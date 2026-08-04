"""Static extraction of error-setting sites and their guard conditions from C.

This runs at BUILD TIME, once, and never sends source text anywhere (see
docs/SECURITY.md). Output is a JSON table the runtime loop reads.

Honest scope statement (D22). A brace-depth scanner is not a compiler. It
reliably finds direct call sites and their enclosing `if`/`while` conditions in
straight-line code. It does NOT resolve:

  * error sites hidden behind macros            -> ERR_SET(WATER, TIMEOUT)
  * per-model conditional compilation           -> #ifdef MODEL_X
  * state tables and function pointers          -> handlers[state]()
  * flags set in an ISR and consumed later      -> cross-context data flow

Every one of those makes the extracted guard set NARROWER than the real one,
which would let a wrong path be declared unique. So each site carries a
`confidence` and a list of `caveats`, and the loop routes anything below
`high` to UNDECIDED rather than to a verdict. Silent under-extraction is the
failure mode this module exists to make loud.

Python stdlib only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

# Call sites that assign an error code. Extend per codebase.
DEFAULT_SETTER_PATTERNS = (
    r"\bset_error\s*\(\s*(?P<code>[A-Za-z_][A-Za-z0-9_]*)",
    r"\berr(?:or)?_code\s*=\s*(?P<code>[A-Za-z_][A-Za-z0-9_]*)",
    r"\bERR_SET\s*\(\s*(?P<code>[A-Za-z_][A-Za-z0-9_]*)",
    r"\bfault_raise\s*\(\s*(?P<code>[A-Za-z_][A-Za-z0-9_]*)",
)

CONTROL_RE = re.compile(r"\b(if|while|for|switch|else\s+if)\b\s*\(")
MACRO_DEF_RE = re.compile(r"^\s*#\s*define\s+(\w+)\s*\(")
IFDEF_RE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif)\b(?P<cond>.*)")
ENDIF_RE = re.compile(r"^\s*#\s*endif\b")
ELSE_RE = re.compile(r"^\s*#\s*else\b")
FNPTR_RE = re.compile(r"\(\s*\*\s*\w+\s*\)\s*\(|\w+\s*\[\s*\w+\s*\]\s*\(")

CONFIDENCE_ORDER = {"low": 0, "medium": 1, "high": 2}


@dataclass
class GuardSite:
    """One place the firmware raises an error code, with its path condition."""

    error_code: str
    file: str
    line: int
    guards: list[str] = field(default_factory=list)      # innermost last
    ifdefs: list[str] = field(default_factory=list)
    confidence: str = "high"
    caveats: list[str] = field(default_factory=list)
    setter: str = ""

    def demote(self, level: str, caveat: str) -> None:
        if CONFIDENCE_ORDER[level] < CONFIDENCE_ORDER[self.confidence]:
            self.confidence = level
        if caveat not in self.caveats:
            self.caveats.append(caveat)

    @property
    def symbols(self) -> list[str]:
        """Identifiers appearing in guard conditions -- the mapping targets."""
        out: list[str] = []
        for g in self.guards:
            for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", g):
                s = m.group(1)
                if s not in out and not s.isupper() and s not in ("if", "while", "for"):
                    out.append(s)
        return out


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _condition_at(text: str, open_paren: int) -> tuple[str, int]:
    """Return the parenthesized condition starting at `open_paren` and its end."""
    depth, i = 0, open_paren
    while i < len(text):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[open_paren + 1 : i].strip(), i
        i += 1
    return text[open_paren + 1 :].strip(), len(text)


def extract_file(path: str, setter_patterns=DEFAULT_SETTER_PATTERNS) -> list[GuardSite]:
    """Extract every error-setting site in one translation unit."""
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    text = _strip_comments(raw)
    lines = text.splitlines()

    macro_names = {m.group(1) for line in lines if (m := MACRO_DEF_RE.match(line))}

    # Walk once, tracking brace depth so we know which guards enclose an offset.
    # stack entries: (depth_at_open, condition_text, kind)
    guard_stack: list[tuple[int, str, str]] = []
    ifdef_stack: list[str] = []
    sites: list[GuardSite] = []
    depth = 0
    offset = 0
    saw_fnptr = False

    setter_res = [re.compile(p) for p in setter_patterns]

    for lineno, line in enumerate(lines, start=1):
        if (m := IFDEF_RE.match(line)):
            ifdef_stack.append(m.group("cond").strip() or m.group(1))
        elif ENDIF_RE.match(line):
            if ifdef_stack:
                ifdef_stack.pop()
        elif ELSE_RE.match(line) and ifdef_stack:
            ifdef_stack[-1] = f"!({ifdef_stack[-1]})"

        if FNPTR_RE.search(line):
            saw_fnptr = True

        # Opening control statements on this line.
        for cm in CONTROL_RE.finditer(line):
            cond, end = _condition_at(line, line.index("(", cm.start()))
            guard_stack.append((depth, cond, cm.group(1)))

        # Error setters on this line, guarded by whatever is currently open.
        for sre in setter_res:
            for sm in sre.finditer(line):
                site = GuardSite(
                    error_code=sm.group("code"),
                    file=str(path),
                    line=lineno,
                    guards=[c for _, c, k in guard_stack if k != "switch"],
                    ifdefs=list(ifdef_stack),
                    setter=sm.group(0).split("(")[0].strip(),
                )
                if site.setter.upper() == site.setter and site.setter in macro_names:
                    site.demote(
                        "low",
                        f"setter '{site.setter}' is a macro defined in this file; "
                        f"the guards inside the macro body are not visible here",
                    )
                elif site.setter.upper() == site.setter:
                    site.demote(
                        "medium",
                        f"setter '{site.setter}' looks like a macro; its definition "
                        f"was not found in this file",
                    )
                if site.ifdefs:
                    site.demote(
                        "medium",
                        f"site is inside conditional compilation ({', '.join(site.ifdefs)}); "
                        f"reachability depends on the build config",
                    )
                if saw_fnptr:
                    site.demote(
                        "medium",
                        "file dispatches through function pointers or a state table; "
                        "callers reaching this site may add guards not seen here",
                    )
                if not site.guards:
                    site.demote(
                        "medium",
                        "no enclosing condition found -- either unconditional, or the "
                        "guard lives in the caller",
                    )
                sites.append(site)

        # Close scopes that ended on this line.
        depth += line.count("{")
        closed = line.count("}")
        depth -= closed
        while guard_stack and guard_stack[-1][0] >= depth:
            guard_stack.pop()
        offset += len(line) + 1

    return sites


def extract_tree(root: str, exts=(".c", ".h")) -> list[GuardSite]:
    sites: list[GuardSite] = []
    for p in sorted(Path(root).rglob("*")):
        if p.suffix in exts and p.is_file():
            sites.extend(extract_file(str(p)))
    return sites


def coverage_report(sites: list[GuardSite]) -> dict:
    """What the extractor is and is not sure about. Print this before trusting it."""
    by_conf: dict[str, int] = {"high": 0, "medium": 0, "low": 0}
    caveats: dict[str, int] = {}
    for s in sites:
        by_conf[s.confidence] += 1
        for c in s.caveats:
            head = c.split(";")[0].split("--")[0].strip()
            caveats[head] = caveats.get(head, 0) + 1
    total = len(sites) or 1
    return {
        "sites": len(sites),
        "error_codes": sorted({s.error_code for s in sites}),
        "by_confidence": by_conf,
        "high_confidence_ratio": round(by_conf["high"] / total, 3),
        "caveats": dict(sorted(caveats.items(), key=lambda kv: -kv[1])),
        "unmapped_symbols": sorted({sym for s in sites for sym in s.symbols}),
    }


def save(sites: list[GuardSite], path: str) -> None:
    Path(path).write_text(
        json.dumps(
            {"sites": [asdict(s) for s in sites], "coverage": coverage_report(sites)},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def load(path: str) -> list[GuardSite]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [GuardSite(**s) for s in data["sites"]]


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("usage: python -m core.guards <source-root> <out.json>")
        raise SystemExit(2)
    found = extract_tree(sys.argv[1])
    save(found, sys.argv[2])
    rep = coverage_report(found)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if rep["high_confidence_ratio"] < 0.5:
        print(
            "\nWARNING: more than half of the extracted sites are uncertain. "
            "Treat 'unique path' verdicts from this table as unproven.",
        )
