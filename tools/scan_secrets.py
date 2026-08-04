"""Pre-push gate: refuse to publish anything that looks like proprietary content.

"We will keep company material out of this repo" is an intention, not a control.
Intentions do not survive the day you paste a real guard condition into an
example to check something. This script is the control: it runs before every
push and exits non-zero on a hit.

Deliberately noisy. A false positive costs one `--allow` entry; a false
negative costs a disclosure that cannot be undone by deleting the commit.

Python stdlib only.  Usage:  python tools/scan_secrets.py [--staged]
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOW_FILE = ROOT / "tools" / "allowlist.txt"

# Paths where synthetic fixtures legitimately live.
SYNTHETIC_OK = ("goldset/", "tests/")

BINARY_EXT = {".png", ".jpg", ".gif", ".pdf", ".zip", ".xlsx", ".bin", ".hex",
              ".elf", ".pyc", ".pyo", ".so", ".dll"}

# Never scanned: not shipped, and their build paths are not disclosures.
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"}

RULES: list[tuple[str, str, str]] = [
    # (id, regex, why it matters)
    ("real-source", r"(?m)^\s*#\s*include\s+[\"<](?!stdio|stdlib|string|stdint|stdbool)",
     "C source with non-standard includes suggests real firmware was copied in"),
    ("abs-path-win", r"[A-Za-z]:\\\\?(?:Users|Program Files|SVN|work|proj)",
     "absolute Windows path leaks a machine or share layout"),
    ("abs-path-nix", r"(?<![\w.])/(?:home|mnt|nas|svn)/[A-Za-z0-9_.-]+/",
     "absolute POSIX path leaks a machine or share layout"),
    ("internal-host", r"\b[a-z0-9-]+\.(?:local|intra|internal|corp|lan)\b",
     "internal hostname"),
    ("private-ip", r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b",
     "private network address"),
    ("confidential", r"(?i)\b(confidential|proprietary|사내한|대외비|기밀|사외비)\b",
     "explicit confidentiality marking"),
    ("model-code", r"\b(?:WF|WD|DV|DW)[- ]?\d{2,4}[A-Z]{1,3}\d*\b",
     "looks like a product model number"),
    ("jira-ticket", r"\b[A-Z]{2,6}-\d{3,6}\b",
     "internal tracker ticket id"),
    ("credential", r"(?i)\b(api[_-]?key|secret|passwd|password|token)\s*[:=]\s*['\"][^'\"]{8,}",
     "hardcoded credential"),
    ("email", r"\b[A-Za-z0-9._%+-]+@(?!example\.|users\.noreply)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
     "email address"),
]


def load_allowlist() -> list[tuple[str | None, str, str]]:
    """Entries are `rule|fragment` or `path|rule|fragment`.

    The path-scoped form matters: allowing the word 대외비 everywhere because
    SECURITY.md documents the rule would disable the rule. Scope it to the file
    that legitimately contains it.
    """
    if not ALLOW_FILE.exists():
        return []
    out = []
    for ln in ALLOW_FILE.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) == 2:
            out.append((None, parts[0], parts[1]))
        elif len(parts) == 3:
            out.append((parts[0], parts[1], parts[2]))
    return out


def allowed(entries, rel: str, rid: str, frag: str) -> bool:
    return any(
        r == rid and f == frag and (p is None or p == rel)
        for p, r, f in entries
    )


def target_files(staged: bool) -> list[Path]:
    if staged:
        out = subprocess.run(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        paths = [ROOT / p for p in out.stdout.split() if (ROOT / p).is_file()]
    else:
        paths = [p for p in ROOT.rglob("*") if p.is_file()]
    return [
        p for p in paths
        if not SKIP_DIRS & set(p.parts) and p.suffix.lower() not in BINARY_EXT
    ]


def scan(staged: bool = False) -> int:
    allow = load_allowlist()
    compiled = [(rid, re.compile(rx), why) for rid, rx, why in RULES]
    hits: list[tuple[str, int, str, str, str]] = []

    for path in target_files(staged):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith("tools/") and path.name in ("scan_secrets.py", "allowlist.txt"):
            continue  # the rules themselves and their exceptions
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        for rid, rx, why in compiled:
            for m in rx.finditer(text):
                frag = m.group(0).strip()
                if allowed(allow, rel, rid, frag):
                    continue
                line = text[: m.start()].count("\n") + 1
                hits.append((rel, line, rid, frag, why))

    # Real cycle data must never ship. Synthetic fixtures are generated, not stored.
    for path in target_files(staged):
        rel = path.relative_to(ROOT).as_posix()
        if path.suffix.lower() in (".csv", ".log", ".dat") and not rel.startswith(SYNTHETIC_OK):
            hits.append((rel, 0, "data-file",
                         path.name, "raw data file outside goldset/ -- generate, do not commit"))
        if path.suffix.lower() in (".c", ".h") and not rel.startswith(SYNTHETIC_OK):
            hits.append((rel, 0, "source-file",
                         path.name, "C source outside tests/ -- this repo ships no firmware"))

    if not hits:
        n = len(target_files(staged))
        print(f"scan_secrets: clean ({n} files, {len(RULES)} rules)")
        return 0

    print(f"scan_secrets: {len(hits)} finding(s) -- push blocked\n")
    for rel, line, rid, frag, why in sorted(hits):
        loc = f"{rel}:{line}" if line else rel
        print(f"  [{rid}] {loc}\n      {frag[:100]}\n      {why}")
    print(
        f"\nIf a finding is genuinely harmless, add it to "
        f"{ALLOW_FILE.relative_to(ROOT).as_posix()} as `path|rule-id|fragment`\n"
        f"(path-scoped; the unscoped `rule-id|fragment` form allows it everywhere).\n"
        f"Do not disable a rule to make this pass."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(scan(staged="--staged" in sys.argv))
