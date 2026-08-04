"""Step F adapters: the only place a model is consulted.

Two stages, on purpose:

  propose   a capable model writes hypotheses in prose      (GEMINI)
  transcribe a small local model fills the typed slots      (local, GBNF-constrained)

Splitting them is not ceremony. Slot-filling is a translation task a weak model
does reliably under a grammar; hypothesis generation is not. Asking one model to
do both means the harder task drags the easier one down, and a malformed slot
loses a hypothesis that was fine.

Neither adapter is trusted. Everything they return passes through the
deterministic gates in slots.admit() before it can enter the ledger.

What is NOT sent to either model: source code text. The generator receives
symbol names, error codes, file:line anchors and column names -- never file
contents. See docs/SECURITY.md.

Python stdlib only. Model access is by subprocess against whatever CLI the
environment already has, so this package installs nothing.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

PROPOSE_PROMPT = """\
You are proposing FALSIFIABLE hypotheses about the cause of a firmware error.

You are not being asked which hypothesis is right. Something else decides that,
by running your falsifiers against logged data. Your job is to propose tests
that could kill a candidate.

Rules:
- Every hypothesis needs a falsifier: an observation that, if seen, proves the
  hypothesis WRONG. No falsifier means the hypothesis is discarded unread.
- The falsifier may only reference the columns listed below. A hypothesis about
  a signal that is not logged is still useful -- say so explicitly and it goes
  to the instrumentation-request list.
- Windows must end at or before the error instant. A signal that changes only
  after the error is a consequence, not a cause.
- Do not repeat a test already listed under ALREADY TESTED.
- Cover the four axes: sensor, actuator, control_logic, environment. One each.

SURVIVING HYPOTHESES
{surviving}

ALREADY KILLED (and by what)
{killed}

AVAILABLE LOG COLUMNS
{columns}

ALREADY TESTED (column, window, aggregate, operator)
{tested}

Return {n} hypotheses. For each: a one-sentence claim in Korean, the axis, and
the falsifier in plain words (which column, over what window before the error,
which aggregate, which comparison, what threshold).
"""

TRANSCRIBE_PROMPT = """\
Convert each hypothesis below into the JSON schema. Do not add, drop, or
reinterpret hypotheses -- transcribe only.

Allowed columns: {columns}
Allowed aggregates: min, max, mean, last, first, slope, count_true, delta
Allowed operators: gt, lt, ge, le, eq, outside, inside
Window: {{"anchor":"error","start":<negative seconds>,"end":<0 or negative>}}
     or {{"anchor":"phase","phase":"<name>"}}

kills_if=true means the hypothesis dies when every atom is true.

HYPOTHESES
{prose}

Output only JSON: {{"proposals":[{{"claim":...,"axis":...,"falsifier":{{...}}}}]}}
"""


@dataclass
class CliModel:
    """A model reachable as a command line. No SDK, no package install.

    argv uses {prompt} as a placeholder, or the prompt goes to stdin when the
    placeholder is absent.
    """

    argv: list[str]
    timeout: int = 180
    name: str = "model"

    def __call__(self, prompt: str) -> str:
        args = [a.replace("{prompt}", prompt) for a in self.argv]
        stdin = None if any("{prompt}" in a for a in self.argv) else prompt
        proc = subprocess.run(
            args, input=stdin, capture_output=True, text=True,
            timeout=self.timeout, encoding="utf-8", errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"{self.name} exited {proc.returncode}: {proc.stderr[:400]}")
        return proc.stdout


def gemini_cli(model: str = "gemini-2.5-pro") -> CliModel:
    return CliModel(argv=["gemini", "-m", model, "-p", "{prompt}"], name="gemini")


def llama_cpp(binary: str, model_path: str, grammar: str = "schema/falsifier.gbnf",
              n_predict: int = 1024) -> CliModel:
    """Local slot-filler with grammar-constrained decoding.

    The grammar is what makes a small model usable here: unconstrained JSON
    compliance is unreliable enough to corrupt the ledger, while a grammar makes
    malformed output structurally impossible without touching the reasoning.
    """
    return CliModel(
        argv=[binary, "-m", model_path, "--grammar-file", grammar,
              "-n", str(n_predict), "--temp", "0", "-p", "{prompt}"],
        name="llama.cpp",
    )


def _extract_json(text: str) -> dict:
    """Pull the JSON object out of whatever framing the CLI added."""
    text = re.sub(r"^\s*```(?:json)?|```\s*$", "", text.strip(), flags=re.M)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in model output")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("unterminated JSON object in model output")


@dataclass
class TwoStageGenerator:
    """propose (capable model) -> transcribe (small local model under a grammar)."""

    proposer: CliModel
    transcriber: CliModel | None = None
    log_dir: Path | None = None
    calls: int = field(default=0, init=False)

    def propose(self, context: dict, n: int = 4) -> list[dict]:
        surviving = "\n".join(
            f"- {h['id']}: {h['claim']}  [{h['code_anchor']}]"
            for h in context.get("surviving", [])
        ) or "(none)"
        killed = "\n".join(
            f"- {h['claim']}  <- {h['killed_by']}"
            for h in context.get("killed", [])
        ) or "(none)"
        columns = ", ".join(context.get("available_columns", []))
        tested = "\n".join(str(t) for t in context.get("already_tested", [])) or "(none)"

        prose = self.proposer(
            PROPOSE_PROMPT.format(surviving=surviving, killed=killed,
                                  columns=columns, tested=tested, n=n)
        )
        self._log("propose", prose)

        raw = (
            self.transcriber(TRANSCRIBE_PROMPT.format(columns=columns, prose=prose))
            if self.transcriber else prose
        )
        self._log("transcribe", raw)

        try:
            return _extract_json(raw).get("proposals", [])
        except (ValueError, json.JSONDecodeError) as e:
            # A parse failure is a rejected round, not a crash. The loop counts
            # it as zero progress and stalls out if it keeps happening -- which
            # is the correct signal that the generator is not usable.
            self._log("parse_error", f"{e}\n{raw[:2000]}")
            return []

    def _log(self, stage: str, text: str) -> None:
        self.calls += 1
        if not self.log_dir:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / f"{self.calls:03d}-{stage}.txt").write_text(text, encoding="utf-8")


@dataclass
class ReplayGenerator:
    """Fixed proposals from a file. For tests and for replaying a past run."""

    proposals: list[dict]
    served: int = field(default=0, init=False)

    @staticmethod
    def from_file(path: str) -> "ReplayGenerator":
        return ReplayGenerator(json.loads(Path(path).read_text(encoding="utf-8")))

    def propose(self, context: dict, n: int = 4) -> list[dict]:
        batch = self.proposals[self.served : self.served + n]
        self.served += len(batch)
        return batch
