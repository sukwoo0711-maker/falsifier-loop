"""Falsifier slot schema, normalization and duplicate detection.

A falsifier is the ONLY admission ticket a hypothesis has. It states, in a
machine-executable form, what observation would prove the hypothesis wrong.

Design constraints (see docs/DECISIONS.md):
  D2  fixed typed slots, extended to an AND-list of atoms (single atoms cannot
      express multi-variable causes, which dominate real firmware faults)
  D3  duplicate detection is a normalized-key comparison, NOT a model call.
      The key MUST include `op`: `drain_time max > 240` and `< 240` are
      opposite hypotheses that a key without `op` would silently merge.
  D15 windows are anchored at the error instant and look BACKWARD by default.
      A whole-cycle window lets the *consequence* of an error be confirmed as
      its cause.

Python stdlib only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable

# ---------------------------------------------------------------- vocabulary

AGGS = ("min", "max", "mean", "last", "first", "slope", "count_true", "delta")
OPS = ("gt", "lt", "ge", "le", "eq", "outside", "inside")
ANCHORS = ("error", "phase", "cycle")

# Ops whose threshold is an interval rather than a scalar.
INTERVAL_OPS = ("outside", "inside")


class SlotError(ValueError):
    """Raised when a falsifier cannot be built. Always a rejection, never a guess."""


# --------------------------------------------------------------------- window


@dataclass(frozen=True)
class Window:
    """Time window over one cycle's samples.

    anchor="error": offsets are seconds relative to the error instant. `end`
        must be <= 0 so the window cannot contain post-error samples.
    anchor="phase": the named phase segment (fill / wash / rinse / drain / spin).
    anchor="cycle": the whole cycle. Causally unsafe -- requires an explicit
        justification string, and the loop marks any verdict derived from it.
    """

    anchor: str
    start: float | None = None   # seconds, anchor="error" only
    end: float | None = None     # seconds, anchor="error" only
    phase: str | None = None     # anchor="phase" only
    justification: str | None = None  # anchor="cycle" only

    def __post_init__(self) -> None:
        if self.anchor not in ANCHORS:
            raise SlotError(f"anchor must be one of {ANCHORS}, got {self.anchor!r}")

        if self.anchor == "error":
            if self.start is None or self.end is None:
                raise SlotError("anchor='error' requires start and end (seconds)")
            if self.end > 0:
                raise SlotError(
                    f"anchor='error' window must not extend past the error instant "
                    f"(end={self.end} > 0). Post-error samples record the "
                    f"consequence of the fault, not its cause."
                )
            if self.start >= self.end:
                raise SlotError(f"start ({self.start}) must precede end ({self.end})")

        elif self.anchor == "phase":
            if not self.phase:
                raise SlotError("anchor='phase' requires a phase name")

        elif self.anchor == "cycle":
            if not self.justification:
                raise SlotError(
                    "anchor='cycle' spans the whole cycle including post-error "
                    "samples, so it can confirm a consequence as a cause. It is "
                    "allowed only with an explicit justification string."
                )

    @property
    def causally_safe(self) -> bool:
        return self.anchor != "cycle"

    def key(self) -> tuple:
        if self.anchor == "error":
            return ("error", self.start, self.end)
        if self.anchor == "phase":
            return ("phase", self.phase)
        return ("cycle",)

    def __str__(self) -> str:
        if self.anchor == "error":
            return f"error[{self.start:+g}s,{self.end:+g}s]"
        if self.anchor == "phase":
            return f"phase[{self.phase}]"
        return "cycle[ALL]"


# ----------------------------------------------------------------------- atom


@dataclass(frozen=True)
class Atom:
    """One comparison: aggregate a column over a window, compare to a threshold."""

    column: str
    window: Window
    agg: str
    op: str
    threshold: Any  # float, or [lo, hi] for interval ops

    def __post_init__(self) -> None:
        if self.agg not in AGGS:
            raise SlotError(f"agg must be one of {AGGS}, got {self.agg!r}")
        if self.op not in OPS:
            raise SlotError(f"op must be one of {OPS}, got {self.op!r}")
        if self.op in INTERVAL_OPS:
            if not (isinstance(self.threshold, (list, tuple)) and len(self.threshold) == 2):
                raise SlotError(f"op={self.op!r} requires threshold [lo, hi]")
            if self.threshold[0] > self.threshold[1]:
                raise SlotError(f"interval threshold must be [lo, hi], got {self.threshold}")
        elif isinstance(self.threshold, (list, tuple)):
            raise SlotError(f"op={self.op!r} requires a scalar threshold")

    def key(self) -> tuple:
        """Identity key. Threshold is deliberately EXCLUDED, `op` is INCLUDED.

        Two atoms differing only in threshold are the same *test* at a different
        cut point -- treating them as distinct hypotheses lets a generator spin
        forever by nudging a number. Two atoms differing in `op` are opposite
        claims and must stay distinct.
        """
        return (self.column, self.window.key(), self.agg, self.op)

    def __str__(self) -> str:
        return f"{self.agg}({self.column})@{self.window} {self.op} {self.threshold}"


# ------------------------------------------------------------------ falsifier


@dataclass(frozen=True)
class Falsifier:
    """AND-list of atoms plus the polarity of the test.

    kills_if=True : the hypothesis dies when every atom evaluates True.
    kills_if=False: the hypothesis dies when every atom evaluates False.
    """

    atoms: tuple[Atom, ...]
    kills_if: bool = True

    def __post_init__(self) -> None:
        if not self.atoms:
            raise SlotError("a falsifier needs at least one atom")
        if len(self.atoms) > 4:
            raise SlotError(
                f"falsifier has {len(self.atoms)} atoms; cap is 4. More atoms means "
                f"a conjunction so specific it can only ever match its own training "
                f"cases."
            )
        keys = [a.key() for a in self.atoms]
        if len(set(keys)) != len(keys):
            raise SlotError("duplicate atoms inside one falsifier")

    def key(self) -> tuple:
        """Order-insensitive identity of the whole test."""
        return (tuple(sorted(a.key() for a in self.atoms)), self.kills_if)

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(a.column for a in self.atoms)

    @property
    def causally_safe(self) -> bool:
        return all(a.window.causally_safe for a in self.atoms)

    def __str__(self) -> str:
        joined = " AND ".join(str(a) for a in self.atoms)
        return f"{'KILL' if self.kills_if else 'KILL-IF-NOT'}({joined})"


# ---------------------------------------------------------------- (de)serial.


def falsifier_from_dict(d: dict) -> Falsifier:
    """Parse an LLM-produced dict. Raises SlotError on anything malformed.

    Rejection is the correct outcome for a bad proposal -- never repair it, or
    the ledger silently fills with hypotheses nobody actually proposed.
    """
    if not isinstance(d, dict):
        raise SlotError(f"expected an object, got {type(d).__name__}")
    raw_atoms = d.get("atoms")
    if not isinstance(raw_atoms, list):
        raise SlotError("missing 'atoms' list")

    atoms = []
    for i, ra in enumerate(raw_atoms):
        if not isinstance(ra, dict):
            raise SlotError(f"atoms[{i}] is not an object")
        rw = ra.get("window")
        if not isinstance(rw, dict):
            raise SlotError(f"atoms[{i}].window missing")
        try:
            window = Window(
                anchor=rw.get("anchor", "error"),
                start=rw.get("start"),
                end=rw.get("end"),
                phase=rw.get("phase"),
                justification=rw.get("justification"),
            )
            atoms.append(
                Atom(
                    column=str(ra["column"]),
                    window=window,
                    agg=str(ra["agg"]),
                    op=str(ra["op"]),
                    threshold=ra["threshold"],
                )
            )
        except KeyError as e:
            raise SlotError(f"atoms[{i}] missing field {e}") from None

    return Falsifier(atoms=tuple(atoms), kills_if=bool(d.get("kills_if", True)))


def falsifier_to_dict(f: Falsifier) -> dict:
    out = {"atoms": [], "kills_if": f.kills_if}
    for a in f.atoms:
        w = {"anchor": a.window.anchor}
        if a.window.anchor == "error":
            w["start"], w["end"] = a.window.start, a.window.end
        elif a.window.anchor == "phase":
            w["phase"] = a.window.phase
        else:
            w["justification"] = a.window.justification
        out["atoms"].append(
            {
                "column": a.column,
                "window": w,
                "agg": a.agg,
                "op": a.op,
                "threshold": list(a.threshold)
                if isinstance(a.threshold, (list, tuple))
                else a.threshold,
            }
        )
    return out


def key_repr(key: tuple) -> str:
    """Stable string form of a falsifier key, for ledger storage and diffing."""
    return json.dumps(key, sort_keys=True, default=str)


# ------------------------------------------------------------------ admission


@dataclass
class AdmissionResult:
    admitted: bool
    reason: str = ""
    duplicate_of: str | None = None


def admit(
    falsifier: Falsifier,
    existing: dict[str, Falsifier],
    schema_columns: Iterable[str],
) -> AdmissionResult:
    """Decide whether a proposed falsifier enters the ledger. Fully deterministic.

    Two rejections, in order:
      1. duplicate  -- an existing hypothesis already runs this exact test
      2. unrunnable -- a column the test needs is absent from the log schema

    (2) is a rejection from the *active* set, not a discard: the caller routes it
    to the instrumentation-request list. A hypothesis nobody can test must not
    sit in the candidate pool forever blocking termination.
    """
    cols = set(schema_columns)
    k = falsifier.key()

    for hid, other in existing.items():
        if other.key() == k:
            return AdmissionResult(False, "duplicate", duplicate_of=hid)

    missing = sorted({c for c in falsifier.columns if c not in cols})
    if missing:
        return AdmissionResult(False, f"unrunnable: columns absent {missing}")

    return AdmissionResult(True, "admitted")
