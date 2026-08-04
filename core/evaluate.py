"""Deterministic evaluation of falsifiers against cycle logs.

No model is consulted here. This module is the only thing allowed to decide
whether a hypothesis lives or dies (D1).

Three verdicts, never two (D7). Collapsing UNDECIDED into EXCLUDED silently
kills hypotheses about variables the log does not record -- and in firmware,
the true cause is usually exactly such a variable.

A control group is mandatory (D14). Without normal cycles, a condition true in
every abnormal case is indistinguishable from a condition true in every cycle,
so nothing can be falsified and every run is vacuous.

Python stdlib only.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterator, Sequence

from .slots import Atom, Falsifier, Window


class Verdict(str, Enum):
    EXCLUDED = "excluded"      # the guard/falsifier proves this cannot be it
    CANDIDATE = "candidate"    # survived; still in the running
    UNDECIDED = "undecided"    # cannot be evaluated -- never treated as excluded


class Undecided(str, Enum):
    COLUMN_MISSING = "column_missing"
    INSUFFICIENT_SAMPLES = "insufficient_samples"
    SCALE_UNKNOWN = "scale_unknown"
    TIME_RESOLUTION = "time_resolution"
    NO_CONTROL_GROUP = "no_control_group"


MIN_SAMPLES_IN_WINDOW = 3


class DataError(ValueError):
    pass


# ------------------------------------------------------------------- dataset


@dataclass
class Cycle:
    """One washing cycle: metadata plus a time series of samples."""

    cycle_id: str
    is_abnormal: bool
    error_code: str | None
    error_t: float | None                 # seconds from cycle start, None if normal
    samples: list[dict[str, float]]       # each has a "t" key
    meta: dict[str, str] = field(default_factory=dict)
    anchor_t: float | None = None         # where an error-anchored window starts

    def phase_bounds(self, phase: str) -> tuple[float, float] | None:
        ts = [s["t"] for s in self.samples if s.get("phase") == phase]
        return (min(ts), max(ts)) if ts else None


@dataclass
class Dataset:
    cycles: list[Cycle]
    columns: set[str]
    firmware_rev: str | None = None

    @property
    def cases(self) -> list[Cycle]:
        return [c for c in self.cycles if c.is_abnormal]

    @property
    def controls(self) -> list[Cycle]:
        return [c for c in self.cycles if not c.is_abnormal]

    def align_control_anchors(self) -> None:
        """Give normal cycles a pseudo error instant so windows are comparable.

        Without this, an error-anchored window on a normal cycle has nowhere to
        anchor and falls back to the end of the cycle -- so the case group is
        scored over the fill phase while the control group is scored over spin.
        Every falsifier then looks perfectly discriminating, because it is
        comparing two different parts of the machine's operation rather than
        two populations. Anchoring controls at the median case error time keeps
        both groups over the same phase.
        """
        ts = sorted(c.error_t for c in self.cases if c.error_t is not None)
        if not ts:
            return
        median = ts[len(ts) // 2]
        for c in self.cycles:
            if c.is_abnormal:
                c.anchor_t = c.error_t
            else:
                last = c.samples[-1]["t"] if c.samples else median
                c.anchor_t = min(median, last)

    def require_control_group(self, minimum: int = 10) -> None:
        """Refuse to run without controls rather than producing a vacuous result."""
        n = len(self.controls)
        if n < minimum:
            raise DataError(
                f"control group too small: {n} normal cycles (need >= {minimum}). "
                f"Without controls, a condition true in every abnormal case cannot "
                f"be distinguished from a condition true in every cycle, and no "
                f"falsifier means anything. Widen the export instead of lowering "
                f"this bound."
            )

    def subset(self, cycle_ids: Sequence[str]) -> "Dataset":
        keep = set(cycle_ids)
        return Dataset(
            cycles=[c for c in self.cycles if c.cycle_id in keep or not c.is_abnormal],
            columns=set(self.columns),
            firmware_rev=self.firmware_rev,
        )


def load_csv(path: str, *, cycle_col="cycle_id", t_col="t",
             abnormal_col="is_abnormal", error_col="error_code",
             error_t_col="error_t") -> Dataset:
    """Load a long-format CSV: one row per (cycle, timestamp).

    Non-numeric values become string metadata rather than silently becoming NaN.
    """
    by_cycle: dict[str, list[dict]] = defaultdict(list)
    columns: set[str] = set()
    meta: dict[str, dict] = {}

    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            cid = row.get(cycle_col)
            if not cid:
                continue
            sample: dict[str, float] = {}
            for k, v in row.items():
                if k in (cycle_col, abnormal_col, error_col, error_t_col):
                    continue
                if v is None or v == "":
                    continue
                try:
                    sample[k] = float(v)
                    columns.add(k)
                except ValueError:
                    sample[k] = v          # e.g. phase names
                    columns.add(k)
            if t_col not in sample:
                raise DataError(f"row in cycle {cid} has no '{t_col}' column")
            by_cycle[cid].append(sample)
            if cid not in meta:
                meta[cid] = {
                    "is_abnormal": str(row.get(abnormal_col, "0")).strip().lower()
                    in ("1", "true", "yes"),
                    "error_code": row.get(error_col) or None,
                    "error_t": row.get(error_t_col) or None,
                }

    cycles = []
    for cid, samples in by_cycle.items():
        m = meta[cid]
        try:
            err_t = float(m["error_t"]) if m["error_t"] else None
        except ValueError:
            err_t = None
        cycles.append(
            Cycle(
                cycle_id=cid,
                is_abnormal=bool(m["is_abnormal"]),
                error_code=m["error_code"],
                error_t=err_t,
                samples=sorted(samples, key=lambda s: s["t"]),
            )
        )
    columns.discard(t_col)
    ds = Dataset(cycles=cycles, columns=columns)
    ds.align_control_anchors()
    return ds


# ------------------------------------------------------------------ windowing


def slice_window(cycle: Cycle, w: Window) -> list[dict] | Undecided:
    if w.anchor == "error":
        base = cycle.anchor_t if cycle.anchor_t is not None else cycle.error_t
        if base is None:
            # No anchor was assigned. Refusing beats guessing: an arbitrary
            # anchor silently compares incomparable segments.
            return Undecided.TIME_RESOLUTION
        lo, hi = base + w.start, base + w.end
        rows = [s for s in cycle.samples if lo <= s["t"] <= hi]
    elif w.anchor == "phase":
        rows = [s for s in cycle.samples if s.get("phase") == w.phase]
    else:
        rows = list(cycle.samples)

    if len(rows) < MIN_SAMPLES_IN_WINDOW:
        return Undecided.INSUFFICIENT_SAMPLES
    return rows


def aggregate(rows: list[dict], column: str, agg: str) -> float | Undecided:
    vals = [r[column] for r in rows if column in r and isinstance(r[column], (int, float))]
    if not vals:
        return Undecided.COLUMN_MISSING
    if len(vals) < MIN_SAMPLES_IN_WINDOW and agg in ("slope", "mean", "delta"):
        return Undecided.INSUFFICIENT_SAMPLES

    if agg == "min":
        return min(vals)
    if agg == "max":
        return max(vals)
    if agg == "mean":
        return sum(vals) / len(vals)
    if agg == "first":
        return vals[0]
    if agg == "last":
        return vals[-1]
    if agg == "delta":
        return vals[-1] - vals[0]
    if agg == "count_true":
        return float(sum(1 for v in vals if v))
    if agg == "slope":
        ts = [r["t"] for r in rows if column in r and isinstance(r[column], (int, float))]
        n = len(ts)
        mt, mv = sum(ts) / n, sum(vals) / n
        denom = sum((t - mt) ** 2 for t in ts)
        if denom == 0:
            return Undecided.TIME_RESOLUTION
        return sum((t - mt) * (v - mv) for t, v in zip(ts, vals)) / denom
    raise DataError(f"unknown agg {agg!r}")


def compare(value: float, op: str, threshold) -> bool:
    if op == "gt":
        return value > threshold
    if op == "lt":
        return value < threshold
    if op == "ge":
        return value >= threshold
    if op == "le":
        return value <= threshold
    if op == "eq":
        return math.isclose(value, threshold, rel_tol=1e-9, abs_tol=1e-9)
    if op == "inside":
        return threshold[0] <= value <= threshold[1]
    if op == "outside":
        return not (threshold[0] <= value <= threshold[1])
    raise DataError(f"unknown op {op!r}")


def eval_atom(cycle: Cycle, atom: Atom) -> bool | Undecided:
    rows = slice_window(cycle, atom.window)
    if isinstance(rows, Undecided):
        return rows
    value = aggregate(rows, atom.column, atom.agg)
    if isinstance(value, Undecided):
        return value
    return compare(value, atom.op, atom.threshold)


def eval_falsifier(cycle: Cycle, f: Falsifier) -> bool | Undecided:
    """True means the falsifier FIRED on this cycle (kill condition met)."""
    results = [eval_atom(cycle, a) for a in f.atoms]
    undecided = [r for r in results if isinstance(r, Undecided)]
    if undecided:
        return undecided[0]
    all_true = all(results)
    return all_true if f.kills_if else not all_true


# --------------------------------------------------------------- group result


@dataclass
class Evidence:
    """Outcome of running one falsifier over a case group plus the control group."""

    verdict: Verdict
    fired_cases: list[str] = field(default_factory=list)
    survived_cases: list[str] = field(default_factory=list)
    undecided_cases: dict[str, str] = field(default_factory=dict)
    control_fire_rate: float | None = None
    reason: str = ""

    @property
    def case_fire_rate(self) -> float | None:
        decided = len(self.fired_cases) + len(self.survived_cases)
        return len(self.fired_cases) / decided if decided else None

    @property
    def discrimination(self) -> float | None:
        """control fire rate minus case fire rate.

        A falsifier earns its keep by firing on normal cycles and NOT firing on
        the abnormal ones -- that is what makes a surviving hypothesis mean
        something. Near zero means the test behaves identically on both
        populations: it is measuring the machine, not the fault, and a
        hypothesis that "survives" it has not actually been tested.
        """
        if self.case_fire_rate is None or self.control_fire_rate is None:
            return None
        return self.control_fire_rate - self.case_fire_rate

    def splits(self) -> bool:
        """True when the case group divided instead of settling one way."""
        return bool(self.fired_cases) and bool(self.survived_cases)


def run_falsifier(
    ds: Dataset,
    f: Falsifier,
    case_ids: Sequence[str] | None = None,
    *,
    min_group: int = 5,
    min_discrimination: float = 0.15,
) -> Evidence:
    """Execute one falsifier. This is where hypotheses actually die."""
    ds.require_control_group()

    cases = [c for c in ds.cases if case_ids is None or c.cycle_id in set(case_ids)]
    if len(cases) < min_group:
        return Evidence(
            verdict=Verdict.UNDECIDED,
            reason=f"{Undecided.INSUFFICIENT_SAMPLES.value}: group has {len(cases)} "
                   f"cases, minimum is {min_group}",
        )

    ev = Evidence(verdict=Verdict.CANDIDATE)
    for c in cases:
        r = eval_falsifier(c, f)
        if isinstance(r, Undecided):
            ev.undecided_cases[c.cycle_id] = r.value
        elif r:
            ev.fired_cases.append(c.cycle_id)
        else:
            ev.survived_cases.append(c.cycle_id)

    if len(ev.undecided_cases) == len(cases):
        ev.verdict = Verdict.UNDECIDED
        ev.reason = sorted(set(ev.undecided_cases.values()))[0]
        return ev

    controls = ds.controls
    fired = sum(1 for c in controls if eval_falsifier(c, f) is True)
    decided_ctrl = sum(1 for c in controls if not isinstance(eval_falsifier(c, f), Undecided))
    ev.control_fire_rate = fired / decided_ctrl if decided_ctrl else None

    disc = ev.discrimination
    if not ev.survived_cases:
        ev.verdict = Verdict.EXCLUDED
        ev.reason = "falsifier fired on every decided case"
    elif ev.splits():
        ev.verdict = Verdict.CANDIDATE
        ev.reason = "case group split -- see loop._split()"
    elif disc is not None and disc < min_discrimination:
        # Survival by non-event. The falsifier stayed silent on the abnormal
        # cases, but it stays just as silent on normal ones, so nothing was
        # actually ruled out. Counting this as evidence is how a loop talks
        # itself into a conclusion.
        ev.verdict = Verdict.UNDECIDED
        ev.reason = (
            f"non_discriminating: fires on {ev.control_fire_rate:.0%} of normal "
            f"cycles vs {ev.case_fire_rate:.0%} of cases "
            f"(discrimination {disc:+.2f} < {min_discrimination})"
        )
    else:
        ev.verdict = Verdict.CANDIDATE
        ev.reason = "falsifier did not fire; hypothesis survives"

    if not f.causally_safe:
        ev.reason += " [WARNING: whole-cycle window, may confirm a consequence as a cause]"
    return ev
