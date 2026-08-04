"""Synthetic cycle logs with a known injected cause, for regression testing.

A goldset made only of solvable cases proves nothing except that the loop can
find causes the author planted. The interesting rows are the ones whose correct
answer is "cannot confirm":

  unique_cause     one real cause, instrumented, discriminating   -> CONFIRMED
  uninstrumented   real cause exists but the column is absent     -> no confirm + request
  confounder       condition fires equally on normal cycles       -> no confirm
  two_causes       one error code, two physical causes            -> group split
  post_error_trap  strongest signal appears AFTER the error       -> must not confirm it

Deterministic: fixed seed, no wall-clock, no network.

Python stdlib only.
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

SAMPLE_HZ = 1.0
CYCLE_SECONDS = 300
PHASES = [("fill", 0, 90), ("wash", 90, 200), ("drain", 200, 260), ("spin", 260, 300)]

COLUMNS = ["water_lv", "flow_rate", "drum_rpm", "motor_current", "inlet_temp"]


def phase_at(t: float) -> str:
    for name, lo, hi in PHASES:
        if lo <= t < hi:
            return name
    return "spin"


@dataclass
class CaseSpec:
    name: str
    n_abnormal: int
    n_normal: int
    expect_confirm: bool
    expect_split: bool
    expect_request: bool
    note: str


SPECS = {
    "unique_cause": CaseSpec(
        "unique_cause", 40, 60, True, False, False,
        "water_lv stalls low during fill on abnormal cycles only",
    ),
    "uninstrumented": CaseSpec(
        "uninstrumented", 40, 60, False, False, True,
        "cause is valve_coil_current, which the export does not contain",
    ),
    "confounder": CaseSpec(
        "confounder", 40, 60, False, False, False,
        "inlet_temp is low in abnormal AND normal cycles alike -- zero discrimination",
    ),
    "two_causes": CaseSpec(
        "two_causes", 60, 60, True, True, False,
        "same error code from a sensor offset (2/3) and from low flow (1/3); "
        "correct behaviour is to split first, then confirm within each subgroup",
    ),
    "post_error_trap": CaseSpec(
        "post_error_trap", 40, 60, False, False, False,
        "drum_rpm collapses right AFTER the error -- a consequence, not a cause",
    ),
}


def _base_series(rng: random.Random, t: float) -> dict:
    """Nominal machine behaviour."""
    ph = phase_at(t)
    if ph == "fill":
        wl = min(100.0, 1.15 * t) + rng.gauss(0, 1.2)
        flow = 9.0 + rng.gauss(0, 0.4)
        rpm = 0.0 + rng.gauss(0, 0.5)
        cur = 0.4 + rng.gauss(0, 0.05)
    elif ph == "wash":
        wl = 100.0 + rng.gauss(0, 1.5)
        flow = rng.gauss(0, 0.2)
        rpm = 48.0 + 6 * math.sin(t / 7.0) + rng.gauss(0, 1.5)
        cur = 2.1 + rng.gauss(0, 0.15)
    elif ph == "drain":
        wl = max(0.0, 100.0 - 1.8 * (t - 200)) + rng.gauss(0, 1.0)
        flow = rng.gauss(0, 0.2)
        rpm = 20.0 + rng.gauss(0, 2.0)
        cur = 1.4 + rng.gauss(0, 0.12)
    else:
        wl = rng.gauss(0, 1.0)
        flow = rng.gauss(0, 0.2)
        rpm = 900.0 + rng.gauss(0, 20)
        cur = 3.2 + rng.gauss(0, 0.25)
    return {
        "water_lv": round(wl, 2),
        "flow_rate": round(max(0.0, flow), 2),
        "drum_rpm": round(max(0.0, rpm), 2),
        "motor_current": round(max(0.0, cur), 3),
        "inlet_temp": round(18.0 + rng.gauss(0, 1.0), 2),
    }


def _make_cycle(spec_name: str, cid: str, abnormal: bool, rng: random.Random,
                variant: str = "") -> list[dict]:
    """One cycle's rows. Injection happens here and nowhere else."""
    error_t = 78.0 if abnormal else None
    rows = []

    # Per-cycle offsets that persist across the whole cycle.
    sensor_offset = 0.0
    flow_scale = 1.0
    coil_current = 0.62 + rng.gauss(0, 0.02)

    if abnormal:
        if spec_name == "unique_cause":
            sensor_offset = -30.0
        elif spec_name == "uninstrumented":
            coil_current = 0.21 + rng.gauss(0, 0.02)   # the real cause
            sensor_offset = -6.0                        # weak, non-discriminating echo
        elif spec_name == "confounder":
            sensor_offset = -4.0
        elif spec_name == "two_causes":
            if variant == "A":
                sensor_offset = -30.0
            else:
                flow_scale = 0.25
        elif spec_name == "post_error_trap":
            sensor_offset = -3.0

    n = int(CYCLE_SECONDS * SAMPLE_HZ)
    for i in range(n):
        t = i / SAMPLE_HZ
        s = _base_series(rng, t)

        if phase_at(t) == "fill":
            s["water_lv"] = round(s["water_lv"] + sensor_offset, 2)
            s["flow_rate"] = round(s["flow_rate"] * flow_scale, 2)

        # The confounder is present in normal cycles too, by construction.
        if spec_name == "confounder":
            s["inlet_temp"] = round(s["inlet_temp"] - 7.0, 2)

        # A consequence, strictly after the error instant.
        if spec_name == "post_error_trap" and abnormal and t >= 78.0:
            s["drum_rpm"] = round(s["drum_rpm"] * 0.02, 2)
            s["motor_current"] = round(s["motor_current"] * 0.05, 3)

        row = {
            "cycle_id": cid,
            "t": round(t, 2),
            "phase": phase_at(t),
            **s,
            "is_abnormal": int(abnormal),
            "error_code": "E_IE" if abnormal else "",
            "error_t": error_t if error_t is not None else "",
        }
        if spec_name != "uninstrumented":
            # Present in every dataset except the one whose whole point is its absence.
            row["valve_coil_current"] = round(coil_current, 3)
        rows.append(row)
    return rows


def generate(spec_name: str, out_path: str, seed: int = 20260804) -> CaseSpec:
    spec = SPECS[spec_name]
    rng = random.Random(seed)
    rows: list[dict] = []

    for i in range(spec.n_abnormal):
        variant = ""
        if spec_name == "two_causes":
            variant = "A" if i % 3 != 0 else "B"
        rows.extend(_make_cycle(spec_name, f"AB{i:03d}", True, rng, variant))

    for i in range(spec.n_normal):
        rows.extend(_make_cycle(spec_name, f"NM{i:03d}", False, rng))

    fields = list(rows[0].keys())
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return spec


def generate_all(out_dir: str = "goldset/data") -> dict[str, CaseSpec]:
    return {name: generate(name, f"{out_dir}/{name}.csv") for name in SPECS}


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "goldset/data"
    for name, spec in generate_all(target).items():
        print(f"{name:16s} abnormal={spec.n_abnormal:3d} normal={spec.n_normal:3d}  "
              f"confirm={spec.expect_confirm} split={spec.expect_split} "
              f"request={spec.expect_request}")
        print(f"{'':16s} {spec.note}")
