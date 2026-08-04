"""Goldset regression. Run: python -m tests.test_regression

The gate is FALSE CONFIRMATIONS = 0. Everything else is a quality metric that
may move as models change; a false confirmation means a deterministic gate is
broken, which no model swap can excuse.

Python stdlib only -- no pytest required.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.evaluate import Dataset, load_csv, run_falsifier          # noqa: E402
from core.ledger import Hypothesis, Ledger, Status                  # noqa: E402
from core.loop import (Budget, Config, Termination, instrumentation_requests,  # noqa: E402
                       run)
from core.slots import (Atom, Falsifier, SlotError, Window, admit,  # noqa: E402
                        falsifier_from_dict)
from goldset.gen_synthetic import SPECS, generate                   # noqa: E402

FAILURES: list[str] = []
CHECKS = 0


def check(cond: bool, label: str) -> bool:
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILURES.append(label)
        print(f"  FAIL  {label}")
    else:
        print(f"  ok    {label}")
    return cond


# --------------------------------------------------------------- unit: slots


def test_slots() -> None:
    print("\n[slots] schema invariants")

    # A window reaching past the error instant is the single easiest way to
    # confirm a consequence as a cause. It must be impossible to construct.
    try:
        Window(anchor="error", start=-60, end=30)
        check(False, "post-error window rejected")
    except SlotError:
        check(True, "post-error window rejected")

    # Whole-cycle windows require an explicit justification.
    try:
        Window(anchor="cycle")
        check(False, "unjustified whole-cycle window rejected")
    except SlotError:
        check(True, "unjustified whole-cycle window rejected")

    w = Window(anchor="error", start=-60, end=0)
    gt = Falsifier((Atom("water_lv", w, "min", "gt", 5),))
    lt = Falsifier((Atom("water_lv", w, "min", "lt", 5),))
    check(gt.key() != lt.key(), "opposite ops are distinct hypotheses")

    hi = Falsifier((Atom("water_lv", w, "min", "gt", 5),))
    lo = Falsifier((Atom("water_lv", w, "min", "gt", 900),))
    check(hi.key() == lo.key(), "same test at a different cut point is one hypothesis")

    a = Atom("water_lv", w, "min", "gt", 5)
    b = Atom("flow_rate", w, "mean", "lt", 2)
    check(Falsifier((a, b)).key() == Falsifier((b, a)).key(), "atom order is irrelevant")

    res = admit(gt, {"H-001": gt}, {"water_lv"})
    check(not res.admitted and res.duplicate_of == "H-001", "duplicate rejected")

    res = admit(Falsifier((Atom("no_such_col", w, "min", "gt", 1),)), {}, {"water_lv"})
    check(not res.admitted and res.reason.startswith("unrunnable"), "absent column rejected")

    try:
        falsifier_from_dict({"atoms": [{"column": "x"}]})
        check(False, "malformed proposal rejected, not repaired")
    except SlotError:
        check(True, "malformed proposal rejected, not repaired")


# ------------------------------------------------------------- unit: controls


def test_control_group_required(tmp: Path) -> None:
    print("\n[evaluate] control group is mandatory")
    generate("unique_cause", str(tmp / "uc.csv"))
    ds = load_csv(str(tmp / "uc.csv"))
    only_cases = Dataset(cycles=ds.cases, columns=ds.columns)
    try:
        only_cases.require_control_group()
        check(False, "refuses to run without normal cycles")
    except Exception:
        check(True, "refuses to run without normal cycles")


# ------------------------------------------------------------------ scenarios


def seed(ledger: Ledger, ds: Dataset) -> None:
    """Stand in for static extraction: the candidate set a guard table produces."""
    fill = Window(anchor="phase", phase="fill")
    pre = Window(anchor="error", start=-60, end=0)

    cands = [
        ("H-SENSOR", "수위센서 오프셋 드리프트로 LEVEL_MIN 미달 오판",
         "wash.c:412 (E_IE)",
         Falsifier((Atom("water_lv", fill, "max", "ge", 85.0),), kills_if=True)),
        ("H-FLOW", "급수 유량 부족 (수압/필터)",
         "valve.c:88 (E_IE)",
         Falsifier((Atom("flow_rate", fill, "mean", "ge", 4.0),), kills_if=True)),
        ("H-TEMP", "급수 온도 이상으로 밸브 제어 오동작",
         "safety.c:203 (E_IE)",
         Falsifier((Atom("inlet_temp", fill, "mean", "ge", 15.0),), kills_if=True)),
        ("H-MOTOR", "구동계 이상으로 급수 단계 중단",
         "motor.c:77 (E_IE)",
         Falsifier((Atom("drum_rpm", pre, "max", "gt", 5.0),), kills_if=True)),
    ]
    for hid, claim, anchor, f in cands:
        if not all(c in ds.columns for c in f.columns):
            continue
        ledger.admit(Hypothesis(id=hid, claim=claim, falsifier=f,
                                code_anchor=anchor, guard_confidence="high"))


def run_case(name: str, tmp: Path):
    csv_path = tmp / f"{name}.csv"
    spec = generate(name, str(csv_path))
    ds = load_csv(str(csv_path))
    ledger = Ledger(str(tmp / f"{name}.jsonl"))
    seed(ledger, ds)

    if name == "uninstrumented":
        # The real cause. Admission must route it to the request list, not the pool.
        f = Falsifier((Atom("valve_coil_current",
                            Window(anchor="phase", phase="fill"),
                            "mean", "ge", 0.4),))
        h = Hypothesis(id="H-COIL", claim="급수밸브 코일 전류 저하", falsifier=f,
                       code_anchor="valve.c:88 (E_IE)")
        ledger.admit(h)
        ledger.set_status("H-COIL", Status.UNMEASURABLE, killed_by="column absent")

    outs = run(ds, ledger, generator=None,
               cfg=Config(min_group=5, stall_k=2),
               budget=Budget(max_iterations=12, max_llm_calls=0))
    return spec, ds, ledger, outs


def test_scenarios(tmp: Path) -> None:
    for name, spec in SPECS.items():
        print(f"\n[goldset] {name} — {spec.note}")
        _, ds, ledger, outs = run_case(name, tmp)

        confirmed = [o for o in outs if o.termination is Termination.CONFIRMED]
        terms = ", ".join(f"{o.group}:{o.termination.value}" for o in outs)
        print(f"  terminations: {terms}")

        if spec.expect_confirm:
            check(bool(confirmed), "confirms the planted cause")
            claims = [o.confirmed.claim for o in confirmed if o.confirmed]
            if name == "unique_cause":
                check(any("수위센서" in c for c in claims),
                      f"confirmed the planted cause, not a bystander ({claims})")
            elif name == "two_causes":
                check(any("수위센서" in c for c in claims)
                      and any("유량" in c for c in claims),
                      f"each subgroup confirms its own cause ({claims})")
        else:
            # THE GATE.
            check(not confirmed,
                  f"NO false confirmation (got {[o.confirmed.id for o in confirmed if o.confirmed]})")

        if spec.expect_split:
            check(len(outs) > 1, "case group split into subgroups")

        if spec.expect_request:
            reqs = instrumentation_requests(ledger, ds)
            check(bool(reqs), "emits an instrumentation request")
            if reqs:
                check(reqs[0]["signal"] == "valve_coil_current",
                      "names the missing signal")
                check(reqs[0]["min_sampling_hz"] is not None or
                      reqs[0]["window"].startswith("phase"),
                      "request carries an actionable window")

        check(all(o.signed is False for o in outs),
              "no outcome self-signs its confirmation")


def test_post_error_isolation(tmp: Path) -> None:
    """The trap case, checked directly rather than through the loop."""
    print("\n[causality] post-error signal cannot be reached")
    generate("post_error_trap", str(tmp / "pe.csv"))
    ds = load_csv(str(tmp / "pe.csv"))

    pre = Window(anchor="error", start=-60, end=0)
    f = Falsifier((Atom("drum_rpm", pre, "mean", "gt", 1.0),), kills_if=False)
    ev = run_falsifier(ds, f)
    disc = ev.discrimination
    print(f"  pre-error drum_rpm discrimination: {disc}")
    check(disc is not None and abs(disc) < 0.3,
          "collapse is invisible before the error instant")


def test_ledger_resume(tmp: Path) -> None:
    print("\n[ledger] append-only replay")
    p = tmp / "resume.jsonl"
    w = Window(anchor="error", start=-30, end=0)
    l1 = Ledger(str(p))
    l1.admit(Hypothesis(id="H-001", claim="c1",
                        falsifier=Falsifier((Atom("water_lv", w, "min", "gt", 1),))))
    l1.set_status("H-001", Status.KILLED, killed_by="fired")
    l2 = Ledger(str(p))
    check(l2.hypotheses["H-001"].status is Status.KILLED, "status survives a restart")
    check(l2.hypotheses["H-001"].falsifier is not None, "falsifier round-trips")


def test_guard_extraction(tmp: Path) -> None:
    print("\n[guards] extraction reports its own blind spots")
    src = tmp / "wash.c"
    src.write_text(
        "#define ERR_SET(a,b) set_error_impl(a,b)\n"
        "void fill_step(void) {\n"
        "    if (state == ST_FILL) {\n"
        "        if (water_level < LEVEL_MIN && fill_elapsed > TIMEOUT_FILL) {\n"
        "            set_error(E_IE);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "#ifdef MODEL_X\n"
        "void guarded(void) { if (hw_rev >= 2) { ERR_SET(E_UE, 0); } }\n"
        "#endif\n",
        encoding="utf-8",
    )
    from core.guards import coverage_report, extract_file

    sites = extract_file(str(src))
    codes = {s.error_code for s in sites}
    check("E_IE" in codes, "finds a direct setter")

    ie = [s for s in sites if s.error_code == "E_IE"][0]
    check(any("water_level" in g for g in ie.guards), "captures the innermost guard")
    check(any("state == ST_FILL" in g for g in ie.guards), "captures the outer guard")
    check(ie.confidence == "high", "clean site keeps high confidence")

    ue = [s for s in sites if s.error_code == "E_UE"]
    if check(bool(ue), "finds the macro-hidden setter"):
        check(ue[0].confidence != "high", "macro/ifdef site is demoted, not trusted")
        check(bool(ue[0].ifdefs), "records the conditional-compilation context")

    rep = coverage_report(sites)
    check("high_confidence_ratio" in rep, "coverage report states what it is unsure of")


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="falsifier-loop-"))
    try:
        test_slots()
        test_control_group_required(tmp)
        test_ledger_resume(tmp)
        test_guard_extraction(tmp)
        test_scenarios(tmp)
        test_post_error_isolation(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"FAILED {len(FAILURES)}/{CHECKS}")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print(f"PASSED {CHECKS}/{CHECKS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
