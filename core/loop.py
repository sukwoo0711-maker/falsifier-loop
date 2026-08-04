"""The loop runner.

Control flow is code. A model is called at exactly one place: step F, and only
when the candidate set fails to narrow on its own. Everything else -- selection,
evaluation, verdicts, branching, termination -- is deterministic (D1).

    iteration 0   batch-evaluate every statically extracted guard   [0 LLM calls]
    A  select     cheapest falsifier that splits the set best       [deterministic]
    B  code       evaluate the path guards                          [deterministic]
    C  data       run the falsifier against cases + controls        [deterministic]
    D  verdict    excluded / candidate / undecided                  [deterministic]
    E  branch     confirm / exhaust / stall / continue              [deterministic]
    F  generate   propose new falsifiable hypotheses                [LLM]

Iteration 0 exists because most cases never need the loop at all: if the batch
pass leaves one candidate, the run confirms and exits having spent zero tokens.
The share of runs that end at iteration 0 is also the measurement of whether
the loop machinery earns its keep (see docs/DECISIONS.md, 쟁점 3).

Python stdlib only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Protocol, Sequence

from .evaluate import Dataset, Evidence, Verdict, run_falsifier
from .ledger import Hypothesis, Ledger, Status
from .slots import Falsifier, admit as admit_check


class Termination(str, Enum):
    CONFIRMED = "confirmed"    # evidence bar met
    EXHAUSTED = "exhausted"    # every hypothesis died; the data cannot explain it
    STALLED = "stalled"        # progress measure flat for K iterations
    BUDGET = "budget"          # global cap hit -- the last-resort backstop


@dataclass
class Budget:
    """Global, not per-loop. Group splitting must not multiply the ceiling."""

    max_iterations: int = 20
    max_llm_calls: int = 8
    max_seconds: float = 1800.0
    iterations: int = 0
    llm_calls: int = 0

    def exhausted(self) -> str | None:
        """Checked at the top of every iteration. Deliberately excludes the LLM
        cap: running out of generation budget must not abort deterministic work
        that costs nothing. See `can_generate`."""
        if self.iterations >= self.max_iterations:
            return f"iteration cap {self.max_iterations}"
        return None

    def can_generate(self) -> bool:
        return self.llm_calls < self.max_llm_calls


@dataclass
class Config:
    stall_k: int = 2               # flat iterations before declaring a stall
    min_group: int = 5             # smallest case group a verdict may rest on
    max_split_depth: int = 1       # tunable; see DECISIONS.md 쟁점 2
    min_discrimination: float = 0.15   # case fire rate minus control fire rate
    require_high_confidence_guard: bool = True


@dataclass
class Outcome:
    termination: Termination
    group: str
    confirmed: Hypothesis | None = None
    survivors: list[Hypothesis] = field(default_factory=list)
    unmeasurable: list[Hypothesis] = field(default_factory=list)
    unresolved_undecided: list[str] = field(default_factory=list)
    iterations: int = 0
    llm_calls: int = 0
    detail: str = ""

    @property
    def signed(self) -> bool:
        """Confirmation is never self-signed. A human countersigns after the run."""
        return False


class Generator(Protocol):
    """Step F. Implemented by an adapter over GEMINI + a local slot-filler.

    Returns dicts of {"claim": str, "falsifier": {...slot dict...}}. The runner
    validates and rejects; the generator is never trusted to self-police.
    """

    def propose(self, context: dict, n: int) -> list[dict]: ...


# ------------------------------------------------------------------ selection


def selection_order(
    hyps: Sequence[Hypothesis], ds: Dataset, case_ids: Sequence[str]
) -> list[Hypothesis]:
    """A: cheapest-to-run first, then most evenly splitting.

    Random order costs several times more iterations. Two deterministic keys:
      1. every column present in the schema (cost 0 to evaluate)
      2. fewest atoms (a single-atom test is faster and easier to interpret)
    """
    def key(h: Hypothesis):
        f = h.falsifier
        if f is None:
            return (2, 99, h.id)
        runnable = all(c in ds.columns for c in f.columns)
        return (0 if runnable else 1, len(f.atoms), h.id)

    return sorted(hyps, key=key)


# --------------------------------------------------------------- confirmation


def confirmation_check(
    survivors: list[Hypothesis],
    ledger: Ledger,
    ds: Dataset,
    group: str,
    cfg: Config,
) -> tuple[bool, str, list[str]]:
    """E: may we confirm? Returns (ok, reason, unresolved_undecided).

    Three bars, all deterministic:
      1. exactly one surviving hypothesis in this group
      2. its guard chain is high confidence and its falsifier discriminates
         against the control group
      3. every competitor is either KILLED by evidence, or UNMEASURABLE

    Bar 3 is the one that took an argument to get right. Requiring every
    competitor to be *killed* makes confirmation unreachable in practice: any
    hypothesis touching an uninstrumented variable stays undecided forever, and
    real firmware logs always have at least one. So an undecided competitor may
    be set aside -- but only via a deterministic schema check (the column is
    genuinely absent), never because it was tedious to test, and the unresolved
    list rides along on the confirmation label.
    """
    if len(survivors) != 1:
        return False, f"{len(survivors)} survivors, need exactly 1", []

    h = survivors[0]

    if cfg.require_high_confidence_guard and h.guard_confidence != "high":
        return False, (
            f"guard chain for {h.code_anchor} is '{h.guard_confidence}' confidence; "
            f"a narrower-than-real guard set can make a wrong path look unique"
        ), []

    disc = h.notes.get("discrimination")
    if disc is not None and disc < cfg.min_discrimination:
        return False, (
            f"{h.id} survived a falsifier that does not discriminate "
            f"({disc:+.2f}); survival by non-event is not evidence"
        ), []

    unresolved: list[str] = []
    for other in ledger.hypotheses.values():
        if other.id == h.id or other.group != group:
            continue
        if other.status is Status.KILLED:
            continue
        if other.status is Status.UNTESTED:
            unresolved.append(f"{other.id}: never actually tested -- {other.killed_by}")
            continue
        if other.status is Status.UNMEASURABLE:
            cols = other.falsifier.columns if other.falsifier else ()
            missing = [c for c in cols if c not in ds.columns]
            if not missing:
                return False, (
                    f"{other.id} is marked unmeasurable but all of its columns exist "
                    f"in the schema -- set-aside requires a real schema gap"
                ), []
            unresolved.append(f"{other.id}: needs {', '.join(sorted(set(missing)))}")
            continue
        if other.status is Status.ACTIVE:
            return False, f"{other.id} is still active", []

    return True, "confirmation bar met", unresolved


# ------------------------------------------------------------------- the loop


def run(
    ds: Dataset,
    ledger: Ledger,
    generator: Generator | None = None,
    *,
    group: str = "root",
    case_ids: Sequence[str] | None = None,
    cfg: Config | None = None,
    budget: Budget | None = None,
    depth: int = 0,
) -> list[Outcome]:
    """Drive one case group to a terminal state. Returns one Outcome per group."""
    cfg = cfg or Config()
    budget = budget or Budget()
    ds.require_control_group()

    if case_ids is None:
        case_ids = [c.cycle_id for c in ds.cases]

    flat_rounds = 0
    last_measure = ledger.progress_measure(group)
    ledger.note("group_start", group=group, cases=len(case_ids), depth=depth)

    while True:
        if (why := budget.exhausted()):
            return [_finish(Termination.BUDGET, ledger, ds, group, budget, cfg, why)]

        budget.iterations += 1
        actives = ledger.active(group)

        # ---- A/B/C/D: evaluate every active hypothesis that has not been run
        for h in selection_order(actives, ds, case_ids):
            if h.falsifier is None:
                continue
            if h.notes.get("evaluated_at_iter") == budget.iterations:
                continue

            ev = run_falsifier(ds, h.falsifier, case_ids, min_group=cfg.min_group,
                               min_discrimination=cfg.min_discrimination)
            h.notes["evaluated_at_iter"] = budget.iterations
            h.notes["discrimination"] = ev.discrimination
            ledger.note(
                "evidence", id=h.id, group=group, verdict=ev.verdict.value,
                reason=ev.reason, fired=len(ev.fired_cases),
                survived=len(ev.survived_cases), undecided=len(ev.undecided_cases),
                control_fire_rate=ev.control_fire_rate,
                discrimination=ev.discrimination,
            )

            if ev.verdict is Verdict.EXCLUDED:
                ledger.set_status(h.id, Status.KILLED, killed_by=ev.reason)
            elif ev.verdict is Verdict.UNDECIDED:
                missing = [c for c in h.falsifier.columns if c not in ds.columns]
                h.notes["undecided_columns"] = missing
                if missing:
                    ledger.set_status(h.id, Status.UNMEASURABLE, killed_by=ev.reason)
                elif ev.reason.startswith("non_discriminating"):
                    # The columns exist; the test just cannot tell the two
                    # populations apart. Leaving it ACTIVE would block
                    # termination forever on a test that proves nothing.
                    ledger.set_status(h.id, Status.UNTESTED, killed_by=ev.reason)
            elif ev.splits() and depth < cfg.max_split_depth:
                subs = _split(ledger, ds, h, ev, group, cfg, budget, depth)
                if subs:
                    return subs

        actives = ledger.active(group)

        # ---- E: branch
        ok, why, unresolved = confirmation_check(actives, ledger, ds, group, cfg)
        if ok:
            return [_finish(Termination.CONFIRMED, ledger, ds, group, budget, cfg,
                            why, unresolved)]
        if not actives:
            return [_finish(Termination.EXHAUSTED, ledger, ds, group, budget, cfg,
                            "every hypothesis died or became unmeasurable")]

        measure = ledger.progress_measure(group)
        if measure >= last_measure:
            flat_rounds += 1
        else:
            flat_rounds = 0
        last_measure = measure

        if flat_rounds >= cfg.stall_k:
            return [_finish(Termination.STALLED, ledger, ds, group, budget, cfg,
                            f"progress measure flat for {flat_rounds} iterations")]

        # ---- F: the only LLM call in the loop
        if generator is None:
            return [_finish(Termination.STALLED, ledger, ds, group, budget, cfg,
                            "candidates remain but no generator is configured")]
        if not budget.can_generate():
            return [_finish(Termination.BUDGET, ledger, ds, group, budget, cfg,
                            f"LLM call cap {budget.max_llm_calls} reached")]

        budget.llm_calls += 1
        admitted = _generate(ledger, ds, generator, actives, group, budget)
        if admitted == 0:
            flat_rounds += 1


def _generate(
    ledger: Ledger,
    ds: Dataset,
    generator: Generator,
    actives: list[Hypothesis],
    group: str,
    budget: Budget,
) -> int:
    """Step F. The generator proposes; deterministic gates decide what enters."""
    context = {
        "surviving": [
            {"id": h.id, "claim": h.claim, "code_anchor": h.code_anchor}
            for h in actives
        ],
        "killed": [
            {"claim": h.claim, "killed_by": h.killed_by}
            for h in ledger.by_status(Status.KILLED)
        ],
        "available_columns": sorted(ds.columns),
        "already_tested": [
            list(h.falsifier.key()[0]) for h in ledger.hypotheses.values() if h.falsifier
        ],
        "axes_required": ["sensor", "actuator", "control_logic", "environment"],
    }

    proposals = generator.propose(context, n=4)
    existing = ledger.falsifier_map()
    admitted = 0

    for p in proposals:
        claim = str(p.get("claim", "")).strip()
        if not claim:
            ledger.reject("(empty)", "no claim text")
            continue
        try:
            from .slots import falsifier_from_dict
            f = falsifier_from_dict(p.get("falsifier") or {})
        except Exception as e:
            ledger.reject(claim, f"malformed falsifier: {e}")
            continue

        res = admit_check(f, existing, ds.columns)
        if not res.admitted:
            ledger.reject(claim, res.reason, duplicate_of=res.duplicate_of)
            if res.reason.startswith("unrunnable"):
                # Not a discard: it becomes an instrumentation request.
                h = Hypothesis(
                    id=ledger.next_id(), claim=claim, falsifier=f,
                    status=Status.UNMEASURABLE, born_iter=budget.iterations,
                    group=group, origin="generated",
                    notes={"undecided_columns":
                           [c for c in f.columns if c not in ds.columns]},
                )
                ledger.admit(h)
                ledger.set_status(h.id, Status.UNMEASURABLE, killed_by=res.reason)
            continue

        h = Hypothesis(id=ledger.next_id(), claim=claim, falsifier=f,
                       born_iter=budget.iterations, group=group, origin="generated")
        ledger.admit(h)
        existing[h.id] = f
        admitted += 1

    return admitted


def _split(
    ledger: Ledger,
    ds: Dataset,
    h: Hypothesis,
    ev: Evidence,
    group: str,
    cfg: Config,
    budget: Budget,
    depth: int,
) -> list[Outcome]:
    """Divide a case group that a registered falsifier cut in two.

    Constrained on purpose (DECISIONS.md 쟁점 2): depth 1, split predicates
    restricted to falsifiers already in the ledger, and a minimum group size.
    Free re-splitting on arbitrary columns is multiple comparisons by another
    name -- with enough columns, some partition always makes some hypothesis
    look confirmed.
    """
    if min(len(ev.fired_cases), len(ev.survived_cases)) < cfg.min_group:
        return []

    ledger.note("split", parent_group=group, by=h.id, depth=depth + 1,
                fired=len(ev.fired_cases), survived=len(ev.survived_cases))

    # Snapshot before mutating: retiring the parents inside the per-subgroup
    # loop would leave the second subgroup with nothing to clone.
    originals = list(ledger.active(group))
    subgroups = (
        (f"{group}/A", ev.survived_cases),
        (f"{group}/B", ev.fired_cases),
    )

    for sub, _ in subgroups:
        for src in originals:
            ledger.admit(Hypothesis(
                id=ledger.next_id(), claim=src.claim, falsifier=src.falsifier,
                code_anchor=src.code_anchor, guard_confidence=src.guard_confidence,
                born_iter=budget.iterations, group=sub, origin=src.origin,
            ))
    for src in originals:
        ledger.set_status(src.id, Status.KILLED,
                          killed_by=f"superseded by split of {group}")

    outcomes: list[Outcome] = []
    for sub, ids in subgroups:
        outcomes.extend(
            run(ds, ledger, generator=None, group=sub, case_ids=ids,
                cfg=cfg, budget=budget, depth=depth + 1)
        )
    return outcomes


def _finish(
    term: Termination,
    ledger: Ledger,
    ds: Dataset,
    group: str,
    budget: Budget,
    cfg: Config,
    detail: str,
    unresolved: list[str] | None = None,
) -> Outcome:
    survivors = ledger.active(group)
    unmeasurable = [h for h in ledger.by_status(Status.UNMEASURABLE) if h.group == group]
    out = Outcome(
        termination=term,
        group=group,
        confirmed=survivors[0] if term is Termination.CONFIRMED and survivors else None,
        survivors=survivors,
        unmeasurable=unmeasurable,
        unresolved_undecided=unresolved or [],
        iterations=budget.iterations,
        llm_calls=budget.llm_calls,
        detail=detail,
    )
    if term is Termination.CONFIRMED and out.confirmed:
        ledger.set_status(out.confirmed.id, Status.CONFIRMED, killed_by="")
    ledger.note("terminate", group=group, termination=term.value, detail=detail,
                iterations=budget.iterations, llm_calls=budget.llm_calls,
                unresolved=out.unresolved_undecided)
    return out


# ------------------------------------------------------------- instrumentation


def instrumentation_requests(ledger: Ledger, ds: Dataset) -> list[dict]:
    """Turn unmeasurable hypotheses into something an instrumentation team can act on.

    Half the value of a stalled run is this list. "The logs are insufficient" is
    not actionable; a signal name with a sampling rate and a trigger is.
    """
    reqs: dict[str, dict] = {}
    for h in ledger.by_status(Status.UNMEASURABLE):
        if not h.falsifier:
            continue
        for atom in h.falsifier.atoms:
            if atom.column in ds.columns:
                continue
            r = reqs.setdefault(atom.column, {
                "signal": atom.column,
                "needed_by": [],
                "window": str(atom.window),
                "aggregate": atom.agg,
                "min_sampling_hz": None,
                "trigger": "log continuously through the phase containing the error",
                "min_cycles": 30,
            })
            r["needed_by"].append(f"{h.id}: {h.claim}")
            if atom.window.anchor == "error" and atom.window.start is not None:
                span = abs(atom.window.end - atom.window.start)
                if span > 0:
                    hz = round(max(3.0 / span, 1.0), 2)
                    r["min_sampling_hz"] = max(r["min_sampling_hz"] or 0, hz)
    return sorted(reqs.values(), key=lambda r: -len(r["needed_by"]))


def report(outcomes: list[Outcome], ledger: Ledger, ds: Dataset) -> str:
    """Plain-text run report. Korean, because a person reads this one."""
    lines = ["# 실행 보고", ""]
    for o in outcomes:
        lines.append(f"## 그룹 {o.group} — {o.termination.value}")
        lines.append(f"반복 {o.iterations}회 / LLM 호출 {o.llm_calls}회")
        lines.append(f"사유: {o.detail}")
        if o.confirmed:
            lines.append(f"확정(미승인): {o.confirmed.id} — {o.confirmed.claim}")
            lines.append(f"  코드 근거: {o.confirmed.code_anchor}")
            disc = o.confirmed.notes.get("discrimination")
            if disc is not None:
                lines.append(f"  판별력(케이스−정상군): {disc:+.3f}")
            if o.unresolved_undecided:
                lines.append("  미해소 미결정 (확정의 신뢰도를 제한함):")
                lines.extend(f"    - {u}" for u in o.unresolved_undecided)
            lines.append("  ※ 사람 서명 전까지 이 확정은 잠정이다.")
        for h in o.survivors:
            if not o.confirmed or h.id != o.confirmed.id:
                lines.append(f"생존: {h.id} — {h.claim}")
        lines.append("")

    reqs = instrumentation_requests(ledger, ds)
    if reqs:
        lines.append("## 계측 요구")
        for r in reqs:
            hz = f"{r['min_sampling_hz']}Hz 이상" if r["min_sampling_hz"] else "미산출"
            lines.append(f"- `{r['signal']}` — {r['window']} 구간, {r['aggregate']}, "
                         f"샘플링 {hz}, 최소 {r['min_cycles']}사이클")
            lines.extend(f"    필요 가설 {n}" for n in r["needed_by"])
        lines.append("")

    lines.append("## 생성기 품질")
    lines.append(f"제안 거부율: {ledger.rejection_rate():.1%} "
                 f"(높을수록 생성기가 중복·미실행 가설을 많이 낸다는 뜻)")
    return "\n".join(lines)
