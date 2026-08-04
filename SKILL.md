---
name: falsifier-loop
description: 에러코드·이상현상의 원인을 소스코드 가드 조건과 로그 데이터를 대조해 후보 소거로 규명하는 루프. 판정은 전부 결정론 코드가 하고 LLM은 가설 생성에만 개입한다. "원인 규명", "가설 검증 반복", "ABNORMAL 분석", "결함 원인 추적", "falsifier-loop" 등을 언급하면 실행.
---

# falsifier-loop

Drive a hypothesis-elimination loop over an error code whose cause is unknown.

**The one rule that makes this work: you never decide which hypothesis is
right.** Deterministic code decides, by running falsifiers against logged data.
Your job is to keep the loop fed and to stop when it says stop.

If you find yourself reasoning about which cause is most plausible, you have
left the protocol. Plausibility is not admissible here.

## Preconditions — check before starting

Refuse to proceed if any is missing. Each failure is silent if ignored.

| Requirement | Check | If absent |
|---|---|---|
| C source access | the guard table exists or can be built | stop — the candidate set comes from code, not from you |
| Normal cycles, >= 10 | `Dataset.require_control_group()` | stop — without controls nothing can be falsified |
| Error timestamp per case | `error_t` column | stop — windows cannot be anchored |
| Firmware revision matches the logs | ask the user | stop — a mismatch invalidates every result |

The revision check has no automated detection. Ask, and record the answer.

## Procedure

### 1. Build the guard table (once per firmware revision)

```bash
python -m core.guards <source-root> guards.json
```

Read `coverage` before anything else. If `high_confidence_ratio` is below 0.5,
say so plainly: more than half the extraction is uncertain, and "unique path"
verdicts resting on it are unproven. Do not proceed as if the table were
complete.

`guards.json` is company property. Never commit it, never paste its contents
into a model prompt.

### 2. Seed the ledger from the guard table

One hypothesis per error-setting site. Each carries its `code_anchor` and
inherits the site's `guard_confidence`. Do not invent hypotheses at this stage —
the code already enumerates the candidate space.

### 3. Map symbols to log columns

The only step where a human must sign off. `water_level` in the source and
`water_lv` in the log may or may not be the same thing, and the units may
differ (ADC counts vs mm, ticks vs seconds). A wrong scale inverts every
verdict downstream.

Propose the mapping, show it, get confirmation. Unmapped symbols are not a
failure — they are the instrumentation-gap list.

### 4. Run

```python
from core.evaluate import load_csv
from core.ledger import Ledger
from core.loop import Budget, Config, run, report

ds = load_csv("cycles.csv")
ledger = Ledger("run.jsonl")
outcomes = run(ds, ledger, generator, cfg=Config(), budget=Budget())
print(report(outcomes, ledger, ds))
```

Iteration 0 batch-evaluates every guard with zero model calls. Many runs end
there. That is the good case, not a shortcut.

### 5. Step F — the only place you generate

You are called when candidates remain and none can be eliminated. What you
produce is not an answer.

**Produce falsifiers, not conclusions.** For each hypothesis state what
observation would prove it WRONG. A hypothesis without a falsifier is discarded
unread — that rule is enforced in code, not by your judgement.

Constraints, all enforced downstream:

- Reference only the columns you were given. A hypothesis about an unlogged
  signal is still valuable — say so, and it becomes an instrumentation request.
- Windows end at or before the error instant. A signal that changes only after
  the error is a **consequence**. This is the single most common way this kind
  of analysis produces a confident wrong answer.
- Do not restate a test already in `already_tested`. Two hypotheses with the
  same `(column, window, agg, op)` are the same hypothesis regardless of wording.
- Cover four axes — sensor, actuator, control_logic, environment — one each.
  Structural diversity substitutes for inspiration.

Prefer seeding from past defect records over invention. A cause that actually
occurred on this product line beats anything you can think of.

### 6. Report the termination honestly

| Termination | What to say |
|---|---|
| `confirmed` | the cause, its code anchor, **and the unresolved-undecided list**. Always add that it is provisional until a human signs it |
| `exhausted` | every hypothesis died. The data cannot explain these cases |
| `stalled` | "I could not determine this" — plus what each surviving candidate would need |
| `budget` | the run was cut short; the state is resumable from the ledger |

**Never upgrade a stall to a confirmation in prose.** If the loop declined to
confirm, your summary declines too. The instrumentation-request list is the
deliverable in that case, and "add one bit to the log and 43 cases resolve" is
worth more than a guess dressed as a finding.

## Failure modes to watch in yourself

- **Rephrasing a dead hypothesis.** If the falsifier key matches, it is the same
  hypothesis. Changing the threshold is not a new idea.
- **Treating silence as evidence.** A falsifier that did not fire on the cases
  but also does not fire on normal cycles proved nothing. The code flags this
  as `untested`; do not narrate it as "survived".
- **Reaching for the strongest signal.** In failure logs the largest deviation
  is usually post-error. It is the wreckage, not the cause.
- **Confirming on a small subgroup.** After a split, groups shrink. Minimum
  sample size is enforced; do not argue around it.

## Costs

Deterministic steps are free and reproducible. Model calls happen only at step
F. A rising `ledger.rejection_rate()` means the generator is producing
duplicates or unrunnable tests — report the number rather than silently burning
budget.
