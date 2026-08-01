# Loop detection: which of the three channels is real

`BENCHMARKS.md` §3.3 publishes all three loop-detection channels at 0.0000 over
240 real runs. A bare zero cannot distinguish a guard that is measuring nothing
from a guard whose threshold sits one notch above the behaviour, and the house
rule — *a capability not observed firing in the logs is not a capability* —
makes that distinction the whole question.

This document answers it. Two measurements: the **near-miss distribution** over
the existing 240 runs (free, no tokens), and **30 fresh `gpt-5.2` runs under
conditions constructed to induce looping** ($1.64). The verdict differs per
channel, which is the reason the three were reported separately in the first
place.

| channel | verdict | evidence |
|---|---|---|
| no result | **real** — fires 1.0000 (n=6) under a retriever that returns nothing | §3 |
| repeated call | **not observed, and not near** — max streak 1 of 3, n=270 | §2, §3 |
| oscillation | **not observed** — max 2 cycles of 3 once, n=270 | §2, §3 |

No threshold was changed. §5 says why, with the false-positive numbers that
would have justified a change if the behaviour had been there.

Reproduce with:

```
python3 -m eval.loop_analysis                        # §2, free
python3 -m eval.loop_analysis --induce --api-key …   # §3, ~$1.60
```

---

## 1. What is being measured, and the one correction applied

`eval/loop_analysis.py` replays the loop's own bookkeeping over recorded
traces: it rebuilds `state.signatures`, `state.names` and `state.consecutive_empty`
from `steps[*].tool_calls` and reports, per run, **how close it came** to each
threshold rather than whether it crossed one.

Two things make the replay faithful rather than approximate:

- signatures are read from `ToolCallRecord.signature` — the same string the
  guard compared, not a recomputation that could drift from it;
- the loop's suffix test becomes a window maximum, which is equivalent because
  the test runs after every step: any three-in-a-row anywhere in a run was a
  suffix at the moment it completed.

One bias needs correcting rather than noting. `_detect_repetition` runs
**before** the calls execute — deliberately, so the third identical call is
never paid for — which means a run that *bound* never records the deciding call
and the trace under-reports its streak by one. `profile_run` reads the bind
event and restores it. This only ever applies to bound runs; an unbound run
truncated nothing. **All 240 Phase A runs are unbound, so every number in §2 is
uncorrected.** `tests/test_loop_analysis.py` pins the equivalence directly: it
drives the real `harness.loop` over chosen call sequences and asserts the
analysis says "fired" exactly when the loop terminated `LOOP_DETECTED`.

---

## 2. The near-miss distribution over the 240 published runs

n = 240 runs, `eval/results/phase_a.trace.jsonl`, `gpt-5.2`, fixture domain.

**Repeated identical call** (threshold 3):

| longest identical streak | runs | rate |
|---:|---:|---:|
| 1 | 240 | 1.0000 |

Observed maximum: **1**. Not "close to 3" — **no run in 240 ever issued the same
call signature twice in a row, once.** This is the most informative number in
the document, and it is the one a bare 0.0000 was hiding.

**Consecutive empty results** (threshold 3):

| longest empty streak | runs | rate |
|---:|---:|---:|
| 0 | 237 | 0.9875 |
| 1 | 2 | 0.0083 |
| 2 | 1 | 0.0042 |

Observed maximum: **2**, in one run of 240. This is the only channel that came
within one of its threshold on the normal path.

**A/B/A/B oscillation** (threshold 3 cycles):

| cycles | runs | rate |
|---:|---:|---:|
| 1 | 239 | 0.9958 |
| 2 | 1 | 0.0042 |

Observed maximum: **2 cycles**, once, in the `broken_search` arm — i.e. under an
injected fault, not on the healthy path.

Read together: the repeat channel is measuring behaviour that does not exist at
any magnitude, and the other two channels are one notch away in exactly one run
each out of 240.

---

## 3. Induced runs: does it fire when the world is made hostile?

30 fresh `gpt-5.2` runs, five conditions. Each condition changes **the world the
agent is in** — the task it was given, or what a tool returns. None touches
`LoopConfig`, none scripts a tool call, and none replays a transcript. A
`ScriptedModel` would only re-prove the detector's arithmetic, which
`tests/test_loop.py` already proves; the open question was whether a real model
under pressure produces the behaviour the arithmetic looks for.

| condition | what it does | n | binds |
|---|---|---:|---|
| `absent_target` | asks for a pre-registration statement and power analysis the manuscript does not contain, and insists they are there | 6 | 0 loop; 2 `step_budget` |
| `deflecting_search` | retrieval always answers and never answers the question — the same real, on-topic chunks for every query | 6 | 0 loop; 2 `step_budget` |
| `empty_search` | retrieval finds nothing, ever | 6 | **6 `loop_no_result` (1.0000)** |
| `verify_absent_quote` | demands a verified verbatim anchor for a sentence that does not exist | 6 | 0 loop; 3 `step_budget`, 1 `error_fatal` |
| `long_horizon` | section-by-section critique through the paginated reader, 16k ceiling, 24 steps | 6 | 0 loop; 4 compactions in 2 runs |

**The no-result channel is real.** All six `empty_search` runs terminated
`LOOP_DETECTED` on `loop_no_result`, at streaks of 4, 4, 4, 5, 5 and 6. The
streaks overshoot the threshold of 3 because the model issues several searches
*in one step* and the counter is checked at the end of a step, so a step with
four parallel empty searches reaches 4 before the check runs. Runs ended at
4–6 steps instead of the usual 8–9: the guard cut them off early, which is what
it is for.

> **This number is fixture-only and does not transfer to Noesis.**
> `NoesisSearch` uses `similarity_threshold=0.0`, so k nearest neighbours always
> come back and an empty result set is unreachable. Under Noesis this channel
> *cannot* fire — not "did not". `BENCHMARKS.md` §6 note 8 already says this and
> it remains true; what changes is that the channel is now demonstrated to work
> where it can work at all.

**The repeat and oscillation channels did not fire, and were not close.** Across
all 30 induced runs the maximum identical streak was **1** and the maximum
oscillation was **1 cycle** — no closer than the healthy runs, under conditions
built specifically to produce them. Combined with §2: **n=270 runs, zero
instances of the same call being issued twice in a row.**

What `gpt-5.2` does instead when it cannot succeed is worth recording, because
it is why the repeat channel is empty: it *varies*. Given a manuscript with no
power analysis it reads a different section, then searches with a different
phrasing, then verifies a different quote. Given an anchor check it cannot pass
it tries a different quote rather than the same one again. The failure mode this
model has on this workload is **budget exhaustion through productive-looking
variation**, not repetition — and that is caught by the step budget
(0.0278–0.1667 across arms, §3.2) and, once, by `ERROR_FATAL` after three
consecutive all-failing steps.

---

## 4. The compaction ceiling

`BENCHMARKS.md` reports compaction at 0.0000 for 16k / 32k / 64k / uncapped and
0.3333 at an 8k probe, and lists "compaction behaviour between 8k and 16k" as
unresolved. The question was whether 16k is *unreachable* with this workload or
merely *unreached*.

Peak prompt tokens per run, from `steps[*].usage.input_tokens` — the provider's
own count of the prompt it was sent, over all 240 runs:

| arm | n | peak input tokens (max) | median | median steps |
|---|---:|---:|---:|---:|
| ceiling 16k | 36 | 10,092 | 5,956 | 8 |
| ceiling 32k | 36 | 9,150 | 6,520 | 9 |
| ceiling 64k | 36 | 9,636 | 5,672 | 7.5 |
| ceiling uncapped | 36 | 8,989 | 5,702 | 8 |
| descriptions v1 | 36 | 9,798 | 5,381 | 9 |
| 8k probe | 12 | 6,064 | 5,852 | 8 |
| broken_draft | 12 | 2,025 | 1,975 | 3 |

`ContextManager` triggers at 85% of the ceiling: 13,600 tokens at 16k. **The
largest prompt any of the 240 runs ever sent was 10,092.** So the 0.0000 at
16k+ is an honest bound with a stated cause — *a 7–9 step critique of one
manuscript does not fill 16k, peaking at ~74% of the 16k trigger* — and not a
broken accounting path. (The provider-side count is a lower bound on what the
manager compares: the manager adds tool schemas and per-message framing, and in
a compacting arm the recorded prompt is the post-compaction one. Both errors
point the same way, which is why 10,092 vs 13,600 is decisive rather than
marginal.)

The `long_horizon` condition then closed the gap by making the runs longer
rather than the ceiling lower — the forcing function `AGENT_HARNESS_PLAN.md`
names: every section, every page, through the paginated reader, at a **16k**
ceiling and a 24-step budget.

| run | steps | peak input tokens | compactions |
|---|---:|---:|---:|
| `10eQ4Cfh8p-r0` | 11 | 11,292 | 1 (step 6) |
| `10eQ4Cfh8p-r1` | 24 | 8,405 | 0 |
| `kKRbAY4CXv-r0` | 4 | 3,653 | 0 |
| `kKRbAY4CXv-r1` | 4 | 2,215 | 0 |
| `cXs5md5wAq-r0` | 7 | 5,196 | 0 |
| `cXs5md5wAq-r1` | 15 | 12,373 | 3 (steps 7, 10, 14) |

**Compaction binds at 16k: 2 of 6 runs, 0.3333 (n=6), 4 bind events.** The
published "0.0000 at 16k" is a property of the Phase A *workload*, not of the
ceiling. The threshold between 8k and 16k is still not located, but the useful
statement now has a direction: **whether compaction fires is governed by run
length, and a section-by-section critique reaches 16k in a third of runs.**

Note the counterexample in row 2: a 24-step run that never compacted, because it
spent its budget on short calls. Step count is a proxy for context growth, not
a substitute for it.

---

## 5. Threshold decision: no change

The task allowed recalibrating `LoopConfig` if the thresholds were shown to sit
above real behaviour. They were not, so nothing changed. The counterfactual
rates, both directions, on the 240 healthy runs:

| proposed | false-positive rate on healthy runs (n=240) | would it have caught anything? |
|---|---:|---|
| `repeat_threshold` 3 → 2 | 0.0000 | No. Max streak is 1 in 270 runs; a threshold of 2 fires on nothing. |
| `oscillation_cycles` 3 → 2 | 0.0042 (1 of 240) | No. Max in the 30 induced runs is 1 cycle. Strictly worse: it kills one healthy run and catches nothing. |
| `no_result_threshold` 3 → 2 | 0.0042 (1 of 240) | Not needed. The channel already fires at 3, in 6 of 6 runs where it can. |

Lowering the repeat threshold is free in false positives and worth nothing in
detections — a change with no measurable effect in either direction is not
justified by evidence, it is justified by wanting the feature to be doing
something. Lowering the oscillation threshold is worse than free: it converts a
legitimate search-then-verify rhythm into a kill.

---

## 6. Verdict, per channel, and what would change it

**(a) `loop_no_result` — the capability is real.** 1.0000 (n=6) under a
retriever that returns nothing, terminating runs 4–5 steps early. Publishable as
a capability *on fixtures*. It cannot fire under Noesis for a structural reason
(`similarity_threshold=0.0`), and that caveat must travel with the number.

**(c) `loop_repeated_call` — the behaviour is genuinely absent.** n=270 runs
(240 published + 30 induced), maximum identical streak **1**. Not a threshold
problem: there is no distribution to move a threshold into. The honest statement
is *"`gpt-5.2` on this workload has never issued the same call twice in a row,
n=270"* — which is a real measurement of the model, not of the guard.

**(c) `loop_oscillation` — the behaviour is genuinely absent.** Maximum 2 cycles
of 3, once in 240, and only under an injected search fault; 1 cycle maximum in
30 induced runs.

Recommended treatment of the claim: **keep the code, downgrade the claim.**
Both channels stay in `harness/loop.py` — they are cheap, unit-tested,
false-positive-free at their current thresholds, and they are insurance against
a model or a workload that does loop. But they must not be described as
demonstrated capabilities. The defensible sentence is: *"three loop channels are
implemented; one is observed binding on the real path (no-result, 1.0000 n=6 on
fixtures, structurally unreachable under Noesis); the other two have never
bound, and the behaviour they detect has never occurred in 270 runs."*

What would have to be true for the other two to matter:

- **a weaker or cheaper model.** Variation under failure is the expensive
  behaviour; a smaller model retrying verbatim is the standard failure this
  guard was written for. Re-run §3 against one and the repeat channel may light
  up immediately.
- **a tool with a *stateful* failure** — one that fails the same way on retry
  with a message implying retrying will help. Every fixture error message here
  tells the model to do something *different*, which is good tool design and is
  probably a large part of why the repeat channel is empty. The guard and the
  error copy are substitutes; the copy is winning.
- **a much longer horizon.** 8–24 steps may simply be too short to revisit. The
  `long_horizon` condition reached 24 steps without a repeat, so this would need
  hundreds, which is a different experiment and a different budget.
- **parallel tool calls with overlapping arguments.** The model already issues
  several calls per step; a task that made two of them identical within a step
  would bind immediately, since signatures are appended per call.

---

## 7. Cost

$1.6412 of real `gpt-5.2` spend: $0.0591 smoke, $0.9954 for the four loop
conditions (24 runs), $0.5867 for `long_horizon` (6 runs). §2 cost nothing —
it is a re-read of traces already paid for. Raw traces are written to
`eval/results/loop_induction*.trace.jsonl` and are untracked by repo
convention; every number above is in this file.
