# Worker yield: why 29 of 30 workers produced nothing

Investigation of the observation that, on the real `gpt-5.2` path, all findings
in an orchestrated run came from one worker and the rest returned nothing. If
true, the runtime-decided worker count and the per-worker context isolation —
the two headline Phase B results — are buying far less than the numbers
suggest: a 5-worker decomposition where 4 produce nothing is a 1-worker run
with extra cost.

The observation reproduces. The cause is **not** that the empty workers had
nothing to say, and it is **not** the prompt or the concern taxonomy. It is that
the step pool is allocated by concern *priority* and is blind to scope *size*,
so a worker is cut off mid-read, having never been given a turn in which to
write anything down.

Every number below carries its `n`. Nothing in the worker prompt was changed.

---

## 1. The fact

Real `gpt-5.2`, the three committed fixture manuscripts, 2 replicates each —
`n = 6` orchestrations, `n = 30` workers — through the real
`Orchestrator → ScopedWorkerAdapter → Worker → harness.loop` path with model
triage. Shipped config (`total_worker_steps=24`, `total_worker_tokens=48_000`).

### `WorkerStatus` distribution (n = 30 workers)

| status | count | rate |
|---|---|---|
| `budget_exhausted` | 29 | 0.9667 |
| `complete` | 1 | 0.0333 |
| `empty` | **0** | 0.0000 |
| everything else | 0 | 0.0000 |

**There is no `EMPTY` in this population.** The original report described the
non-producing workers as `EMPTY`; they are not. `EMPTY` means the worker
finished cleanly and said `NO FINDINGS`. Not one worker did that. All 29
terminated on `TerminationReason.STEP_BUDGET` with `final_text == ""` — the loop
took their last turn away from them mid-tool-call. This matches the independent
Phase B measurement (58/60 `budget_exhausted`, n = 60) and refutes the `EMPTY`
reading.

The distinction matters for the coverage accounting. `EMPTY` counts as
`covered_its_concern=True`; `budget_exhausted` sets `exhausted → degraded →
covered_its_concern=False` and the concern lands in `uncovered_concerns`. So
the accounting was already honest — but only because the workers were failing
in the *other* way. Had they genuinely been `EMPTY`, 29 concerns would have been
reported as investigated-and-clean.

### What an exhausted worker did with its steps

Not one of the 29 stopped early. Every single one ran the same trajectory:

```
step 0            draft.list_sections            (1 call)
step 1..k-1       draft.get_section, 1-4 pages per turn, no prose
step k = max      STEP_BUDGET — no final turn, no text, no FINDING: line
```

Steps used equalled steps allocated for **30 of 30** workers. Pages read before
the wall, per worker: 4 to 18 (median 9). No worker wrote a single `FINDING:`
line on any intermediate turn, so the "report findings as you establish them"
instruction rescued nothing — the model reads first and writes at the end, and
the end never arrived.

The one `complete` worker is the exception that names the rule:

| | scope | pages | budget | steps used | findings |
|---|---|---|---|---|---|
| `w5` (cXs5md5wAq) | ABSTRACT, INTRODUCTION, CONCLUSION | 8 | 4 | 4 | 5 |

It read its whole scope in two turns (3 and 4 parallel `get_section` calls),
then spent turn 3 writing. **It is the only worker in the run whose scope fit
inside its budget.**

### Is the same concern always empty?

In the earlier heuristic-triage measurement (n = 6 orchestrations, 28 workers,
21 findings) the answer was yes and it was always the same one:
`framing_and_overclaim`, on every manuscript, produced 100% of the findings. In
this model-triage run the concern labels are free text and differ per run, but
the pattern is identical in substance: the producing worker is always the one
scoped to ABSTRACT + INTRODUCTION + CONCLUSION.

`framing_and_overclaim` is the concern whose rule keywords
(`abstract`, `conclusion`, `discussion`, `summary`) select the manuscript's
**shortest** sections — 1–2 pages each — and it is allocated the **smallest**
step budget of any worker, because it carries the lowest priority (0.5) in
`CONCERN_RULES`. It wins anyway. Yield is anti-correlated with budget and
correlated with scope size.

Per-manuscript scope sizes, in pages (`draft.get_section` pages, ~1200 chars each):

| manuscript | ABSTRACT+CONCLUSION | METHODS-like | EXPERIMENTS-like |
|---|---|---|---|
| 10eQ4Cfh8p | 2 | 8 + 2 | 6 |
| kKRbAY4CXv | 2 | 7 + 5 | 7 + 7 |
| cXs5md5wAq | 3 | 11 | 11 + 11 |

Against 4–6 steps per worker.

---

## 2. Cause: five hypotheses, tested

### H1 — Scope too narrow: the sections do not contain what the concern asks about. **Refuted.**

Refuted twice over. The exhausted workers never finished reading, so they never
reached a position from which "there is nothing here" could be concluded; and
the sections assigned are exactly the ones the concern is about (`METHODS` for a
method concern, `EXPERIMENTS` for an evaluation concern). `_resolve_sections`
drops any concern whose sections do not exist rather than widening it, and the
drop is recorded — no `CONCERN_DROPPED_NO_SECTIONS` event fired in any of the 6
orchestrations.

### H2 — Budget too small. **Supported, and it is the cause.**

- 30/30 workers used exactly their allocation; 29/30 hit `STEP_BUDGET`.
- Median scope 9 pages against a median budget of 5 steps.
- The single worker whose scope fit its budget was the single worker that
  produced findings.
- Raising the pool (§3) turned 1 producer into 11 and 5 findings into 77,
  with no other change.

The mechanism is precise, and it is worse than "not enough steps". A worker
needs `ceil(pages / parallel_tool_width) + 2` steps: one to list, `k` to read,
one to write. Parallel width is 1–4 observed. When the budget binds, the loop
returns on `STEP_BUDGET` *before* issuing the model call that would have
produced the text — so the marginal step that is missing is not a step of
analysis, it is the entire output. The failure is discontinuous: a worker one
step short produces exactly as much as a worker five steps short, namely
nothing.

The allocation rule is `_largest_remainder(total_worker_steps, [priority...],
min_worker_steps)`. It weights by priority and **never looks at how much text
the scope contains.** That is the defect. The pool size makes it bite; the
size-blindness is what makes it bite the same workers every time.

### H3 — Concern taxonomy: unanswerable or near-duplicate concerns. **Refuted.**

The two triage arms produce very different concern sets and the same failure.
Heuristic triage yields the 5 structural labels; model triage yields specific,
answerable, manuscript-aware concerns ("Baseline strength and fairness of
comparisons", "Handling of compositional data and zero inflation"). Both arms
produce findings from exactly one worker — the short-scope one. Changing the
taxonomy changes which words are on the concern and nothing about the outcome.

There is real near-duplication in the model triage ("Baselines and fairness of
comparisons" appears twice in one run's 6 concerns), which is worth fixing on
its own merits, but it cannot explain a worker that never wrote a line.

### H4 — The prompt makes `NO FINDINGS` the path of least resistance. **Refuted.**

Zero workers emitted `NO FINDINGS` in n = 30 (that is what a status count of
`empty = 0` means). Zero workers produced any final text at all. The prompt was
never reached as a decision point. Nothing here licenses a prompt change, and
none was made.

### H5 — Genuinely correct behaviour: the paper really is clean there. **Refuted by the human labels.**

This is the hypothesis that would make the whole thing a non-defect, so it was
tested directly. Every human review unit in the fixture bundle (n = 212, from
the ICLR reviews the fixtures carry) was classified into the concern taxonomy by
`gpt-5.2` in one call per manuscript:

| concern | 10eQ4Cfh8p | kKRbAY4CXv | cXs5md5wAq | total |
|---|---|---|---|---|
| method_soundness | 24 | 23 | 15 | **62** |
| claims_vs_evidence | 23 | 17 | 14 | **54** |
| framing_and_overclaim | 3 | 4 | 13 | **20** |
| reproducibility | 7 | 5 | 5 | **17** |
| related_work_coverage | 3 | 10 | 4 | **17** |
| other / unmapped | 19 | 13 | 10 | 42 |
| **units** | 79 | 72 | 61 | **212** |

The human reviewers raised **150 of 170 mapped units (88%)** against the four
concerns whose workers produced nothing, and **20 (12%)** against
`framing_and_overclaim` — the one concern that produced 100% of the agent's
findings. On two of three manuscripts `framing_and_overclaim` is the *least*
populated concern in the human labels (3 and 4 units).

The agent's yield is not merely uncorrelated with where the humans found
problems; it is concentrated on the concern the humans had the least to say
about, and absent from the two concerns carrying 116 of 170 units. The papers
are not clean where the workers were silent. H5 is refuted.

---

## 3. Before / after, with `n`

One change, measured: raise the pool. `total_worker_steps` 24 → 40 and
`total_worker_tokens` 48_000 → 80_000 (raised together so that a worker with
more steps does not simply relocate the bind onto its context ceiling). Same
manuscripts, same 2 replicates, same triage, **byte-identical worker prompt**.

| | pool = 24 (shipped) | pool = 40 |
|---|---|---|
| orchestrations | 6 | 6 |
| workers | 30 | 30 |
| worker count per run | 4 / 5 / 6 | 4 / 5 / 6 (unchanged) |
| `complete` | 1 (0.0333) | 11 (0.3667) |
| `budget_exhausted` | 29 (0.9667) | 19 (0.6333) |
| `empty` | 0 | 0 |
| workers producing ≥1 finding | 1/30 | **11/30** |
| findings, total | 5 | **77** |
| findings per orchestration | 0.83 | **12.83** |
| spend | $0.4963 | $0.9454 |
| **cost per finding** | **$0.0993** | **$0.0123** |

Cost per finding improves **8.1×** for a 1.9× increase in spend. The
orchestrated cost multiplier reported in the Phase B benchmark is substantially
a property of an under-funded pool, not of orchestration.

A third arm was measured to find out whether 40 is enough. It is not the
ceiling, and it is where the tradeoff turns:

| | pool = 24 | pool = 40 | pool = 60 |
|---|---|---|---|
| producers | 1/30 | 11/30 | **23/30** |
| findings | 5 | 77 | 143 |
| spend | $0.4963 | $0.9454 | $1.0798 |
| cost per finding | $0.0993 | $0.0123 | **$0.0076** |
| unverified quote rate | 0.2000 (n=5) | 0.0658 (n=76) | **0.1399 (n=143)** |

### Fabrication rate

The instruction is that any yield increase bought by prompt pressure is not an
improvement. **No prompt was touched in any arm** — the three arms differ by two
integers in `OrchestratorConfig`. Rate = quotes that fail `anchor.verify` /
quotes offered:

| arm | quotes | unverified | rate | vs baseline |
|---|---|---|---|---|
| prior real-path baseline | 21 | 1 | 0.0476 | — |
| pool = 24 (this run) | 5 | 1 | 0.2000 | n too small to read |
| pool = 40 (this run) | 76 | 5 | **0.0658** | Fisher two-sided p = 1.0 |
| pool = 60 (this run) | 143 | 20 | 0.1399 | Fisher two-sided p = 0.48 |

Quote-carrying rate 76/77 (0.987) at pool 40, 143/143 (1.000) at pool 60.

Neither arm is statistically distinguishable from the 0.0476 baseline, because
that baseline's `n` is 21. But the pool=60 point estimate is 3× it, and the
honest reading is that the comparison is not like-for-like: **the baseline's 21
quotes came entirely from one worker scoped to ABSTRACT and CONCLUSION**, i.e.
from flowing prose. As workers start finishing, the quote population shifts into
methods and derivations. Broken out by manuscript at pool = 60:

| manuscript | quotes | rate |
|---|---|---|
| cXs5md5wAq (GNN/microbiome) | 38 | 0.0263 |
| 10eQ4Cfh8p (RL/FJSP) | 56 | 0.1250 |
| kKRbAY4CXv (PDE/Green's functions) | 49 | **0.2449** |

The failures on kKRbAY4CXv are almost all the model re-rendering mathematics it
did read — `\(G_0(x, y)\)` for the section's own unicode, `…` elisions joining
two passages, `(ref1),(ref1)` for a citation marker. These are formatting
failures against a substring check, not invented content, but `anchor.verify`
cannot tell the difference and neither can this report.

**This is why the adopted default is 40 and not 60.** 40 buys an 11× yield
increase at a fabrication rate indistinguishable from baseline; 60 buys another
1.9× at a rate whose point estimate has tripled on a population this `n` cannot
adjudicate. Going higher should wait for a fabrication measurement with enough
quotes per manuscript to separate "the model invented it" from "the model
reformatted the LaTeX".

---

## 4. What was changed

`OrchestratorConfig.total_worker_steps` 24 → **40** and
`total_worker_tokens` 48_000 → **80_000**, in `harness/orchestrator.py`. Two
integers and their docstring. Nothing else — no prompt, no allocation rule, no
worker code. Two tests added to `tests/test_orchestrator.py`:
`test_the_default_step_pool_funds_a_full_slate_above_the_read_requirement`
pins the pool to the measurement, and `test_step_allocation_is_blind_to_scope_size`
asserts the residual defect below so that fixing it is visible.

The token pool was raised alongside the steps so that a worker with more steps
does not simply relocate the bind from `STEP_BUDGET` onto its context ceiling.
No worker in either raised arm terminated on `CONTEXT_LIMIT`, so the steps are
what bound.

## 5. What is left, and what is not fixed

11 of 30 workers still produce findings at pool = 40; 19 still exhaust. The
residual is the same defect, unmoved: those 19 read **7 to 21 pages** against
6–10 steps. Grouping the pool=40 workers by whether their scope fit:

- workers whose scope was ≤ ~10 pages: mostly `complete`
- workers scoped to two long sections (kKRbAY4CXv `EXPERIMENTS` + `ADDITIONAL
  NUMERICAL EXPERIMENTS` = 14 pages; cXs5md5wAq `EXPERIMENTS AND RESULTS` +
  `ADDITIONAL RESULTS` = 22 pages): still `budget_exhausted`

So raising the pool is the right *direction* and the wrong *shape* of fix. It
buys yield by over-funding the small scopes to bring the medium ones over the
line, and it still cannot fund the large ones. Pushing the pool higher would
keep working and would keep being the wrong instrument: the whole point of a
fixed pool is that "N workers" cannot become a way to multiply the bill.

**The correct fix, recommended and not implemented here: allocate steps by
scope size, not by concern priority alone.** A worker's requirement is
`ceil(pages / parallel_width) + 2`, which is a function of the text in its
scope. Priority should break ties and buy *depth* above the read requirement,
not decide whether a worker can read at all.

Raising the pool is a knob, not that fix. It is not implemented because it
cannot be done inside `orchestrator.py`. The
orchestrator is forbidden — by design and by test (`StubDraft.get_section`
raises `AssertionError("the orchestrator must not read manuscript text")`) —
from reading the manuscript, and `ManuscriptProfile` carries only
`total_tokens` for the whole document, no per-section sizes. Making the
allocation size-aware needs a new field on `ManuscriptProfile` (per-section
token or page counts, obtainable from structure alone and therefore still
free) plus the two adapters that build it. That is a `harness/ports.py` +
`adapters/*` change, outside this investigation's ownership, and it should be
proposed as its own piece of work.

Two smaller recommendations, also not implemented:

1. **A worker should know its step budget.** It currently cannot tell whether it
   has 4 steps or 40, so it cannot decide to stop reading and start writing.
   Telling it is a prompt change and therefore out of bounds until it can be
   measured against fabrication on a corpus where workers actually finish —
   which, after §3, they now do.
2. **`draft.get_section` pagination is very fine** (~1200 chars/page). A worker
   burns its whole budget on transport. A page-range argument, or a larger
   page, would cut the read cost several-fold without touching any budget.

---

## Method

- `harness.orchestrator.Orchestrator` + `ScopedWorkerAdapter` + `harness.worker.Worker`
  over `adapters/fixture`, model `gpt-5.2` (`max_completion_tokens=2000`),
  spend bounded by `harness.model.SpendGuard`.
- 3 fixture manuscripts × 2 replicates per arm. Triage is a live model call with
  no seed, so concern sets differ between replicates; the arms are therefore
  compared on aggregate rates, not paired.
- Fabrication measured with `domain.anchor.verify` over every quote a finding
  carried, independent of synthesis.
- Human units read from `fixtures/manuscripts/<id>.json`, classified into the
  taxonomy with one `gpt-5.2` call per manuscript. The classifier is a single
  model pass and its labels are not hand-audited; the conclusion drawn from it
  (88% vs 12%) is far larger than any plausible classification error.
- Three arms (pool 24 / 40 / 60), plus one label-classification pass.
- Total spend for this investigation: **$2.5642** (`SpendGuard`, gpt-5.2).
