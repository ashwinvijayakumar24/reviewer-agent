# Size-aware step allocation: 0.6222 → 0.1154 exhaustion, and what it costs

`docs/WORKER_YIELD.md` found that worker yield collapses because the step pool is
split by concern *priority* and never looks at how much text a scope contains.
Raising the pool 24 → 40 mitigated it — producers 1/30 → 11/30 — and left the
defect intact: 19 of 30 workers still ran out mid-read. That report named the
fix and did not implement it, because implementing it needs per-section sizes on
`ManuscriptProfile`, which is a `harness/ports.py` + `adapters/*` change.

This is that change, measured. Every number carries its `n`. No prompt was
touched, in any arm, by any commit in this work.

**The result in one line:** funding each worker to the amount of text it was
given takes `budget_exhausted` from **28/45 (0.6222)** to **3/26 (0.1154)** and
cost per *verified* finding from **$0.0145 to $0.0079**, at the price of
**19 concerns dropped as unaffordable** across 9 orchestrations and a worker
count that falls from 4–6 to 1–4.

It is **off by default.** See §6.

---

## 1. What was added

### `ManuscriptProfile.section_pages` — the size, and only the size

```python
section_pages: Mapping[str, int]   # title -> ceil(len(text) / PAGE_CHARS)
```

The unit is **pages at the reader's own page size**, not tokens and not
sections, and it is computed with the identical expression `get_section` uses
for its own `total_pages`. That identity is the point: the number the planner
sizes a scope by is the number of `get_section` calls the worker will have to
make. Tokens would need a conversion the orchestrator would have to guess;
sections are useless as a unit here because the scopes on this corpus run from 1
to 22 pages *per section*. `tests/test_ports_conformance.py::test_section_pages_agree_with_what_get_section_actually_serves`
asserts the agreement against `get_section` itself rather than against the
formula, so the two cannot drift.

**The orchestrator still may not read manuscript text**, and that is unchanged
rather than merely still true: `StubDraft.get_section` in
`tests/test_orchestrator.py` raises `AssertionError("the orchestrator must not
read manuscript text")` and every test here runs against it. A page count is
structure, on the same footing as `section_titles` and `total_tokens`, both of
which the profile has always carried.

**The label-leak guard.** `adapters/fixture` has a standing guard —
`test_profile_is_computable_from_the_manuscript_alone` — that rebuilds the
profile from a label-stripped `Manuscript` and requires it byte-identical,
because a label-derived field (`extra["review_unit_count"]`, literally the
ground-truth finding count) reached the profile once before. `section_pages` is
derived from `section.text` alone and the guard passes. It was checked, not
assumed.

Both adapters get the field from one expression: `NoesisDraft` subclasses
`FixtureDraft` and does not override `profile`. `adapters/noesis/COMPARABILITY.md`
records it under §0 *Identical by construction*, with the one interaction worth
naming — GROBID's finer sectioning spreads the same total across more titles
(existing difference D2), and allocation consumes the total, so the direction of
effect on a budget is nil.

### The allocation rule

```
requirement(scope) = max(min_worker_steps,
                         ceil(pages / assumed_parallel_reads) + steps_read_overhead)
                   = max(3, ceil(pages / 2) + 2)
```

`+2` is one step to `list_sections` and orient and one step to write. That
second one is the whole failure: `docs/WORKER_YIELD.md` found the loop returns on
`STEP_BUDGET` *before* issuing the model call that would have produced the text,
so the step the budget takes away is not a step of analysis, it is the entire
output.

`assumed_parallel_reads = 2` sits at the pessimistic end of the 1–4 parallel tool
width observed on the real path, because the error is not symmetric:
over-funding wastes steps a worker does not spend, under-funding by one step
costs everything it would have written. A worker that batches wider than assumed
arrives at its writing turn early, which is free.

**Priority is kept as the secondary term, not dropped.** It no longer decides
whether a worker can read at all; it distributes whatever the pool has left once
every funded worker's requirement is met, through the same `_largest_remainder`
so the pool still sums exactly. Dropping it would throw away triage's ranking at
the one moment it is actionable — the difference between funding depth on "the
central empirical claim is unsupported" and on "the notation in §2 is
inconsistent".

**A scope of unknown size gets the floor.** `section_pages` is optional on the
port and an empty mapping means "this adapter does not know", never "these
sections are free". An adapter that does not publish sizes degrades to
`min_worker_steps` plus the priority split — no worse than the flag-off
behaviour, which is the only safe direction for a field a third-party adapter
may not implement.

---

## 2. The real design decision: fewer funded workers, not more starved ones

When the pool cannot fund every scope to its requirement there are two options —
N workers at a fraction of what they need, or fewer workers each fully funded.
**This implementation funds in priority order and drops the tail.**

The justification is that worker yield is a step function, not a ramp. A worker
one step short produces exactly what a worker five steps short produces. Under a
step function, `k` funded workers beat `N` at `k/N` funding for every `k < N`,
because the second term is zero. An equal-fraction split is only defensible if
partial funding buys partial output.

That is a claim about the model's behaviour, so it was measured rather than
asserted, on **two independent populations**.

### Evidence A — the pool-40 and pool-60 runs from `docs/WORKER_YIELD.md` (n = 60 workers)

Re-analysed from that investigation's own per-worker records, classifying each
worker by whether its granted budget met the requirement above:

| | adequately funded | under-funded |
|---|---|---|
| produced ≥ 1 finding | 18 / 22 (**0.8182**) | 16 / 38 (**0.4211**) |

Fisher two-sided **p = 0.0033**, n = 60 workers. This population is entirely
independent of the change — it predates it, and both arms in it used
priority-blind allocation. Adequacy was accidental there; here it is the policy.

### Evidence B — this measurement (n = 71 workers, both arms pooled)

| | adequately funded | under-funded |
|---|---|---|
| produced ≥ 1 finding | 32 / 42 (**0.7619**) | 8 / 29 (**0.2759**) |

Fisher two-sided **p = 0.000076**, n = 71 workers.

Both populations say the same thing at the same effect size. An under-funded
worker is roughly a coin-flip-to-nothing; an adequately funded one produces
three times out of four. Spreading a fixed pool evenly across more workers buys
more of the first kind.

**What it costs, stated plainly and not netted out.** 19 concerns across 9
orchestrations were dropped as unaffordable. They land in `Plan.deferred` and
therefore in `Orchestration.uncovered_concerns`, and they emit
`CONCERN_DROPPED_UNAFFORDABLE` naming the requirement that could not be met.
Coverage is traded for yield, deliberately. The trade was already being made
before this change — it was just being made silently, by a worker that consumed
a synthesis slot and returned nothing.

---

## 3. Before / after, with `n`

Real `gpt-5.2` (`max_completion_tokens=2000`), the three committed fixture
manuscripts × 3 replicates per arm, through the real
`Orchestrator → ScopedWorkerAdapter → Worker → harness.loop` path with model
triage. **The two arms differ by one environment variable.** Same pool (40 steps
/ 80,000 tokens), same prompts, same corpus, same process, interleaved in time.

| | flag off (shipped) | flag on |
|---|---|---|
| orchestrations | 9 | 9 |
| workers | **45** | **26** |
| `complete` | 17 (0.3778) | 23 (**0.8846**) |
| `budget_exhausted` | **28 (0.6222)** | **3 (0.1154)** |
| `empty` | 0 | 0 |
| workers producing ≥ 1 finding | 17/45 (0.378) | **23/26 (0.885)** |
| findings, total | 105 | **164** |
| findings per worker | 2.333 | **6.308** |
| findings per orchestration | 11.67 | **18.22** |
| worker count per run | 4 / 5 / 6 | 1 / 2 / 3 / 4 |
| concerns dropped unaffordable | 0 | 19 |
| spend | $1.3464 | **$1.0461** |
| **cost per finding** | $0.0128 | **$0.0064** |
| **cost per verified finding** | $0.0145 | **$0.0079** |
| median wall clock / orchestration | 77.4 s | 87.8 s |

The flag-off arm reproduces `docs/WORKER_YIELD.md` §3's pool-40 measurement
closely (there: 19/30 exhausted, 11/30 producers, $0.0123/finding; here on a
different 9 runs: 0.6222 exhausted, 0.378 producers, $0.0128/finding), which is
what makes it usable as a control.

Cost per finding halves and cost per *verified* finding falls 1.84×, on **less**
absolute spend, because the arm stops paying for workers that read for eight
steps and write nothing.

### The residual

3 of 26 still exhaust, and all three were funded **at or above** their
requirement (10, 8, 10 steps against scopes of 10, 8, 10 pages, requiring 7, 6,
7). So `ceil(pages/2) + 2` is not sufficient for every worker — some read at
width 1, or re-read. It is sufficient for 23 of 26, against 17 of 45.

---

## 4. Fabrication: reported with its Fisher test, and the honest reading

Rate = quotes failing `domain.anchor.verify` / quotes offered. Quote-carrying
rate was 105/105 (1.000) off and 161/164 (0.982) on.

| population | quotes | unverified | rate | vs this run's control |
|---|---|---|---|---|
| Q1 real-path baseline | 21 | 1 | 0.0476 | — |
| W1 pool-40 (`WORKER_YIELD.md`) | 76 | 5 | 0.0658 | — |
| **this run, flag off** | 105 | 12 | **0.1143** | control |
| **this run, flag on** | 161 | 29 | **0.1801** | **Fisher two-sided p = 0.167** |

**Against the matched contemporaneous control the difference is not
statistically distinguishable (p = 0.167, n = 266 quotes).** Against W1's
earlier pool-40 measurement it would be (p = 0.018) — but this run's *own*
control arm, at the byte-identical shipped configuration, measured 0.1143 where
W1 measured 0.0658 (those two are themselves indistinguishable, p = 0.31). Most
of that gap is between-run variance, not the flag, and the only comparison that
holds the run fixed is the p = 0.167 one.

That is not a clean bill of health, and it is not reported as one. The point
estimate rose, and the direction is consistent enough to name a mechanism.
Broken out by manuscript:

| manuscript | flag off | flag on | Fisher p |
|---|---|---|---|
| 10eQ4Cfh8p (RL/FJSP) | 1/55 = 0.0182 | 6/63 = 0.0952 | 0.1199 |
| kKRbAY4CXv (PDE/Green's functions) | 9/27 = **0.3333** | 20/71 = **0.2817** | 0.6277 |
| cXs5md5wAq (GNN/microbiome) | 2/23 = 0.0870 | 3/27 = 0.1111 | 1.0000 |

Two effects, pulling opposite ways:

1. **Composition.** kKRbAY4CXv is the LaTeX-heavy manuscript whose failures W1
   already characterised as the model re-rendering mathematics it genuinely read
   — `\(G_0(x,y)\)` for the section's own unicode, `…` elisions joining two
   passages. Its rate is ~0.3 in *both* arms. Under the flag its workers finish,
   so it contributes 71 of 161 quotes instead of 27 of 105. A quote population
   that shifts toward the paper with the hard quoting problem raises the
   aggregate without anything getting worse.
2. **A genuine rise on the other two.** Excluding kKRbAY4CXv: 3/78 (0.0385) off
   vs 9/90 (0.1000) on, Fisher p = 0.144. Not significant at n = 168, and the
   point estimate did go up.

`anchor.verify` is a substring check and cannot separate "invented" from
"reformatted", and neither can this report. **The conclusion drawn is the weak
one that the data supports: no statistically detectable increase in fabrication
against a matched control, on a point estimate that moved in the wrong
direction, on a corpus where one of three manuscripts dominates the failures for
a reason that is documented and is not fabrication.** Anyone raising this
further should first get a fabrication measurement that can tell a
re-rendered `\(\Omega\)` from a made-up sentence.

---

## 5. Worker count did not degenerate — it moved, and one case is a warning

The headline Phase B claim is that worker count is decided at runtime and is not
a constant. An allocator that drops the tail until everything fits could quietly
turn every run into a one-worker run and take the claim with it. It did not:

| arm | per-orchestration worker counts (n = 9) | distinct values |
|---|---|---|
| off | 4, 5, 6, 4, 5, 6, 4, 5, 6 | 3 |
| on | 4, 3, 1, 4, 4, 2, 4, 3, 1 | **4** |

The distribution is *wider* under the flag, and it is wider for a legible reason
— it now responds to scope size and not only to `max_workers` and section count.
`tests/test_orchestrator.py::test_size_aware_worker_count_is_still_not_a_constant`
pins this.

**But N = 1 happened twice, both on `cXs5md5wAq`**, where model triage handed the
first worker a 38-page scope: requirement `ceil(38/2)+2 = 21`, and after the
second concern's requirement the pool of 40 could not fund a third. Both runs
produced findings (6 and 8) and neither exhausted. Still, a one-worker
orchestration is a one-worker orchestration: the per-worker context-isolation
claim has no content when there is one worker, and this is a case where the
allocator is telling the truth about a pool that is too small rather than
solving anything. On the longest manuscript **the pool, not the allocation rule,
is now the binding constraint** — which is the correct place for the constraint
to sit, and it is visible in the event log (`CONCERN_DROPPED_UNAFFORDABLE` × 5)
instead of hidden in five silent workers, but it is not fixed.

Two follow-ups this measurement does not take, named so they are not
rediscovered:

1. **Greedy-by-priority is not the only packing.** Dropping the tail can drop
   four cheap concerns to fund one expensive one. A knapsack that maximised
   *funded concerns* per pool would keep more coverage; it would also override
   triage's ranking, which is a different design and would need its own arm.
   Not measured. Not claimed.
2. **`get_section` pages ~1,500 chars.** A worker spends its budget on
   transport. A page-range argument would cut the requirement several-fold and
   would make every number here better without touching a budget. Out of scope;
   `harness/tools/*` is not this work's to edit.

---

## 6. Off by default, and why that is not timidity

`SIZE_AWARE_STEP_ALLOCATION` is read per call by
`harness.orchestrator.size_aware_allocation_enabled()` and is **off unless set**,
following `DRAFT_VALIDATION_CHEAP_PARSE` in the companion project.

The default stays the priority split because the committed head-to-head and
`BENCHMARKS.md` §4.5 are measurements *of that allocation*, and one of them was
running while this was written. Changing the system under test underneath a
benchmark in flight is a failure this project has hit repeatedly, and it is
cheaper to type one environment variable than to re-derive which committed
numbers stopped describing the code.

`test_step_allocation_is_blind_to_scope_size` now pins both halves in one test:
flag off, two equal-priority workers with a 1-page and a 22-page scope are still
funded identically (the defect, still shipped); flag on, the 22-page scope is
funded above the 1-page scope. If the first half ever fails, the committed
benchmarks have silently stopped describing the default.

---

## Method

- `harness.orchestrator.Orchestrator` + `ScopedWorkerAdapter` +
  `harness.worker.Worker` over `adapters/fixture`, model `gpt-5.2`
  (`max_completion_tokens=2000`), spend bounded by `harness.model.SpendGuard`.
- 3 fixture manuscripts × 3 replicates × 2 arms = **18 orchestrations, 71
  workers, 269 findings, 266 quotes.** Arms run in one process, interleaved by
  arm-major order, so they share the corpus, the model object and the guard.
- Triage is a live model call with no seed, so concern sets differ between
  replicates. The arms are compared on aggregate rates, not paired.
- Fabrication measured with `domain.anchor.verify` over every quote a finding
  carried, independent of synthesis.
- Evidence A in §2 re-analyses the per-worker records from
  `docs/WORKER_YIELD.md`'s pool-40 and pool-60 arms. Nothing in that
  investigation's own conclusions is restated as new here.
- All Fisher tests are two-sided exact, computed over the 2×2 of
  (unverified, verified) or (produced, silent).
- Total spend for this measurement: **$2.3925** (`SpendGuard`, gpt-5.2).
