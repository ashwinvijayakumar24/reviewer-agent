# The orchestrated agent against the Noesis DAG

`HEADTOHEAD.md` §9 ends by naming the measurement it did not take:

> It does not measure the **orchestrated** agent against the DAG. `BENCHMARKS.md`
> §4.5 measured orchestration against the single agent on fixtures and found it
> produced 5× the findings at 1.4–1.7× the cost per verified finding. Whether
> that 5× yield closes a 5–8× recall gap is the obvious next measurement and it
> is **not run here**.

This is that run.

## The verdict, first

**Orchestration closes most of the recall gap and it does not cost more — it
costs less.**

| | single agent (`HEADTOHEAD.md`) | **orchestrated** | Noesis DAG |
|---|---:|---:|---:|
| severity-weighted recall, per-run mean | 0.0063 (n=12 runs) | **0.0362 (n=12 runs)** | 0.0496 (n=6 runs) |
| pooled at matched replicates (r=2) | 0.0000 (n=212) | **0.0578 (n=212)** | 0.0815 (n=212) |
| distinct review units matched | 2 of 212 | **19 of 212** | 21 of 212 |
| $ per finding | $0.0045 (n=56) | **$0.0041 (n=237)** | $0.0094 (n=99) |
| $ per **verified** finding | $0.0062 (n=41) | **$0.0045 (n=217)** | $0.0114 (n=82) |
| unverified-quote rate | 0.2679 (n=56) | **0.0805 (n=236)** | 0.0000 (n=82), *by construction* |
| wall clock per manuscript | 12.7 s (n=12) | **59.6 s (n=12)** | 74.1 s (n=6) |

> ↻ **Corrected 2026-08-01 — every recall row above is at the uncalibrated
> `COS_THRESHOLD = 0.55`.** The table is unchanged and reproduces; setting
> `NOESIS_MATCH_COS_THRESHOLD=0.55` restores the lineage.
>
> That threshold has now been calibrated on **n = 266** hand-labelled pairs:
> its prefilter recall is **0.202** [0.081, 0.424], against **0.842** [0.625,
> 0.945] at the adopted **0.44**. The re-baseline (Noesis ceiling corpus, 201
> findings, 212 units, `ceiling.jsonl` config hash `06723c2f759c246a`) gives
> the **DAG 61 ± 7 of 212** and the **single agent 24 ± 3**, against 31 and 12
> at 0.55; against the **76 defect-addressable** units, **29 ± 3 (38.2%)** and
> **12 ± 2 (15.8%)**, up from 18.4% and 7.9%. **The pipeline did not change.
> Only the measurement did.**
>
> **The orchestrated column cannot be re-baselined at 0.44, and §5.1 says
> exactly why and exactly what replaces it.** This arm's 237 finding texts were
> never persisted — the run predates the decision record — so there is no corpus
> to re-score, and none will be reconstructed. What this arm *does* have is its
> own sensitivity at **0.45**, computed at run time from those texts while they
> still existed (§5), and 0.45 sits on calibration's **0.43–0.47 plateau**:
>
> | of 212 | at 0.55 | at 0.45 |
> |---|---:|---:|
> | single agent | 2 ± 1 | 11 ± 2 |
> | **orchestrated** | **19 ± 2** | **50 ± 5** |
> | DAG | 21 ± 3 | 60 ± 6 |
>
> **The ordering does not change and the gap widens.** The DAG leads by 2 units
> at 0.55 (1.11×) and by 10 at 0.45 (1.20×). The orchestrated arm does not
> overtake the DAG on units at either threshold. **The pipeline did not change.
> Only the measurement did.** Bands are `ceil(10%)` of the count, from judge
> run-to-run variance (κ(judge, judge) = 0.75–0.85 vs κ(judge, hand) = 0.647).
>
> **Two things this box will not do.** It will not quote a figure at 0.44 for
> this arm — 0.45 is adjacent to 0.44, not equal to it; §5.1 gives the bound and
> the measured step between them instead. And it will not give this arm's count
> against the **76 defect-addressable** units, at either threshold: the row
> persisted *how many* distinct units were matched and not *which*, so the
> intersection with the taxonomy cannot be taken. Every other figure in this
> project carries both denominators. This one carries one, and that is a defect
> in the row, not a presentation choice.
>
> Source: Noesis `scripts/eval/ceiling/CALIBRATION.md` and `CEILING.md`.

The gap the first head-to-head published — **7.87×** on the per-run mean, **2 of
212 units against 21** — becomes **1.37×** and **19 against 21**. The
severity-weighted recall difference between the orchestrated agent and the DAG
is **not statistically distinguishable**: Welch on 0.0496 (sd 0.0526, n=6)
against 0.0362 (sd 0.0348, n=12) gives **t = 0.57, df = 7.3, p ≈ 0.59**. That is
not a claim that they are equal. It is a claim that at n=6 and n=12 this
measurement cannot tell them apart, which is a different and weaker statement
than the one `HEADTOHEAD.md` was able to make about the single agent.

And the cost multiple runs the *other* way from the question as posed. The task
this file answers was "if it closes the gap but costs 3× more per verified
finding, say exactly that." It does not cost more. **The DAG costs 2.53× as much
per verified finding as the orchestrated agent** ($0.0114 against $0.0045), and
2.30× per finding, and 1.24× in wall clock.

So the sentence `HEADTOHEAD.md` earned — *the agent architecture loses to the
DAG on this task* — **is not the sentence this measurement supports.** The
correct statement is narrower and it has to carry two caveats:

> At the configuration measured here, the orchestrated agent reaches recall
> statistically indistinguishable from the degraded DAG's at roughly 40% of its
> cost per verified finding. It still matches fewer review units in absolute
> count — **19 ± 2 against 21 ± 3** at 0.55, and **50 ± 5 against 60 ± 6** at
> the near-calibrated 0.45, so recalibration *widens* the DAG's lead rather than
> closing it — and it is still, in absolute terms, terrible: it
> reproduces **9%** of what four human reviewers weighted as their concerns
> (pooled over all 12 runs; 0.0578 at the DAG's replicate count).

The two caveats, both carried forward from `HEADTOHEAD.md` and both unchanged:
the DAG ran **degraded** (`HEADTOHEAD.md` §6, "what could not be controlled",
item 5 — empty corpus, so its literature, citation-mapping and gap nodes
returned nothing), which is *against* the DAG; and the DAG
was handed 24.3% more manuscript text (`T1`), which is *for* it.

---

## 1. What was measured

| | |
|---|---|
| Manuscripts | the same three ICLR 2024 submissions, `10eQ4Cfh8p` / `kKRbAY4CXv` / `cXs5md5wAq` |
| Labels | the same **212 review units**, 79 / 72 / 61, total severity weight **85.4** |
| Label snapshot id | `2367cb823bf21b59` — **asserted equal** to the DAG arm's at run time, or the run refuses to start |
| Orchestrated arm | 12 runs (3 manuscripts × 4 replicates), 36 workers, config hash `f4c9c868e2651611` |
| DAG arm | **not re-run.** `84bff044a0e6a8df` read back out of `eval/results/headtohead.jsonl` — see §1.1 |
| Orchestrator | `OrchestratorConfig()` defaults, pool 40 steps / 80,000 tokens (`docs/WORKER_YIELD.md`), `orchestrator_config_id` `e784a0101c9119b2`, worker prompt `cda46bea7b6edcc5` |
| Model | `gpt-5.2`, `max_completion_tokens=2000`, no temperature, no seed |
| Noesis pipeline version | `865a33d0844a9940a79b7ad244c848d705eef734d3464cd317a6055550317c9d` — **byte-identical to the DAG row's** |
| Supabase | `http://127.0.0.1:54321` only, `adapters/noesis/runtime.assert_local_only`, no override flag. Production was never contacted, and the DAG — the only thing in either file that writes rows — was not executed at all |
| Sink | `eval/results/headtohead_orchestrated.jsonl`, 1 record |
| Total spend | **$3.3695 measured + ≈$0.40 unrecoverable** against a $5.00 ceiling (§7) |

The labels are the same **model-segmented human reviews** `HEADTOHEAD.md` §1
describes: real ICLR 2024 reviewers' wording, `gpt-5.2`'s segmentation via
`atomize_reviews_v1`. Calling them human labels would be an overclaim.
`eval/labels.compute_severity_weight` is asserted identical to Noesis's on five
inputs **at run time**, not only in the test suite — the test proves it for the
checkout the tests ran against, and the run has to prove it for the checkout
that produced the row.

### 1.1 The DAG arm was read, not re-run — and that is the safer choice

`HEADTOHEAD.md`'s DAG arm cost $0.9324 for 6 runs. Re-running it would have been
affordable. It would also have been **wrong**, and the reason is the one this
project has already been bitten by:

- The Noesis checkout has moved since `d1e253eab436`, and its working tree
  carries **uncommitted edits to `draft_analysis` nodes** — the DAG's own code.
  A fresh DAG arm would measure a different DAG and then be differenced against
  numbers taken from the old one.
- What must be identical is the **scoring** path, and it is:
  `scripts/eval/match.py` and `scripts/eval/atomize_reviews.py` are unchanged
  between the two shas (`git diff --stat` over the range touches neither), the
  label snapshot id is asserted equal, and the recorded
  `noesis_pipeline_version` is byte-identical to the one this run computed.
- The embedding half of the matcher is a shared warm cache
  (`eval/results/.matchcache`), so both arms' findings are embedded by the same
  model and compared under the same cosine geometry.

**The residual, stated rather than removed:** the confirmation judge is
`gpt-5.2`, unseeded and single-pass (`HEADTOHEAD.md` row `M1`). The DAG's
verdicts were judged in H2H's session and the orchestrated arm's in this one.
For the DAG-vs-orchestrated difference, `M1` therefore now spans two sessions.
It is unquantified on both sides, as it was before.

---

## 2. Recall — the result

| | orchestrated | DAG | ratio |
|---|---:|---:|---:|
| severity-weighted recall, per-run mean | **0.0362** (n=12 runs) | **0.0496** (n=6 runs) | 1.37× |
| per-run sd | 0.0348 | 0.0526 | |
| pooled at matched replicates (r=2) | **0.0578** (n=212) | **0.0815** (n=212) | 1.41× |
| pooled over every run of the arm | 0.0902 (n=212, 12 runs) | 0.0815 (n=212, 6 runs) | — |
| **distinct review units matched** | **19 of 212** | **21 of 212** | |
| matched severity weight | 7.700 of 85.4 | 6.960 of 85.4 | |

**Read the last two rows together and do not quote either alone.** Pooled recall
rises monotonically with replicate count, so 0.0902 over 12 runs against 0.0815
over 6 is not a comparison — it is a statement that the arm with twice the runs
pooled higher, which it must. The comparable pooled figure is the matched one at
r=2 (0.0578 against 0.0815), and the primary figure is the per-run mean.

> ↻ **2026-08-01 — the two unit counts are at `COS_THRESHOLD = 0.55` and neither
> is quotable to the integer: 19 ± 2 against 21 ± 3.** At the near-calibrated
> 0.45 the same run reads **50 ± 5 against 60 ± 6** (§5), so the DAG's lead
> widens from 2 units to 10 and the ordering is unchanged. There is no figure for
> this arm at the deployed 0.44 and there cannot be — see §5.1.

Per manuscript, pooled over that arm's own runs:

| manuscript | units | orch findings | orch recall | orch units | DAG findings | DAG recall |
|---|---:|---:|---:|---:|---:|---:|
| `10eQ4Cfh8p` | 79 | 57 (4 runs) | 0.0197 | 4 | 32 (2 runs) | 0.0295 |
| `kKRbAY4CXv` | 72 | 85 (4 runs) | 0.0541 | 12 | 34 (2 runs) | 0.0520 |
| `cXs5md5wAq` | 61 | 95 (4 runs) | 0.0164 | 3 | 33 (2 runs) | 0.0000 |

The orchestrated arm beats the DAG on two of three manuscripts and loses badly on
the third. With n=3 manuscripts that is a description, not an effect.

### Against the single agent

Same labels, same matcher, same adapter, same manuscripts, different session:
**0.0362 against 0.0063**, a **5.72×** increase in per-run mean recall, and
**19 units against 2**. Welch: t = 2.73, df = 14.8, **p ≈ 0.016**. That is the
`BENCHMARKS.md` §4.5 yield effect reproducing on recall rather than on finding
count, and it is the largest movement in this file. It is also a **cross-session
comparison** — different day, different cache warmth, different matcher session —
so it inherits every caveat §1.1 lists for the DAG side, and more of them.

**Both systems remain bad in absolute terms.** 0.0578 severity-weighted recall
means 94% of the weighted concerns four human reviewers raised were missed.
Noesis's own published `mean_weakness_recall` of 0.1872 is on a different paper
set with a wider item definition and must not be quoted as either column here.

> ↻ **2026-08-01 — that 94% was measured at an uncalibrated threshold, and the
> corrected figure is not a drop-in replacement for it.** This line is
> *severity-weighted recall on this document's corpus* at `COS_THRESHOLD = 0.55`.
> The re-baseline is *distinct-unit counts on the ceiling corpus* at the
> calibrated 0.44, where the union misses **63.7% of all 212 units** and
> **51.3% of the 76 addressable ones**. Different corpora, different estimands,
> different config hashes — **the two are not differenceable**, so 63.7% does
> not simply replace 94%.
>
> What is safe to say: 94% **overstates** the miss rate, because at 0.55 four in
> five true matches never reached the confirmation judge (prefilter recall 0.202
> [0.081, 0.424] against 0.842 [0.625, 0.945] at 0.44). What does not change:
> neither system is a useful reviewer yet.

---

## 3. Grounding

| | single agent | orchestrated | DAG |
|---|---:|---:|---:|
| findings | 56 (n=12 runs) | **237** (n=12 runs) | 99 (n=6 runs) |
| findings per run | 4.67 | **19.75** | 16.50 |
| quote-carrying rate | 1.0000 (n=56) | 0.9958 (n=237) | 0.8283 (n=99) |
| **unverified-quote rate** | **0.2679** (n=56) | **0.0805** (n=236) | **0.0000** (n=82) |
| verified findings | 41 of 56 | **217 of 237** | 82 of 99 |
| short-anchor exempt rate | 0.0179 (n=56) | 0.0000 (n=236) | 0.0000 (n=82) |

**The DAG's 0.0000 is by construction and must be labelled every time it is
printed.** Noesis runs `strip_unanchored_findings` *inside* the pipeline: a
finding whose `anchor_text` is non-empty and not verbatim in `draft_content` is
deleted before it becomes a finding. The rate is zero because the failures were
removed upstream, not because they were not made. The agent has no such gate on
either arm; 0.2679 and 0.0805 are measured after the fact on everything the model
said.

The comparable operation is per-**verified**-finding cost (§4), which applies the
same filter to both sides.

Two honesty notes, both inherited:

- **0.0805 is an upper bound on fabrication, not a count of lies.**
  `anchor.verify` cannot separate invention from a model correctly re-rendering
  notation it genuinely read. The failures concentrate exactly where
  `docs/WORKER_YIELD.md` §3 said they would: **12 of the 19** unverified quotes
  are on `kKRbAY4CXv`, the PDE/Green's-function manuscript, against 4 and 3 on
  the other two.
- **Scoping is the mechanism, and it reproduces.** `BENCHMARKS.md` §4.5 found
  0.3958 unverified for the unscoped single agent against 0.0523 for scoped
  workers on fixtures. Here it is 0.2679 against 0.0805 on the Noesis adapter —
  same direction, same rough size, measured on a different corpus. A worker
  quotes from the two-to-seven sections it has just paged through; an unscoped
  agent reconstructs from a context it read many steps ago.

---

## 4. Cost, tokens and time

| | orchestrated | DAG | DAG ÷ orchestrated |
|---|---:|---:|---:|
| tokens per finding | 2,566 (n=237) | 4,505 (n=99) | **1.76×** |
| $ per finding | $0.0041 (n=237) | $0.0094 (n=99) | **2.30×** |
| tokens per **verified** finding | 2,802 (n=217) | 5,439 (n=82) | **1.94×** |
| $ per **verified** finding | **$0.0045** (n=217) | $0.0114 (n=82) | **2.53×** |
| wall clock per manuscript | 59.6 s (n=12) | 74.1 s (n=6) | 1.24× |
| prefix-cache hit rate | 0.7762 (n=197 calls) | 0.6804 (n=48 calls) | |
| arm spend | $0.9769 | $0.9324 | |

**Report both denominators, because the distinction has now changed the answer
three times in this project.** In `BENCHMARKS.md` §4.5 orchestration's cost
disadvantage against the single agent fell from 2.56× to 1.69× once unverifiable
findings left the denominator. In `HEADTOHEAD.md` §4 the single agent's advantage
over the DAG narrowed from 2.09× to 1.84×. Here it moves the *other* way and
widens orchestration's advantage from 2.30× to **2.53×**, because the DAG loses
17 of 99 findings to verification and orchestration loses only 20 of 237.

**The token inversion `HEADTOHEAD.md` §4 reported is gone.** The single agent
spent *more* tokens per finding than the DAG (5,094 against 4,505) while costing
fewer dollars. The orchestrated agent spends fewer of both. The mechanism is
straightforward and is not a virtue of orchestration as such: the single agent
re-sends a growing conversation on every one of ~11 steps and emits 4.67 findings
per run for it; a worker re-sends a *scoped* conversation over ~4.8 steps and the
orchestration emits 19.75. Denominator, not efficiency.

**The token comparison is still not measuring one quantity** (`P1`). The DAG's
tokens are single-shot per node over whole-manuscript prompts; the orchestrated
arm's are 36 workers' growing scoped conversations plus 12 triage calls plus 12
synthesis passes. "Tokens per finding" is a billing statement.

Wall clock excludes the one-time PDF parse on both sides (~53 s per manuscript
cold), as in `HEADTOHEAD.md` §4. Both arms are warm-cache figures and neither
reproduces cold.

### Tool use — `N1` is no longer bounded at zero, but only just

Across 12 orchestrations, 36 workers made **320 tool calls: 281
`draft.get_section`, 36 `draft.list_sections`, and 3 `lit.search`.** Zero
`anchor.verify`, zero `cite.check`.

`HEADTOHEAD.md` row `N1` recorded the agent's 24-document reference corpus — an
advantage the DAG's empty project did not have — as **bounded at zero, because
the single agent made 0 of 136 `lit.search` calls**. Under orchestration the
bound is no longer exactly zero: **3 of 320 calls, 0.94%**. That is a change in
kind and not in magnitude. Three searches across 36 workers cannot plausibly
carry a recall difference, and the honest restatement is that the corpus
advantage is now *bounded at 0.94% of tool calls* rather than at zero. It remains
the smallest term in this file.

### What the orchestrator did with its pool

| | |
|---|---|
| workers per run | 2 / 3 / 4 (by manuscript, identical across all 4 replicates) |
| workers, total | 36 |
| `WorkerStatus` | **`complete` 36 / 36.** Zero `budget_exhausted`, zero `empty`, zero retries |
| workers producing ≥1 finding | **36 / 36** |
| steps used, mean | 4.81 |
| sections per worker, mean | 4.44 |
| slice share of manuscript, mean | 0.2128 (min 0.066, max 0.434) |
| concerns triaged but never dispatched | **4–6 per run** (8 triaged, 2–4 dispatched) |

**`docs/WORKER_YIELD.md`'s residual does not reproduce here, and the reason is
not that it was fixed.** That document measured 19 of 30 workers still
`budget_exhausted` at pool 40 on the *fixture* adapter, where planning produced
4–6 workers per run. On the Noesis adapter the same planner produces **2–4**, so
the same 40-step pool is split fewer ways and every worker finishes inside it —
using 4.81 steps of the 10-to-20 it was allocated. The defect W1 named (allocation
blind to scope size) is untouched; it simply does not bind when the slate is
small.

It has been traded for a different one, visible in the last row: **the
orchestrator triages 8 concerns and dispatches 2 to 4.** Four to six concerns per
run are deferred at capacity and never investigated. Whatever recall lives in
those concerns is not in the 0.0362.

---

## 5. Is the matcher's prefilter doing this? (`M2`)

> ↻ **Corrected 2026-08-01: `M2` was not a confound to be bounded — it was a
> defect.** This section reads the 0.45 column as a *relaxation*. Calibration on
> **n = 266** hand-labelled pairs puts 0.45 on the **0.43–0.47 plateau** of
> defensible operating points and 0.55 nowhere near it (recall 0.202
> [0.081, 0.424] vs 0.819 [0.599, 0.932]). **The `at 0.45` rows below are the
> closer of the two to the truth**, and the deployed value has since moved to
> **0.44**. The section's conclusion — the prefilter does not change the
> ordering — holds; its framing of which column is the sensitivity check is
> backwards.

`HEADTOHEAD.md` §5's sensitivity, re-run on this arm. Prefilter relaxed from
0.55 to **0.45**, confirmation prompt unchanged, both arms pooled over all of
their own runs:

| | single agent | orchestrated | DAG | DAG ÷ orch |
|---|---:|---:|---:|---:|
| units matched at 0.55 | 2 ± 1 | **19 ± 2** | 21 ± 3 | |
| units matched at 0.45 | 11 ± 2 | **50 ± 5** | 60 ± 6 | |
| pooled recall at 0.55 | 0.0098 | **0.0902** | 0.0815 | 0.90× |
| pooled recall at 0.45 | 0.0520 | **0.2448** | 0.2807 | 1.15× |

The DAG's relaxed figures are `HEADTOHEAD.md` §5's, quoted rather than
recomputed: the DAG's findings have not changed, its confirmation verdicts are
warm in the same cache, and re-judging them would have spent money to reproduce a
published number.

**The relaxation does not change the ordering and it does not change the
conclusion.** At 0.55 the two arms are within 1.4× (matched r=2) and at 0.45 they
are within 1.15× pooled. The length artifact the prefilter can create — the DAG's
findings average 643 characters against the single agent's 214 — bites the
orchestrated arm far less, because a worker's `FINDING:` line concatenated with
its `QUOTE:` is not a one-clause sentence. `M2` survives as a confound; it is
bounded here at a factor that cannot invert anything.

### 5.1 At the calibrated 0.44 — the bound, and why there is not a figure

**The 237 finding texts this arm produced were not persisted, so this arm cannot
be re-scored at 0.44 and will not be.** The decision record that makes a
re-scoring possible (`eval/results/headtohead_decisions.jsonl`, commit
`8d6d8ed`) was written *after* this run; `headtohead_orchestrated.jsonl` carries
metrics and no text, this arm never wrote a trace, `--detail-path` defaults to
`None` and no detail file was written, and the matcher's confirm cache is keyed
on `sha256(prompt, model, pair)` and stores only a verdict and a reason. There is
no `headtohead_orchestrated_decisions.jsonl` and there never can be one for
config hash `f4c9c868e2651611`. The corpus is gone. Reconstructing it by re-running
the orchestrator would produce a *different* sample under a different hash, and
publishing that as this row's re-baseline would be a fabrication.

**What survives is enough to answer the question that was asked.** Four facts,
each recorded rather than inferred:

| | value | where |
|---|---|---|
| units at `cos ≥ 0.55` | **19 ± 2** of 212 | `headtohead_orchestrated.jsonl`, `distinct_units_matched` |
| units at `cos ≥ 0.45` | **50 ± 5** of 212 | §5 above, computed in-run from the texts |
| prefilter is monotone | `match.match` scores the **full cross product** and drops a pair only on `cosine < COS_THRESHOLD` — no `top_k`, no cap | Noesis `scripts/eval/match.py` |
| 0.45 → 0.44 step, measured | DAG **57 → 61**, single agent **23 → 24**, union **73 → 77** | Noesis ceiling corpus, below |

From the second and third: **units at 0.44 ≥ 50 ± 5 of 212.** Lowering the
threshold admits a superset of candidate pairs and a cached verdict is
authoritative for its key, so the confirmed set can only grow. That is a bound,
and it is the strongest statement this arm's surviving evidence supports.

**The step from 0.45 to 0.44, measured on the two arms whose texts do survive.**
`scripts/eval/ceiling/score_ceiling.run()` over the 201-finding ceiling corpus
and the same 212 units, at both thresholds, **fully cache-served — 0 live
verdicts, `EVAL_REPLAY_ONLY=1`, $0.0000** — and byte-identical on a second run:

| of 212 | 0.45 (`b022a3c88f8fd59a`) | 0.44 (`06723c2f759c246a`) | step |
|---|---:|---:|---:|
| DAG | 57 ± 6 | 61 ± 7 | +4 (+7.0%) |
| single agent | 23 ± 3 | 24 ± 3 | +1 (+4.3%) |
| union | 73 ± 8 | 77 ± 8 | +4 (+5.5%) |

Both hashes carry their threshold, and the 0.44 hash reproduces the one RECAL
published. **This table is not a figure for the orchestrated arm.** It says the
0.45→0.44 step is small on this corpus — between +4.3% and +7.0% — which is why
0.45 is a defensible stand-in for a threshold that cannot be measured here. It is
not licence to multiply 50 by 1.05 and print the product: that would be a
different corpus's step applied to an arm whose findings are not in it, i.e. a
number with no measurement behind it. **50 ± 5 at 0.45, and ≥ 50 at 0.44. No
figure at 0.44.**

**Two caveats on the comparison, both against this arm's favour being
overstated.** The pooled unit counts are each over that arm's *own* runs — 12 for
the orchestrated arm, 6 for the DAG — and pooling rises monotonically with
replicates, so the DAG's 21 and 60 are the more thinly-pooled numbers and it wins
anyway. And the `f4c9c868e2651611` row was written with `thresholds={}`: **the
cosine threshold was never in this arm's config hash**, so its 0.55 headline and
its 0.45 sensitivity — 19 units and 50 units — sit under one identifier, and the
rule "never difference across config hashes" was unenforceable for precisely the
pair of numbers that mattered. Fixed forward in `build_run_config`
(`thresholds={"match_cos": ...}`, read from the live matcher, not declared) and
pinned by `test_the_matcher_threshold_is_in_the_config_hash`. The recorded row
keeps its own hash and is not rewritten.

---

## 6. Confounds

`HEADTOHEAD.md` §6's table, carried forward. **Direction is stated as which arm
it flatters.** Rows whose status changed under orchestration are in bold; rows
that carry over unchanged are stated once and not re-argued.

| # | Confound | Applies | Direction | Status under orchestration |
|---|---|---|---|---|
| **`T1`** | **The DAG reads more manuscript than the agent can** | Yes | flatters the DAG | **Changed, and not in the direction the question expected — see §6.1.** Arm-level: 59.8% of the DAG's 82 anchors lie inside some worker's assigned scope, against **62.2%** inside the single agent's whole haystack. Per *worker*: **16.1%**. Mean slice share 0.2128 (n=36 workers) |
| **`P1`** | The DAG gets the whole manuscript per reviewer; a worker gets 2–7 sections under a shared 40-step pool | Yes | flatters the DAG on recall | **Unchanged in kind, smaller in effect.** It is the architectural difference under test. The consequence for accounting is unchanged: the two token columns count different things |
| **`N1`** | The DAG's project has no reference corpus; the agent has 24 documents | Yes | would flatter the agent | **Changed: no longer bounded at exactly zero.** 3 of 320 tool calls were `lit.search` (0.94%), against 0 of 136 for the single agent. Bounded at 0.94% of tool calls |
| **`M2`** | Cosine prefilter is length-sensitive | Yes | flatters the DAG | **Re-measured (§5).** Ratio moves 0.90× → 1.15× pooled under relaxation to 0.45. Ordering unchanged, magnitude unchanged |
| **`G1`** | The DAG's anchors are pre-filtered by `strip_unanchored_findings`; the agent's quotes are not filtered at all | Yes | flatters the DAG's grounding rate | Unchanged and still not removable. Handled by comparing per-**verified**-finding cost (§4) |
| **`E1`** | Replicate asymmetry: orchestrated 4 per manuscript, DAG 2 | Yes | pooling would flatter the orchestrated arm | Handled: primary metric is the per-run mean; pooled is reported at matched r=2 (0.0578), and the all-runs figure (0.0902) is labelled as not a comparison |
| **`V1`** | n=6 DAG runs against n=12 orchestrated | Yes | — | **Now the dominant limitation.** It is why t = 0.57. Not fixable within budget: a DAG run costs $0.1554 against $0.0814 for an orchestration |
| **`M1`** | The matcher is `gpt-5.2`, unseeded, single pass | Yes, both arms | — | **Worse than before: now spans two sessions** for the DAG-vs-orchestrated difference (§1.1). Still unquantified — no repeats were run |
| **`L1`** | Labels are model-segmented, not human-authored | Yes, both arms equally | — | Unchanged. n=212 |
| `S1` | `NoesisSearch` never returns empty, so the loop's no-result termination channel cannot fire | Partly | against the agent, on cost | Nearly moot: 3 `lit.search` calls total, so no no-result sequence could arise |
| `A1` | short-anchor exemption (<3 words **and** <24 chars verifies free) | Yes, both arms | inflates both grounding rates | **Fired on 0 of 236** orchestrated quotes and 0 of 82 DAG anchors. It moves nothing here |
| `I1` | The DAG's *input* is replayed from a node-state fixture | Yes | unknown sign | Unchanged, and now doubly so: the DAG was not re-run at all, so this row describes the recorded arm exactly as `HEADTOHEAD.md` described it |
| `R1` | Two DB-backed post-graph steps not reproduced | Yes | none | Unchanged (coordinates only) |
| `R2` | The DAG's findings are canonical revision tasks only | Yes | **against the DAG** | Unchanged. The DAG's recall here is a lower bound relative to Noesis's own scoreboard method |
| `C1`–`C5` | citation-port differences | agent only | — | zero `cite.check` calls; effect exactly nil |
| `D6`/`D7` | GROBID spurious sections; duplicate `"CAN WE GENERALIZE"` on `cXs5md5wAq` | agent only | against the agent | Unchanged, and it lands on the manuscript with the worst orchestrated recall (0.0164) |
| `X2` | infra failure ≠ agent failure | Yes | — | none observed; 0 `NoesisUnavailable`, 0 worker failures, 0 retries |
| `X3` | wall clock must state cache state | Yes | — | both arms warm; one-time parses excluded |
| **`O1`** | **new: the orchestrator module had uncommitted edits from another agent's work in the tree during this run** | Yes | unknown, argued nil | The size-aware allocation path (`SIZE_AWARE_STEP_ALLOCATION`) is **off by default and the env var was unset**, so the allocation measured is the pool-40 priority split `docs/WORKER_YIELD.md` measured. `orchestrator_config_id` `e784a0101c9119b2` is in the config hash |
| **`O2`** | **new: 4–6 of 8 triaged concerns per run were never dispatched** | Yes | against the orchestrated arm | Structural, at every replicate. Recall living in the deferred concerns is not in this arm's numbers |

### 6.1 `T1` under scoping — the question, answered

The question posed was: *a worker sees a slice, so its haystack is smaller again
— does per-worker scoping make `T1` worse? Quantify it.*

Measured against the recorded DAG arm's 82 anchored findings, with each anchor
attributed to the manuscript that contains it verbatim (the method reproduces
`HEADTOHEAD.md`'s published 62.2% exactly, which is the check that it is the
right method):

| | rate | n |
|---|---:|---:|
| DAG anchor exists in the whole manuscript (= the single agent's haystack) | **0.6220** | 82 |
| DAG anchor exists in **some** worker's assigned scope | **0.5976** | 82 |
| DAG anchor exists in **one given** worker's scope (mean over workers) | **0.1606** | 82 |
| mean slice share of the manuscript, per worker | 0.2128 | 36 workers |

**Both answers are true and they are different questions.** Per worker, scoping
makes `T1` dramatically worse: an individual worker can reach 16% of what the DAG
quoted, against the single agent's 62%. At the level of the *arm* — which is what
recall is computed over — the loss is **2.4 percentage points**, 0.5976 against
0.6220, because the union of 2–4 workers' scopes covers nearly the whole
manuscript.

That is the mechanism behind the headline. Orchestration does not give any
reviewer more text; it gives several reviewers a fair share of the same text and
then keeps everything they write. The recall gain is a coverage-and-yield effect,
not an access effect, and the 2.4-point arm-level loss is the price paid for it.

### What could not be controlled

1. **`V1`.** The DAG arm is n=6 and was not re-run. Every DAG figure in this file
   is `HEADTOHEAD.md`'s and is thin. The per-run difference is t = 0.57.
2. **`G1`.** The DAG's grounding rate cannot be measured without its gate.
3. **`M1`.** Matcher variance, now across two sessions for the key difference.
4. **The DAG's project had no corpus.** `search_literature`, `map_citations` and
   `detect_gaps` returned nothing and `coverage_gaps` was 0 in every recorded
   run. The DAG in this comparison is **degraded**, and the direction of that is
   *against* the DAG — which means the one substantial uncontrolled confound
   would, if removed, move the result back towards the DAG.
5. **`T1` + `P1` together**, as before: the DAG is handed 24% more text and reads
   all of it. Not separable from the architecture.

---

## 7. Spend

Ceiling **$5.00**, in force as the harness `SpendGuard` ($2.00 per invocation)
and Noesis's `NOESIS_LLM_MAX_SPEND_USD` ($1.80). Neither tripped.

| Item | Spend |
|---|---:|
| Dry runs (scripted model, real orchestrator, real matcher) | $0.0150 |
| Calibration probe, 3 runs (discarded, not in the sink) | $0.2422 |
| **Discarded 12-run arm** — crashed in an optional analysis after the arm and the scoring, before the sink write | $1.0236 |
| Orchestrated arm, 12 runs (harness `SpendGuard`) | $0.9769 |
| Matching + label embeddings + §5 sensitivity, this run (`NOESIS_LLM_MAX_SPEND_USD`) | $1.1118 |
| **Measured total** | **$3.3695** |
| Matcher spend of the two discarded runs — **not recoverable** | ≈$0.40 |
| **Estimated total** | **≈$3.77** |

The last line is an estimate and is labelled as one. Noesis's `llm_budget` ledger
is process-local and both discarded runs died before printing it; the estimate is
their observed matcher call counts (7 and 14) at this session's measured
$0.019/call. Reporting only the $3.3695 that survived would be reporting the
spend of the runs that worked.

**$1.27 of the total bought nothing that appears in a table**, and the reason is
worth recording rather than rounding away: the first 12-run arm completed, was
scored, and was then destroyed by a `TypeError` in the *optional* prefilter
sensitivity, which ran before the sink write. The runner now writes the sink row
and the detail dump first and runs every optional analysis afterwards, inside a
`try`. That ordering is the fix, and it is the only code change this file's
result depends on.

---

## 8. Reproducing this

```bash
export NOESIS_PATH=/path/to/noesis          # needs local Supabase, GROBID, Redis
python3 -m eval.run_headtohead_orchestrated --dry-run --replicates 1   # $0.00 on the model
python3 -m eval.run_headtohead_orchestrated \
    --replicates 4 --max-usd 2.00 \
    --dag-detail /path/to/h2h_detail.json \
    --relaxed-cosine 0.45 \
    --detail-path /tmp/h2ho_detail.json
```

Without `NOESIS_PATH` the runner exits 2 naming what is missing, and every test
in `tests/test_headtohead_orchestrated.py` that needs a checkout skips —
`env -u NOESIS_PATH python3 -m pytest -q` is green.

The row carries both systems' identity: the orchestrator config digest, the
worker prompt hash, the label snapshot, the Noesis pipeline version and git sha,
and `compared_against` — the config hash of the DAG arm the numbers are beside.
A row that did not name its baseline could be differenced against any DAG arm
that ever ran.

---

## 9. What this does not say

- It does not say the orchestrated agent is as good as the DAG. It says that at
  n=6 and n=12 the difference in severity-weighted recall is not
  distinguishable (t = 0.57), that the orchestrated arm matched **19 ± 2** review
  units to the DAG's **21 ± 3** at `cos ≥ 0.55` — and **50 ± 5** to its
  **60 ± 6** at the near-calibrated 0.45 — and that it did so at 40% of the cost
  per verified finding. At neither threshold does it match more units than the
  DAG, and at the calibrated one there is no figure for it at all (§5.1).
- It does not say the agent architecture beats the DAG. `HEADTOHEAD.md`'s DAG
  arm ran **degraded**, with no reference corpus; a DAG with a populated project
  is not measured anywhere in this repository.
- It does not retract `HEADTOHEAD.md`. That file measured the **single** agent
  and its finding stands: 2 units of 212, 7.87× behind. What it could not know
  is that the gap was mostly a property of that configuration.
- It does not measure the orchestrated agent against a DAG re-run in the same
  session. §1.1 argues that would have been worse, not better; it is still a
  thing that was not done.
- It does not establish the orchestrated-vs-DAG recall difference as
  statistically absent. p ≈ 0.59 at these `n` is "cannot tell", not "equal".
- It does not measure the 4–6 concerns per run the orchestrator triaged and
  never dispatched (`O2`). Those are the most obvious place the next
  measurement's recall would come from.
