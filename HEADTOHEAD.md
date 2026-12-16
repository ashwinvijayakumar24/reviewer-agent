# The agent against the Noesis DAG

The original build plan (not in this repo) set the project one acceptance test:

> **"If it can't be scored against the Noesis DAG on the same labels, it's a toy. Kill it."**

`BENCHMARKS.md` §6.2 records that test as **not measured**. This file closes it.

## The verdict, first

> ↻ **Corrected 2026-08-01 — the verdict stands, the numbers under it do not.**
> Every recall figure in this file was produced at `COS_THRESHOLD = 0.55`, a
> value `match.py` shipped with next to a comment specifying a calibration study
> that was never run. **Everything below this box reproduces exactly** from the
> committed rows; nothing is deleted, and setting
> `NOESIS_MATCH_COS_THRESHOLD=0.55` reproduces the lineage.
>
> The study has now been run at **n = 266** hand-labelled pairs. **0.55's
> prefilter recall is 0.202** [0.081, 0.424], against **0.842** [0.625, 0.945]
> at the calibrated **0.44** now adopted. §5 below treats the prefilter as a
> *threat to be bounded* and relaxes it to 0.45 as a sensitivity check; that
> instinct was right and the check under-sold it — 0.45 was not a relaxation,
> it was approximately the correct operating point, and 0.55 was the artefact.
>
> Re-baselined at 0.44 on the ceiling corpus (201 findings, 212 units, 3
> manuscripts, `ceiling.jsonl` config hash `06723c2f759c246a`):
>
> | of 212 | 0.55 | **0.44** | of the **76** addressable |
> |---|---:|---:|---|
> | DAG | 31 | **61 ± 7** | 14 (18.4%) → **29 ± 3 (38.2%)** |
> | agent | 12 | **24 ± 3** | 6 (7.9%) → **12 ± 2 (15.8%)** |
> | union | 41 | **77 ± 8** | 19 (25.0%) → **37 ± 4 (48.7%)** |
>
> **The pipeline did not change. Only the measurement did — and the ordering,
> the ratio, and the verdict survive it.** The DAG still matches ~2.5× the
> agent's units. Bands are `ceil(10%)` of the count, from judge run-to-run
> variance (κ(judge, judge) = 0.75–0.85 vs κ(judge, hand) = 0.647). These counts
> are on a different corpus from this file's and under a different config hash;
> **they are never differenced against the rows below.** Source:
> Noesis `scripts/eval/ceiling/CALIBRATION.md` and `CEILING.md`.

**The agent loses.** On severity-weighted recall against 212 human review units,
Noesis's 18-node DAG beats this repository's agent by **7.9× on the per-run mean**
(0.0496, n=6 runs, against 0.0063, n=12 runs) and by **8.3× pooled**
(0.0815 against 0.0098, n=212 units). Across 12 runs and 56 findings the agent
matched **2 of 212** review units. The DAG matched **21 of 212** in half as many
runs. Relaxing the matcher's prefilter until the agent's findings get five times
as many chances (§5) moves both numbers up and the ratio to **5.4×**; it does not
change the ordering, and the agent's ceiling under that relaxation (0.0520) is
still below the DAG's unrelaxed figure.

The agent is cheaper — **$0.0045 per finding against $0.0094**, and **$0.0062 per
*verified* finding against $0.0114** — and about **5.8× faster per manuscript**
(12.7 s against 74.1 s). It is cheaper per finding partly because it produces
3.5× fewer findings per run and partly because 26.8% of the quotes it does
produce are not in the manuscript.

There is one number where the agent is not merely behind but *inverted*: it uses
**more tokens per finding** than the DAG (5,094 against 4,505) while costing
**less money** per finding. §4 explains that, and §6 explains why the token
comparison is between two quantities that are not the same thing.

So: on the measurement this project named as its own kill criterion, the agent
does not beat the DAG on quality, and its cost advantage is roughly 2× rather
than the order of magnitude that would justify the architecture. **This is the
headline and it is a negative result.**

---

## 1. What was measured

| | |
|---|---|
| Manuscripts | 3 ICLR 2024 submissions, `10eQ4Cfh8p` / `kKRbAY4CXv` / `cXs5md5wAq`, all rejected |
| Labels | **212 review units**, 79 / 72 / 61. Total severity weight **85.4** |
| Label snapshot id | `2367cb823bf21b59` |
| Agent arm | 12 runs (3 manuscripts × 4 replicates), config hash `3d040c8b5131b3bc` |
| DAG arm | 6 runs (3 manuscripts × 2 replicates), config hash `84bff044a0e6a8df` |
| Model | `gpt-5.2`, `max_completion_tokens=2000`, no temperature, no seed — both arms |
| Pricing | $1.75 / $14.00 / $0.175 per 1M input / output / cached input, identical tables on both sides (asserted by `tests/test_baseline.py::test_pricing_tables_agree_across_the_two_projects`) |
| Noesis pipeline version | `865a33d0844a9940a79b7ad244c848d705eef734d3464cd317a6055550317c9d` |
| Noesis checkout | git `d1e253eab436`, `EVAL_SKIP_EXTERNAL_SOURCE_DISCOVERY=1`, `EVAL_DISABLE_PRE_REVIEWER_HALT=1` (the flags `Makefile:16` sets for every scored Noesis eval) |
| Supabase | `http://127.0.0.1:54321` only, asserted by `adapters/noesis/runtime.assert_local_only`, which has no override flag. Production was never contacted |
| Sink | `eval/results/headtohead.jsonl`, 2 records |
| Total spend | **$2.2057** against an $8.00 ceiling |

### The labels are not human-authored

The wording of every unit is a real ICLR 2024 reviewer's, posted publicly on
OpenReview. **The segmentation is `gpt-5.2`'s** — Noesis's `atomize_reviews_v1`
splits each reviewer's `weaknesses` and `questions` into atomic units. A
different segmentation would move every recall number in this file. Calling
these "human labels" would be an overclaim; they are *model-segmented human
reviews*.

The unit **texts** are byte-identical to the ones `BENCHMARKS.md` reports at
n=212 (asserted in `tests/test_baseline.py`). What differs is the **weights**:
the committed fixture bundle carries no per-review `rating` or `confidence`, so
every weight there defaults to 0.3 and "severity-weighted" would have meant
"unweighted". Loading through Noesis's own atomizer recovers the real ratings, so
the weights are real and the snapshot id changes from `29237d999a88fa15` to
`2367cb823bf21b59`. That is correct behaviour: the two labellings must not share
a config hash, and `eval/report.py` will not let them be differenced.

`eval/labels.py`'s `compute_severity_weight` is asserted equal to Noesis's on
five inputs including the messy `"5: marginally below"` rating string.

### One matcher, both arms, live

Noesis's `scripts/eval/match.py`, unmodified: cosine prefilter at 0.55 over
`text-embedding-3-small`, then a `gpt-5.2` pair-confirmation judge
(`match_v1`). Recall is `judge_openreview`'s definition — matched severity weight
over total severity weight.

Its cache is redirected to `eval/results/.matchcache`. Partly because the Noesis
checkout is read-only to this repository, and mostly because Noesis's own 77 MB
match cache is **warm for the DAG's findings and cold for the agent's**. Scoring
one arm from cache and the other live would have put a cache-age confound inside
the metric that decides the whole comparison. Both arms were matched live, in one
session, against the same embeddings.

---

## 2. Recall — the result

| | agent | DAG | ratio |
|---|---:|---:|---:|
| severity-weighted recall, per-run mean | **0.0063** (n=12 runs) | **0.0496** (n=6 runs) | **7.87×** |
| per-run sd | 0.0148 | 0.0526 | |
| pooled at matched replicates (r=2) | 0.0000 (n=212) | **0.0815** (n=212) | — |
| pooled over every run of the arm | 0.0098 (n=212, 12 runs) | 0.0815 (n=212, 6 runs) | 8.29× |
| **distinct review units matched** | **2 of 212** | **21 of 212** | |
| matched severity weight | 0.840 of 85.4 | 6.960 of 85.4 | |

Per manuscript, pooled over that arm's runs:

| manuscript | units | agent findings | agent recall | DAG findings | DAG recall |
|---|---:|---:|---:|---:|---:|
| `10eQ4Cfh8p` | 79 | 19 (4 runs) | 0.0000 | 32 (2 runs) | 0.0295 |
| `kKRbAY4CXv` | 72 | 23 (4 runs) | 0.0000 | 34 (2 runs) | 0.0520 |
| `cXs5md5wAq` | 61 | 14 (4 runs) | 0.0098 | 33 (2 runs) | 0.0000 |

**Read the per-run means with their `n`.** Welch on 0.0496 (sd 0.0526, n=6)
against 0.0063 (sd 0.0148, n=12) gives SE = 0.0219, **t = 1.98, df = 5.4** —
about two standard errors, p ≈ 0.10 two-sided. *The per-run mean difference is
not statistically distinguishable at these sample sizes.* Publishing "7.9×" and
stopping there would be exactly the overclaim this repository has already
retracted once.

The evidence that survives that caveat is the count, not the mean: **2 units
against 21**, and **11 against 60** under the relaxed prefilter of §5. The agent
did not narrowly lose a noisy comparison. Over 56 findings it connected with two
reviewer concerns.

Both arms are terrible in absolute terms. A 0.0815 recall means the DAG
reproduced 8% of the severity-weighted concerns four human reviewers raised.
Noesis's own historical scoreboard reports `mean_weakness_recall` **0.1872** on a
different paper set and with a **wider** item definition than the one used here
(§6, row `R2`), so the DAG figure in this file is conservative relative to
Noesis's published one and must not be quoted as it.

---

## 3. Grounding

| | agent | DAG |
|---|---:|---:|
| findings | 56 (n=12 runs) | 99 (n=6 runs) |
| findings per run | 4.67 | 16.50 |
| quote-carrying rate | **1.0000** (n=56) | 0.8283 (n=99) |
| **unverified-quote rate** | **0.2679** (n=56) | **0.0000** (n=82) |
| verified findings | 41 of 56 | 82 of 99 |
| short-anchor exempt rate | 0.0179 (n=56) | 0.0000 (n=82) |
| DAG anchors also found in the agent's haystack | — | 0.5152 (n=99) — 51 of the 82 anchored, **62.2%** |

**The DAG produces quotes, so the per-verified-finding comparison is
computable.** Its quote field is `anchor_text` and it is populated on 82.8% of
findings.

**But its 0.0000 is not a measurement of model behaviour.** Noesis runs
`strip_unanchored_findings` inside the pipeline: any finding whose `anchor_text`
is non-empty and not verbatim in `draft_content` is **deleted before it becomes a
finding**. The observed rate is zero because the failures were removed, not
because they were not made. In one observed run the gate logged *"Dropped 2
unanchored findings"*. The agent has no such gate; its 26.8% is measured after
the fact on everything it said.

The comparable pair is therefore not the two rates but the two
**per-verified-finding** figures in §4, which is the same operation the gate
performs, applied to both arms.

Two further honesty notes:

- **0.2679 is an upper bound on fabrication, not a count of lies.** `anchor.verify`
  cannot distinguish invention from a model correctly re-rendering notation it
  genuinely read. `BENCHMARKS.md` §4.5 found the same failure concentrated on
  mathematical text.
- **The short-anchor exemption applies to both arms.** `draft_evidence_gate`
  returns `verified=True` without looking for any quote under 3 words *and*
  under 24 characters (`COMPARABILITY.md` A1). It fired on **1 of 56** agent
  quotes (0.0179) and **0 of 82** DAG anchors, so it moves nothing here — but a
  grounding rate measured with this predicate always inherits it, and this is
  what that inheritance cost.
- No significance test is reported on the two quote rates. With one side at zero
  **by construction**, a p-value would be a statement about the gate.

---

## 4. Cost, tokens and time

| | agent | DAG | DAG ÷ agent |
|---|---:|---:|---:|
| tokens per finding | 5,094 (n=56) | 4,505 (n=99) | **0.88×** |
| $ per finding | $0.0045 (n=56) | $0.0094 (n=99) | **2.09×** |
| tokens per **verified** finding | 6,957 (n=41) | 5,439 (n=82) | **0.78×** |
| $ per **verified** finding | $0.0062 (n=41) | $0.0114 (n=82) | **1.84×** |
| wall clock per manuscript | 12.74 s (n=12) | 74.08 s (n=6) | 5.81× |
| prefix-cache hit rate | 0.7973 (n=78 calls) | 0.6804 (n=48 calls) | |
| arm spend | $0.2532 | $0.9324 | |

**Report both per-finding and per-verified-finding, because the distinction
mattered before and it matters again.** In `BENCHMARKS.md` §4.5 the single
agent's cost advantage over orchestration fell from 2.56× to 1.69× once
unverifiable findings were removed from the denominator. Here the movement is in
the same direction and smaller: the agent's advantage narrows from **2.09× to
1.84×** on dollars, because it loses 15 of 56 findings to verification and the
DAG loses 17 of 99. The agent's cheapness is *partly* bought by unverified
quotes; unlike §4.5 it is not mostly bought by them.

**The token inversion is real and is the most interesting line in the table.**
The agent spends *more* tokens per finding than the DAG and *fewer* dollars,
because 79.7% of its input is prefix-cached at a tenth of the input rate while
the DAG's long structured reviewer outputs are billed as output at 8× the input
rate. Both figures are warm-cache figures and neither would reproduce cold.

**The token comparison is not measuring one quantity.** See §6 row `P1`. The
agent's tokens are dominated by re-sending its growing conversation on every one
of its ~11 steps; the DAG's are single-shot per node over whole-manuscript
prompts. "Tokens per finding" is a billing statement, not an information
measure, and the two systems bill differently for reasons that have nothing to
do with which one reviews better.

Wall clock excludes the one-time PDF parse on both sides: the agent's GROBID
parse was warm in `adapters/noesis/parse.cache_dir()`, and the DAG's ingest was
replayed (§6 row `I1`). A cold parse is ~53 s per manuscript and would dominate
both columns.

### Tool use, and the confound it deletes

Across 12 runs the agent made **136 tool calls: 124 `draft.get_section` and 12
`draft.list_sections`. Zero `lit.search`, zero `anchor.verify`, zero
`cite.check`.**

This reproduces `BENCHMARKS.md` §2's degenerate tool selection exactly, now on
the Noesis adapter rather than the fixture one, and it has a useful consequence:
the agent had a 24-document reference corpus available and the DAG's project had
none (`[Literature Search] No documents found in project`). That asymmetry would
have favoured the agent. **It is bounded at zero, because the agent never
searched.**

---

## 5. Is the matcher's prefilter doing this?

> ↻ **Corrected 2026-08-01: yes, more than this section concluded.** The
> sensitivity check below is described as a *relaxation* to 0.45, framed as
> giving the agent "five times as many chances". Calibration on **n = 266**
> hand-labelled pairs says otherwise: 0.45 sits on the **0.43–0.47 plateau** of
> defensible operating points and 0.55 does not — 0.55's prefilter recall is
> **0.202** [0.081, 0.424] against 0.45's 0.819 [0.599, 0.932] and 0.44's 0.842
> [0.625, 0.945]. The "relaxed" column was closer to correct than the headline
> column. `COS_THRESHOLD` is now **0.44**
> (`NOESIS_MATCH_COS_THRESHOLD=0.55` reproduces this section).
>
> The conclusion this section reaches — *the prefilter does not change the
> ordering* — is unchanged and is confirmed by the re-baseline in the box at the
> head of this file (DAG 61 ± 7, agent 24 ± 3 of 212). What is wrong is only the
> word "relaxed" and the implication that 0.55 was the neutral choice.

The single largest threat to the headline: the DAG's findings are **3× longer**
than the agent's (mean 643 characters against 214, because Noesis's
`_critique_text` concatenates `problem` + `why_it_matters` + `suggested_action`
while a `FINDING:` line is one sentence). Longer text clears a cosine threshold
more easily, so the 0.55 prefilter could be manufacturing the gap.

Measured, from the cached embeddings, at $0.0000:

| | agent | DAG |
|---|---:|---:|
| distinct findings, summed per manuscript | 56 | 87 |
| mean / median characters | 214 / 200 | 643 / 675 |
| mean best-cosine against any unit | 0.500 | 0.542 |
| candidate pairs at ≥0.55, per finding | 0.45 | 2.08 |

So the DAG does clear the prefilter about **4.6× more often per finding**. Its
*best* match quality is only slightly higher (0.542 against 0.500); it mostly
casts a wider net.

**The sensitivity test.** Re-running the confirmation judge with the prefilter
relaxed to **0.45** — the confirmation prompt unchanged, both arms pooled over
all of their own runs, which favours the agent 12 runs to 6:

| | agent | DAG | ratio |
|---|---:|---:|---:|
| units matched | 2 → **11** | 21 → **60** | |
| pooled severity-weighted recall | 0.0098 → **0.0520** | 0.0815 → **0.2807** | **5.40×** |

The relaxation helps the agent proportionally more (5.3× against 3.4×), which is
the direction the length hypothesis predicts. **It does not change the ordering
or the order of magnitude.** The agent's recall under a prefilter loose enough to
give it five times as many chances (0.0520) is still below the DAG's under the
unrelaxed one (0.0815).

Cost of this check: **$0.6152**. It is reported because a headline that had not
been probed for its most obvious artifact would not be worth publishing.

*This sensitivity run was a one-off diagnostic and is not a committed code path.
It is reproducible from `eval/results/.matchcache` and the `--detail-path` dump
by setting `scripts.eval.match.COS_THRESHOLD = 0.45` and re-calling
`match_findings`; the candidate-pair table above needs no model call at all.*

---

## 6. Confounds

**Most of `COMPARABILITY.md` does not apply to this comparison, and that is by
design.** That document tables the differences between the *fixture* adapter and
the *Noesis* adapter. Running the agent arm on the **Noesis** adapter deletes
those rows: there is no fixture arm here, both sides read GROBID output of the
same three PDFs, and both sides verify quotes with the same
`draft_evidence_gate` predicate. What survives is below, together with six
confounds `COMPARABILITY.md` could not have listed because they are properties of
the DAG rather than of an adapter.

Direction is stated as *which arm it flatters*.

| # | Confound | Applies | Direction | Size, or the bound |
|---|---|---|---|---|
| `S1` | `NoesisSearch` never returns empty, so the loop's no-result termination channel **cannot fire** | Partly | against the agent, on cost | **No termination-reason metric is compared in this file** — the DAG has no agentic loop, so there is nothing to compare it to. S1 remains fatal to any attempt to difference this agent arm against `BENCHMARKS.md` §4.5's fixture arm, which is why no such difference is taken here. Residual effect on run length: unquantified, but the agent never called `lit.search` at all, so no no-result sequence could have arisen |
| `D1` | section-title numbering | **No** | — | both arms are GROBID-derived; the fixture/Noesis mismatch has no arm to act on |
| `A1` | short-anchor exemption (<3 words **and** <24 chars verify free) | **Yes, both arms** | inflates both grounding rates | measured: 1 of 56 agent quotes, 0 of 82 DAG anchors |
| `D6`/`D7` | GROBID spurious sections; duplicate `"CAN WE GENERALIZE"` on `cXs5md5wAq` | agent only | against the agent | wasted steps on 1 of 3 manuscripts |
| `C1`–`C5` | citation-port differences | agent only | — | zero `cite.check` calls; effect is exactly nil |
| `X2` | infra failure ≠ agent failure | Yes | — | none observed; 0 `NoesisUnavailable` |
| `X3` | wall clock must state cache state | Yes | — | both arms warm; one-time parses excluded, §4 |
| **`T1`** | **The DAG reads more manuscript than the agent can.** `draft_content` is 31,363 / 49,589 / 57,801 chars; the agent's paginated manuscript is 29,448 / 38,811 / 43,405 | Yes | **flatters the DAG** | **+6.5% / +27.8% / +33.2%, +24.3% overall.** Measured consequence: only **62.2%** of the DAG's anchors (51 of 82) exist in the agent's haystack at all. Over a third of what the DAG quoted, the agent could not have read. **This is the single largest uncontrolled confound in the file and it cannot be removed without changing what "running the DAG" means** |
| **`P1`** | **The DAG gets the whole manuscript per reviewer; the agent reads 1,500 characters at a time under a 12-step budget** | Yes | flatters the DAG on recall, flatters the DAG on tokens-per-finding | Not removable: it *is* the architectural difference under test. The consequence for accounting is that the two token columns count different things (§4) and the per-token comparison is reported with that caveat rather than as a like-for-like |
| `I1` | The DAG's **input** (`draft_content`, `parse_artifact`) is replayed from a node-state fixture written by an earlier ingest; reproducing the ingest would mean writing project, draft and storage rows into Noesis | Yes | unknown sign | **No DAG output, no LLM response and no cost figure is cached.** All 18 nodes ran live. The bound: the DAG reads the text an earlier GROBID pass produced rather than the text today's would. Same PDFs, same parser, same entry point |
| `R1` | Two DB-backed post-graph steps are not reproduced: `_apply_parse_artifact_anchors`, `_map_revision_task_pages` | Yes | none | both attach page/anchor **coordinates**; neither adds or removes a task. Recorded in `eval/baseline.OMITTED_POST_PROCESSING` |
| `R2` | The DAG's findings are **canonical revision tasks only**. Noesis's own `extract_noesis_items` additionally counts raw reviewer-panel issues that the task builder merged away | Yes | **against the DAG** | deliberate: counting both would score the DAG's own duplicates. The DAG's recall here is a **lower** bound relative to Noesis's published scoreboard method |
| `N1` | The DAG's project has no reference corpus; the agent has 24 documents | Yes | would flatter the agent | **bounded at zero: 0 of 136 tool calls were `lit.search`** |
| **`G1`** | **The DAG's anchors are pre-filtered by `strip_unanchored_findings`; the agent's quotes are not filtered at all** | Yes | flatters the DAG's grounding rate | Its 0.0000 unverified rate is **by construction**. Not removable without disabling a production safety gate. Handled by comparing per-**verified**-finding cost instead (§4) |
| `L1` | Labels are model-segmented, not human-authored | Yes, **both arms equally** | — | n=212; a different segmentation moves both numbers |
| `M1` | The matcher is `gpt-5.2`, unseeded, single pass | Yes, **both arms equally** | — | **not quantified — no repeats were run.** Both recalls carry an unmeasured matcher variance |
| `M2` | Cosine prefilter is length-sensitive and the arms' findings differ 3× in length | Yes | flatters the DAG | measured and bounded in §5: relaxing to 0.45 moves the ratio from 8.3× to **5.4×** and does not invert it |
| `E1` | Replicate asymmetry: agent 4 per manuscript, DAG 2 | Yes | pooling would flatter the agent | handled: primary metric is the per-run mean; pooled is also reported at matched r=2, where the agent scores 0.0000 |
| `V1` | n=6 DAG runs against n=12 agent runs | Yes | — | **the reason the per-run mean difference is only t = 1.98** (§2). Not fixable within budget: a DAG run costs 7.4x an agent run in dollars ($0.1554 against $0.0211) and 5.8x in wall clock |

### What could not be controlled

1. **`T1` + `P1` together.** The DAG is handed 24% more text and reads all of it;
   the agent must page through less text under a step budget. These are not
   separable from the architecture and they are not separable from each other.
   Any statement of the form "the DAG is better at reviewing" is really "the DAG,
   given more of the manuscript and no obligation to choose what to read, matched
   more reviewer concerns."
2. **`G1`.** The DAG's grounding rate cannot be measured without its gate,
   because the gate is upstream of the output.
3. **`M1`.** Matcher variance is unmeasured on both sides. Two repeats of the
   scoring would have cost roughly $0.25 and were not run; the sensitivity in §5
   probes the prefilter, not the judge.
4. **`V1`.** The DAG arm is n=6. Every DAG figure in this file is thin.
5. **The DAG's project had no corpus.** Bounded at zero for the *agent's*
   advantage (`N1`), but it also means the DAG ran with `search_literature`,
   `map_citations` and `detect_gaps` returning nothing — a **degraded** DAG.
   `coverage_gaps` was 0 in every run. The direction of that is *against* the
   DAG, and it is the one substantial confound that would move the result further
   in the direction it already points.

---

## 7. Spend

Ceiling **$8.00**. Actual **$2.2057**, zero unpriced calls, so every figure above
is an equality rather than a lower bound.

| Item | Spend |
|---|---:|
| DAG calibration probe, 1 manuscript (discarded, not in the sink) | $0.1619 |
| Matcher smoke probe | $0.0009 |
| Dry runs | $0.0001 |
| Agent arm, 12 runs (harness `SpendGuard`) | $0.2532 |
| DAG arm, 6 runs (`NOESIS_LLM_MAX_SPEND_USD`) | $0.9324 |
| Matching + label embeddings | $0.2420 |
| Prefilter sensitivity, §5 | $0.6152 |
| **Total** | **$2.2057** |

$0.1629 of that bought the two probes and is reported because a spend figure
that counts only the runs you kept is not a spend figure.

Two ceilings were in force and neither tripped: the harness `SpendGuard` at
$2.00 (checked before each call and recorded after) and Noesis's
`NOESIS_LLM_MAX_SPEND_USD` at $5.00 (checked before every call, trips *after* the
call that crosses it, so it can overshoot by one call).

---

## 8. Reproducing this

```bash
export NOESIS_PATH=/path/to/noesis          # needs local Supabase, GROBID, Redis
python3 -m eval.run_headtohead --dry-run    # scripted agent, no DAG, $0.0000
python3 -m eval.run_headtohead \
    --max-usd 2.00 --dag-max-usd 5.00 \
    --agent-replicates 4 --dag-replicates 2 \
    --detail-path /tmp/h2h_detail.json
```

Without `NOESIS_PATH` the runner exits 2 naming what is missing, and every test
in `tests/test_baseline.py` that needs a checkout skips — `env -u NOESIS_PATH
python3 -m pytest -q` is green.

Both sink rows carry the harness configuration **and** `noesis_pipeline_version`,
`noesis_git_sha` and the two `EVAL_*` behaviour flags, so a row can be read a
month from now and a DAG that has changed underneath it separates onto its own
hash instead of being silently differenced.

---

## 9. What this does not say

- It does not say the agent is a toy. It says the agent, on this workload, at
  this scale, finds fewer of the concerns four human reviewers raised than the
  system it was meant to be compared against, at roughly half the cost per
  verified finding and a fifth of the latency.
- It does not say the DAG is good. 0.0815 severity-weighted recall means 92% of
  the weighted human concerns were missed.
- It does not measure the **orchestrated** agent against the DAG. `BENCHMARKS.md`
  §4.5 measured orchestration against the single agent on fixtures and found it
  produced 5× the findings at 1.4–1.7× the cost per verified finding. Whether
  that 5× yield closes a 5–8× recall gap is the obvious next measurement and it
  is **not run here**.
- It does not measure recall against a whole-manuscript agent. The 12-step
  budget and 1,500-character pages are the agent's, not the workload's.
- It does not establish the per-run recall difference as statistically
  significant. §2: t = 1.98, df = 5.4.
