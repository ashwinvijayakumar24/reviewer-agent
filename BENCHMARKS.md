# Benchmarks

Measured numbers for the reviewer agent, run against a real model. Every number
carries its `n`. Negative results are published, and there are several.

This file is written by hand from the append-only sinks under `eval/results/`.
It is not the machine-generated board — `eval/report.py:to_markdown` renders that
from the same rows, and the two must agree. Nothing here was typed from memory:
every figure below is reproducible with

```bash
python3 -m eval.run_benchmarks --dry-run     # the whole pipeline, $0.0000
python3 -m eval.run_benchmarks               # the paid run
```

## The short version

Five results, four of them negative.

1. **The agent uses one tool.** 90.2% of 2,751 calls go to `draft.get_section`.
   It consults the reference corpus in 1.2% of runs (§2).
2. **The context ceiling does not matter.** 16k / 32k / 64k / uncapped are
   indistinguishable at n=36 each; the whole spread is about one standard
   error (§3.5).
3. **The disciplined tool descriptions lost.** v2 costs +988 catalogue tokens
   and was 0.61 steps *worse*, not better (§3.6).
4. **Orchestration still loses on cost, but by 2.19× and not 11.94×** — and
   the single agent buys its cheapness with quotes that fail verification
   **39.6%** of the time against the orchestrated **5.2%** (Fisher
   p = 3.4×10⁻⁸). Per *verified* finding the gap is 1.44× (§4.5).
5. **Loop detection has never been observed firing on the real path** — all
   three patterns at 0.0000 over 240 runs (§3.3).

The one clean positive: with `draft.get_section` broken, the agent degraded
loudly and correctly — 12/12 runs terminated normally having fabricated
nothing (§3.7).

> **Correction.** An earlier version of this file reported orchestration at
> **11.94×** cost per finding. That number was correct for the configuration it
> measured and wrong as a statement about orchestration: the worker pool was
> under-funded (agent W1 diagnosed it, `c4558b1`), and the two sides of the
> ratio counted different things. The superseded row is kept in §4.1–4.4 as the
> evidence that the pool was the binding constraint; §4.5 is the matched
> replacement. Nothing was deleted or overwritten.

---

## 1. What was measured, and on what

| | |
|---|---|
| Model | `gpt-5.2` via OpenAI chat completions |
| Sampling | `max_completion_tokens=2000`. **No `temperature`** (stripped upstream for `gpt-5.2*`) and **no seed** — run-to-run variance is real, unbounded, and reported |
| Pricing | $1.75 / $14.00 / $0.175 per 1M input / output / cached-input tokens |
| Tokenizer | `tiktoken` `cl100k_base` (`TokenCounter.backend = tiktoken:cl100k_base`) |
| Adapter | `adapters/fixture` — offline, BM25 retrieval, no network |
| Hardware | Apple Silicon arm64, macOS 15.6.1, Python 3.13.7, `openai` 1.109.1, `tiktoken` 0.8.0 |
| Fixture bundle id | `3982d29fff18d4e4` |
| Label snapshot id | `29237d999a88fa15`, n=212 |
| Sinks | `eval/results/phase_a.jsonl` (10 records), `phase_b.jsonl` (1), `matched.jsonl` (2) — tracked, 0 skipped lines, 0 unpriced calls |
| Traces | `eval/results/phase_a.trace.jsonl`, 240 runs, 6.1 MB — **not tracked**, per the repo's `*.trace.jsonl` rule. Regenerate with the command above |

### The fixture bundle

3 manuscripts, 28 sections, **212 review units** (157 weakness / 55 question),
24 reference documents, 1,881 chunks. Manuscript sizes, `cl100k_base`:

| `draft_id` | Sections | Tokens | Review units |
|---|---:|---:|---:|
| `10eQ4Cfh8p` | 8 | 9,689 | 79 |
| `kKRbAY4CXv` | 12 | 16,432 | 72 |
| `cXs5md5wAq` | 8 | 18,005 | 61 |
| **Total** | **28** | **44,126** | **212** |

### What the labels are

**Human reviews, model-segmented.** The wording of every unit is a real ICLR
2024 reviewer's, posted publicly on OpenReview. The *segmentation* — where one
criticism ends and the next begins — is `gpt-5.2`'s judgment. A different
segmentation would move every recall number computed against these labels.
"Human-authored labels" would be an overclaim.

All three manuscripts were rejected. These are 212 concerns from reviews that
did not recommend acceptance.

> ↻ **Corrected 2026-08-01 — the warning above ("a different segmentation would
> move every recall number") was right, and it has now been quantified.** All
> 212 units were hand-labelled into a taxonomy
> (Noesis `scripts/eval/ceiling/CEILING.md`, **n = 212, not a sample**):
>
> - **76 (35.8%) are defect-addressable** — findable by reading the manuscript.
> - **27 (12.7%) are segmentation fragments** the atomiser manufactured, which
>   no system can match: *"This will add more strength to the paper."*,
>   *"The authors should square these two facts."* One is a verbatim quote of
>   the manuscript with no critique attached at all.
> - The remainder need domain expertise (27), need literature (21), are requests
>   with no defect attached (34), or are copyedits (23).
>
> **`n = 212` is a corpus size, not a recall denominator.** Every figure computed
> against it in this file — `label_overlap_proxy` included — is deflated by a
> population that is unmatchable by construction. Both denominators are
> published together from here on: **all 212 and the addressable 76.** Quoting
> only the flattering one is denominator shopping.
>
> Separately, the matcher's `COS_THRESHOLD` moved **0.55 → 0.44** on 2026-08-01,
> calibrated at **n = 266** hand-labelled pairs (`CALIBRATION.md`); 0.55's
> prefilter recall was **0.202** [0.081, 0.424]. **No table in this file
> changes** — nothing here runs the matcher, `label_overlap_proxy` is lexical
> Jaccard. It bears on §6.1 and §6.2 below, and on `HEADTOHEAD.md`.

### Two things that had to be fixed before any of this counted

1. **A label leak in the profile** (fixed in `0ee82d5`). `ManuscriptProfile.extra`
   carried `review_unit_count` — the ground-truth finding count — and
   `decision` — the reviewers' accept/reject verdict on the manuscript the agent
   is being asked to judge independently. Both were readable by the agent before
   it spent anything. **Every run in this file is post-fix.** Runs made before it
   were discarded, not marked: they are a different configuration and this repo
   has already paid once for differencing two configs that shared a hash.
   The `bundle_id` above is a hash over the profile and section titles of every
   manuscript in the run — not over `fixtures/` on disk — precisely so that a
   change to *what the agent can perceive* separates the hashes even when no
   byte on disk moved.

2. **An empty label snapshot.** `eval.labels.load_snapshot` walks
   `fixtures/<draft_id>/review_units.json`; the bundle that shipped puts units
   inside `fixtures/manuscripts/<draft_id>.json`. It therefore returned `n=0`,
   which would have made every recall-shaped number a zero denominator and put
   the snapshot id of the empty set into the config hash. `run_benchmarks.py`
   loads units through the bundle's own accessor and hands them to
   `eval.labels.snapshot_from_units`; `eval/labels.py` is unmodified. The runner
   now refuses to start on an empty snapshot.

---

## 2. The headline result: the agent uses one tool

Across **240 runs** and **2,751 tool calls**, tool selection is almost degenerate.

| Tool | Calls | Share | Runs that used it ≥once (n=240) |
|---|---:|---:|---:|
| `draft.get_section` | 2,481 | 90.19% | 240 (100.0%) |
| `draft.list_sections` | 241 | 8.76% | 240 (100.0%) |
| `anchor.verify` | 24 | 0.87% | 21 (8.8%) |
| `lit.search` | 4 | 0.15% | 3 (1.2%) |
| `cite.check` | 1 | 0.04% | 1 (0.4%) |

The loop offers the whole catalogue on every turn and nothing in the harness
orders the calls — that property is real and is what makes this an agent rather
than a workflow. But given the freedom, `gpt-5.2` reads the manuscript
front-to-back and does essentially nothing else. It grounds a quote in 8.8% of
runs and consults the reference corpus in 1.2% of them.

This conditions everything below. **Two of the four tools are effectively not
part of the system on the real path**, and any claim about "multi-tool agentic
behaviour" on this workload is not supported by these logs.

---

## 3. Phase A

### 3.1 Steps to completion

Per `eval/trajectory.py`: the highest step index a run reached. Percentiles are
nearest-rank, so every reported value is one that actually occurred.

| Arm | n | mean | p50 | p95 | sd |
|---|---:|---:|---:|---:|---:|
| ceiling 16k | 36 | 7.22 | 7.00 | 11.00 | 1.88 |
| ceiling 32k | 36 | 8.11 | 8.00 | 11.00 | 1.86 |
| ceiling 64k | 36 | 6.83 | 6.00 | 11.00 | 2.14 |
| ceiling uncapped | 36 | 7.39 | 7.00 | 11.00 | 2.00 |
| descriptions v1 | 36 | 7.50 | 8.00 | 11.00 | 2.63 |
| 8k probe | 12 | 7.17 | 7.00 | 9.00 | 1.19 |

n=36 supports a p95 (nearest-rank rank 35 of 36). n=12 supports it weakly —
rank 12 of 12, i.e. the maximum — and the 8k p95 should be read as "the largest
observed value", not as a percentile estimate.

### 3.2 Termination reasons

Only two reasons were ever observed across all 240 runs.

| Arm | n | `model_done` | `step_budget` |
|---|---:|---:|---:|
| ceiling 16k | 36 | 0.9722 | 0.0278 |
| ceiling 32k | 36 | 0.8333 | 0.1667 |
| ceiling 64k | 36 | 0.9444 | 0.0556 |
| ceiling uncapped | 36 | 0.9444 | 0.0556 |
| descriptions v1 | 36 | 0.8611 | 0.1389 |
| 8k probe | 12 | 1.0000 | 0.0000 |

`model_length`, `spend_budget`, `context_limit`, `loop_detected` and
`error_fatal` were **never observed on the unbroken path**. Published as zero.

### 3.3 Bind rates — what actually fired

House rule: a capability not observed firing is not a capability. `n` is runs.

| Guard | 16k | 32k | 64k | uncapped | 8k probe |
|---|---:|---:|---:|---:|---:|
| | n=36 | n=36 | n=36 | n=36 | n=12 |
| step budget | 0.0278 | 0.1667 | 0.0556 | 0.0556 | 0.0000 |
| loop: repeated call | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| loop: no result | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| loop: oscillation | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| error recovery | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0833 |
| non-retryable tool | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| context compaction | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **0.3333** |
| spend guard | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

**All three loop-detection patterns are at zero on the real path.** They are
unit-tested and fire against adversarial scripted models, but `gpt-5.2` on this
workload never repeated a call three times, never drew three consecutive empty
results, and never oscillated between two tools for three cycles. As a
measurement of the real path, loop detection is decoration here — it has never
been observed doing anything.

**Compaction fires only below the specified sweep.** It is at 0.0000 at every
one of 16k / 32k / 64k / uncapped. The 8k probe — added outside the specified
sweep for exactly this reason — fires it in 4 of 12 runs (0.3333, n=12). So the
mechanism works and the honest statement is bounded rather than empty:
*compaction does not fire at or above 16k with this workload, and does fire at
8k.* Without the probe the only publishable claim would have been "never
observed", which cannot distinguish a broken mechanism from a sweep whose floor
was above the trigger.

### 3.4 Wasted-call rate

`eval/trajectory.py`'s definition, with its stated caveat carried verbatim:
**this is an upper bound on waste with a known false-positive mode.** A result
the agent correctly paraphrased scores as wasted; a failed anchor check that
correctly stopped the agent making a claim scores as wasted even though it did
its job; coincidental shared vocabulary scores as referenced. It cannot see
influence that never became text. `n` is successful calls.

| Arm | n (successful calls) | wasted-call rate |
|---|---:|---:|
| ceiling 16k | 418 | 0.0502 |
| ceiling 32k | 455 | 0.2308 |
| ceiling 64k | 399 | 0.1053 |
| ceiling uncapped | 410 | 0.0878 |
| descriptions v1 | 451 | 0.1885 |
| 8k probe | 135 | 0.0074 |

The spread across identically-configured-but-for-ceiling arms (0.05 to 0.23) is
larger than any effect the ceiling could plausibly have. Read this as noise
around ~0.1, not as a ceiling effect.

### 3.5 Quality versus context ceiling — the headline context result

**There is no measurable effect.** This is the result.

| Ceiling | n | findings/run | sd | completion rate | tokens/run | $/run | label overlap proxy (n=212) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16k | 36 | 2.14 | 1.71 | 0.9722 | 35,138 | $0.0169 | 0.0219 |
| 32k | 36 | 2.22 | 1.91 | 0.8333 | 40,761 | $0.0189 | 0.0316 |
| 64k | 36 | 2.19 | 1.69 | 0.9444 | 31,792 | $0.0161 | 0.0447 |
| uncapped | 36 | 1.89 | 1.45 | 0.9444 | 33,975 | $0.0155 | 0.0139 |

Findings per run range over 1.89–2.22 with a within-arm standard deviation of
~1.7, i.e. a standard error of ~0.28 per arm. The whole spread between the best
and worst ceiling is 0.33 — barely one standard error. The ceiling did not
matter, and the reason is visible in §2 and §3.3: the agent's context never
approaches 16k, so three of the four ceilings are not binding on anything.

`label_overlap_proxy` is **not recall.** It is a lexical Jaccard over content
words, reported against its construction ceiling of n=212, and it is wrong in
both directions. Semantic `recall@k` against these labels is published as
**unknown** — see §5.

### 3.6 The tool-description A/B — v2 lost

Everything held fixed except the description set. Same names, same parameters,
same validation, same rendering, same cap, same 32k ceiling. The v2 side and the
32k ceiling arm are the same configuration and therefore the same runs and the
same config hash — re-running them under a second name would have paid twice for
one measurement.

| | v1 (terse) | v2 (disciplined) | Δ (v2 − v1) |
|---|---:|---:|---:|
| catalogue tokens | **558** | **1,546** | **+988** |
| n | 36 | 36 | |
| steps to completion, mean | 7.50 | 8.11 | **+0.61** |
| steps sd | 2.63 | 1.86 | |
| findings/run | 1.92 | 2.22 | +0.31 |
| completion rate | 0.8611 | 0.8333 | −0.0278 |
| step-budget bind rate | 0.1389 | 0.1667 | +0.0278 |
| tokens/run | 30,336 | 40,761 | +10,425 |
| $/run | $0.0234 | $0.0189 | |

**Verdict: the disciplined descriptions did not pay for themselves.**

The criterion was that v2 must beat v1 on steps-to-completion by enough to
justify +988 tokens on every call. It did not beat v1 at all — it was **0.61
steps worse** (Welch SE = 0.538, t = 1.14, n=36 per arm, so the difference is
not distinguishable from zero, but it certainly is not a win). Meanwhile v2
carried 10,425 more tokens per run.

The honest reading is not "prose quality does not matter" but something
narrower and better supported by §2: **on this workload the model does not
choose between tools, so there is almost nothing for a tool description to
influence.** 90% of calls go to `draft.get_section` under both description sets.
An A/B on descriptions is an A/B on a decision the model is barely making.
Whether v2 pays off on a workload with genuine tool competition is **not
measured here**.

Two notes on the token counts. They are `cl100k_base` counts of the catalogue as
`harness/tools/registry.py` emits it, matching agent A1's measurement exactly
(v1 558, v2 1,546). The bytes that actually go on the wire carry `__` instead of
`.` in tool names (§7), which costs **+5 tokens per catalogue in both arms**
(563 / 1,551) — identical on both sides, so it cancels exactly in the +988
delta.

### 3.7 Error recovery on the real path

Each of the four ports broken in turn, `retryable=False` so the loop marks the
capability down after the first failure and the agent must finish without it.
Baseline for comparison is the 32k arm (completion 0.8333, 2.22 findings/run,
n=36).

| Broken port | n | completion rate | findings/run | steps mean | error-recovery bind rate | tool calls | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| `search` (`lit.search`) | 12 | 0.9167 | 1.58 | 7.67 | 0.0000 | 147 | 0 |
| `draft` (`draft.get_section`) | 12 | 1.0000 | **0.00** | 2.00 | **1.0000** | 56 | 44 |
| `anchor` (`anchor.verify`) | 12 | 1.0000 | 2.33 | 6.83 | 0.2500 | 130 | 3 |
| `citation` (`cite.check`) | 12 | 0.9167 | 2.25 | 7.92 | 0.0000 | 148 | 0 |

Read this carefully, because two of the four rows measure nothing:

- **`search` and `citation` broke a tool the agent never calls.** Zero failed
  calls, zero bind events. Completion is unaffected because the fault was never
  reached. These arms are evidence about tool non-use (§2), *not* evidence about
  error recovery. Publishing them as "the agent recovers from a broken corpus"
  would be false.
- **`anchor`** is a genuine but thin observation: 3 failed calls across 12 runs,
  the capability was marked down, and the agent completed 12/12 runs with
  findings/run (2.33) at or above the unbroken baseline (2.22). Recovery worked;
  n is 3 failed calls.
- **`draft`** is the real test and the honest outcome is a clean, loud
  degradation: 44 failed calls, every run bound the guard, and the agent
  terminated normally in 12/12 runs having produced **zero findings**. It did
  not fabricate. It read the section list, discovered it could not read any
  section, and stopped. That is the correct behaviour and it is the failure mode
  the baseline DAG's synthetic mid-scale rating is designed around.

`error_recovery_rate` from `eval/trajectory.py` — "fraction of failed calls
followed by a later success of the *same* tool" — is 0.0000 (n=44) for `draft`
and 0.0000 (n=3) for `anchor`, and `no data (n=0)` for the other two. That is
expected and not a defect: the faults are non-retryable by construction, so the
loop suppresses the tool and a later success of the same tool is impossible.
The metric answers a question this arm deliberately does not pose.

### 3.8 Cost

| Arm | n | calls | input | cached input | cached % | output | cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| ceiling 16k | 36 | 296 | 1,247,584 | 1,154,176 | 92.5% | 17,395 | $0.6090 |
| ceiling 32k | 36 | 328 | 1,449,074 | 1,342,080 | 92.6% | 18,327 | $0.6787 |
| ceiling 64k | 36 | 282 | 1,127,679 | 1,035,520 | 91.8% | 16,830 | $0.5781 |
| ceiling uncapped | 36 | 302 | 1,206,563 | 1,133,440 | 93.9% | 16,531 | $0.5578 |
| descriptions v1 | 36 | 306 | 1,074,820 | 813,824 | **75.7%** | 17,258 | $0.8408 |
| 8k probe | 12 | 98 | 368,883 | 341,888 | 92.7% | 5,934 | $0.1901 |
| broken search | 12 | 104 | 447,780 | 427,904 | 95.6% | 5,617 | $0.1883 |
| broken draft | 12 | 36 | 64,378 | 59,904 | 93.1% | 1,486 | $0.0391 |
| broken anchor | 12 | 94 | 371,821 | 347,136 | 93.4% | 5,670 | $0.1833 |
| broken citation | 12 | 107 | 471,602 | 442,368 | 93.8% | 6,081 | $0.2137 |

No unpriced calls occurred, so these are equalities rather than lower bounds. If
any call had been unpriced the figure would render `>=` and stay that way.

**Prefix caching carries ~92% of input tokens and dominates the economics.** At
list price the uncached input for the 32k arm would have cost ~$2.54 instead of
$0.68. Every cost figure in this file is a warm-cache figure and would not
reproduce on a cold cache.

This produces the one place where v1 costs more than v2 in dollars despite
carrying fewer tokens: v1 cached only **75.7%** of its input against v2's 92.6%,
so it paid full input rate on a much larger share. That is an artifact of cache
warming across the run order, not a property of the descriptions — it is the
reason §3.6 compares the arms on **steps and tokens**, which are cache-invariant,
rather than on dollars.

---

## 4. Phase B — the orchestrated agent loses, badly

12 orchestrations, 3 manuscripts × 4 replicates, 60 workers.

Configuration: `Orchestrator` with model-driven triage, `ScopedWorkerAdapter`
over `harness.worker.Worker`, and `ConcatSynthesis`. **`VerifyingSynthesis` was
not used**, so this file publishes no verification rate, no rejection rate and
no corroboration figure — there is nothing here to retract on that front.

> **These rows predate commit `746eb62`.** That commit rewrote the worker system
> prompt to ask for a groundable `QUOTE:` line, which changes what a worker
> emits and therefore findings-per-worker. Phase B here ran under the previous
> prompt, `6b4c1fa08fec8816`; `HEAD` is `a773cc3e4a922a6d`. **Do not difference
> these rows against any later Phase B run.**
>
> The committed row does not carry a `worker_prompt_id` because the field did
> not exist when it was written — a post-fix run would have collided with it
> under an identical config hash while measuring a different agent. The field
> now exists and is hashed from the live module (not a version string nobody
> remembers to bump), so every future row separates on its own. This row is the
> last one that needs a human to keep it apart, and this paragraph is that
> human's instruction.

### 4.1 The result

| Metric | n | Value |
|---|---:|---:|
| worker count, mean | 12 | 5.00 |
| worker count, sd / min / max | 12 | 0.85 / 4 / 6 |
| **workers ending `budget_exhausted`** | **60** | **0.9667** |
| workers ending `complete` | 60 | 0.0333 |
| **workers that produced any finding** | **60** | **0.0333** |
| worker steps used, mean | 60 | 4.80 |
| worker step budget, mean | 60 | 4.80 |
| findings reaching synthesis, total | 12 | 10 |

**58 of 60 workers used their entire step budget and were cut off.** Mean steps
used (4.80) equals mean steps allocated (4.80) to two decimal places — not one
worker finished early. Two workers out of sixty produced a finding.

The cause is arithmetic, and §3 predicts it. `OrchestratorConfig` splits a fixed
pool of `total_worker_steps = 24` across the workers it spawns. At the observed
mean of 5 workers that is **4.8 steps each**, against a single agent that needs
**7–8 steps** (§3.1) to produce ~2 findings. The pool was sized for workers that
do less work each; the measured agent does not. Every worker was funded below
the point where it emits its first `FINDING:` line, so the orchestration paid
for five agents and got the output of roughly one-tenth of one.

### 4.2 Cost per finding at pool 24 — and why the ratio was withdrawn

| | n (findings) | tokens/finding | $/finding |
|---|---:|---:|---:|
| Single agent, `single_agent_v1` (32k, n=36 runs) | 80 | 18,343 | $0.0085 |
| Orchestrated, pool 24 (n=12 orchestrations) | 10 | 97,245 | $0.1015 |

Both rows stand. **The ratio between them does not**, and this file previously
published it as **11.94×**. Two independent reasons, either of which is
disqualifying:

1. **The orchestrated side was starved, not representative.** §4.1: 58 of 60
   workers were cut off mid-read. Agent W1 then isolated the cause and showed
   that raising the pool from 24 to 40 moves cost per finding from $0.0993 to
   $0.0123 — an 8× swing from two integers, with the worker prompt
   byte-identical (`docs/WORKER_YIELD.md`).
2. **The two sides did not count the same object.** `single_agent_v1` never
   asks for a quote, so 0% of its 80 findings carry one and their fabrication
   rate is not merely unmeasured but *unmeasurable*. The orchestrated findings
   are ~97% quote-carrying and every quote is checkable against
   `anchor.verify`. Dividing dollars by each treats a verifiable claim and an
   unverifiable one as the same unit.

The arithmetically tempting move — divide W1's $0.0123 by the $0.0085 above and
publish "≈1.45×" — reproduces reason 2 exactly, and additionally differences two
config hashes across two sessions with different prefix-cache warmth, which
§3.8 shows can invert a dollar ordering on its own. §4.5 replaces it with a
matched measurement instead, and the matched answer is **2.19×**, not 1.45×.

### 4.3 Context isolation — the claim does not survive measurement

| Metric | n | Value | Fixture-time expectation |
|---|---:|---:|---|
| `isolation_ratio` mean | 60 | **0.5244** | 0.37–0.409 |
| `isolation_ratio` min / max | 60 | 0.1735 / 0.8105 | |
| planned `context_share` mean | 12 | 0.3472 | |

Two things are wrong here and both are worth publishing.

1. **The real path is less isolated than fixture-time measurement predicted.**
   0.52 against 0.37–0.409. `isolation_ratio` charges prompt overhead — system
   prompt plus the 1,546-token tool catalogue — to both numerator and
   denominator, and on manuscripts this small that overhead is a large share of
   a worker's window. A worker reading 2 of 8 sections still carries the full
   catalogue. The fixture-time figure was computed on the same definition but
   evidently not on the same scopes.
2. **The plan's prediction does not match the measurement.** Planned section
   share is 0.3472; measured token share is 0.5244. The plan is made before any
   text is read and predicts from section counts; the measurement counts real
   tokens. They are both reported, deliberately, because a prediction that stops
   tracking its measurement is a bug — and this one has stopped tracking it.

At `isolation_ratio` max 0.8105, at least one worker carried 81% of what a
whole-manuscript reviewer would carry. For that worker the isolation claim is
not merely weak, it is not a claim worth making.

### 4.4 Worker count on the real path

| Manuscript | Sections | Workers (all 4 replicates) | Bound by |
|---|---:|---:|---|
| `10eQ4Cfh8p` | 8 | 4, 4, 4, 4 | `tokens` |
| `kKRbAY4CXv` | 12 | 5, 5, 5, 5 | `tokens` |
| `cXs5md5wAq` | 8 | 6, 6, 6, 6 | `max_workers` |

Mean 5.00, sd 0.85, n=12 orchestrations. Bound by `tokens` in 8 of 12 and by the
`max_workers` clamp in 4 of 12.

**Worker count is perfectly stable within a manuscript across four replicates**,
despite triage being an unseeded model call. So the variance in worker count is
entirely between-manuscript here, and the policy is discriminative on this corpus
— it returns three different answers for three manuscripts.

Compare the fixture-time distribution `{1:1, 2:2, 4:1, 5:3}`, n=7, which spanned
1–5 with most mass low. The real path spans 4–6 with none below 4. These are
different distributions and the fixture-time one does not predict the real one.
Note the `max_workers=6` clamp binds on a third of runs, so the upper tail is
censored — the policy would have spawned more.

### 4.5 The matched comparison — single agent versus orchestrated, done properly

§4.2 explains why the pool-24 ratio was withdrawn rather than repaired. This is
the replacement, and it was run to make the comparison honest rather than to
caveat it.

**What is held fixed.** One process, one session, the same three manuscripts,
4 replicates each. Both sides use the **same quote-asking format**, the **same
parser** (`parse_findings_with_quotes` is byte-identical in output to
`harness/worker.py:_raw_findings`, pinned by a test), and the **same
`anchor.verify` check** on every quote. Orchestrated runs at the adopted
pool = 40.

**What still differs, and cannot be removed:** the single agent is unscoped and
the workers are scoped, and their prompts differ in the sentences that are about
scope. That is the thing being compared, not a defect in the comparison.

| | single agent | orchestrated (pool 40) |
|---|---:|---:|
| config hash | `3fcd2d82536bcadd` | `f145094575dd3b1c` |
| runs | 12 | 12 orchestrations / 60 workers |
| findings | 48 | 158 |
| findings per run | 4.00 | 13.17 |
| quote-carrying rate | 1.000 (n=48) | 0.968 (n=158) |
| **unverified quote rate** | **0.3958 (n=48)** | **0.0523 (n=153)** |
| tokens per finding | 6,307 (n=48) | 13,786 (n=158) |
| $ per finding | $0.0048 (n=48) | $0.0122 (n=158) |
| prefix-cache hit rate | 0.863 | 0.763 |
| spend | $0.2288 | $1.9311 |

**Orchestration is 2.19× more tokens and 2.56× more dollars per finding.** It
still loses on cost. The 11.94× in §4.2 was five times too harsh.

**But the denominators are not equally trustworthy, and that is the result.**
The single agent's quotes fail `anchor.verify` **39.6%** of the time; the
orchestrated worker's fail **5.2%**. Fisher exact, two-sided, 19/48 against
8/153: **p = 3.4×10⁻⁸**. This is not a marginal difference and it is not noise.

Recomputing on findings whose quote actually verified:

| | verified findings | tokens each | $ each |
|---|---:|---:|---:|
| single agent | 29 | 10,439 | $0.0079 |
| orchestrated | 145 | 15,022 | $0.0133 |
| **orchestrated ÷ single** | | **1.44×** | **1.69×** |

So the honest summary is narrower than either previous claim: **orchestration
costs about 1.4–1.7× per verified finding and produces 5× as many of them, and
the single agent's apparent cheapness is substantially bought by asserting
quotes that are not in the manuscript.**

The mechanism is visible in the design. A scoped worker quotes from the two or
three sections it has just paged through; an unscoped agent ranges over the
whole manuscript and reconstructs quotes from further back in a context it read
many steps ago. W1 found the same failure concentrated on mathematical text —
the model re-rendering notation it genuinely read — and `anchor.verify` cannot
distinguish that from invention. Neither can this table: **0.3958 is an upper
bound on fabrication, not a count of lies.**

Per-manuscript, the orchestrated yield is extremely uneven and the pool-40
residual defect is visible in it:

| manuscript | sections | single-agent findings (4 runs) | orchestrated findings (4 runs) |
|---|---:|---:|---:|
| `10eQ4Cfh8p` | 8 | 21 | 96 |
| `cXs5md5wAq` | 8 | 13 | 46 |
| `kKRbAY4CXv` | 12 | 14 | **16** (16, 0, 0, 0) |

Three of four `kKRbAY4CXv` orchestrations returned **zero** findings even at
pool 40. That is the manuscript W1 identified as having workers scoped to 14-page
section pairs, and it is direct confirmation that raising the pool is a
mitigation and not a fix (§4.6).

### 4.6 What is still broken

W1's own accounting, reproduced because it bounds every number in §4.5: at
pool 40, **19 of 30 workers still exhaust their budget**, reading 7–21 pages
against 6–10 steps. The allocation rule weights by concern priority and **never
looks at how much text a scope contains**, so it over-funds short scopes to drag
medium ones over the line and still cannot fund long ones.

The real fix is size-aware allocation, which needs per-section sizes on
`ManuscriptProfile` — the orchestrator is forbidden from reading manuscript text
and a test enforces that. It is outside anyone's current ownership, recommended
in `docs/WORKER_YIELD.md`, and pinned by
`test_step_allocation_is_blind_to_scope_size` so that fixing it becomes visible.
**Raising the pool from 24 to 40 is a mitigation. The `kKRbAY4CXv` column above
is what the unfixed defect looks like at the new default.**

---

## 5. Spend

Hard ceiling **$14.00**, enforced by `SpendGuard` at the model port. It raises;
it never truncates.

| Session | Outcome | Spend |
|---|---|---:|
| Pilot, 1 manuscript, Phase A | calibration | $0.1694 |
| Full run #1 | **discarded** — killed on discovery of the empty label snapshot | $0.6800 |
| Full run #2 | Phase A complete (240 runs); interrupted during Phase B | $4.2322 |
| Phase B #1 | **discarded** — killed to add worker-status diagnostics | $0.3408 |
| Phase B #2 | complete, 12 orchestrations at pool 24 | $1.0150 |
| Matched comparison (§4.5) | complete, 12 single-agent runs + 12 orchestrations at pool 40 | $2.1599 |
| **Total actual spend** | | **$8.5973** |

Of that, **$7.2538** is attributable to rows that survive in the sinks
(`phase_a` $4.0789 over 10 records, `phase_b` $1.0150 over 1, `matched` $2.1599
over 2). The remaining $1.3435 bought the pilot and two discarded runs, and is
reported because a spend figure that counts only the runs you kept is not a
spend figure.

**Zero unpriced calls.** Every cost above is an equality, not a lower bound. Had
any call been unpriced, `CostSummary.is_lower_bound` would have set and every
figure derived from it would render `>=` permanently.

$5.40 of the $14.00 ceiling was left unspent. Nothing was skipped for budget;
the "not measured" items below are limited by time and by dependencies in
flight, and each says which.

---

## 6. Not measured

Stated plainly, with the reason.

1. **Semantic `recall@k` against the 212 labels.** Requires an LLM judge — a
   second model, a second prompt, a second variance source and a materially
   larger bill. Published as `recall_at_k_semantic = no data (n=212)`. The
   lexical `label_overlap_proxy` is reported instead and is explicitly *not* a
   recall number.

2. **The head-to-head against the Noesis DAG.** The acceptance test for the
   whole project. Not run: `adapters/noesis` landed during this measurement wave
   and pointing a paid sweep at a moving adapter would have produced numbers
   that describe neither version.

   > ↻ **Corrected 2026-08-01.** Both items above have since been measured, and
   > both were then re-measured once the matcher was calibrated.
   >
   > §6.1: semantic matching against the labels is `scripts/eval/match.py` — an
   > embedding prefilter plus a `gpt-5.2` confirmation. It was run
   > (`HEADTOHEAD.md`), and its prefilter threshold turned out to be an
   > uncalibrated guess: **0.55, prefilter recall 0.202** [0.081, 0.424] at
   > **n = 266** hand-labelled pairs. Calibrated to **0.44** (recall **0.842**
   > [0.625, 0.945]).
   >
   > §6.2: the head-to-head ran. Re-baselined at the calibrated threshold, of
   > 212 units the DAG matches **61 ± 7** and the single agent **24 ± 3**; of the
   > **76 defect-addressable** units, **29 ± 3 (38.2%)** and **12 ± 2 (15.8%)** —
   > up from 18.4% and 7.9% at 0.55. **The pipeline did not change; only the
   > measurement did.** Bands are `ceil(10%)` of the count and come from the
   > confirmation judge's disagreement with *itself* (κ(judge, judge) =
   > 0.75–0.85 against κ(judge, hand) = 0.647), not from sampling error.
   >
   > The **orchestrated** arm is not in that re-baseline and cannot be: its
   > finding texts were never persisted. Its own recorded sensitivity at the
   > near-calibrated **0.45** reads **50 ± 5 of 212** against the DAG's
   > **60 ± 6**, up from **19 ± 2** against **21 ± 3** at 0.55 — the ordering does
   > not change and the DAG's lead widens from 2 units to 10. No figure at 0.44,
   > and no count against the addressable 76 at any threshold, because that row
   > recorded how many units it matched and not which
   > (`HEADTOHEAD_ORCHESTRATED.md` §5.1).

3. **Whether the residual 19-of-30 exhaustion is fixable by allocation rather
   than by funding.** §4.6: the fix is size-aware allocation and it needs
   per-section sizes on `ManuscriptProfile`, which the orchestrator is forbidden
   from deriving. Not attempted here — it is outside this file's ownership and
   is recommended in `docs/WORKER_YIELD.md`. *(The question this entry used to
   ask — whether orchestration wins with an adequate pool — is now measured in
   §4.5. It narrows sharply, from 11.94× to 2.19× per finding and 1.44× per
   verified finding, and still does not win.)*

4. **Tool-selection accuracy.** `tool_selection_accuracy` reports
   `no data (n=0)` in every arm: there are no hand-labelled expected
   trajectories in `eval/labels/` to score against. The metric is wired and
   ready; the labels do not exist.

5. **Whether v2 descriptions pay off under genuine tool competition.** §3.6
   measures them on a workload where the model barely chooses between tools.
   The result generalises to that workload and no further.

6. **Compaction behaviour between 8k and 16k.** The probe establishes it fires
   at 8k and not at 16k. The threshold between them is not located.

7. **Cold-cache cost.** Every figure here is a warm-cache figure (§3.8).

8. **Anything on the Noesis adapter.** In particular the no-result
   loop-detection bind rate in §3.3 is a **fixture-arm number and does not
   transfer**: `NoesisSearch` uses a default `similarity_threshold` of 0.0, so
   k nearest neighbours always come back and an empty result set is
   unreachable. That loop-detection channel *cannot* fire under Noesis. The
   0.0000 above means "did not fire on fixtures", which is a weaker and
   different statement.

9. **Sandboxed execution.** Not built, not claimed. This repo builds approval
   gates and per-resource authorization; writing a blob through an authorized
   client is an authorized API call, not sandboxing.

---

## 7. Notes for anyone reproducing this

**Tool names cannot go on the wire as the harness spells them.** OpenAI
validates function names against `^[a-zA-Z0-9_-]+$` and returns a 400 for
`lit.search` — before a token is spent. `eval/run_benchmarks.py` transliterates
`.` ↔ `__` at the transport boundary only (`_wire_name` / `_harness_name`).
`harness/tools/registry.py` is unmodified, no tool was renamed, and the
toolbox, traces, bind events and every number in this file keep the dotted name.
The cost is +5 tokens per catalogue (§3.6). A second model port in this repo
independently arrived at the same workaround, which is an argument for hoisting
it — but it must stay a *transport-side* transliteration: renaming the tools in
`registry.py` would change the catalogue text and invalidate both A1's 558/1,546
counts and the A/B in §3.6.

**Compaction can desynchronise the provider's message contract.** It evicts
oldest-first and does not know that an assistant turn and the tool results
answering it are a unit. Either half can survive alone, and both orphan shapes
are a 400 — mid-run, after the expensive turns are paid for. The model port
repairs this rather than dropping content: an assistant turn whose results are
gone keeps its text and loses its `tool_calls`; a tool result whose assistant
turn is gone is re-roled as a user message naming its origin.

**`gpt-5.2` requires `max_completion_tokens`.** `max_tokens` is rejected.
`temperature` is stripped, so passing it advertises a determinism that does not
exist.

**The spend ceiling is enforced at the model, not the loop.** `Worker` builds
its own per-run guard internally, so a session-wide ceiling checked only at the
loop would miss every worker call and every triage call. One shared `SpendGuard`
is checked before each request and recorded after it — the only ordering that
cannot overspend by one call at the boundary. It raises; it never truncates,
because truncating silently changes the `n` behind every number the run
produces.
