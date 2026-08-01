# reviewer-agent

An autonomous manuscript-critique agent, benchmarked head-to-head against a
hand-built 18-node review DAG on identical labels.

**545 tests. Green on a fresh clone with no external dependencies.**

---

## The headline

The agent was scored against the DAG on identical labels. Both configurations
were published, including the one that lost.

| | single agent | **orchestrated** | Noesis DAG |
|---|---:|---:|---:|
| severity-weighted recall, per run | 0.0063 (n=12) | **0.0362** (n=12) | 0.0496 (n=6) |
| label units matched, of 212 | 2 | **19** | 21 |
| $ per **verified** finding | $0.0062 | **$0.0045** | $0.0114 |
| unverified-quote rate | 0.2679 | **0.0805** | 0.0000 *by construction* |
| wall clock / manuscript | 12.74 s | 59.6 s | 74.08 s |

**Orchestrated, the agent reaches recall indistinguishable from the DAG's**
(Welch t = 0.57, df = 7.3, **p ≈ 0.59**) at **2.53× lower cost per verified
finding**. As a single actor it lost by 7.87×. The architecture did not lose —
the single-actor configuration did.

**Four things that must travel with those numbers:**

1. **The DAG ran degraded** — empty corpus, so its literature and gap nodes
   returned nothing.
2. **Both systems miss 94% of weighted human concerns.** This measures how far a
   critique agent is from useful, not that it is useful.
3. The agent still matches **fewer units in absolute count** (19 vs 21).
4. **4–6 of 8 triaged concerns are never dispatched** — coverage is partial by
   construction, and recorded as such.

## What else was measured

| result | where |
|---|---|
| Fund **fewer workers adequately** rather than all partially — producers 0.82 vs 0.42 (n=60, p=0.0033) and 0.76 vs 0.28 (n=71, p=0.000076) | [`docs/WORKER_YIELD_V2.md`](docs/WORKER_YIELD_V2.md) |
| Size-aware step allocation: budget exhaustion **0.62 → 0.12**, cost per verified finding halved | [`docs/WORKER_YIELD_V2.md`](docs/WORKER_YIELD_V2.md) |
| Why orchestration first appeared to lose: workers funded at 5 steps against 9-page scopes; yield **anti-correlated** with where humans found problems | [`docs/WORKER_YIELD.md`](docs/WORKER_YIELD.md) |
| Durable approval gate: **SIGKILL 20/20**, side effect exactly once; unauthorized writes **1.0 → 0.0** under forced compliance, with the utility cost beside it | [`eval/injection/INTERLOCK.md`](eval/injection/INTERLOCK.md) |
| Injection, 61 cases across two corpora — **no defense reduced ASR**; what bounds the blast radius is tool design, not the gate | [`INJECTION.md`](eval/injection/INJECTION.md) · [`INJECTION_V2.md`](eval/injection/INJECTION_V2.md) |
| Loop detection: **1 of 3 channels has ever bound**; max repeated-call streak is **1** against a threshold of 3 over 270 runs | [`eval/LOOP_DETECTION.md`](eval/LOOP_DETECTION.md) |
| The tool-description A/B: the disciplined version **lost** — 0.61 steps worse for +988 catalogue tokens | [`BENCHMARKS.md`](BENCHMARKS.md) |
| Every behavioural difference between the two adapters, with its direction of effect | [`adapters/noesis/COMPARABILITY.md`](adapters/noesis/COMPARABILITY.md) |

Full numbers with their `n`, and everything that was **not** measured and why:
[`BENCHMARKS.md`](BENCHMARKS.md) · [`HEADTOHEAD.md`](HEADTOHEAD.md) ·
[`HEADTOHEAD_ORCHESTRATED.md`](HEADTOHEAD_ORCHESTRATED.md)

## Why it exists

The comparison is the point. There is an existing non-agentic system — a
LangGraph workflow where control flow is decided at graph-build time, no tool
is ever chosen by a model, and there are zero function-calling sites — that
reviews the same manuscripts against the same labels. That gives this repo
something most portfolio agent projects do not have: a real domain, awkward
real payloads, and a baseline on identical labels.

### What the labels actually are

Precision here matters more than the sentence it costs. The labels are ICLR
2024 peer reviews posted publicly on OpenReview, **segmented into atomic units
by GPT-5.2** (`atomize_reviews_v1`) and severity-weighted by a deterministic
formula over the reviewer's own rating and confidence.

So: the *wording* of every unit is a human reviewer's. The *segmentation* — where
one criticism ends and the next begins — is a model's judgment, and a different
segmentation would move every recall number computed against it. "Human-authored
labels" would be an overclaim. "Human reviews, model-segmented" is the honest
description, and it is what this repo uses throughout.

The committed bundle covers **3 manuscripts, 28 sections, 212 review units
(157 weakness / 55 question), 24 reference documents, 1,881 chunks** — see
[`fixtures/PROVENANCE.md`](fixtures/PROVENANCE.md), which also names the one
corpus PDF that arrived truncated and is therefore absent from the bundle.

**The acceptance test for the whole project:** if it cannot be scored against
that DAG on the same labels, it is a toy.

## Standalone by construction

Everything the agent can do to the world goes through a Protocol in
[`harness/ports.py`](harness/ports.py). Two implementations exist:

| Adapter | Needs | Used for |
|---|---|---|
| `adapters/fixture` | nothing — data ships in this repo | the test suite, the demo, CI |
| `adapters/noesis` | `NOESIS_PATH` → a Noesis checkout | the head-to-head benchmark |

A fresh clone with no Noesis checkout runs the full test suite green. That is
enforced by a test, not by intent.

```bash
pip install -e ".[dev]"
pytest                     # green with no external anything
```

## House rules for every number in this repo

Inherited deliberately from the companion project's benchmark discipline:

- no metric appears without its `n`;
- `recall@k` is reported against its construction ceiling, or explicitly as
  `unknown`;
- results are **append-only and keyed by config hash**; runs with different
  hashes are different measurements and are never differenced;
- every cost figure is a **lower bound** and renders with `>=` if any call went
  unpriced;
- **a capability not observed firing in the logs is not a capability.** This
  applies to compaction, loop detection, step-budget binding, error recovery,
  and the approval gate — each reports a bind rate, and a rate of zero is
  published as zero;
- negative results ship.

## Honesty note on sandboxing

Writing a blob to storage through an authorized client is an authorized API
call, **not** sandboxing. Real sandboxing constrains arbitrary code:
filesystem isolation, network egress policy, syscall filtering, resource
limits, escape resistance. This repo builds approval gates and per-resource
authorization. It does not build sandboxed execution.

## License

MIT for the harness code. Fixture data derives from publicly posted OpenReview
ICLR 2024 reviews and open-access papers; see `fixtures/PROVENANCE.md`.
