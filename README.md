# reviewer-agent

An autonomous manuscript-critique agent, benchmarked head-to-head against a
hand-built 18-node review DAG on identical labels.

**626 tests (30 skipped). Green on a fresh clone with no external dependencies** —
the MCP surface's tests skip rather than fail when the optional `mcp` extra is
absent.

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

> ↻ **Corrected 2026-08-01 — the two recall rows above were measured at an
> uncalibrated matcher threshold and understate every arm.** The table is
> unchanged: those runs happened, and their config hashes pin them to
> `scripts/eval/match.py:COS_THRESHOLD = 0.55`.
>
> That threshold shipped with a source comment specifying a calibration study
> that was never run. It has now been run at **n = 266** hand-labelled pairs.
> **0.55 scores prefilter recall 0.202** [0.081, 0.424] — four in five true
> matches never reached the confirmation judge — against **0.842** [0.625,
> 0.945] at the adopted **0.44**. It was also *worse than 0.60 on precision*, so
> it was indefensible from either direction.
>
> **Of 212 units, 76 are addressable. At a calibrated threshold the DAG matches
> 29 ± 3 and the agent 12 ± 2, i.e. 38% and 16% of the addressable subset — up
> from 18% and 8% under an uncalibrated threshold that was never validated. The
> pipeline did not change.**
>
> Against **all 212** the same run reads DAG **61 ± 7 (28.8%)**, single agent
> **24 ± 3 (11.3%)**, union **77 ± 8 (36.3%)**. Both denominators travel
> together: 27 of the 212 are segmentation fragments no system can match, and
> quoting only the flattering one is denominator shopping. Bands are `ceil(10%)`
> of the count and come from the confirmation judge's disagreement **with
> itself** — κ(judge, judge) = 0.75–0.85 against κ(judge, hand) = 0.647; four
> judgements of the same 80 pairs gave 10/13/13/10 positives. **No unit count
> here is quotable to the integer.**
>
> Three limits on this correction. The **orchestrated** arm **cannot** be
> re-baselined at 0.44: its 237 finding texts were never persisted, so there is
> no corpus to re-score and none will be reconstructed. Its `19` stays a 0.55-era
> number, not comparable to the `61`/`24` above. What it has instead is its own
> recorded sensitivity at **0.45** — on calibration's 0.43–0.47 plateau — where
> it reads **50 ± 5 of 212** against the DAG's **60 ± 6**, up from **19 ± 2**
> against **21 ± 3**. **The ordering does not change and the DAG's lead widens**,
> from 2 units to 10. At 0.44 the arm is bounded at **≥ 50** and has no figure;
> and at no threshold does it have a count against the addressable 76, because
> the row recorded how many units it matched and not which
> ([`HEADTOHEAD_ORCHESTRATED.md`](HEADTOHEAD_ORCHESTRATED.md) §5.1). The
> re-baseline is
> distinct-unit counts on the ceiling corpus (201 findings pooled over every
> recorded run), not severity-weighted per-run recall on this table's corpus;
> **the two are never differenced.** And the ordering does not change: the DAG
> still matches ~2.5× the single agent's units.
>
> Caveat 2 below is the one that moves: calibrated, the union misses **63.7% of
> all 212** and **51.3% of the 76 addressable**, not 94%. The conclusion it
> supports — this is not yet a useful reviewer — is unchanged.
>
> Derivation and intervals: Noesis `scripts/eval/ceiling/CALIBRATION.md`;
> taxonomy and the 76: `scripts/eval/ceiling/CEILING.md`; the re-baseline row:
> `ceiling.jsonl`, config hash `06723c2f759c246a`.

**Orchestrated, the agent reaches recall indistinguishable from the DAG's**
(Welch t = 0.57, df = 7.3, **p ≈ 0.59**) at **2.53× lower cost per verified
finding**. As a single actor it lost by 7.87×. The architecture did not lose —
the single-actor configuration did.

**Four things that must travel with those numbers:**

1. **The DAG ran degraded** — empty corpus, so its literature and gap nodes
   returned nothing.
2. **Both systems miss most of what human reviewers raised** — calibrated, the
   union misses **63.7% of all 212 units** and **51.3% of the 76 addressable
   ones**. (The *94%* figure this line used to carry was measured at the
   uncalibrated 0.55 threshold; see the correction box above.) The conclusion is
   unchanged: this measures how far a critique agent is from useful, not that it
   is useful.
3. The agent still matches **fewer units in absolute count** — 19 ± 2 vs 21 ± 3
   at the uncalibrated threshold, 50 ± 5 vs 60 ± 6 at the near-calibrated 0.45.
   Recalibration widens the DAG's lead; it does not close it.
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
| What MCP costs: a flat **~0.6 ms per call** (n=1,000 × 4 repeats, spread 0.050 ms) and **~0.45 s once** for the handshake; the catalogue is **40 tokens cheaper**, not dearer | [`BENCHMARKS.md`](BENCHMARKS.md) §8 |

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

## The same tools, over MCP

`mcp_server/` serves the five read-only tools over the Model Context Protocol on
stdio. No tool is declared there: `Toolbox.catalogue()` is read and re-enveloped,
and a test asserts the re-envelope is lossless. `artifact.write` — the one
side-effecting capability — is absent twice over: the server binds no artifact
port, and the name is denied by policy. An MCP server is something a stranger
points a host at, so the surface is read-only.

MCP has three primitives, and the harness already had one of each:

| Primitive | What it carries | Why that primitive |
|---|---|---|
| **Tools** | the five reads | the choice — which tool, what arguments, what order — is the thing under study. That is a model-invoked action |
| **Resource** | `draft://<id>/profile` | `ManuscriptProfile` takes no arguments, costs no model call and never varies within a session. Nothing about it is a decision, so it is fetched by the application, not "called" by the model |
| **Prompt** | `review_manuscript` | user-controlled: a human picks a manuscript. The text is `eval.run_benchmarks.SINGLE_AGENT_SYSTEM` verbatim — the exact wording every published single-agent number was measured under, so the two stay comparable |

Tool names go on the wire as `lit__search`, not `lit.search`, for the reason
[`BENCHMARKS.md`](BENCHMARKS.md) §7 already records: OpenAI rejects the dotted
form, and a server that breaks under the most common downstream host is a server
that works until someone plugs it in. The mapping is transport-side only and the
registry, the traces and every published number keep the dotted name.

```bash
pip install -e ".[mcp]"
.venv/bin/python -m mcp_server --adapter fixture     # stdio, offline, read-only
```

The `mcp` SDK is installed in this repo's `.venv` only, so use
`.venv/bin/python` rather than a bare `python3`.

**What it costs, measured** ([`BENCHMARKS.md`](BENCHMARKS.md) §8, `$0.00`, no
model): a flat **~0.6 ms per call** added over the in-process toolbox (added p50
0.582–0.632 ms pooled, n=1,000 per repeat × 4 repeats, run-to-run spread 0.050
ms), plus **~0.45 s once** for spawn and handshake. Flat, not proportional: the
underlying tools differ in cost by ~125× and the added figure does not move, so
as a multiplier it is ~17.8× on the cheapest tool and ~1.17× on the dearest.
The tool catalogue is **40 tokens cheaper** over MCP than the provider envelope,
not more expensive. What that does **not** establish — network transports,
concurrent clients, real model turns, the Noesis adapter — is §8.6.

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
