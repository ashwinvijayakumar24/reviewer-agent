# reviewer-agent

[![CI](https://github.com/ashwinvijayakumar24/reviewer-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/ashwinvijayakumar24/reviewer-agent/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

An agent that reads a research manuscript and writes the kind of criticism a peer
reviewer would. The model decides which tool to call, what to read next, and when
to stop. The agent loop, tools, context manager, multi-worker orchestrator and
approval gate are written here from scratch, without an agent framework.

I built it to answer one question: does an agent beat a fixed pipeline at this
job? The pipeline is [Noesis](https://github.com/ashwinvijayakumar24/noesis), my
paused startup, which reviews manuscripts with an 18-step LangGraph workflow whose
order is set in advance. Both were scored on the same three papers, against the
same 212 points raised by the papers' real reviewers.

**Short answer:** the pipeline still finds more. A single agent loses clearly.
Splitting the work across several agents gets close, at 40% of the pipeline's cost
per verified finding.

## Results

All three systems used `gpt-5.2` on three ICLR 2024 submissions.

| | Single agent | Orchestrated agents | Noesis pipeline |
|---|---:|---:|---:|
| Runs | 12 | 12 | 6 |
| Reviewer points matched, of 212 | 11 | **50** | **60** |
| Findings | 56 | 237 | 99 |
| Quotes not found in the manuscript | 26.8% | 8.1% | 0%, filtered out |
| Cost per verified finding | $0.0062 | **$0.0045** | $0.0114 |
| Time per manuscript | 12.7 s | 59.6 s | 74.1 s |

A *verified finding* is one whose quote appears word for word in the manuscript.
It does not mean the criticism is right.

How to read the table:

- **The papers are few and the runs are noisy.** On recall per run, the gap between
  the orchestrated agents and the pipeline is too small for this sample to resolve
  (p ≈ 0.59). That is not evidence that they are equal.
- **The match counts pool all runs**, which favors the agents, with 12 runs against
  6. The pipeline leads anyway.
- **The pipeline ran without its reference library**, so its literature steps had
  nothing to work with. It was also given 24% more manuscript text than the agent.
- **All three miss most of what reviewers raised.** None is a useful reviewer yet.
- The match counts use a similarity cutoff of 0.45. My first published cutoff, 0.55,
  was never calibrated and gave 2, 19 and 21. The order is the same at both
  ([what changed](docs/METHODOLOGY.md#the-matching-threshold)).

Full write-ups: [single agent](HEADTOHEAD.md),
[orchestrated agents](HEADTOHEAD_ORCHESTRATED.md).

## What I learned

- **Workers that run out of steps produce nothing.** In my first orchestrated runs,
  29 of 30 workers were cut off while still reading. Budgets followed a concern's
  priority and ignored how much text it covered
  ([diagnosis](docs/WORKER_YIELD.md)). Sizing budgets by page count cut exhausted
  workers from 62% to 12% and nearly halved the cost per verified finding, but it
  dropped 19 concerns. It is off by default, and the table above does not use it
  ([experiment](docs/WORKER_YIELD_V2.md)).
- **The agent barely uses its tools.** Across 240 runs, 90% of calls just read the
  next page of the manuscript. It searched the reference papers in 3 runs
  ([details](BENCHMARKS.md#2-the-headline-result-the-agent-uses-one-tool)).
- **Better tool descriptions did not help.** The careful version added 988 tokens
  to every call and took 0.6 more steps, a difference within noise
  ([A/B test](BENCHMARKS.md#36-the-tool-description-ab--v2-lost)).
- **My defenses against prompt injection did not measurably reduce it.** Planted
  instructions worked in 2 of 31 cases
  ([threat model and results](eval/injection/INJECTION.md)).
- **The approval gate works, but the model never tested it.** With a scripted agent
  that always obeys the attacker, the gate stopped 31 of 31 unauthorized writes.
  The real model never tried to write at all, attacked or not, so this says little
  about real attacks ([gate](eval/injection/INTERLOCK.md),
  [follow-up](eval/injection/INJECTION_V2.md)).

Two mistakes I had to correct:

- The manuscript summary given to the agent once included the number of reviewer
  comments and the accept/reject decision. I discarded the affected runs, and a test
  now blocks any field derived from the labels.
- I first reported orchestration as 11.94× more expensive per finding than a single
  agent. The workers were underfunded and only one side was asked for quotes. The
  matched rerun gave 2.56× in cost and 2.19× in tokens
  ([correction](BENCHMARKS.md#45-the-matched-comparison--single-agent-versus-orchestrated-done-properly)).

## How it works

```mermaid
flowchart TD
    P[Manuscript profile<br/>section titles and sizes, no text] --> T[Triage<br/>one model call lists concerns]
    T --> O[Orchestrator<br/>picks worker count and budgets]
    O --> W1[Worker 1<br/>sees only its sections]
    O --> W2[Worker N<br/>sees only its sections]
    W1 --> S[Synthesis<br/>merges the findings]
    W2 --> S
    subgraph loop[Inside each worker]
      M[Model] -->|tool call| B[Toolbox<br/>validates arguments, trims output]
      B -->|result or readable error| M
    end
    W1 -.- loop
```

Each worker runs the same loop as the single agent. The loop stops on a step, spend
or context limit, or when it detects repetition. Workers run one after another.

The model has five read-only tools: list sections, read a section page by page,
search the reference papers, check that a quote is in the manuscript, and check
whether a reference supports a claim. A sixth tool writes a review artifact and is
not connected by default. When it is, a write can be paused on disk and approved
later by a different process; a test kills the first process to check this.

Everything outside the harness sits behind the interfaces in
[`harness/ports.py`](harness/ports.py). One adapter uses data in this repo and needs
no network. The other connects to a Noesis checkout.

| Path | Contents |
|---|---|
| [`harness`](harness) | Agent loop, context manager, tools, workers, orchestrator, synthesis, approval gate |
| [`adapters`](adapters) | `fixture` (offline, BM25 search) and `noesis` (live retrieval and PDF parsing) |
| [`mcp_server`](mcp_server) | The five read-only tools served over the Model Context Protocol |
| [`eval`](eval) | Benchmark runners, injection tests, and raw results in `eval/results` |
| [`fixtures`](fixtures) | Three manuscripts, 212 review points, 24 reference papers as text |

## Try it

None of this needs an API key or a Noesis checkout.

```bash
git clone https://github.com/ashwinvijayakumar24/reviewer-agent.git
cd reviewer-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,mcp]"

pytest                                                       # about 1 minute
python -m eval.run_benchmarks --dry-run --results-dir /tmp/reviewer-dry
python -m mcp_server --adapter fixture                       # MCP server on stdio
```

The dry run sends a scripted model through the benchmark and orchestrator in about a
second; its findings are placeholders. Dropping `--dry-run` calls `gpt-5.2` and costs real money. It needs
`OPENAI_API_KEY`, and `--max-usd` caps the spend. The comparison with Noesis also
needs that project's local services
([instructions](HEADTOHEAD.md#8-reproducing-this)).

The suite has 656 tests. 626 pass, and 30 are skipped without a Noesis checkout.

## Limits

- Three papers, all rejected, and at most 12 runs per system. Treat small
  differences as noise.
- The review points are real reviewers' words, but `gpt-5.2` split them into 212
  items and also judged the matches. A different split would move every score.
- The text of the 237 orchestrated findings was not saved, so that run cannot be
  rescored. Its count at 0.45 was computed during the run and survives only in the
  write-up.
- On the offline data, orchestration cost 1.7× more per verified finding than a
  single agent. In the comparison above it cost less. Only the direction of the
  quote accuracy result held in both.
- The approval gate controls which writes run. It does not sandbox code.

## Documentation

| Document | What it covers |
|---|---|
| [Methodology](docs/METHODOLOGY.md) | Labels, matching threshold, rules for reporting numbers |
| [Benchmarks](BENCHMARKS.md) | Tools, context limits, loop detection, cost, MCP overhead |
| [Loop detection](eval/LOOP_DETECTION.md) | Which of the three detectors has ever fired |
| [Adapter differences](adapters/noesis/COMPARABILITY.md) | Why offline and live numbers cannot be mixed |
| [Fixture provenance](fixtures/PROVENANCE.md) | Where the papers and reviews came from |

## License

The harness code is intended to be MIT, but there is no LICENSE file yet. The
fixture text belongs to its authors; see [provenance](fixtures/PROVENANCE.md).
