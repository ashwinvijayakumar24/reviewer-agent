# reviewer-agent

An autonomous manuscript-critique agent, benchmarked head-to-head against a
hand-built 18-node review DAG on identical human-authored labels.

> **Status: under construction.** This README will carry the measured results,
> including the ones where the agent loses. Until a number appears here with an
> `n` next to it, assume nothing has been measured.

## Why it exists

The comparison is the point. There is an existing non-agentic system — a
LangGraph workflow where control flow is decided at graph-build time, no tool
is ever chosen by a model, and there are zero function-calling sites — that
reviews the same manuscripts against the same 61 atomized human ICLR reviews.
That gives this repo something most portfolio agent projects do not have: a
real domain, awkward real payloads, and a baseline on identical labels.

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
