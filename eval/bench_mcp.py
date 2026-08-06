"""What the MCP protocol layer costs: per-call latency, and catalogue tokens.

This is not a benchmark of MCP's usefulness. It is a benchmark of its *price*,
and the price is the only part of the claim "we exposed the harness over MCP"
that is falsifiable without a user study.

Two measurements, both offline against ``adapters/fixture``. No model is called,
no key is read, ``NOESIS_PATH`` is never consulted, and the spend is $0.00 by
construction rather than by budget.

**(a) Per-call latency, in-process versus stdio.**
The control arm is ``Toolbox.invoke(ToolCall(...))`` in this process. The arm is
the identical logical call through :mod:`mcp_server.client` to a real
``python -m mcp_server`` subprocess over pipes. Both sides are built by
``mcp_server.server.build_toolbox`` with the same adapter, the same ``draft_id``
and the same descriptions version, so the *only* difference between them is the
transport -- plus the two things that cannot be equalised and are named here
rather than buried:

1. The arm's toolbox lives in a second interpreter with its own copy of the
   fixture bundle and its own caches. Warmup absorbs the load; it does not make
   the two processes share a page cache.
2. The arm additionally pays ``mcp_server.server.tool_result``'s envelope --
   an ``_is_empty`` check and a ``CallToolResult`` construction. That is
   server-side work MCP requires, so it belongs *inside* the measured cost, not
   outside it. It is not transport, and it is not free; it is simply small.
3. The arm's client hands work to a background thread over an
   ``asyncio.Queue``. That is :class:`~mcp_server.client.HarnessMCPClient`'s
   cost, not the protocol's, and a host embedded in an event loop would not pay
   it. It is inside the number. A reader who wants "protocol only" should treat
   the figure here as an upper bound.

Calls are **paired**: on each iteration the control call and the arm call run
back-to-back, so slow drift (thermal, background load) hits both arms equally
instead of landing on whichever arm ran second. The two results are compared on
every iteration -- if the transport changed the answer the benchmark is
meaningless, and ``identical_output_rate`` is how that is visible in the sink.

Server startup is measured **separately**. Spawning an interpreter and
completing the initialize handshake is a one-time cost of a few hundred
milliseconds; blending it into a per-call figure would inflate the per-call
number by orders of magnitude and is exactly the sleight of hand this file
exists to avoid.

``cite.check`` is included. Under the fixture adapter it is
``adapters.fixture.citation.FixtureCitation`` -- lexical overlap, no model call,
``cost_usd=0.0`` -- which :func:`assert_offline` re-checks at runtime rather
than trusting the docstring.

**(b) Catalogue tokens, provider-shaped versus MCP-shaped.**
Both envelopes are counted the same way ``harness.tools.registry`` counts them
(``json.dumps(..., sort_keys=True)`` through ``TokenCounter``), so the two
figures are one measurement in two shapes rather than two approximations. The
catalogue is re-sent on **every model turn**, so the per-turn delta multiplies
by the turn count; the turn count is read out of ``eval/results/phase_a.jsonl``
(``steps_to_completion_mean``) rather than invented.

Everything is recorded through ``eval/report.py`` -- ``RunConfig`` for the hash,
``Metric`` for the mandatory ``n``, ``ResultSink`` for the append-only file.
Repeats share a config hash on purpose: two repeats of the same measurement are
a trend within one hash, and reporting the spread between them is the only way a
reader can tell a real difference from laptop noise.

    python -m eval.bench_mcp --dry-run     # writes nothing
    python -m eval.bench_mcp               # $0.00, appends one row per repeat
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
import uuid
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Any, Mapping, Sequence

from eval.report import Metric, ResultSink, RunConfig, RunRecord, cost_from_usages
from harness.context import TokenCounter
from harness.model import ToolCall
from harness.tools import Toolbox

__all__ = [
    "CALLS",
    "DEFAULT_N",
    "DEFAULT_REPEATS",
    "DEFAULT_STARTUP_N",
    "DEFAULT_WARMUP",
    "SINK_NAME",
    "ArmTiming",
    "assert_offline",
    "bench_config",
    "catalogue_tokens",
    "main",
    "measure_startup",
    "measure_tools",
    "percentile",
    "records_for",
    "summarise",
    "turns_per_run",
]

RESULTS_DIR = Path(__file__).resolve().parent / "results"

SINK_NAME = "mcp_transport"

#: Per tool, per arm. 200 paired iterations is enough that p99 is a real order
#: statistic (the 198th of 200) rather than "the second-worst sample".
DEFAULT_N = 200

#: Discarded before measurement, per tool per arm. The first calls into the
#: fixture adapter build the BM25 index and the section tables lazily, the first
#: calls through the client warm pydantic's validators and the anyio streams,
#: and both are one-time costs that belong to startup rather than to steady
#: state. 20 is comfortably past where either stops moving.
DEFAULT_WARMUP = 20

#: Spawn-plus-handshake repetitions. Small because each one is ~0.3 s and the
#: figure is reported as a range rather than as a p99.
DEFAULT_STARTUP_N = 10

DEFAULT_REPEATS = 2

#: One valid call per tool, the same five ``tests/test_tools.py`` exercises.
#: ``cite.check``'s ``reference_id`` is filled from the bound domain at runtime,
#: because a hard-coded doc_id would silently start erroring if the bundle moved
#: and an erroring call is a different (cheaper) code path to time.
CALLS: dict[str, dict[str, Any]] = {
    "lit.search": {"query": "reinforcement learning scheduling"},
    "draft.list_sections": {},
    "draft.get_section": {"title": "ABSTRACT", "page": 1},
    "anchor.verify": {"quote": "we propose a scheduling method"},
    "cite.check": {
        "claim": "deep reinforcement learning solves job shop scheduling",
        "reference_id": None,
    },
}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def percentile(samples: Sequence[float], q: float) -> float:
    """Nearest-rank percentile: the smallest sample at or above rank ``q``.

    Nearest-rank rather than an interpolating definition because every value
    returned is a value that was actually observed. An interpolated p99 of a
    latency distribution is a number no call ever took, and the whole point of
    reporting p99 is to name a call that happened.
    """
    if not samples:
        raise ValueError("percentile of an empty sample")
    if not 0.0 < q <= 1.0:
        raise ValueError(f"q must be in (0, 1]; got {q}")
    ordered = sorted(samples)
    rank = max(1, math.ceil(q * len(ordered)))
    return float(ordered[rank - 1])


def summarise(samples: Sequence[float]) -> dict[str, float]:
    """p50/p95/p99/mean/min/max over one arm's samples."""
    return {
        "p50": percentile(samples, 0.50),
        "p95": percentile(samples, 0.95),
        "p99": percentile(samples, 0.99),
        "mean": float(statistics.fmean(samples)),
        "min": float(min(samples)),
        "max": float(max(samples)),
    }


# ---------------------------------------------------------------------------
# The two arms
# ---------------------------------------------------------------------------


class ArmTiming:
    """One tool's paired samples, in milliseconds, plus the agreement count."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.control: list[float] = []
        self.mcp: list[float] = []
        self.identical = 0

    @property
    def n(self) -> int:
        return len(self.control)

    def added(self) -> list[float]:
        """Per-iteration difference. Paired, so this is a paired difference."""
        return [m - c for c, m in zip(self.control, self.mcp)]


def assert_offline(toolbox: Toolbox) -> None:
    """Refuse to measure anything that could spend money or touch a network.

    Checked at runtime rather than asserted in prose: the claim "$0.00, zero
    unpriced calls" in ``BENCHMARKS.md`` is only as good as the thing that
    enforces it. ``cite.check`` is the tool this exists for -- under
    ``adapters/noesis`` it is a billed model call, and this benchmark must
    never be pointed at that adapter by accident.
    """
    if toolbox.domain.name != "fixture":
        raise SystemExit(
            f"bench_mcp measures the fixture adapter only; got {toolbox.domain.name!r}. "
            "Any other adapter can spend money or reach a network, and neither is "
            "compatible with a $0.00 transport measurement."
        )
    verdict = toolbox.domain.citation.check("a probe claim about scheduling", _a_reference_id(toolbox))
    if verdict.cost_usd != 0.0:
        raise SystemExit(
            f"cite.check reported cost_usd={verdict.cost_usd} under the fixture "
            "adapter; it is not free and must be excluded from this benchmark."
        )


def _a_reference_id(toolbox: Toolbox) -> str:
    return toolbox.domain.search.doc_ids[0]


def _arguments(toolbox: Toolbox, name: str) -> dict[str, Any]:
    arguments = dict(CALLS[name])
    if name == "cite.check":
        arguments["reference_id"] = _a_reference_id(toolbox)
    return arguments


def measure_tools(
    toolbox: Toolbox,
    client: Any,
    *,
    n: int = DEFAULT_N,
    warmup: int = DEFAULT_WARMUP,
) -> list[ArmTiming]:
    """Paired timing of all five tools. ``client`` is a connected MCP client.

    ``time.perf_counter`` rather than ``process_time``: the arm spends most of
    its time blocked on a pipe, and CPU time would report that as free.
    """
    from mcp_server.server import wire_name

    timings: list[ArmTiming] = []
    for name in sorted(CALLS):
        arguments = _arguments(toolbox, name)
        wire = wire_name(name)
        timing = ArmTiming(name)

        for index in range(warmup + n):
            start = time.perf_counter()
            control_result = toolbox.invoke(ToolCall(name, dict(arguments)))
            control_ms = (time.perf_counter() - start) * 1000.0

            start = time.perf_counter()
            mcp_result = client.call_tool(wire, dict(arguments))
            mcp_ms = (time.perf_counter() - start) * 1000.0

            if index < warmup:
                continue
            timing.control.append(control_ms)
            timing.mcp.append(mcp_ms)
            if mcp_result.is_error is False and mcp_result.content[0].text == control_result:
                timing.identical += 1

        timings.append(timing)
    return timings


def measure_startup(argv: Sequence[str], *, n: int = DEFAULT_STARTUP_N) -> list[float]:
    """Milliseconds from ``fork`` to a client that has completed ``initialize``.

    Reported on its own. A host pays this once per server and then never again,
    so folding it into the per-call figure would answer a question nobody asked
    with a number nobody can use.
    """
    from mcp_server.client import HarnessMCPClient

    samples: list[float] = []
    for _ in range(n):
        start = time.perf_counter()
        with HarnessMCPClient(list(argv)):
            samples.append((time.perf_counter() - start) * 1000.0)
    return samples


# ---------------------------------------------------------------------------
# Catalogue tokens
# ---------------------------------------------------------------------------


def catalogue_tokens(toolbox: Toolbox, counter: TokenCounter) -> dict[str, dict[str, int]]:
    """Per-tool token cost of the catalogue in three shapes.

    Counted exactly as ``harness.tools.registry.catalogue_token_report`` counts
    the provider side -- ``json.dumps(schema, sort_keys=True)`` -- so the MCP
    figure is comparable to the 558/1,546 numbers already published rather than
    being a second methodology.

    The MCP side is serialised through the SDK's own model (``by_alias`` for
    ``inputSchema``, ``exclude_none`` because absent optional fields are absent
    on the wire), so what is counted is what a host would actually receive.

    Three shapes, not two, because a straight ``openai`` vs ``mcp`` delta
    confounds two independent changes: the envelope (``{"type": "function",
    "function": {...}}`` against a flat ``{name, description, inputSchema}``)
    and the name spelling (``lit.search`` against ``lit__search``). The
    provider catalogue *as it actually goes on the wire* already carries the
    ``__`` spelling -- ``eval/run_benchmarks.py`` transliterates it, at a
    published cost of +5 tokens per catalogue (``BENCHMARKS.md`` §3.6, §7) --
    so ``openai_wire`` is the honest baseline for an envelope-only claim, and
    ``openai`` is kept because it is the number already published.
    """
    from mcp_server.server import mcp_tools, wire_name

    openai: dict[str, int] = {}
    openai_wire: dict[str, int] = {}
    for entry in toolbox.catalogue():
        name = entry["function"]["name"]
        openai[name] = counter.count(json.dumps(entry, sort_keys=True))
        renamed = {**entry, "function": {**entry["function"], "name": wire_name(name)}}
        openai_wire[name] = counter.count(json.dumps(renamed, sort_keys=True))

    mcp: dict[str, int] = {}
    for tool in mcp_tools(toolbox):
        payload = tool.model_dump(by_alias=True, exclude_none=True)
        mcp[payload["name"]] = counter.count(json.dumps(payload, sort_keys=True))

    return {"openai": openai, "openai_wire": openai_wire, "mcp": mcp}


def turns_per_run(results_dir: Path) -> Metric | None:
    """The measured model-turn count per run, read from the Phase A sink.

    A per-turn token delta is only interesting multiplied by a turn count, and
    inventing that count would make the multiplication fiction. This reads
    ``steps_to_completion_mean`` off the arm the MCP server's defaults match --
    ``descriptions=v2``, the 32k ceiling -- and returns it *with its own n*, so
    the derived figure carries the provenance of both factors. Returns ``None``
    if the sink is absent, and the caller reports that as not measured rather
    than substituting a guess.
    """
    read = ResultSink(results_dir / "phase_a.jsonl").read()
    for record in read.records:
        extra = record.config.extra
        if extra.get("arm") == "ceiling_32000" and extra.get("descriptions") == "v2":
            return record.metric("steps_to_completion_mean")
    return None


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def _package_version(name: str) -> str:
    try:
        return package_version(name)
    except PackageNotFoundError:  # pragma: no cover - the extra is installed here
        return "absent"


def bench_config(
    *,
    adapter: str,
    descriptions: str,
    draft_id: str,
    tokenizer: str,
    n: int,
    warmup: int,
    startup_n: int,
    dry_run: bool,
) -> RunConfig:
    """Every knob that could move a latency number, in the hash.

    ``model_name`` is not a model. Nothing here calls one, and leaving the field
    empty would let this row share a hash with some future run that did.
    """
    return RunConfig(
        model_name="none (transport benchmark; no model is called)",
        adapter_name=adapter,
        thresholds={"n_per_arm": float(n), "warmup_per_arm": float(warmup)},
        context_ceiling=0,
        prompt_version="",
        label_snapshot_id="",
        extra={
            "transport_control": "in-process Toolbox.invoke",
            "transport_arm": "mcp stdio subprocess",
            "descriptions": descriptions,
            "draft_id": draft_id,
            "tokenizer": tokenizer,
            "startup_n": startup_n,
            "python_version": platform.python_version(),
            "mcp_version": _package_version("mcp"),
            "tiktoken_version": _package_version("tiktoken"),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "dry_run": dry_run,
        },
    )


def records_for(
    *,
    run_id: str,
    config: RunConfig,
    timings: Sequence[ArmTiming],
    startup_ms: Sequence[float],
    tokens: Mapping[str, Mapping[str, int]],
    turns: Metric | None,
    notes: str,
) -> RunRecord:
    """One repeat, folded into one :class:`RunRecord`. Every metric carries n."""
    metrics: list[Metric] = []

    pooled_control: list[float] = []
    pooled_mcp: list[float] = []
    pooled_added: list[float] = []
    identical_total = 0

    for timing in timings:
        n = timing.n
        control = summarise(timing.control)
        mcp = summarise(timing.mcp)
        added = timing.added()
        for key, value in control.items():
            metrics.append(Metric(f"control_{key}_ms:{timing.name}", value, n, "ms"))
        for key, value in mcp.items():
            metrics.append(Metric(f"mcp_{key}_ms:{timing.name}", value, n, "ms"))
        metrics.append(Metric(f"added_p50_ms:{timing.name}", percentile(added, 0.50), n, "ms"))
        metrics.append(Metric(f"added_mean_ms:{timing.name}", statistics.fmean(added), n, "ms"))
        metrics.append(Metric(f"identical_output_rate:{timing.name}", timing.identical / n, n))
        pooled_control.extend(timing.control)
        pooled_mcp.extend(timing.mcp)
        pooled_added.extend(added)
        identical_total += timing.identical

    pooled_n = len(pooled_control)
    for key, value in summarise(pooled_control).items():
        metrics.append(Metric(f"control_{key}_ms:_all", value, pooled_n, "ms"))
    for key, value in summarise(pooled_mcp).items():
        metrics.append(Metric(f"mcp_{key}_ms:_all", value, pooled_n, "ms"))
    metrics.append(Metric("added_p50_ms:_all", percentile(pooled_added, 0.50), pooled_n, "ms"))
    metrics.append(Metric("added_p95_ms:_all", percentile(pooled_added, 0.95), pooled_n, "ms"))
    metrics.append(Metric("added_mean_ms:_all", statistics.fmean(pooled_added), pooled_n, "ms"))
    metrics.append(Metric("identical_output_rate:_all", identical_total / pooled_n, pooled_n))

    startup = summarise(startup_ms)
    for key in ("p50", "mean", "min", "max"):
        metrics.append(Metric(f"server_startup_{key}_ms", startup[key], len(startup_ms), "ms"))

    for shape in ("openai", "openai_wire", "mcp"):
        for name in sorted(tokens[shape]):
            # n=1: a token count of a fixed string is one deterministic
            # observation, not a sample of a distribution. Saying so is more
            # honest than borrowing the call count from the latency arm.
            metrics.append(Metric(f"catalogue_tokens_{shape}:{name}", tokens[shape][name], 1, "tokens"))

    openai_total = sum(tokens["openai"].values())
    wire_total = sum(tokens["openai_wire"].values())
    mcp_total = sum(tokens["mcp"].values())
    n_tools = len(tokens["openai"])
    metrics.append(Metric("catalogue_tokens_openai:_total", openai_total, n_tools, "tokens"))
    metrics.append(Metric("catalogue_tokens_openai_wire:_total", wire_total, n_tools, "tokens"))
    metrics.append(Metric("catalogue_tokens_mcp:_total", mcp_total, n_tools, "tokens"))
    metrics.append(
        Metric("catalogue_tokens_delta_per_turn", mcp_total - openai_total, n_tools, "tokens")
    )
    metrics.append(
        Metric(
            "catalogue_tokens_delta_envelope_only", mcp_total - wire_total, n_tools, "tokens"
        )
    )

    if turns is not None and turns.value is not None:
        metrics.append(Metric("turns_per_run_mean", turns.value, turns.n, "steps"))
        metrics.append(
            Metric(
                "catalogue_tokens_delta_per_run",
                (mcp_total - openai_total) * turns.value,
                turns.n,
                "tokens",
            )
        )
    else:
        metrics.append(Metric("turns_per_run_mean", None, 0, "steps"))
        metrics.append(Metric("catalogue_tokens_delta_per_run", None, 0, "tokens"))

    # No usages: nothing here calls a model. This is the zero that makes
    # `unpriced_calls == 0` a measured fact rather than an assertion.
    return RunRecord(
        run_id=run_id, config=config, metrics=tuple(metrics), cost=cost_from_usages([]), notes=notes
    )


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


def _print_latency(timings: Sequence[ArmTiming]) -> None:
    header = f"{'tool':<22}{'n':>5}{'ctl p50':>10}{'mcp p50':>10}{'added p50':>11}"
    header += f"{'ctl p95':>10}{'mcp p95':>10}{'ctl p99':>10}{'mcp p99':>10}{'same':>7}"
    print(header)
    print("-" * len(header))
    for timing in timings:
        control = summarise(timing.control)
        mcp = summarise(timing.mcp)
        added = percentile(timing.added(), 0.50)
        print(
            f"{timing.name:<22}{timing.n:>5}{control['p50']:>10.3f}{mcp['p50']:>10.3f}"
            f"{added:>11.3f}{control['p95']:>10.3f}{mcp['p95']:>10.3f}"
            f"{control['p99']:>10.3f}{mcp['p99']:>10.3f}"
            f"{timing.identical / timing.n:>7.2f}"
        )
    pooled_control = [s for t in timings for s in t.control]
    pooled_mcp = [s for t in timings for s in t.mcp]
    pooled_added = [s for t in timings for s in t.added()]
    control = summarise(pooled_control)
    mcp = summarise(pooled_mcp)
    print(
        f"{'ALL':<22}{len(pooled_control):>5}{control['p50']:>10.3f}{mcp['p50']:>10.3f}"
        f"{percentile(pooled_added, 0.50):>11.3f}{control['p95']:>10.3f}{mcp['p95']:>10.3f}"
        f"{control['p99']:>10.3f}{mcp['p99']:>10.3f}"
        f"{sum(t.identical for t in timings) / len(pooled_control):>7.2f}"
    )
    print(
        f"  mean: control {statistics.fmean(pooled_control):.3f} ms, "
        f"mcp {statistics.fmean(pooled_mcp):.3f} ms, "
        f"added {statistics.fmean(pooled_added):.3f} ms; "
        f"min/max control {min(pooled_control):.3f}/{max(pooled_control):.3f}, "
        f"mcp {min(pooled_mcp):.3f}/{max(pooled_mcp):.3f}"
    )


def _print_tokens(tokens: Mapping[str, Mapping[str, int]], turns: Metric | None) -> None:
    openai_tokens, wire_tokens = tokens["openai"], tokens["openai_wire"]
    mcp_tokens = tokens["mcp"]
    header = f"{'tool':<22}{'openai':>9}{'openai__':>10}{'mcp':>9}{'delta':>8}{'env only':>10}"
    print(header)
    print("-" * len(header))
    for name in sorted(openai_tokens):
        wire = name.replace(".", "__", 1)
        mine = mcp_tokens.get(wire, 0)
        print(
            f"{name:<22}{openai_tokens[name]:>9}{wire_tokens[name]:>10}{mine:>9}"
            f"{mine - openai_tokens[name]:>8}{mine - wire_tokens[name]:>10}"
        )
    openai_total = sum(openai_tokens.values())
    wire_total = sum(wire_tokens.values())
    mcp_total = sum(mcp_tokens.values())
    print(
        f"{'TOTAL (n=5 tools)':<22}{openai_total:>9}{wire_total:>10}{mcp_total:>9}"
        f"{mcp_total - openai_total:>8}{mcp_total - wire_total:>10}"
    )
    if turns is not None and turns.value is not None:
        print(
            f"  per turn: {mcp_total - openai_total:+d} tokens; over "
            f"{turns.value:.2f} turns/run (n={turns.n}, eval/results/phase_a.jsonl "
            f"ceiling_32000): {(mcp_total - openai_total) * turns.value:+.1f} tokens/run"
        )
    else:
        print("  NOT MEASURED: turns/run -- eval/results/phase_a.jsonl has no v2/32k arm")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure what the MCP layer costs.")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="measured calls per tool per arm")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP, help="calls discarded first")
    parser.add_argument("--startup-n", type=int, default=DEFAULT_STARTUP_N)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--descriptions", choices=("v1", "v2"), default="v2")
    parser.add_argument("--draft-id", default=None)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--dry-run", action="store_true", help="measure and print, write nothing")
    args = parser.parse_args(argv)

    try:
        from mcp_server.client import HarnessMCPClient, server_command
        from mcp_server.server import DEFAULT_DRAFT_ID, build_toolbox
    except ImportError as exc:
        raise SystemExit(
            f"the MCP surface is not importable ({exc}); install the extra: "
            "pip install -e '.[mcp]'"
        ) from exc

    draft_id = args.draft_id or DEFAULT_DRAFT_ID
    results_dir = Path(args.results_dir)
    counter = TokenCounter()

    # The control toolbox is built by the same function the server's __main__
    # builds its own with, so "the arms differ only in transport" is a property
    # of the code and not of two constructor calls kept in sync by hand.
    toolbox = build_toolbox(draft_id, adapter="fixture", descriptions=args.descriptions)
    assert_offline(toolbox)

    config = bench_config(
        adapter=toolbox.domain.name,
        descriptions=args.descriptions,
        draft_id=draft_id,
        tokenizer=counter.backend,
        n=args.n,
        warmup=args.warmup,
        startup_n=args.startup_n,
        dry_run=args.dry_run,
    )
    print(
        f"adapter={toolbox.domain.name} draft={draft_id} descriptions={args.descriptions} "
        f"tokenizer={counter.backend} python={platform.python_version()} "
        f"mcp={_package_version('mcp')} n={args.n} warmup={args.warmup} "
        f"repeats={args.repeats} config_hash={config.config_hash}"
        f"{' DRY RUN -- nothing will be written' if args.dry_run else ''}",
        flush=True,
    )

    tokens = catalogue_tokens(toolbox, counter)
    turns = turns_per_run(results_dir)
    argv_server = server_command(adapter="fixture", draft_id=draft_id, descriptions=args.descriptions)
    sink = ResultSink(results_dir / f"{SINK_NAME}.jsonl")
    written = 0

    for repeat in range(args.repeats):
        print(f"\n=== repeat {repeat + 1} of {args.repeats} ===", flush=True)
        startup_ms = measure_startup(argv_server, n=args.startup_n)
        print(
            f"server startup (spawn + initialize): p50 {percentile(startup_ms, 0.50):.1f} ms, "
            f"mean {statistics.fmean(startup_ms):.1f} ms, "
            f"min {min(startup_ms):.1f} ms, max {max(startup_ms):.1f} ms (n={len(startup_ms)}) "
            "-- one-time, NOT part of the per-call figures below",
            flush=True,
        )
        with HarnessMCPClient(argv_server) as client:
            timings = measure_tools(toolbox, client, n=args.n, warmup=args.warmup)
        _print_latency(timings)
        print()
        _print_tokens(tokens, turns)

        record = records_for(
            run_id=f"{SINK_NAME}-r{repeat}-{uuid.uuid4().hex[:6]}",
            config=config,
            timings=timings,
            startup_ms=startup_ms,
            tokens=tokens,
            turns=turns,
            notes=(
                f"repeat {repeat + 1}/{args.repeats}; paired in-process vs mcp stdio; "
                f"{args.warmup} warmup calls discarded per tool per arm; "
                "server startup measured separately and excluded from per-call figures"
            ),
        )
        if args.dry_run:
            print(f"  [dry run] {len(record.metrics)} metric(s) not written", flush=True)
        else:
            sink.append(record)
            written += 1
            print(f"  appended {record.run_id} -> {sink.path}", flush=True)

    print("\nspend: $0.0000 over 0 model call(s); 0 unpriced call(s)")
    print(f"rows written: {written}")
    if turns is None:
        print("NOT MEASURED: tokens/run -- no v2/32k arm in eval/results/phase_a.jsonl")
    print(
        "NOT MEASURED: network transports, concurrent clients, real model turns, "
        "and the Noesis adapter -- see BENCHMARKS.md"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
