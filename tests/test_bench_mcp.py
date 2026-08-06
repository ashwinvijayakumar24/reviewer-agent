"""``eval/bench_mcp.py`` -- the parts that can be wrong without looking wrong.

A latency benchmark fails silently. A percentile helper that is off by one rank
still prints a plausible table; two arms that quietly diverge still print a
plausible delta; a record written without its ``n`` still looks like a row. So
these tests target exactly those three, plus the two file-level guarantees the
sink is supposed to give.

The expensive part -- 200 paired calls per tool -- is **not** run here. What is
run is one paired call per tool against a real subprocess, which is enough to
assert the thing that matters most: **the transport does not change the answer.**
If it did, every number the benchmark produces would be a comparison between two
different operations and the whole file would be meaningless.

Offline and free throughout: ``--adapter fixture``, no key, no network. The
module-scoped client is one handshake for the whole file, matching
``tests/test_mcp_integration.py``; there is no ``conftest.py`` in this repo and
none is added here.
"""

from __future__ import annotations

import importlib.util
import json

import pytest

from eval.bench_mcp import (
    CALLS,
    SINK_NAME,
    ArmTiming,
    bench_config,
    catalogue_tokens,
    main,
    percentile,
    records_for,
    summarise,
    turns_per_run,
)
from eval.report import Metric, MissingSampleSize, ResultSink
from harness.context import TokenCounter

HAVE_MCP = importlib.util.find_spec("mcp") is not None
needs_mcp = pytest.mark.skipif(
    not HAVE_MCP, reason="the MCP surface needs the `mcp` extra: pip install -e '.[mcp]'"
)


# ---------------------------------------------------------------------------
# Percentiles on a distribution whose answers are known by construction
# ---------------------------------------------------------------------------


def test_percentiles_of_one_to_one_hundred():
    """Nearest-rank on 1..100: the k-th percentile is exactly k."""
    samples = list(range(1, 101))
    assert percentile(samples, 0.50) == 50
    assert percentile(samples, 0.95) == 95
    assert percentile(samples, 0.99) == 99
    assert percentile(samples, 1.0) == 100


def test_percentile_is_order_independent():
    forwards = list(range(1, 101))
    assert percentile(list(reversed(forwards)), 0.95) == percentile(forwards, 0.95)


def test_percentile_returns_an_observed_value_not_an_interpolation():
    """p99 of a 200-sample run must be a call that happened, not an average."""
    samples = [1.0] * 197 + [50.0, 99.0, 250.0]
    # Rank 198 of 200: the third-slowest call, which is the 50.0 -- not the
    # mean of 50 and 99, and not the 250 outlier.
    assert percentile(samples, 0.99) == 50.0
    assert percentile(samples, 0.99) in samples


def test_summarise_on_a_known_distribution():
    stats = summarise(list(range(1, 101)))
    assert stats == {"p50": 50, "p95": 95, "p99": 99, "mean": 50.5, "min": 1, "max": 100}


def test_summarise_of_a_single_sample_is_that_sample():
    assert summarise([3.5]) == {"p50": 3.5, "p95": 3.5, "p99": 3.5, "mean": 3.5, "min": 3.5, "max": 3.5}


@pytest.mark.parametrize("q", [0.0, -0.1, 1.5])
def test_percentile_rejects_a_q_outside_the_range(q):
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], q)


def test_percentile_of_nothing_raises_rather_than_returning_zero():
    with pytest.raises(ValueError):
        percentile([], 0.5)


def test_added_is_a_paired_difference():
    timing = ArmTiming("lit.search")
    timing.control = [1.0, 2.0, 3.0]
    timing.mcp = [1.5, 2.5, 10.0]
    assert timing.added() == [0.5, 0.5, 7.0]
    assert timing.n == 3


# ---------------------------------------------------------------------------
# The two arms must be the same logical call
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def toolbox():
    from mcp_server.server import build_toolbox

    return build_toolbox(adapter="fixture")


@pytest.fixture(scope="module")
def client(toolbox):
    from mcp_server.client import HarnessMCPClient, server_command
    from mcp_server.server import DEFAULT_DRAFT_ID

    argv = server_command(adapter="fixture", draft_id=DEFAULT_DRAFT_ID, descriptions="v2")
    with HarnessMCPClient(argv) as connected:
        yield connected


@needs_mcp
@pytest.mark.mcp
def test_the_two_arms_produce_identical_output(toolbox, client):
    """The benchmark's load-bearing assumption, asserted rather than assumed.

    One paired call per tool, not 200 -- the equality is deterministic under the
    fixture adapter, so a second call proves nothing the first did not.
    """
    from eval.bench_mcp import measure_tools

    timings = measure_tools(toolbox, client, n=1, warmup=0)
    assert {timing.name for timing in timings} == set(CALLS)
    for timing in timings:
        assert timing.identical == 1, f"{timing.name} differed between the arms"


@needs_mcp
@pytest.mark.mcp
def test_warmup_calls_are_discarded_not_measured(toolbox, client):
    from eval.bench_mcp import measure_tools

    timings = measure_tools(toolbox, client, n=2, warmup=3)
    assert all(timing.n == 2 for timing in timings)


@needs_mcp
def test_the_benchmark_refuses_a_non_fixture_adapter(toolbox):
    """The $0.00 claim is enforced, not asserted in a docstring."""
    from eval.bench_mcp import assert_offline

    class NotFixture:
        name = "noesis"

    fake = type("T", (), {"domain": NotFixture()})()
    with pytest.raises(SystemExit, match="fixture adapter only"):
        assert_offline(fake)


# ---------------------------------------------------------------------------
# Catalogue tokens
# ---------------------------------------------------------------------------


@needs_mcp
def test_the_provider_catalogue_count_matches_the_published_figure(toolbox):
    """1,546 / 1,551 are in BENCHMARKS.md §3.6. A drift here invalidates that."""
    tokens = catalogue_tokens(toolbox, TokenCounter())
    assert sum(tokens["openai"].values()) == 1546
    assert sum(tokens["openai_wire"].values()) == 1551
    assert set(tokens["mcp"]) == {name.replace(".", "__", 1) for name in tokens["openai"]}


# ---------------------------------------------------------------------------
# Recording: every metric carries its n, and the sink only ever appends
# ---------------------------------------------------------------------------


def _a_timing(name: str) -> ArmTiming:
    timing = ArmTiming(name)
    timing.control = [1.0, 2.0, 3.0, 4.0]
    timing.mcp = [2.0, 3.0, 4.0, 5.0]
    timing.identical = 4
    return timing


def _a_record(run_id: str = "bench-mcp-test"):
    return records_for(
        run_id=run_id,
        config=bench_config(
            adapter="fixture",
            descriptions="v2",
            draft_id="10eQ4Cfh8p",
            tokenizer="tiktoken:cl100k_base",
            n=4,
            warmup=2,
            startup_n=2,
            dry_run=False,
        ),
        timings=[_a_timing("lit.search"), _a_timing("draft.list_sections")],
        startup_ms=[300.0, 320.0],
        tokens={
            "openai": {"lit.search": 409, "draft.list_sections": 143},
            "openai_wire": {"lit.search": 410, "draft.list_sections": 144},
            "mcp": {"lit__search": 401, "draft__list_sections": 135},
        },
        turns=Metric("steps_to_completion_mean", 8.111, 36),
        notes="synthetic",
    )


def test_every_recorded_metric_carries_an_integer_n():
    record = _a_record()
    assert record.metrics
    for metric in record.metrics:
        assert isinstance(metric.n, int) and not isinstance(metric.n, bool)
        assert metric.n >= 0


def test_a_metric_without_n_cannot_be_constructed():
    """The rule is enforced by the type, so the benchmark cannot route around it."""
    with pytest.raises(MissingSampleSize):
        Metric("added_p50_ms:lit.search", 0.7, None)  # type: ignore[arg-type]


def test_the_record_costs_nothing_and_has_no_unpriced_calls():
    record = _a_record()
    assert record.cost.total_usd == 0.0
    assert record.cost.calls == 0
    assert record.cost.unpriced_calls == 0
    assert record.cost.is_lower_bound is False


def test_the_config_hash_captures_what_could_move_the_number():
    extra = json.loads(
        bench_config(
            adapter="fixture",
            descriptions="v2",
            draft_id="10eQ4Cfh8p",
            tokenizer="tiktoken:cl100k_base",
            n=200,
            warmup=20,
            startup_n=10,
            dry_run=False,
        ).canonical()
    )["extra"]
    for key in ("python_version", "mcp_version", "platform", "descriptions", "draft_id"):
        assert key in extra, key


def test_two_repeats_of_one_measurement_share_a_hash():
    """Otherwise the between-run spread could never be read off the sink."""
    kwargs = dict(
        adapter="fixture",
        descriptions="v2",
        draft_id="10eQ4Cfh8p",
        tokenizer="tiktoken:cl100k_base",
        n=200,
        warmup=20,
        startup_n=10,
        dry_run=False,
    )
    assert bench_config(**kwargs).config_hash == bench_config(**kwargs).config_hash


def test_changing_n_changes_the_hash():
    kwargs = dict(
        adapter="fixture",
        descriptions="v2",
        draft_id="10eQ4Cfh8p",
        tokenizer="tiktoken:cl100k_base",
        warmup=20,
        startup_n=10,
        dry_run=False,
    )
    assert bench_config(n=200, **kwargs).config_hash != bench_config(n=50, **kwargs).config_hash


def test_the_sink_only_ever_appends(tmp_path):
    sink = ResultSink(tmp_path / f"{SINK_NAME}.jsonl")
    sink.append(_a_record("first"))
    first_line = sink.path.read_text(encoding="utf-8").splitlines()[0]
    sink.append(_a_record("second"))

    lines = sink.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[0] == first_line
    assert [record.run_id for record in sink.read().records] == ["first", "second"]
    assert not hasattr(sink, "update") and not hasattr(sink, "delete")


def test_a_written_record_reloads_with_its_n_intact(tmp_path):
    sink = ResultSink(tmp_path / f"{SINK_NAME}.jsonl")
    sink.append(_a_record())
    read = sink.read()
    assert read.skipped == 0
    assert all(isinstance(metric.n, int) for metric in read.records[0].metrics)
    assert read.records[0].metric("added_mean_ms:_all").n == 8


def test_turns_per_run_is_absent_rather_than_guessed(tmp_path):
    assert turns_per_run(tmp_path) is None


# ---------------------------------------------------------------------------
# --dry-run
# ---------------------------------------------------------------------------


@needs_mcp
@pytest.mark.mcp
def test_dry_run_writes_nothing(tmp_path, capsys):
    exit_code = main(
        [
            "--dry-run",
            "--n", "1",
            "--warmup", "0",
            "--startup-n", "1",
            "--repeats", "1",
            "--results-dir", str(tmp_path),
        ]
    )
    assert exit_code == 0
    assert list(tmp_path.iterdir()) == []
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "rows written: 0" in out
