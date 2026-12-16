"""The house rules, asserted rather than trusted.

Each test here maps to one bullet in docs/METHODOLOGY.md, "House rules for every number
in this repo". If one of these fails, a rule has become a comment.
"""

from __future__ import annotations

import pytest

from eval.report import (
    Board,
    Metric,
    MissingSampleSize,
    ResultSink,
    RunConfig,
    RunRecord,
    cost_from_usages,
    to_markdown,
)
from harness.model import Usage


def make_config(**overrides) -> RunConfig:
    base = dict(
        model_name="scripted",
        adapter_name="fixture",
        thresholds={"anchor": 0.8, "citation": 0.6},
        context_ceiling=32000,
        prompt_version="reviewer_v1",
        label_snapshot_id="deadbeefdeadbeef",
    )
    base.update(overrides)
    return RunConfig(**base)


# --- config hash -----------------------------------------------------------


def test_identical_config_gives_identical_hash():
    assert make_config().config_hash == make_config().config_hash


def test_hash_ignores_dict_insertion_order():
    """Ordering dependence would make the hash a function of how it was built."""
    a = make_config(thresholds={"anchor": 0.8, "citation": 0.6})
    b = make_config(thresholds={"citation": 0.6, "anchor": 0.8})
    assert a.config_hash == b.config_hash


@pytest.mark.parametrize(
    "override",
    [
        {"model_name": "gpt-5.2"},
        {"adapter_name": "noesis"},
        {"thresholds": {"anchor": 0.81, "citation": 0.6}},
        {"context_ceiling": 64000},
        {"prompt_version": "reviewer_v2"},
        {"label_snapshot_id": "0000000000000000"},
        {"extra": {"workers": 3}},
    ],
)
def test_any_config_change_changes_the_hash(override):
    assert make_config(**override).config_hash != make_config().config_hash


def test_hash_is_stable_across_processes():
    """No ``hash()`` anywhere: a salted digest would break every trend line."""
    import os
    import subprocess
    import sys

    code = (
        "from eval.report import RunConfig;"
        "print(RunConfig('m','a',{'b':1.0},10,'p','s').config_hash)"
    )
    seen = set()
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        seen.add(out.stdout.strip())
    assert len(seen) == 1


# --- append-only sink ------------------------------------------------------


def test_same_config_twice_appends_two_rows_under_one_hash(tmp_path):
    sink = ResultSink(tmp_path / "results.jsonl")
    config = make_config()
    sink.append(RunRecord("run-1", config, [Metric("quality", 0.5, 10)]))
    sink.append(RunRecord("run-2", config, [Metric("quality", 0.6, 10)]))

    board = sink.board()
    assert board.hashes() == [config.config_hash]
    assert [r.run_id for r in board.group(config.config_hash)] == ["run-1", "run-2"]
    assert sink.path.read_text(encoding="utf-8").count("\n") == 2


def test_changed_config_lands_in_a_separate_group(tmp_path):
    sink = ResultSink(tmp_path / "results.jsonl")
    sink.append(RunRecord("run-1", make_config(), [Metric("quality", 0.5, 10)]))
    sink.append(
        RunRecord("run-2", make_config(context_ceiling=64000), [Metric("quality", 0.9, 10)])
    )
    assert len(sink.board().hashes()) == 2


def test_trend_takes_one_hash_and_there_is_no_cross_hash_diff(tmp_path):
    sink = ResultSink(tmp_path / "results.jsonl")
    config = make_config()
    sink.append(RunRecord("run-1", config, [Metric("quality", 0.5, 10)]))
    sink.append(RunRecord("run-2", config, [Metric("quality", 0.7, 10)]))
    board = sink.board()

    trend = board.trend(config.config_hash, "quality")
    assert [m.value for m in trend] == [0.5, 0.7]

    # Rule 5: no method exists that differences two hashes.
    for banned in ("diff", "compare", "delta", "subtract"):
        assert not any(banned in name for name in dir(Board))


# --- n is mandatory --------------------------------------------------------


def test_metric_without_n_raises():
    with pytest.raises(MissingSampleSize):
        Metric(name="quality", value=0.5, n=None)  # type: ignore[arg-type]


def test_metric_from_dict_without_n_raises():
    with pytest.raises(MissingSampleSize):
        Metric.from_dict({"name": "quality", "value": 0.5})


def test_metric_always_renders_its_n():
    assert "(n=10)" in Metric("quality", 0.5, 10).render()
    assert "n=0" in Metric("quality", None, 0).render()


# --- cost is a lower bound -------------------------------------------------


def test_unpriced_call_flips_the_lower_bound_flag(tmp_path):
    priced = Usage(input_tokens=100, output_tokens=10, cost_usd=0.01)
    unpriced = Usage(input_tokens=50, output_tokens=5, cost_usd=0.0, priced=False)

    clean = cost_from_usages([priced, priced])
    assert clean.is_lower_bound is False
    assert clean.render() == "$0.0200"

    dirty = cost_from_usages([priced, unpriced])
    assert dirty.is_lower_bound is True
    assert dirty.render().startswith(">= $0.0100")
    assert "1 unpriced call" in dirty.render()

    sink = ResultSink(tmp_path / "results.jsonl")
    sink.append(RunRecord("run-1", make_config(), [Metric("quality", 0.5, 3)], cost=dirty))
    loaded = sink.board().group(make_config().config_hash)[0]
    assert loaded.cost.is_lower_bound is True
    assert ">= $0.0100" in to_markdown(sink.board())


def test_lower_bound_metric_renders_with_ge():
    assert Metric("cost_per_finding", 0.02, 5, "usd", lower_bound=True).render().startswith(">=")


# --- markdown --------------------------------------------------------------


def _populated_sink(tmp_path) -> ResultSink:
    sink = ResultSink(tmp_path / "results.jsonl")
    sink.append(
        RunRecord(
            "run-1",
            make_config(),
            [Metric("quality", 0.5, 61), Metric("wasted_call_rate", 0.25, 40)],
            cost=cost_from_usages([Usage(input_tokens=10, cost_usd=0.01)]),
        )
    )
    sink.append(RunRecord("run-2", make_config(model_name="gpt-5.2"), [Metric("quality", 0.6, 61)]))
    return sink


def test_to_markdown_is_byte_identical_across_calls(tmp_path):
    sink = _populated_sink(tmp_path)
    first = to_markdown(sink.board())
    second = to_markdown(ResultSink(sink.path).board())
    assert first == second


def test_to_markdown_has_no_timestamp(tmp_path):
    """A clock in the output would make every no-op regeneration a diff."""
    import re

    text = to_markdown(_populated_sink(tmp_path).board()).lower()
    assert "generated on" not in text
    assert "timestamp" not in text
    assert not re.search(r"\d{4}-\d{2}-\d{2}", text)  # ISO date
    assert not re.search(r"\d{2}:\d{2}:\d{2}", text)  # wall clock
    assert "utc" not in text


def test_to_markdown_reports_every_n(tmp_path):
    text = to_markdown(_populated_sink(tmp_path).board())
    assert "(n=61)" in text and "(n=40)" in text


# --- malformed lines -------------------------------------------------------


def test_malformed_trailing_line_is_counted_not_dropped(tmp_path):
    sink = ResultSink(tmp_path / "results.jsonl")
    sink.append(RunRecord("run-1", make_config(), [Metric("quality", 0.5, 10)]))
    with sink.path.open("a", encoding="utf-8") as handle:
        handle.write('{"run_id": "run-2", "config": {"model_na')  # killed mid-write

    read = sink.read()
    assert len(read.records) == 1
    assert read.skipped == 1
    assert read.lines == 2
    assert "not JSON" in read.skip_reasons[0][1]
    assert "skipped" in to_markdown(Board(read)).lower()


def test_record_with_an_n_less_metric_is_skipped_not_silently_loaded(tmp_path):
    sink = ResultSink(tmp_path / "results.jsonl")
    with sink.path.open("w", encoding="utf-8") as handle:
        handle.write('{"run_id":"bad","config":{},"metrics":[{"name":"q","value":0.5}]}\n')
    read = sink.read()
    assert read.records == []
    assert read.skipped == 1


def test_absent_sink_reads_empty(tmp_path):
    read = ResultSink(tmp_path / "nope.jsonl").read()
    assert read.present is False and read.records == [] and read.skipped == 0
