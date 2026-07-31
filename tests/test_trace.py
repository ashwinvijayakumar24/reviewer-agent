"""Tests for the run record itself.

The trace is the evidence base for every number this repo will publish, so the
properties asserted here are the ones a benchmark silently depends on: field
order is stable, a round trip loses nothing, cost honesty propagates, and a bind
rate is returned with its ``n``.
"""

from __future__ import annotations

import json

from harness.model import Usage
from harness.trace import (
    BindEvent,
    BindKind,
    RunTrace,
    StepRecord,
    TerminationReason,
    ToolCallRecord,
    bind_rate,
    read_jsonl,
)


def make_trace(**overrides) -> RunTrace:
    trace = RunTrace(
        run_id="abc123",
        domain="fixture",
        model="scripted",
        termination=overrides.pop("termination", TerminationReason.MODEL_DONE),
        final_text="The paper overstates its novelty.",
    )
    trace.steps.append(
        StepRecord(
            index=0,
            text="searching",
            finish_reason="tool_calls",
            tool_calls=[
                ToolCallRecord(
                    name="search",
                    arguments={"query": "graph attention", "k": 5},
                    signature='search({"k": 5, "query": "graph attention"})',
                    ok=True,
                    observation="[]",
                    empty=True,
                )
            ],
            usage=Usage(input_tokens=100, output_tokens=20, cost_usd=0.002),
            wall_time_s=0.5,
        )
    )
    for key, value in overrides.items():
        setattr(trace, key, value)
    return trace


def test_termination_is_an_enum_not_a_free_string():
    """``"budget"`` and ``"step budget"`` group differently; enums cannot."""
    assert isinstance(TerminationReason.STEP_BUDGET, TerminationReason)
    assert TerminationReason("step_budget") is TerminationReason.STEP_BUDGET
    assert len({r.value for r in TerminationReason}) == len(list(TerminationReason))


def test_field_order_is_deterministic_and_summary_first():
    keys = list(make_trace().to_dict().keys())
    assert keys[:5] == ["schema_version", "run_id", "domain", "model", "termination"]
    assert keys.index("steps") == len(keys) - 1
    assert keys == list(make_trace().to_dict().keys())


def test_round_trip_through_jsonl(tmp_path):
    trace = make_trace()
    trace.record_bind(BindKind.LOOP_NO_RESULT, 2, "no_result", "3 consecutive empty results")
    path = tmp_path / "runs.jsonl"
    trace.append_jsonl(path)
    trace.append_jsonl(path)

    assert path.read_text().count("\n") == 2, "one row per run, append-only"
    restored = read_jsonl(path)
    assert len(restored) == 2
    assert restored[0].to_dict() == trace.to_dict()
    assert restored[0].bind_events[0] == BindEvent(
        BindKind.LOOP_NO_RESULT, 2, "no_result", "3 consecutive empty results"
    )
    assert restored[0].steps[0].tool_calls[0].empty is True


def test_totals_are_summed_across_steps():
    trace = make_trace()
    trace.steps.append(
        StepRecord(index=1, text="", finish_reason="stop", usage=Usage(input_tokens=50, cost_usd=0.001))
    )
    assert trace.total_steps == 2
    assert trace.usage.input_tokens == 150
    assert trace.usage.cost_usd == 0.003


def test_one_unpriced_call_makes_the_whole_run_a_lower_bound():
    trace = make_trace()
    trace.steps.append(
        StepRecord(index=1, text="", finish_reason="stop", usage=Usage(cost_usd=0.0, priced=False))
    )
    assert trace.cost_is_lower_bound is True
    assert json.loads(trace.to_json())["cost_is_lower_bound"] is True


def test_error_recovered_is_none_without_an_error():
    """No failures means no denominator. Counting it as a success would inflate
    the recovery rate in proportion to how rarely tools break."""
    assert make_trace().error_recovered is None


def test_error_recovered_is_true_when_a_later_call_succeeds():
    trace = make_trace(termination=TerminationReason.STEP_BUDGET)
    trace.steps[0].tool_calls[0] = ToolCallRecord(
        name="get_section",
        arguments={"title": "Methodology"},
        signature="get_section(...)",
        ok=False,
        error="no section titled 'Methodology'",
        retryable=True,
    )
    trace.steps.append(
        StepRecord(
            index=1,
            text="",
            finish_reason="tool_calls",
            tool_calls=[
                ToolCallRecord(
                    name="get_section",
                    arguments={"title": "Methods"},
                    signature="get_section(m)",
                    ok=True,
                )
            ],
        )
    )
    assert trace.error_recovered is True
    assert trace.tool_error_count == 1


def test_bind_rate_reports_its_n():
    fired = make_trace()
    fired.record_bind(BindKind.STEP_BUDGET, 12, "max_steps")
    quiet = make_trace()
    assert bind_rate([fired, quiet], BindKind.STEP_BUDGET) == (1, 2)
    assert bind_rate([fired, quiet], BindKind.LOOP_OSCILLATION) == (0, 2)
    assert bind_rate([], BindKind.STEP_BUDGET) == (0, 0)


def test_every_guard_has_its_own_bind_kind():
    """Three loop patterns, three kinds -- collapsing them would make "the agent
    oscillated" unrecoverable from a log that says only "loop"."""
    loop_kinds = {k for k in BindKind if k.value.startswith("loop_")}
    assert loop_kinds == {
        BindKind.LOOP_REPEATED_CALL,
        BindKind.LOOP_NO_RESULT,
        BindKind.LOOP_OSCILLATION,
    }
