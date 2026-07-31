"""Trajectory metrics, checked against hand-computed values on one small trace.

Every expected number below is worked out in the comment above it. If a metric
changes definition, this file should fail loudly rather than quietly agreeing
with whatever the new implementation returns.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.report import Metric
from eval.trajectory import (
    Bind,
    Call,
    ExpectedTrajectory,
    Trace,
    Turn,
    all_metrics,
    cost_per_finding,
    error_recovery_rate,
    load_expected_trajectories,
    loop_detection_trigger_rate,
    step_budget_bind_rate,
    steps_to_completion,
    termination_reason_distribution,
    tokens_per_finding,
    tool_selection_accuracy,
    wasted_call_rate,
)
from harness.model import Usage

REPO_ROOT = Path(__file__).resolve().parent.parent

TRACE_A = Trace(
    draft_id="d1",
    calls=(
        Call(1, "draft.profile", {}, True, "sections: Introduction Experiments Ablation"),
        Call(2, "search", {"query": "attention"}, False, ""),
        Call(2, "search", {"query": "graph attention"}, True, "heterophilous benchmarks discussion"),
        Call(3, "anchor.verify", {"quote": "zzz"}, True, "qwertyuiop unmatched"),
    ),
    turns=(
        Turn(1, "I will start with the structure."),
        Turn(2, "The manuscript has ablation tables."),
        Turn(3, "Writing up."),
    ),
    bind_events=(Bind("loop_detected", 2),),
    final_output="The ablation is missing. heterophilous coverage is thin.",
    termination_reason="stop",
    usages=(Usage(input_tokens=1000, output_tokens=100, cost_usd=0.02),),
    findings=("no ablation", "thin heterophily coverage"),
)

TRACE_B = Trace(
    draft_id="d2",
    calls=(Call(1, "draft.profile", {}, True, "introduction methods"),),
    turns=(Turn(1, "Starting."), Turn(2, "Done.")),
    bind_events=(),
    final_output="methods section is fine",
    termination_reason="step_budget_exhausted",
    usages=(Usage(input_tokens=500, output_tokens=50, cost_usd=0.01, priced=False),),
    findings=("methods are underspecified",),
)

TRACES = (TRACE_A, TRACE_B)


# --- tool selection --------------------------------------------------------

EXPECTED = {
    "d1": ExpectedTrajectory.from_dict(
        {
            "schema": "expected_trajectory_v1",
            "draft_id": "d1",
            "steps": [
                {"step": 1, "expected_tools": ["draft.profile"]},
                {"step": 2, "expected_tools": ["anchor.verify"]},
                {"step": 5, "expected_tools": ["citation.check"]},
            ],
        }
    ),
    "d_never_run": ExpectedTrajectory.from_dict(
        {
            "schema": "expected_trajectory_v1",
            "draft_id": "d_never_run",
            "steps": [{"step": 1, "expected_tools": ["draft.profile"]}],
        }
    ),
}


def test_tool_selection_accuracy():
    """d1: step1 hit, step2 miss (searched), step5 miss (no call). d_never_run
    has no trace and contributes nothing. 1/3 over n=3 labeled steps."""
    metric = tool_selection_accuracy(TRACES, EXPECTED)
    assert metric.n == 3
    assert metric.value == pytest.approx(1 / 3)


def test_tool_selection_accuracy_without_labels_is_n_zero():
    """The metric requires human labels; unlabeled means n=0, not 100%."""
    metric = tool_selection_accuracy(TRACES, {})
    assert metric.n == 0 and metric.value is None


def test_shipped_worked_example_and_template_load():
    labels = load_expected_trajectories(REPO_ROOT / "eval" / "trajectory_labels")
    assert "iclr_2024_graph_attention" in labels
    assert len(labels["iclr_2024_graph_attention"].steps) == 4
    # The template is not a label and must not inflate n.
    assert not any(key.startswith("<") for key in labels)


def test_wrong_schema_is_rejected():
    with pytest.raises(ValueError):
        ExpectedTrajectory.from_dict({"schema": "v0", "draft_id": "d1", "steps": []})


# --- steps -----------------------------------------------------------------


def test_steps_to_completion():
    """A reaches step 3, B reaches step 2. mean 2.5; nearest-rank p50 = 2,
    p95 = 3; n = 2 runs on all three."""
    dist = steps_to_completion(TRACES)
    assert dist.mean.value == pytest.approx(2.5)
    assert dist.p50.value == pytest.approx(2.0)
    assert dist.p95.value == pytest.approx(3.0)
    assert all(m.n == 2 for m in dist.as_tuple())


def test_steps_to_completion_on_no_traces():
    dist = steps_to_completion([])
    assert all(m.value is None and m.n == 0 for m in dist.as_tuple())


# --- wasted calls ----------------------------------------------------------


def test_wasted_call_rate():
    """Four successful calls across both traces. The anchor check at A step 3
    is the only one whose result tokens never reappear later, so 1/4."""
    metric = wasted_call_rate(TRACES)
    assert metric.n == 4
    assert metric.value == pytest.approx(0.25)


def test_wasted_call_rate_ignores_argument_echo():
    """A tool that only parrots its own query back has referenced nothing."""
    trace = Trace(
        draft_id="d",
        calls=(Call(1, "search", {"query": "heterophilous graphs"}, True, "heterophilous graphs"),),
        turns=(Turn(2, "heterophilous graphs are interesting"),),
        final_output="heterophilous graphs",
    )
    metric = wasted_call_rate([trace])
    assert metric.n == 1 and metric.value == pytest.approx(1.0)


def test_wasted_call_rate_excludes_failed_calls():
    trace = Trace(draft_id="d", calls=(Call(1, "search", {"q": "x"}, False, ""),))
    assert wasted_call_rate([trace]).n == 0


# --- errors and binds ------------------------------------------------------


def test_error_recovery_rate():
    """One failed search in A, followed by a successful search. 1/1."""
    metric = error_recovery_rate(TRACES)
    assert metric.n == 1 and metric.value == pytest.approx(1.0)


def test_error_recovery_rate_with_no_failures_is_n_zero():
    metric = error_recovery_rate([TRACE_B])
    assert metric.n == 0 and metric.value is None


def test_unrecovered_failure_counts_against_the_rate():
    trace = Trace(draft_id="d", calls=(Call(1, "search", {}, False, ""),))
    metric = error_recovery_rate([trace])
    assert metric.n == 1 and metric.value == pytest.approx(0.0)


def test_bind_rates_publish_zero():
    """A capability not observed firing is not a capability -- so the step
    budget, which never bound here, reports 0.0 with n=2 rather than nothing."""
    assert loop_detection_trigger_rate(TRACES).value == pytest.approx(0.5)
    budget = step_budget_bind_rate(TRACES)
    assert budget.value == pytest.approx(0.0) and budget.n == 2


def test_termination_reason_distribution():
    dist = termination_reason_distribution(TRACES)
    assert dist.n == 2
    assert dist.get("termination:stop").value == pytest.approx(0.5)
    assert dist.get("termination:step_budget_exhausted").value == pytest.approx(0.5)
    assert sum(m.value for m in dist.metrics) == pytest.approx(1.0)


# --- per finding -----------------------------------------------------------


def test_tokens_per_finding():
    """1000+100+500+50 = 1650 tokens over 3 findings."""
    metric = tokens_per_finding(TRACES)
    assert metric.n == 3
    assert metric.value == pytest.approx(1650 / 3)


def test_cost_per_finding_is_a_lower_bound_when_a_call_is_unpriced():
    """$0.03 over 3 findings, and B's call was unpriced, so the figure is a
    floor and says so."""
    metric = cost_per_finding(TRACES)
    assert metric.n == 3
    assert metric.value == pytest.approx(0.01)
    assert metric.lower_bound is True
    assert metric.render().startswith(">=")


def test_cost_per_finding_is_exact_when_every_call_is_priced():
    assert cost_per_finding([TRACE_A]).lower_bound is False


def test_no_metric_escapes_as_a_bare_float():
    metrics = all_metrics(TRACES, EXPECTED)
    assert metrics and all(isinstance(m, Metric) for m in metrics)
    assert all(isinstance(m.n, int) for m in metrics)


# --- the seam against the real harness trace -------------------------------


def test_from_run_trace_flattens_the_real_harness_trace():
    """The seam is wired, not merely documented.

    ``harness.trace.RunTrace`` nests tool calls inside steps and names the
    observation field differently; this asserts the adapter bridges that, and
    that the loop's three loop-detection kinds all count as loop detection.
    """
    from harness.trace import BindKind, RunTrace, StepRecord, TerminationReason
    from harness.trace import ToolCallRecord as HarnessCall

    from eval.trajectory import from_run_trace

    run = RunTrace(run_id="r1", domain="fixture", model="scripted")
    run.steps.append(
        StepRecord(
            index=1,
            text="Looking at the structure.",
            finish_reason="tool_calls",
            tool_calls=[
                HarnessCall(
                    name="draft.profile",
                    arguments={},
                    signature="draft.profile({})",
                    ok=True,
                    observation="sections: Introduction Ablation",
                )
            ],
            usage=Usage(input_tokens=100, output_tokens=10, cost_usd=0.001),
        )
    )
    run.steps.append(StepRecord(index=2, text="The ablation is thin.", finish_reason="stop"))
    run.record_bind(BindKind.LOOP_OSCILLATION, step=2)
    run.termination = TerminationReason.MODEL_DONE
    run.final_text = "The ablation is thin."

    trace = from_run_trace(run, draft_id="d1", findings=("thin ablation",))

    assert trace.draft_id == "d1"
    assert [c.name for c in trace.calls] == ["draft.profile"]
    assert trace.calls[0].step == 1 and trace.calls[0].result_text.startswith("sections:")
    assert [t.step for t in trace.turns] == [1, 2]
    assert trace.termination_reason == "model_done"

    # LOOP_OSCILLATION is one of three loop kinds and must count as detection.
    assert loop_detection_trigger_rate([trace]).value == pytest.approx(1.0)
    assert step_budget_bind_rate([trace]).value == pytest.approx(0.0)
    assert tokens_per_finding([trace]).value == pytest.approx(110.0)
    assert cost_per_finding([trace]).lower_bound is False
