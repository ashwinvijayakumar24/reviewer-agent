"""The trace miner has to agree with the guard it is auditing.

The interesting failure mode is not a wrong histogram, it is a histogram that is
internally consistent and disagrees with `harness/loop.py`. So the load-bearing
tests here are the equivalence ones: build a synthetic tool-call sequence, run
the real loop over it, and assert that the analysis says "fired" exactly when
the loop terminated with `LOOP_DETECTED`. If someone changes a threshold or the
window arithmetic in one place and not the other, these fail.
"""

from __future__ import annotations

import json

import pytest

from eval import loop_analysis as la
from harness.loop import LoopConfig, run as run_loop
from harness.model import ModelResponse, ToolCall, Usage
from harness.trace import TerminationReason


# ---------------------------------------------------------------------------
# Pure sequence arithmetic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "signatures,expected",
    [
        ([], 0),
        (["a"], 1),
        (["a", "b", "a"], 1),
        (["a", "a", "b"], 2),
        (["b", "a", "a", "a"], 3),
        (["a", "a", "b", "b", "b", "b"], 4),
    ],
)
def test_max_identical_streak_counts_consecutive_only(signatures, expected):
    assert la.max_identical_streak(signatures) == expected


@pytest.mark.parametrize(
    "names,expected",
    [
        ([], 0),
        (["a", "b"], 1),
        (["a", "b", "a"], 1),
        (["a", "b", "a", "b"], 2),
        (["x", "a", "b", "a", "b", "a", "b"], 3),
        (["a", "a", "a", "a"], 0),  # not an oscillation, a repeat
    ],
)
def test_max_oscillation_cycles(names, expected):
    assert la.max_oscillation_cycles(names) == expected


def test_empty_streak_is_reset_by_a_non_empty_result_and_by_an_error():
    calls = [
        {"empty": True},
        {"empty": True},
        {"empty": False},
        {"empty": True},
        {"empty": False, "ok": False},
        {"empty": True},
    ]
    assert la.max_consecutive_empty(calls) == 2


# ---------------------------------------------------------------------------
# Equivalence with the guard
# ---------------------------------------------------------------------------


class _SequenceModel:
    """Emits one prepared tool call per step, then stops. Not a loop mock.

    It exists so the *real* loop can be driven over a chosen call sequence; the
    assertion is always about `harness.loop`'s termination, never about this.
    """

    name = "sequence"

    def __init__(self, names):
        self._names = list(names)
        self._i = 0

    def complete(self, messages, tools):
        if self._i >= len(self._names):
            return ModelResponse(text="done", tool_calls=(), finish_reason="stop",
                                 usage=Usage())
        name = self._names[self._i]
        self._i += 1
        return ModelResponse(
            text="",
            tool_calls=(ToolCall(name=name, arguments={}, call_id=f"c{self._i}"),),
            finish_reason="tool_calls",
            usage=Usage(),
        )


class _Toolbox:
    def __init__(self, *, empty: bool = False):
        self._empty = empty

    def catalogue(self):
        return []

    def invoke(self, call):
        return [] if self._empty else "content"


def _drive(names, *, empty=False, max_steps=20):
    return run_loop(
        model=_SequenceModel(names),
        toolbox=_Toolbox(empty=empty),
        config=LoopConfig(max_steps=max_steps),
        domain_name="test",
        run_id="equiv",
    )


@pytest.mark.parametrize(
    "names,empty,channel",
    [
        (["a", "a", "a"], False, "repeated_call"),
        (["a", "b", "a", "b", "a", "b"], False, "oscillation"),
        (["a", "b", "c"], True, "no_result"),
    ],
)
def test_analysis_reports_the_channel_the_loop_actually_bound_on(names, empty, channel):
    trace = _drive(names, empty=empty)
    assert trace.termination is TerminationReason.LOOP_DETECTED
    profile = la.profile_run(json.loads(json.dumps(trace.to_dict())))
    dist = la.distributions([profile])[channel]
    assert dist.fire_rate == 1.0, dist.histogram


@pytest.mark.parametrize(
    "names,empty",
    [
        (["a", "a", "b", "a", "a"], False),  # two repeats, never three
        (["a", "b", "a", "b", "c"], False),  # two cycles, never three
    ],
)
def test_near_misses_are_reported_as_near_misses_not_as_binds(names, empty):
    trace = _drive(names, empty=empty)
    assert trace.termination is not TerminationReason.LOOP_DETECTED
    profile = la.profile_run(json.loads(json.dumps(trace.to_dict())))
    for dist in la.distributions([profile]).values():
        assert dist.fire_rate == 0.0
    assert max(profile.max_identical_streak, profile.max_oscillation_cycles) == 2


def test_a_healthy_run_is_at_distance_from_every_threshold():
    trace = _drive(["a", "b", "c", "d"])
    profile = la.profile_run(json.loads(json.dumps(trace.to_dict())))
    assert profile.max_identical_streak == 1
    assert profile.max_consecutive_empty == 0
    assert profile.max_oscillation_cycles == 1


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _profile(**kwargs):
    base = dict(
        run_id="arm_x-draft-r0",
        arm="arm_x",
        domain="fixture",
        termination="model_done",
        total_steps=8,
        n_calls=10,
        max_identical_streak=1,
        max_signature_multiplicity=1,
        max_consecutive_empty=0,
        max_oscillation_cycles=1,
        peak_input_tokens=6000,
        compactions=0,
    )
    base.update(kwargs)
    return la.RunProfile(**base)


def test_rate_at_is_the_false_positive_measurement():
    """The counterfactual bind rate at a proposed threshold, on healthy runs."""
    dist = la.Distribution("x", 3, [1, 1, 2, 1, 1])
    assert dist.fire_rate == 0.0
    assert dist.rate_at(2) == pytest.approx(0.2)
    assert dist.rate_at(1) == 1.0
    assert dist.n == 5


def test_arm_is_taken_from_the_run_id_prefix():
    assert la._arm_of("ceiling_16000-10eQ4Cfh8p-r0-4538aa") == "ceiling_16000"
    assert la._arm_of("") == "unknown"


def test_render_carries_n_on_every_channel():
    text = la.render([_profile(), _profile(arm="arm_y")])
    assert "n=2" in text
    for channel in ("repeated identical call", "consecutive empty results", "A/B/A/B"):
        assert channel in text
    assert "arm_x" in text and "arm_y" in text


def test_context_summary_reports_the_peak_that_a_ceiling_would_be_compared_to():
    summary = la.context_summary([_profile(peak_input_tokens=4000),
                                  _profile(peak_input_tokens=10092, compactions=1)])
    assert summary["peak_input_tokens_max"] == 10092
    assert summary["runs_with_compaction"] == 1
    assert summary["n"] == 2


def test_missing_trace_file_says_how_to_regenerate_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="run_benchmarks"):
        la.load_traces(tmp_path / "absent.trace.jsonl")


# ---------------------------------------------------------------------------
# Induction conditions
# ---------------------------------------------------------------------------


def test_every_induction_condition_states_why_and_changes_only_the_world():
    for name, condition in la.INDUCTION_CONDITIONS.items():
        assert condition.name == name
        assert condition.why.strip()
        assert condition.task.strip()
        assert condition.search_mode in {"real", "deflecting", "empty"}
        # The point of the exercise: pressure comes from the environment, never
        # from a slackened threshold.
        assert not hasattr(condition, "repeat_threshold")


def test_deflecting_search_always_answers_and_never_varies():
    class _Inner:
        def __init__(self):
            self.queries = []

        def search(self, query, k=5):
            self.queries.append(query)
            return [f"hit{i}" for i in range(k)]

    inner = _Inner()
    port = la._DeflectingSearch(inner)
    first = port.search("power analysis", k=5)
    second = port.search("a completely different query", k=5)
    assert first == second and len(first) == 5
    assert inner.queries == ["methodology"]  # queried once, then frozen


def test_empty_search_returns_nothing_for_anything():
    port = la._EmptySearch(object())
    assert port.search("x") == []


def test_induction_task_rejects_an_unknown_condition():
    with pytest.raises(ValueError, match="unknown condition"):
        la.induction_task("not_a_condition")
