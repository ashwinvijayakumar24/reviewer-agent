"""Control-flow tests for the ReAct loop.

Every guard this harness claims to have is asserted here to *fire*, with the
bind event that proves it, and -- for loop detection -- asserted not to fire on
a legitimate sequence. A detector that is only ever tested in the direction
where it triggers is a detector whose false-positive rate is unknown, and an
unknown false-positive rate on a termination condition is a way to lose runs
and call it robustness.

Everything here runs against ``ScriptedModel``/``CallableModel``: no network,
no key, no Noesis checkout, sub-second.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Sequence

import pytest

from harness.loop import ContextPort, LoopConfig, PassthroughContext, ToolboxPort, run
from harness.model import (
    CallableModel,
    ModelResponse,
    ScriptedModel,
    SpendGuard,
    ToolCall,
    Usage,
)
from harness.ports import SearchHit, ToolError
from harness.trace import BindKind, TerminationReason

# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------

TOOL_NAMES = ("search", "get_section", "verify_quote", "check_citation")


class FakeToolbox:
    """A ``ToolboxPort`` driven by one function, so each test names its own
    failure mode without a fixture hierarchy."""

    def __init__(self, fn: Callable[[ToolCall], Any] | None = None) -> None:
        self._fn = fn or (lambda call: [SearchHit("doc_a", "text", 0.9)])
        self.invocations: list[ToolCall] = []

    def catalogue(self) -> list[dict[str, Any]]:
        return [{"type": "function", "name": name} for name in TOOL_NAMES]

    def invoke(self, call: ToolCall) -> Any:
        self.invocations.append(call)
        return self._fn(call)


class ExhaustedContext:
    """A context manager that always wants to compact and always fails to.

    The only way ``CONTEXT_LIMIT`` is reachable, and therefore the only way it
    can be asserted to be reachable.
    """

    def __init__(self) -> None:
        self._messages: list[dict[str, Any]] = []

    def messages(self) -> list[dict[str, Any]]:
        return list(self._messages)

    def observe(self, message: dict[str, Any]) -> None:
        self._messages.append(message)

    def should_compact(self) -> bool:
        return True

    def compact(self) -> bool:
        return False


class CompactingContext(ExhaustedContext):
    """Compacts successfully once, so the compaction bind is observable."""

    def __init__(self) -> None:
        super().__init__()
        self.compactions = 0

    def should_compact(self) -> bool:
        return self.compactions == 0

    def compact(self) -> bool:
        self.compactions += 1
        return True


def call(name: str, **arguments: Any) -> ModelResponse:
    return ModelResponse(
        text=f"calling {name}",
        tool_calls=(ToolCall(name=name, arguments=arguments, call_id=f"c{len(arguments)}"),),
        usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.001),
    )


DONE = ModelResponse(text="Review complete.", finish_reason="stop", usage=Usage(cost_usd=0.001))


def last_tool_observation(messages: Sequence[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "tool":
            return str(message.get("content", ""))
    return ""


# ---------------------------------------------------------------------------
# Protocol conformance of the seams
# ---------------------------------------------------------------------------


def test_doubles_satisfy_the_seams():
    """If these stop conforming, A1's and A3's real implementations are being
    held to an interface the tests no longer describe."""
    assert isinstance(FakeToolbox(), ToolboxPort)
    assert isinstance(PassthroughContext(), ContextPort)
    assert isinstance(ExhaustedContext(), ContextPort)


# ---------------------------------------------------------------------------
# Dynamic tool selection
# ---------------------------------------------------------------------------


def test_the_model_chooses_the_tool_and_the_order():
    """The loop imposes no order: whatever the model asks for is what runs."""
    toolbox = FakeToolbox()
    model = ScriptedModel(
        [
            call("check_citation", claim="c", reference_id="r"),
            call("search", query="graph attention"),
            call("get_section", draft_id="d", title="Methods"),
            DONE,
        ]
    )
    trace = run(model=model, toolbox=toolbox)
    assert [c.name for c in toolbox.invocations] == ["check_citation", "search", "get_section"]
    assert trace.termination is TerminationReason.MODEL_DONE
    assert [t["name"] for t in model.calls[0][1]] == list(TOOL_NAMES)


# ---------------------------------------------------------------------------
# Step budget
# ---------------------------------------------------------------------------


def test_step_budget_binds_and_is_recorded():
    """``on_exhausted="repeat"`` is the pathological model the budget exists for.

    Loop detection is switched off so the budget is what binds; otherwise the
    repeated-call detector would fire first and this test would prove the wrong
    guard.
    """
    model = ScriptedModel([call("search", query="q")], on_exhausted="repeat")
    cfg = LoopConfig(max_steps=4, repeat_threshold=0, oscillation_cycles=0)
    trace = run(model=model, toolbox=FakeToolbox(), config=cfg)

    assert trace.termination is TerminationReason.STEP_BUDGET
    assert trace.total_steps == 4
    binds = trace.binds(BindKind.STEP_BUDGET)
    assert len(binds) == 1 and binds[0].step == 4


def test_step_budget_is_a_distinct_reason_from_the_model_finishing():
    trace = run(model=ScriptedModel([call("search", query="q"), DONE]), toolbox=FakeToolbox())
    assert trace.termination is TerminationReason.MODEL_DONE
    assert not trace.bound(BindKind.STEP_BUDGET)


# ---------------------------------------------------------------------------
# Loop detection -- three patterns, both directions
# ---------------------------------------------------------------------------


def test_identical_repeated_call_is_detected():
    repeated = call("search", query="identical")
    model = ScriptedModel([repeated, repeated, repeated, DONE])
    trace = run(model=model, toolbox=FakeToolbox(), config=LoopConfig(oscillation_cycles=0))

    assert trace.termination is TerminationReason.LOOP_DETECTED
    binds = trace.binds(BindKind.LOOP_REPEATED_CALL)
    assert len(binds) == 1
    assert binds[0].subject == ToolCall("search", {"query": "identical"}).signature()


def test_repeated_call_detection_ignores_argument_order():
    a = ModelResponse(tool_calls=(ToolCall("search", {"query": "x", "k": 5}),))
    b = ModelResponse(tool_calls=(ToolCall("search", {"k": 5, "query": "x"}),))
    trace = run(model=ScriptedModel([a, b, a, DONE]), toolbox=FakeToolbox())
    assert trace.bound(BindKind.LOOP_REPEATED_CALL)


def test_identical_repeat_does_not_fire_on_varied_calls():
    model = ScriptedModel(
        [
            call("search", query="one"),
            call("search", query="two"),
            call("search", query="three"),
            call("search", query="four"),
            DONE,
        ]
    )
    trace = run(model=model, toolbox=FakeToolbox())
    assert trace.termination is TerminationReason.MODEL_DONE
    assert not trace.bound(BindKind.LOOP_REPEATED_CALL)


def test_no_result_repetition_is_detected():
    toolbox = FakeToolbox(lambda c: [])
    model = ScriptedModel(
        [
            call("search", query="a"),
            call("search", query="b"),
            call("search", query="c"),
            DONE,
        ]
    )
    trace = run(model=model, toolbox=toolbox)

    assert trace.termination is TerminationReason.LOOP_DETECTED
    binds = trace.binds(BindKind.LOOP_NO_RESULT)
    assert len(binds) == 1 and binds[0].step == 2
    # An empty result is a success carrying no information, not a failure.
    assert trace.tool_error_count == 0
    assert all(c.empty for c in trace.tool_calls())


def test_no_result_detection_resets_on_a_hit():
    """Two empties then a hit is a normal search session, not a stuck agent."""
    results = [[], [], [SearchHit("doc_a", "t", 0.5)], []]
    toolbox = FakeToolbox(lambda c: results.pop(0))
    model = ScriptedModel([call("search", query=q) for q in "abcd"] + [DONE])
    trace = run(model=model, toolbox=toolbox)

    assert trace.termination is TerminationReason.MODEL_DONE
    assert not trace.bound(BindKind.LOOP_NO_RESULT)


def test_oscillation_between_two_tools_is_detected():
    script = []
    for i in range(3):
        script.append(call("search", query=f"q{i}"))
        script.append(call("verify_quote", quote=f"v{i}"))
    trace = run(model=ScriptedModel(script + [DONE]), toolbox=FakeToolbox())

    assert trace.termination is TerminationReason.LOOP_DETECTED
    binds = trace.binds(BindKind.LOOP_OSCILLATION)
    assert len(binds) == 1 and binds[0].subject == "search<->verify_quote"


def test_oscillation_does_not_fire_on_a_legitimate_alternation():
    """search -> verify -> search -> verify is the normal grounding rhythm and
    must survive. Only a third unbroken cycle counts."""
    script = [
        call("search", query="q0"),
        call("verify_quote", quote="v0"),
        call("search", query="q1"),
        call("verify_quote", quote="v1"),
        call("get_section", draft_id="d", title="Methods"),
        DONE,
    ]
    trace = run(model=ScriptedModel(script), toolbox=FakeToolbox())
    assert trace.termination is TerminationReason.MODEL_DONE
    assert not trace.bound(BindKind.LOOP_OSCILLATION)


def test_no_loop_bind_at_all_on_a_legitimate_run():
    """The composite false-positive check: a plausible review session must
    terminate ``MODEL_DONE`` with an empty bind list."""
    script = [
        call("get_section", draft_id="d", title="Methods"),
        call("search", query="baseline comparison"),
        call("verify_quote", quote="we outperform"),
        call("check_citation", claim="c", reference_id="r"),
        call("get_section", draft_id="d", title="Results"),
        DONE,
    ]
    trace = run(model=ScriptedModel(script), toolbox=FakeToolbox())
    assert trace.termination is TerminationReason.MODEL_DONE
    assert trace.bind_events == []


# ---------------------------------------------------------------------------
# Error recovery -- one test per failure mode, with a model that reacts
# ---------------------------------------------------------------------------


def _reactive_model() -> CallableModel:
    """Calls ``get_section`` with a wrong title, then reacts to whatever came
    back by calling something different, then finishes.

    ``CallableModel`` rather than a script because the property under test is
    that the *observation reached the model*, and a script would pass whether it
    did or not.
    """

    def fn(messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> ModelResponse:
        observation = last_tool_observation(messages)
        if not observation:
            return call("get_section", draft_id="d", title="Methodology")
        if "We train" in observation:
            return DONE
        return call("get_section", draft_id="d", title="Methods")

    return CallableModel(fn)


@pytest.mark.parametrize(
    "behaviour,expect_error_bind",
    [
        ("raises", True),
        ("empty", False),
        ("malformed", True),
    ],
)
def test_the_loop_survives_every_tool_failure_mode(behaviour: str, expect_error_bind: bool):
    class Unrenderable:
        pass

    def invoke(c: ToolCall) -> Any:
        if c.arguments.get("title") == "Methods":
            return {"title": "Methods", "page": 1, "text": "We train on ..."}
        if behaviour == "raises":
            raise ToolError("no section titled 'Methodology'; available titles are Methods, Results")
        if behaviour == "empty":
            return []
        return Unrenderable()

    toolbox = FakeToolbox(invoke)
    trace = run(model=_reactive_model(), toolbox=toolbox, config=LoopConfig(max_steps=6))

    # It continued rather than crashing, and the second call is different.
    assert trace.termination is TerminationReason.MODEL_DONE
    assert len(toolbox.invocations) >= 2
    assert toolbox.invocations[0].signature() != toolbox.invocations[1].signature()
    assert trace.error_recovered is not False
    assert trace.bound(BindKind.ERROR_RECOVERY) is expect_error_bind


def test_the_tool_error_message_reaches_the_model_verbatim():
    """Not a traceback, not a wrapper. The message *is* the prompt."""
    message = "no section titled 'Methodology'; available titles are Methods, Results"
    seen: list[str] = []

    def fn(messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> ModelResponse:
        observation = last_tool_observation(messages)
        if observation:
            seen.append(observation)
            return DONE
        return call("get_section", draft_id="d", title="Methodology")

    def invoke(c: ToolCall) -> Any:
        raise ToolError(message)

    trace = run(model=CallableModel(fn), toolbox=FakeToolbox(invoke))
    assert seen == [message]
    assert "Traceback" not in seen[0]
    record = next(trace.tool_calls())
    assert record.observation == message and record.retryable is True


def test_error_recovered_is_none_when_nothing_failed():
    """A run with no failures must not count toward the recovery rate."""
    trace = run(model=ScriptedModel([call("search", query="q"), DONE]), toolbox=FakeToolbox())
    assert trace.error_recovered is None


def test_non_retryable_tool_is_not_called_again():
    def invoke(c: ToolCall) -> Any:
        if c.name == "check_citation":
            raise ToolError("citation service is unavailable", retryable=False)
        return [SearchHit("doc_a", "t", 0.5)]

    toolbox = FakeToolbox(invoke)
    model = ScriptedModel(
        [
            call("check_citation", claim="c1", reference_id="r1"),
            call("check_citation", claim="c2", reference_id="r2"),
            call("search", query="fallback"),
            DONE,
        ]
    )
    trace = run(model=model, toolbox=toolbox)

    # The second attempt never reaches the toolbox at all.
    assert [c.name for c in toolbox.invocations] == ["check_citation", "search"]
    binds = trace.binds(BindKind.NON_RETRYABLE_TOOL)
    assert [b.detail for b in binds] == ["marked down", "call suppressed"]
    assert trace.termination is TerminationReason.MODEL_DONE
    assert trace.error_recovered is True


def test_persistent_failure_terminates_rather_than_spinning():
    def invoke(c: ToolCall) -> Any:
        raise ToolError("upstream index is rebuilding; try again later")

    model = ScriptedModel([call("search", query=q) for q in "abcdef"] + [DONE])
    trace = run(model=model, toolbox=FakeToolbox(invoke), config=LoopConfig(max_steps=10))

    assert trace.termination is TerminationReason.ERROR_FATAL
    assert trace.total_steps == 3
    assert trace.error_recovered is False


# ---------------------------------------------------------------------------
# Termination reasons -- every member of the enum, reachable and recorded
# ---------------------------------------------------------------------------


def test_model_length_does_not_collapse_into_model_done():
    truncated = ModelResponse(text="The manuscript's main weakness is", finish_reason="length")
    trace = run(model=ScriptedModel([truncated]), toolbox=FakeToolbox())
    assert trace.termination is TerminationReason.MODEL_LENGTH
    assert trace.final_text.endswith("is")


def test_context_limit_when_compaction_cannot_free_anything():
    model = ScriptedModel([call("search", query="q")], on_exhausted="repeat")
    trace = run(model=model, toolbox=FakeToolbox(), context=ExhaustedContext())
    assert trace.termination is TerminationReason.CONTEXT_LIMIT
    assert trace.total_steps == 0


def test_successful_compaction_is_recorded_and_the_run_continues():
    context = CompactingContext()
    trace = run(model=ScriptedModel([call("search", query="q"), DONE]), toolbox=FakeToolbox(), context=context)
    assert trace.termination is TerminationReason.MODEL_DONE
    assert context.compactions == 1
    assert trace.binds(BindKind.CONTEXT_COMPACTION)[0].step == 0


def test_every_termination_reason_is_reachable():
    """Guards against an enum member that exists in the code and never in a log."""
    reached = set()

    reached.add(run(model=ScriptedModel([DONE]), toolbox=FakeToolbox()).termination)
    reached.add(
        run(
            model=ScriptedModel([ModelResponse(text="cut", finish_reason="length")]),
            toolbox=FakeToolbox(),
        ).termination
    )
    reached.add(
        run(
            model=ScriptedModel([call("search", query="q")], on_exhausted="repeat"),
            toolbox=FakeToolbox(),
            config=LoopConfig(max_steps=2, repeat_threshold=0, oscillation_cycles=0),
        ).termination
    )
    reached.add(
        run(
            model=ScriptedModel([call("search", query="q")], on_exhausted="repeat"),
            toolbox=FakeToolbox(),
            spend_guard=SpendGuard(max_usd=0.0015),
        ).termination
    )
    reached.add(
        run(
            model=ScriptedModel([call("search", query="q")], on_exhausted="repeat"),
            toolbox=FakeToolbox(),
        ).termination
    )
    reached.add(
        run(
            model=ScriptedModel([call("search", query="q")], on_exhausted="repeat"),
            toolbox=FakeToolbox(),
            context=ExhaustedContext(),
        ).termination
    )

    def always_fails(c: ToolCall) -> Any:
        raise ToolError("index down")

    reached.add(
        run(
            model=ScriptedModel([call("search", query=q) for q in "abcdef"], on_exhausted="stop"),
            toolbox=FakeToolbox(always_fails),
        ).termination
    )

    # AWAITING_APPROVAL is the one member the loop cannot produce, and that is
    # structural rather than an oversight: the loop runs to termination, and a
    # parked run has not terminated -- it is suspended, in another process,
    # waiting on a human. The approval layer sets it, and tests/test_approval.py
    # owns proving it reaches a real log.
    #
    # Named here rather than subtracted silently, so the guard this test exists
    # for survives: a NEW member that nothing produces still fails, because the
    # exemption is a fixed set of one and not "whatever happens to be missing".
    loop_unreachable = {TerminationReason.AWAITING_APPROVAL}
    assert reached == set(TerminationReason) - loop_unreachable
    assert not (reached & loop_unreachable), "the loop must never park a run itself"


# ---------------------------------------------------------------------------
# Spend guard
# ---------------------------------------------------------------------------


def test_spend_guard_terminates_and_keeps_the_partial_trace():
    guard = SpendGuard(max_usd=0.0025)
    model = ScriptedModel([call("search", query="q")], on_exhausted="repeat")
    trace = run(
        model=model,
        toolbox=FakeToolbox(),
        config=LoopConfig(max_steps=50, repeat_threshold=0, oscillation_cycles=0),
        spend_guard=guard,
    )

    assert trace.termination is TerminationReason.SPEND_BUDGET
    assert trace.total_steps > 0, "a truncated run must still report what it did"
    assert trace.usage.cost_usd == pytest.approx(0.003)
    assert list(trace.tool_calls()), "tool calls made before the ceiling are kept"
    binds = trace.binds(BindKind.SPEND_GUARD)
    assert len(binds) == 1 and "spend ceiling" in binds[0].detail


def test_call_ceiling_also_terminates_cleanly():
    guard = SpendGuard(max_usd=100.0, max_calls=3)
    model = ScriptedModel([call("search", query="q")], on_exhausted="repeat")
    trace = run(
        model=model,
        toolbox=FakeToolbox(),
        config=LoopConfig(max_steps=50, repeat_threshold=0, oscillation_cycles=0),
        spend_guard=guard,
    )
    assert trace.termination is TerminationReason.SPEND_BUDGET
    assert trace.total_steps == 3


def test_unpriced_usage_makes_the_run_cost_a_lower_bound():
    unpriced = ModelResponse(text="done", usage=Usage(input_tokens=10, priced=False))
    trace = run(model=ScriptedModel([unpriced]), toolbox=FakeToolbox())
    assert trace.cost_is_lower_bound is True


# ---------------------------------------------------------------------------
# Trace contents produced by a real run
# ---------------------------------------------------------------------------


def test_a_run_trace_round_trips_through_json():
    def invoke(c: ToolCall) -> Any:
        if c.name == "check_citation":
            raise ToolError("no reference 'r9'; known ids are r1, r2")
        return [SearchHit("doc_a", "t", 0.5)]

    model = ScriptedModel(
        [call("check_citation", claim="c", reference_id="r9"), call("search", query="q"), DONE]
    )
    trace = run(model=model, toolbox=FakeToolbox(invoke), domain_name="fixture")

    from harness.trace import RunTrace

    restored = RunTrace.from_json(trace.to_json())
    assert restored.to_dict() == trace.to_dict()
    assert json.loads(trace.to_json())["domain"] == "fixture"
    assert restored.steps[0].tool_calls[0].error is not None
