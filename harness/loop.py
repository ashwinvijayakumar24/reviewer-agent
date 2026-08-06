"""The ReAct loop: think, call a tool, read the observation, decide again.

What makes this an agent rather than a workflow is one property, and it is
worth naming precisely because the baseline it is compared against does not
have it: **nothing in this file knows which tool should be called, or when, or
how many times.** There is no ordering, no phase, no "first search then read".
The loop offers the whole catalogue on every turn and executes whatever comes
back. Every other line here exists to stop that freedom from becoming an
unbounded bill.

Those stopping conditions are the substance:

- a **step budget** that is observed binding, not merely configured;
- **three separately-reported loop patterns**, because "repeated itself",
  "kept getting nothing" and "ping-ponged between two tools" have different
  causes and different fixes;
- **error recovery** that hands the model the ``ToolError`` message verbatim.
  Those messages were written to be read by a model choosing its next action;
  wrapping one in a traceback would replace a usable prompt with noise;
- a **spend guard** that terminates cleanly and keeps the partial trace.

Two seams are deliberately left open for the other halves of the harness:
``ToolboxPort`` (implemented in ``harness/tools/``) and ``ContextPort``
(implemented in ``harness/context.py``). Both are declared here, as small as
they can be defended, because the loop is the consumer and the consumer should
own the interface.
"""

from __future__ import annotations

import dataclasses
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable

from harness.model import BudgetExceeded, ModelPort, ModelResponse, SpendGuard, ToolCall
from harness.ports import ToolError
from harness.trace import BindKind, RunTrace, StepRecord, TerminationReason, ToolCallRecord

# ---------------------------------------------------------------------------
# Seams
# ---------------------------------------------------------------------------


@runtime_checkable
class ToolboxPort(Protocol):
    """The tool layer, as the loop needs it. Two methods, no more.

    ``catalogue`` returns provider-shaped tool schemas and ``invoke`` executes
    one call. Everything else a tool layer does -- argument validation, response
    trimming, mapping a name onto a ``Domain`` port -- is its own business, and
    keeping it out of this Protocol is what lets the tool layer change without
    touching the loop.

    ``invoke`` raises ``ToolError`` for anything the model should read and adapt
    to. It may return any JSON-renderable value; a value that is not renderable
    is treated as a malformed result and fed back as an error rather than
    crashing the run.
    """

    def catalogue(self) -> list[dict[str, Any]]:
        ...

    def invoke(self, call: ToolCall) -> Any:
        ...


@runtime_checkable
class ContextPort(Protocol):
    """The context manager, as the loop needs it. Four methods.

    The loop owns *when* context work happens and the context manager owns
    *what* it does. That split is the reason compaction can be measured: the
    loop asks ``should_compact()`` at a known point every step and writes a bind
    event when it fires, so the compaction rate is a property of the log rather
    than a claim about the implementation.

    Message shapes the loop emits through ``observe``:

    - ``{"role": "assistant", "content": str, "tool_calls": list[dict]}``
    - ``{"role": "tool", "name": str, "call_id": str, "content": str}``

    ``compact()`` reports whether it managed to free anything: any truthy value
    (``True``, or a record object) means it did, and a falsy one means the
    history cannot be reduced further. The loop turns that into ``CONTEXT_LIMIT``
    termination -- an honest stop, rather than a silent truncation that would
    change what the run saw without changing what it reported. **It must signal
    failure by returning falsy, not by raising**; an exception out of ``compact``
    is a harness bug and is allowed to propagate as one.
    """

    def messages(self) -> list[dict[str, Any]]:
        ...

    def observe(self, message: dict[str, Any]) -> None:
        ...

    def should_compact(self) -> bool:
        ...

    def compact(self) -> object:
        ...


class PassthroughContext:
    """A context manager that never compacts.

    Exists so the loop is testable before ``harness/context.py`` lands, and so
    the benchmark has a no-compaction control arm. It is not a placeholder to be
    deleted: "the same loop with compaction off" is the comparison that tells
    you whether compaction helped.
    """

    def __init__(self, system: str = "", task: str = "") -> None:
        self._messages: list[dict[str, Any]] = []
        if system:
            self._messages.append({"role": "system", "content": system})
        if task:
            self._messages.append({"role": "user", "content": task})

    def messages(self) -> list[dict[str, Any]]:
        return list(self._messages)

    def observe(self, message: dict[str, Any]) -> None:
        self._messages.append(message)

    def should_compact(self) -> bool:
        return False

    def compact(self) -> bool:
        return False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopConfig:
    """Thresholds, all of them defaults that a benchmark may vary.

    The loop-detection thresholds are separate numbers rather than one
    sensitivity dial because they trade off against different legitimate
    behaviours: re-reading page 2 of a section is fine, three identical searches
    is not, and a search/verify alternation is normal until it has run six
    turns without producing anything.
    """

    max_steps: int = 12
    repeat_threshold: int = 3
    """Identical call signatures in a row before the run is called stuck."""

    no_result_threshold: int = 3
    """Consecutive empty results before the run is called stuck."""

    oscillation_cycles: int = 3
    """A,B repeated this many times (2x this many calls) counts as oscillation.
    Two cycles would flag the extremely common search-then-verify rhythm."""

    max_consecutive_error_steps: int = 3
    """Steps in a row where every tool call failed, before ``ERROR_FATAL``."""


# ---------------------------------------------------------------------------
# Observation rendering
# ---------------------------------------------------------------------------

class _Malformed(Exception):
    """A tool returned something that cannot be put in front of a model."""


def _render(result: Any) -> str:
    """Turn a tool result into observation text, or refuse.

    Strings pass through unquoted; dataclasses (every return type in
    ``ports.py`` is one) and containers of them go through JSON. Anything else
    raises ``_Malformed`` and becomes an error observation, because a result
    the harness cannot serialise is a result the model was never going to be
    able to read either.
    """
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, default=_json_default, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise _Malformed(str(exc)) from exc


def _json_default(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    raise TypeError(f"{type(obj).__name__} is not JSON-renderable")


#: What a successful call carrying no information is rendered as. Module-level
#: rather than inline at its one former call site because a second transport
#: (``mcp_server``) now surfaces tool results too, and two hand-copied phrasings
#: of "nothing came back" would be two different observations for the model to
#: learn from -- the exact thing the empty-result channel exists to prevent.
NO_RESULTS_TEMPLATE = "{name} returned no results for these arguments."


def _is_empty(result: Any) -> bool:
    """No-result, distinct from failure. ``0`` and ``False`` are results."""
    if result is None:
        return True
    if isinstance(result, (str, bytes, list, tuple, dict, set)):
        return len(result) == 0
    return False


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


@dataclass
class _State:
    """Mutable bookkeeping for one run. Kept off the module surface."""

    signatures: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    consecutive_empty: int = 0
    consecutive_error_steps: int = 0
    down_tools: set[str] = field(default_factory=set)


def run(
    *,
    model: ModelPort,
    toolbox: ToolboxPort,
    context: ContextPort | None = None,
    config: LoopConfig | None = None,
    spend_guard: SpendGuard | None = None,
    domain_name: str = "unnamed",
    run_id: str | None = None,
    trace: RunTrace | None = None,
) -> RunTrace:
    """Run the agent to termination and return its trace.

    Never raises for anything the agent did -- a blown budget, a dead tool, a
    stuck model are all *results*, and each returns a trace carrying the reason.
    An exception escaping here means the harness itself is broken, which is a
    different thing and should not be confusable with agent misbehaviour.

    ``trace`` lets the caller own the object instead of receiving it at the end.
    That matters for anything that *interrupts* a run rather than finishing it:
    the approval gate suspends mid-flight for a human decision, and the record
    of the steps taken before the pause is otherwise a local that dies with the
    frame. The gate was recovering it by reaching into the unwound stack and
    matching ``__code__`` identity -- correct, but a hack it should not have
    needed. One optional parameter is strictly more general than an
    approval-specific callback, and it costs two lines.
    """
    cfg = config or LoopConfig()
    ctx = context if context is not None else PassthroughContext()
    if trace is not None and run_id is not None and trace.run_id != run_id:
        # Preferring one silently would let the run id in the results sink
        # disagree with the run id in the trace, which is unrecoverable after
        # the fact -- and identity drift between two records of the same thing
        # has already cost this project one published result.
        raise ValueError(
            f"run_id={run_id!r} conflicts with the supplied trace's "
            f"run_id={trace.run_id!r}; pass one or the other, not both"
        )
    if trace is None:
        trace = RunTrace(
            run_id=run_id or uuid.uuid4().hex[:12],
            domain=domain_name,
            model=getattr(model, "name", "unknown"),
        )
    state = _State()
    started = time.perf_counter()

    try:
        _drive(model, toolbox, ctx, cfg, spend_guard, trace, state)
    except BudgetExceeded as exc:
        # The partial trace is the whole point of catching this here.
        trace.record_bind(BindKind.SPEND_GUARD, trace.total_steps, "spend_guard", str(exc))
        trace.termination = TerminationReason.SPEND_BUDGET
    trace.wall_time_s = time.perf_counter() - started
    return trace


def _drive(
    model: ModelPort,
    toolbox: ToolboxPort,
    ctx: ContextPort,
    cfg: LoopConfig,
    guard: SpendGuard | None,
    trace: RunTrace,
    state: _State,
) -> None:
    for step_index in range(cfg.max_steps + 1):
        if step_index >= cfg.max_steps:
            trace.record_bind(
                BindKind.STEP_BUDGET,
                step_index,
                "max_steps",
                f"budget of {cfg.max_steps} steps exhausted",
            )
            trace.termination = TerminationReason.STEP_BUDGET
            return

        if ctx.should_compact():
            if not ctx.compact():
                trace.termination = TerminationReason.CONTEXT_LIMIT
                return
            trace.record_bind(BindKind.CONTEXT_COMPACTION, step_index, "context")

        if guard is not None:
            guard.check()
        step_started = time.perf_counter()
        response = model.complete(ctx.messages(), toolbox.catalogue())
        if guard is not None:
            guard.record(response.usage)

        step = StepRecord(
            index=step_index,
            text=response.text,
            finish_reason=response.finish_reason,
            usage=response.usage,
        )
        trace.steps.append(step)
        ctx.observe(_assistant_message(response))

        if not response.wants_tools:
            trace.final_text = response.text
            # "done" and "cut off mid-sentence" are not the same outcome.
            trace.termination = (
                TerminationReason.MODEL_LENGTH
                if response.finish_reason == "length"
                else TerminationReason.MODEL_DONE
            )
            step.wall_time_s = time.perf_counter() - step_started
            return

        for call in response.tool_calls:
            state.signatures.append(call.signature())
            state.names.append(call.name)

        stuck = _detect_repetition(state, cfg)
        if stuck is not None:
            kind, subject, detail = stuck
            trace.record_bind(kind, step_index, subject, detail)
            trace.termination = TerminationReason.LOOP_DETECTED
            step.wall_time_s = time.perf_counter() - step_started
            return

        failures = 0
        for call in response.tool_calls:
            record = _execute(call, toolbox, trace, state, step_index)
            step.tool_calls.append(record)
            ctx.observe(
                {
                    "role": "tool",
                    "name": call.name,
                    "call_id": call.call_id,
                    "content": record.observation,
                }
            )
            if not record.ok:
                failures += 1
            state.consecutive_empty = state.consecutive_empty + 1 if record.empty else 0

        state.consecutive_error_steps = (
            state.consecutive_error_steps + 1 if failures == len(step.tool_calls) else 0
        )
        step.wall_time_s = time.perf_counter() - step_started

        if (
            cfg.max_consecutive_error_steps > 0
            and state.consecutive_error_steps >= cfg.max_consecutive_error_steps
        ):
            trace.record_bind(
                BindKind.ERROR_RECOVERY,
                step_index,
                "error_fatal",
                f"{state.consecutive_error_steps} consecutive all-failing steps",
            )
            trace.termination = TerminationReason.ERROR_FATAL
            return

        if cfg.no_result_threshold > 0 and state.consecutive_empty >= cfg.no_result_threshold:
            trace.record_bind(
                BindKind.LOOP_NO_RESULT,
                step_index,
                "no_result",
                f"{state.consecutive_empty} consecutive empty results",
            )
            trace.termination = TerminationReason.LOOP_DETECTED
            return

        if guard is not None:
            guard.check()


def _assistant_message(response: ModelResponse) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": response.text,
        "tool_calls": [
            {"name": c.name, "arguments": c.arguments, "call_id": c.call_id}
            for c in response.tool_calls
        ],
    }


def _execute(
    call: ToolCall,
    toolbox: ToolboxPort,
    trace: RunTrace,
    state: _State,
    step_index: int,
) -> ToolCallRecord:
    """One tool call, with every failure mode turned into an observation.

    The three failure modes are kept distinguishable in the record -- raised,
    empty, malformed -- because they need different model behaviour and a
    single ``ok=False`` would make the error-recovery rate uninterpretable.
    """
    if call.name in state.down_tools:
        # A structurally-down capability is not offered a second chance. The
        # model is told, rather than being allowed to burn the budget on it.
        message = (
            f"{call.name} is unavailable for the rest of this run and will not be "
            f"called again. Use a different capability."
        )
        trace.record_bind(BindKind.NON_RETRYABLE_TOOL, step_index, call.name, "call suppressed")
        return ToolCallRecord(
            name=call.name,
            arguments=call.arguments,
            signature=call.signature(),
            ok=False,
            observation=message,
            error=message,
            retryable=False,
        )

    started = time.perf_counter()
    try:
        result = toolbox.invoke(call)
    except ToolError as exc:
        elapsed = time.perf_counter() - started
        if not exc.retryable:
            state.down_tools.add(call.name)
            trace.record_bind(
                BindKind.NON_RETRYABLE_TOOL, step_index, call.name, "marked down"
            )
        trace.record_bind(BindKind.ERROR_RECOVERY, step_index, call.name, "tool raised")
        # Verbatim. The message was written for a model to act on.
        return ToolCallRecord(
            name=call.name,
            arguments=call.arguments,
            signature=call.signature(),
            ok=False,
            observation=str(exc),
            error=str(exc),
            retryable=exc.retryable,
            wall_time_s=elapsed,
        )

    elapsed = time.perf_counter() - started
    try:
        rendered = _render(result)
    except _Malformed as exc:
        message = (
            f"{call.name} returned a result this harness could not read ({exc}). "
            f"Treat it as unavailable and try a different call."
        )
        trace.record_bind(BindKind.ERROR_RECOVERY, step_index, call.name, "malformed result")
        return ToolCallRecord(
            name=call.name,
            arguments=call.arguments,
            signature=call.signature(),
            ok=False,
            observation=message,
            error=message,
            retryable=True,
            wall_time_s=elapsed,
        )

    empty = _is_empty(result)
    if empty:
        # An empty result is a success carrying no information. Saying so beats
        # showing the model an empty list and hoping it infers the same thing.
        rendered = NO_RESULTS_TEMPLATE.format(name=call.name)
    return ToolCallRecord(
        name=call.name,
        arguments=call.arguments,
        signature=call.signature(),
        ok=True,
        empty=empty,
        observation=rendered,
        wall_time_s=elapsed,
    )


def _detect_repetition(
    state: _State, cfg: LoopConfig
) -> tuple[BindKind, str, str] | None:
    """The two patterns visible before a tool has been run.

    Checked pre-execution on purpose: the whole value of catching an identical
    third call is not paying for it.
    """
    sigs = state.signatures
    n = cfg.repeat_threshold
    if n > 0 and len(sigs) >= n and len(set(sigs[-n:])) == 1:
        return (
            BindKind.LOOP_REPEATED_CALL,
            sigs[-1],
            f"{n} identical calls in a row",
        )

    names = state.names
    span = 2 * cfg.oscillation_cycles
    if cfg.oscillation_cycles > 0 and len(names) >= span:
        window = names[-span:]
        a, b = window[0], window[1]
        if a != b and window == [a, b] * cfg.oscillation_cycles:
            return (
                BindKind.LOOP_OSCILLATION,
                f"{a}<->{b}",
                f"{cfg.oscillation_cycles} alternating cycles",
            )
    return None


__all__ = [
    "NO_RESULTS_TEMPLATE",
    "ContextPort",
    "LoopConfig",
    "PassthroughContext",
    "ToolboxPort",
    "run",
]
