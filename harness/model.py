"""The model boundary, and a deterministic stub that stands in for it.

Two reasons this is a port like the domain ports, rather than a direct SDK call
in the loop:

1. **Every loop behaviour worth testing is a behaviour under an adversarial
   model.** Loop detection needs a model that repeats itself; step-budget
   binding needs one that never stops; error recovery needs one that reacts to
   a broken tool. Scripting that with a real model is slow, expensive and
   flaky. ``ScriptedModel`` makes each of those a fast, exact unit test.

2. **The variance problem is already known.** In the companion project,
   ``temperature`` is silently stripped for every ``gpt-5.2*`` model and no seed
   exists anywhere, which put quality CV at 95% over five identical replays. A
   harness whose control-flow tests inherit that variance cannot tell a
   regression from noise. Control flow is tested against the stub; only quality
   is measured against the real model, and always with its ``n``.

``usage`` is returned on every call, not inferred later. The same companion
project lost an unrecoverable amount of spend accounting by attributing cost
after the fact.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class Usage:
    """Token accounting for one call.

    ``cached_input_tokens`` is separate because prefix caching changes the price
    of a token, and a cost figure that ignores it is wrong in the direction that
    flatters you.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float = 0.0
    priced: bool = True
    """False when the model or its price was unknown. Any run containing an
    unpriced call reports its cost with ``>=``, never as an equality."""

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            priced=self.priced and other.priced,
        )


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    call_id: str = ""

    def signature(self) -> str:
        """Stable identity used by loop detection.

        Arguments are sorted so that ``{"q": "x", "k": 5}`` and
        ``{"k": 5, "q": "x"}`` are recognised as the same call. Without this,
        repetition detection misses the most common form of repetition.
        """
        return f"{self.name}({json.dumps(self.arguments, sort_keys=True)})"


@dataclass(frozen=True)
class ModelResponse:
    """One assistant turn: some text, and zero or more tool calls.

    ``finish_reason`` is carried through untouched. "the model stopped because
    it was done" and "the model stopped because it hit a length limit" must
    never collapse into the same termination reason, and they will if the loop
    only inspects whether tool calls are present.
    """

    text: str = ""
    tool_calls: Sequence[ToolCall] = field(default_factory=tuple)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


@runtime_checkable
class ModelPort(Protocol):
    """A single completion, given a message history and a tool catalogue."""

    name: str

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> ModelResponse:
        ...


class ScriptedModel:
    """A model that replays a fixed list of responses.

    The point of the harness's control-flow tests. Construct one whose script
    calls the same tool six times and loop detection is testable in three lines,
    deterministically, for free.

    When the script runs out, behaviour is governed by ``on_exhausted``:

    - ``"stop"`` (default) returns a terminal response, modelling a well-behaved
      model that finishes;
    - ``"repeat"`` replays the final entry forever, modelling the pathological
      case the step budget exists to contain. A budget that is never observed
      binding is decoration, and this is how it gets observed.
    """

    def __init__(
        self,
        script: Sequence[ModelResponse],
        *,
        name: str = "scripted",
        on_exhausted: str = "stop",
    ) -> None:
        if on_exhausted not in {"stop", "repeat"}:
            raise ValueError("on_exhausted must be 'stop' or 'repeat'")
        self._script = list(script)
        self._index = 0
        self.name = name
        self.on_exhausted = on_exhausted
        self.calls: list[tuple[Sequence[dict[str, Any]], Sequence[dict[str, Any]]]] = []

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> ModelResponse:
        self.calls.append((list(messages), list(tools)))
        if self._index < len(self._script):
            response = self._script[self._index]
            self._index += 1
            return response
        if self.on_exhausted == "repeat" and self._script:
            return self._script[-1]
        return ModelResponse(text="Done.", finish_reason="stop")

    @property
    def call_count(self) -> int:
        return len(self.calls)


class CallableModel:
    """Adapts a plain function into a ``ModelPort``.

    For the tests where the response has to depend on what the loop has said so
    far -- error recovery, mainly, where the model must produce a *different*
    call after seeing a tool error. A static script cannot express that, and
    faking it would test the loop against a model that ignores its own
    observations, which is the opposite of the property under test.
    """

    def __init__(
        self,
        fn: Callable[[Sequence[dict[str, Any]], Sequence[dict[str, Any]]], ModelResponse],
        *,
        name: str = "callable",
    ) -> None:
        self._fn = fn
        self.name = name
        self.call_count = 0

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> ModelResponse:
        self.call_count += 1
        return self._fn(messages, tools)


class BudgetExceeded(RuntimeError):
    """Raised when a run would cross its spend ceiling.

    Loud on purpose. The alternative -- truncating the run and reporting what it
    got -- silently changes the ``n`` behind every number the run produces.
    """


@dataclass
class SpendGuard:
    """A hard ceiling, checked before each call and after each response.

    ``max_usd`` mirrors the per-track ceilings in the companion project's spend
    ledger; ``max_calls`` catches a runaway loop whose individual calls are too
    cheap to trip the dollar ceiling.
    """

    max_usd: float
    max_calls: int = 1000
    spent_usd: float = 0.0
    calls: int = 0

    def check(self) -> None:
        if self.spent_usd >= self.max_usd:
            raise BudgetExceeded(
                f"spend ceiling reached: ${self.spent_usd:.4f} of ${self.max_usd:.2f}"
            )
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"call ceiling reached: {self.calls} of {self.max_calls}")

    def record(self, usage: Usage) -> None:
        self.spent_usd += usage.cost_usd
        self.calls += 1
