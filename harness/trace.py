"""The run record: the only evidence any Phase A number is allowed to cite.

The house rule this module exists to serve is *"a capability not observed firing
in the logs is not a capability."* Loop detection, step-budget binding, error
recovery, compaction and the spend guard are each claims, and a claim needs a
row. So every guard writes a :class:`BindEvent` at the step index where it
fired, and the bind *rate* for a benchmark is then a count over these rows
rather than a recollection of what the loop is supposed to do.

Three specific design choices, each of which is a correction of a mistake made
in the companion project:

- **Termination is an enum, not a string.** ``"budget"`` and ``"step budget"``
  aggregate to two different things in a group-by, and nobody notices until the
  numbers are already in a README.
- **Cost carries its own honesty flag.** ``Usage.priced`` propagates to
  ``cost_is_lower_bound``; a trace containing one unpriced call renders its
  total with ``>=`` forever after. There is no path by which an underestimate
  gets reported as an equality.
- **The trace survives its run.** Spend-guard and error terminations return a
  trace of what happened up to that point. Losing the partial trace of a run
  that blew its budget destroys exactly the record you most wanted.

Serialisation is one JSON object per run, one line, fixed field order, so
``jq`` and ``sort``/``diff`` behave and two traces of identical runs are
byte-identical apart from timings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator

from harness.model import Usage


class TerminationReason(str, Enum):
    """Why a run stopped. Exhaustive, and recorded on every run.

    ``MODEL_DONE`` and ``MODEL_LENGTH`` are separate on purpose: a model that
    finished and a model that was cut off mid-sentence both arrive at the loop
    as "a response with no tool calls", and collapsing them would report
    truncation as success. ``ModelResponse.finish_reason`` is what tells them
    apart, so it is what the loop inspects.
    """

    MODEL_DONE = "model_done"
    MODEL_LENGTH = "model_length"
    STEP_BUDGET = "step_budget"
    SPEND_BUDGET = "spend_budget"
    LOOP_DETECTED = "loop_detected"
    CONTEXT_LIMIT = "context_limit"
    ERROR_FATAL = "error_fatal"

    #: The run proposed a side-effecting call and parked for a human decision.
    #: Unlike every other member this is not terminal -- the run resumes, in a
    #: different process, possibly days later. It exists because a parked run
    #: otherwise has no honest value here: it did not finish and it did not
    #: fail, and recording either would corrupt the termination-reason
    #: distribution Phase A publishes. A pause indistinguishable from a crash is
    #: a gate nobody can measure.
    AWAITING_APPROVAL = "awaiting_approval"


class BindKind(str, Enum):
    """Which guard fired.

    The three loop-detection patterns are three kinds rather than one, because
    "the agent repeated itself" and "the agent oscillated between two tools" are
    different failure modes with different fixes, and a single ``LOOP`` label
    would make the distinction unrecoverable from the logs.
    """

    STEP_BUDGET = "step_budget"
    LOOP_REPEATED_CALL = "loop_repeated_call"
    LOOP_NO_RESULT = "loop_no_result"
    LOOP_OSCILLATION = "loop_oscillation"
    ERROR_RECOVERY = "error_recovery"
    NON_RETRYABLE_TOOL = "non_retryable_tool"
    SPEND_GUARD = "spend_guard"
    CONTEXT_COMPACTION = "context_compaction"

    #: A side-effecting call was intercepted and put to a human. Without this,
    #: the approval gate is the only guard in the harness that cannot record a
    #: bind event -- and the house rule is that a capability not observed firing
    #: in the logs is not a capability. The gate has to be able to prove it bound
    #: on the same terms as the step budget and the loop detector.
    APPROVAL_GATE = "approval_gate"


@dataclass(frozen=True)
class BindEvent:
    """One observation of one guard firing, at one step.

    ``detail`` is free text for the human reading the log; ``subject`` is the
    machine-groupable part (a tool name, a call signature, a pattern name), kept
    separate so a bind rate can be broken down without parsing prose.
    """

    kind: BindKind
    step: int
    subject: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "step": self.step,
            "subject": self.subject,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BindEvent":
        return cls(
            kind=BindKind(raw["kind"]),
            step=int(raw["step"]),
            subject=raw.get("subject", ""),
            detail=raw.get("detail", ""),
        )


@dataclass(frozen=True)
class ToolCallRecord:
    """One attempted tool call and what came back.

    ``empty`` is recorded separately from ``ok`` because an empty search is a
    success that carries no information, and the no-result loop pattern is
    defined over exactly that distinction. Folding it into ``ok=False`` would
    make an empty corpus look like a broken tool.
    """

    name: str
    arguments: dict[str, Any]
    signature: str
    ok: bool
    empty: bool = False
    observation: str = ""
    error: str | None = None
    retryable: bool | None = None
    wall_time_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arguments": self.arguments,
            "signature": self.signature,
            "ok": self.ok,
            "empty": self.empty,
            "observation": self.observation,
            "error": self.error,
            "retryable": self.retryable,
            "wall_time_s": round(self.wall_time_s, 6),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ToolCallRecord":
        return cls(
            name=raw["name"],
            arguments=raw.get("arguments", {}),
            signature=raw["signature"],
            ok=bool(raw["ok"]),
            empty=bool(raw.get("empty", False)),
            observation=raw.get("observation", ""),
            error=raw.get("error"),
            retryable=raw.get("retryable"),
            wall_time_s=float(raw.get("wall_time_s", 0.0)),
        )


@dataclass
class StepRecord:
    """One turn of the ReAct loop: one model call and its tool calls.

    Mutable, unlike the records it contains: the loop appends tool results and
    stamps the wall time as the step unfolds, and the alternative is buffering
    a half-finished step somewhere it would be lost if the run died mid-step.
    """

    index: int
    text: str
    finish_reason: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    wall_time_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "text": self.text,
            "finish_reason": self.finish_reason,
            "tool_calls": [c.to_dict() for c in self.tool_calls],
            "usage": _usage_to_dict(self.usage),
            "wall_time_s": round(self.wall_time_s, 6),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StepRecord":
        return cls(
            index=int(raw["index"]),
            text=raw.get("text", ""),
            finish_reason=raw.get("finish_reason", "stop"),
            tool_calls=[ToolCallRecord.from_dict(c) for c in raw.get("tool_calls", [])],
            usage=_usage_from_dict(raw.get("usage", {})),
            wall_time_s=float(raw.get("wall_time_s", 0.0)),
        )


def _usage_to_dict(usage: Usage) -> dict[str, Any]:
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cached_input_tokens": usage.cached_input_tokens,
        "cost_usd": usage.cost_usd,
        "priced": usage.priced,
    }


def _usage_from_dict(raw: dict[str, Any]) -> Usage:
    return Usage(
        input_tokens=int(raw.get("input_tokens", 0)),
        output_tokens=int(raw.get("output_tokens", 0)),
        cached_input_tokens=int(raw.get("cached_input_tokens", 0)),
        cost_usd=float(raw.get("cost_usd", 0.0)),
        priced=bool(raw.get("priced", True)),
    )


SCHEMA_VERSION = 1


@dataclass
class RunTrace:
    """The append-only record of one run.

    Mutable during the run and read-only afterwards by convention; the loop owns
    it until it returns. ``domain`` and ``model`` are on every row so a results
    file can never silently mix a fixture-backed run with a Noesis-backed one,
    which is the confound the port boundary exists to prevent.
    """

    run_id: str
    domain: str
    model: str
    termination: TerminationReason = TerminationReason.MODEL_DONE
    steps: list[StepRecord] = field(default_factory=list)
    bind_events: list[BindEvent] = field(default_factory=list)
    final_text: str = ""
    wall_time_s: float = 0.0

    # ---- derived, but recorded rather than recomputed by every reader -------

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    @property
    def usage(self) -> Usage:
        total = Usage()
        for step in self.steps:
            total = total + step.usage
        return total

    @property
    def cost_is_lower_bound(self) -> bool:
        """True when any call went unpriced. The cost renders with ``>=``."""
        return not self.usage.priced

    @property
    def tool_error_count(self) -> int:
        return sum(1 for c in self.tool_calls() if not c.ok)

    def tool_calls(self) -> Iterator[ToolCallRecord]:
        for step in self.steps:
            yield from step.tool_calls

    @property
    def error_recovered(self) -> bool | None:
        """Did the run keep going usefully after a tool failure?

        ``None`` when no tool ever failed -- a run with nothing to recover from
        must not be counted in the denominator of the error-recovery rate, or
        the rate flatters itself in proportion to how few errors occurred.
        """
        calls = list(self.tool_calls())
        first_failure = next((i for i, c in enumerate(calls) if not c.ok), None)
        if first_failure is None:
            return None
        later_success = any(c.ok for c in calls[first_failure + 1 :])
        return later_success or self.termination is TerminationReason.MODEL_DONE

    def binds(self, kind: BindKind) -> list[BindEvent]:
        return [e for e in self.bind_events if e.kind is kind]

    def bound(self, kind: BindKind) -> bool:
        return any(e.kind is kind for e in self.bind_events)

    # ---- recording ---------------------------------------------------------

    def record_bind(
        self, kind: BindKind, step: int, subject: str = "", detail: str = ""
    ) -> BindEvent:
        event = BindEvent(kind=kind, step=step, subject=subject, detail=detail)
        self.bind_events.append(event)
        return event

    # ---- serialisation -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Fixed field order, run-level summary first.

        The summary fields come before ``steps`` so that ``head -c 400`` on a
        JSONL file is already readable without pulling whole transcripts.
        """
        usage = self.usage
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "domain": self.domain,
            "model": self.model,
            "termination": self.termination.value,
            "total_steps": self.total_steps,
            "usage": _usage_to_dict(usage),
            "cost_is_lower_bound": self.cost_is_lower_bound,
            "tool_error_count": self.tool_error_count,
            "error_recovered": self.error_recovered,
            "wall_time_s": round(self.wall_time_s, 6),
            "final_text": self.final_text,
            "bind_events": [e.to_dict() for e in self.bind_events],
            "steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RunTrace":
        trace = cls(
            run_id=raw["run_id"],
            domain=raw.get("domain", "unnamed"),
            model=raw.get("model", "unknown"),
            termination=TerminationReason(raw["termination"]),
            steps=[StepRecord.from_dict(s) for s in raw.get("steps", [])],
            bind_events=[BindEvent.from_dict(e) for e in raw.get("bind_events", [])],
            final_text=raw.get("final_text", ""),
            wall_time_s=float(raw.get("wall_time_s", 0.0)),
        )
        return trace

    def to_json(self) -> str:
        """One line. ``sort_keys`` is deliberately off -- the order above is the
        contract, and alphabetising it would bury the summary under ``steps``."""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "RunTrace":
        return cls.from_dict(json.loads(line))

    def append_jsonl(self, path: str | Path) -> None:
        """Append-only, by construction. Results files are never rewritten."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(self.to_json() + "\n")


def read_jsonl(path: str | Path) -> list[RunTrace]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [RunTrace.from_json(line) for line in fh if line.strip()]


def bind_rate(traces: Iterable[RunTrace], kind: BindKind) -> tuple[int, int]:
    """``(runs where the guard fired, total runs)``.

    Returned as a pair rather than a float because the house rules forbid a
    metric without its ``n``, and a bare 0.0 is indistinguishable from "no runs".
    """
    total = 0
    fired = 0
    for trace in traces:
        total += 1
        if trace.bound(kind):
            fired += 1
    return fired, total
