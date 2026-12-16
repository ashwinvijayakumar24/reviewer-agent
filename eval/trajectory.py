"""Trajectory metrics: what the agent did, not just what it produced.

The quality score answers "was the review good". These answer "was the agent
worth being an agent" -- did tool choice help, how many steps did it cost, how
much of that was waste, and did the loop's safety machinery ever actually fire.
The docs/METHODOLOGY.md rule that *a capability not observed firing in the logs is not a
capability* is why the bind rates exist and why a rate of zero is published.

The trace seam
--------------
``harness/trace.py`` is built in parallel by another agent. Rather than block on
it -- or, worse, create it here and collide -- this module declares the minimal
shape it needs as Protocols. A trace implementation satisfies the seam if it
provides these attributes; nothing is imported from ``harness.trace``.

The seam, in full:

``ToolCallRecord``
    ``step: int`` -- monotonically increasing index of the loop iteration that
    issued the call; ``name: str``; ``arguments: Mapping[str, object]``;
    ``ok: bool`` -- False when the adapter raised ``ToolError``;
    ``result_text: str`` -- the observation as it was shown to the model,
    already trimmed, empty on failure.

``ModelTurn``
    ``step: int``; ``text: str`` -- the assistant's visible text for that turn.

``BindEvent``
    ``kind: str`` -- one of :data:`BIND_KINDS`; ``step: int``. Emitted by the
    loop when a guard actually fires. Absence of an event means the guard did
    not fire, which is a measurement, not missing data.

``RunTrace``
    ``draft_id: str``; ``calls``; ``turns``; ``bind_events``;
    ``final_output: str``; ``termination_reason: str``;
    ``usages: Sequence[Usage]`` -- per-call model usage, for cost;
    ``findings: Sequence[str]`` -- the review points the run produced, which is
    the denominator of the headline per-finding metrics.

:class:`Trace` and friends at the bottom of this module are minimal concrete
implementations of that seam. They exist so the tests here have something to
build and so the seam has an executable definition.

``harness.trace.RunTrace`` is richer than this and shaped differently: its tool
calls are nested inside ``StepRecord`` rather than carrying their own step
index, the observation field is called ``observation``, termination is an enum,
and it carries no ``draft_id`` or ``findings`` at all -- the loop does not know
which manuscript it was pointed at, and it does not parse its own output.
:func:`from_run_trace` does the flattening and takes those two as arguments.
The import lives inside that function, so this module still loads on a
checkout where ``harness/trace.py`` is absent.

Everything returns a :class:`~eval.report.Metric`. There is no function here
that hands back a bare float.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from harness.model import Usage

from eval.report import Metric, cost_from_usages

#: Guards the loop is expected to emit when they fire. Fixed rather than
#: free-form so a typo in an emitter shows up as an unknown kind instead of
#: silently zeroing a published bind rate. Mirrors ``harness.trace.BindKind``.
BIND_KINDS = (
    "step_budget",
    "loop_repeated_call",
    "loop_no_result",
    "loop_oscillation",
    "error_recovery",
    "non_retryable_tool",
    "spend_guard",
    "context_compaction",
)

#: The loop distinguishes three repetition patterns because they have different
#: fixes. The published *trigger rate* deliberately does not: "loop detection
#: fired at all" is the headline, and the breakdown stays in the trace.
#: ``loop_detected`` is accepted too, for a trace that only records the coarse
#: kind.
LOOP_BIND_KINDS = (
    "loop_detected",
    "loop_repeated_call",
    "loop_no_result",
    "loop_oscillation",
)

#: Schema marker for a hand-labeled expected trajectory file.
EXPECTED_TRAJECTORY_SCHEMA = "expected_trajectory_v1"

#: Tokens shorter than this are ignored when deciding whether a tool result was
#: referenced later. Four characters removes "the", "and", "for" and most
#: numerals without needing a stopword list to maintain.
_MIN_TOKEN_LEN = 4
_TOKEN = re.compile(r"[a-z0-9]{%d,}" % _MIN_TOKEN_LEN)


# ---------------------------------------------------------------------------
# The seam
# ---------------------------------------------------------------------------


class ToolCallRecord(Protocol):
    step: int
    name: str
    arguments: Mapping[str, Any]
    ok: bool
    result_text: str


class ModelTurn(Protocol):
    step: int
    text: str


class BindEventRecord(Protocol):
    kind: str
    step: int


class RunTrace(Protocol):
    draft_id: str
    calls: Sequence[ToolCallRecord]
    turns: Sequence[ModelTurn]
    bind_events: Sequence[BindEventRecord]
    final_output: str
    termination_reason: str
    usages: Sequence[Usage]
    findings: Sequence[str]


# ---------------------------------------------------------------------------
# Hand labels
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpectedStep:
    """One labeled decision point.

    ``expected_tools`` is a set, not a single name, because more than one tool
    is often defensible at a step -- reading another section or searching the
    literature can both be right. Forcing a single answer would measure the
    labeler's preference rather than the agent's competence.
    """

    step: int
    expected_tools: tuple[str, ...]
    rationale: str = ""


@dataclass(frozen=True)
class ExpectedTrajectory:
    """A hand-labeled reference trajectory for one manuscript.

    **This metric requires human labels.** There is no automatic source for
    "what should the agent have done at step 4", and generating the labels with
    a model would measure agreement with that model. ``n`` is therefore the
    number of *labeled steps*, not the number of steps taken, and it will be
    small. Reporting it small is the honest option.
    """

    draft_id: str
    steps: tuple[ExpectedStep, ...]
    labeled_by: str = "unknown"
    notes: str = ""

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExpectedTrajectory":
        schema = str(payload.get("schema", ""))
        if schema != EXPECTED_TRAJECTORY_SCHEMA:
            raise ValueError(
                f"expected schema {EXPECTED_TRAJECTORY_SCHEMA!r}, got {schema!r}"
            )
        steps = tuple(
            ExpectedStep(
                step=int(raw["step"]),
                expected_tools=tuple(str(t) for t in raw.get("expected_tools") or ()),
                rationale=str(raw.get("rationale", "")),
            )
            for raw in payload.get("steps") or ()
        )
        return cls(
            draft_id=str(payload.get("draft_id", "")),
            steps=steps,
            labeled_by=str(payload.get("labeled_by", "unknown")),
            notes=str(payload.get("notes", "")),
        )


def load_expected_trajectories(
    directory: str | Path = "eval/trajectory_labels",
) -> dict[str, ExpectedTrajectory]:
    """Load every ``*.json`` label file, keyed by ``draft_id``.

    Files starting with ``TEMPLATE`` are skipped -- the template ships next to
    the real labels so it is findable, and it is not itself a label. A missing
    directory yields ``{}``, which downstream reports as ``n=0``.
    """
    root = Path(directory)
    out: dict[str, ExpectedTrajectory] = {}
    if not root.exists():
        return out
    for path in sorted(root.glob("*.json")):
        if path.name.startswith("TEMPLATE"):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = ExpectedTrajectory.from_dict(payload)
        out[expected.draft_id] = expected
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def tool_selection_accuracy(
    traces: Sequence[RunTrace],
    expected: Mapping[str, ExpectedTrajectory],
) -> Metric:
    """Fraction of labeled steps where the agent chose an acceptable tool.

    A labeled step with no matching call in the trace counts as a miss: the
    agent was supposed to do something at that step and did not. ``n`` is the
    number of labeled steps that had a trace to be scored against, so an
    unlabeled manuscript contributes nothing rather than free credit.
    """
    hits = 0
    labeled = 0
    by_draft = {trace.draft_id: trace for trace in traces}
    for draft_id in sorted(expected):
        trace = by_draft.get(draft_id)
        if trace is None:
            continue
        calls_by_step: dict[int, set[str]] = {}
        for call in trace.calls:
            calls_by_step.setdefault(call.step, set()).add(call.name)
        for step in expected[draft_id].steps:
            labeled += 1
            actual = calls_by_step.get(step.step, set())
            if actual & set(step.expected_tools):
                hits += 1
    value = hits / labeled if labeled else None
    return Metric(name="tool_selection_accuracy", value=value, n=labeled)


@dataclass(frozen=True)
class StepDistribution:
    """Steps-to-completion, as three metrics that each carry the same ``n``."""

    mean: Metric
    p50: Metric
    p95: Metric

    def as_tuple(self) -> tuple[Metric, Metric, Metric]:
        return (self.mean, self.p50, self.p95)


def _percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile.

    Nearest-rank rather than interpolated because step counts are integers: an
    interpolated p95 of 7.35 steps is not a thing that ever happened, and a
    percentile that reports an unobservable value invites over-reading.
    """
    ordered = sorted(values)
    rank = max(1, min(len(ordered), int(-(-q * len(ordered) // 1))))
    return float(ordered[rank - 1])


def steps_to_completion(traces: Sequence[RunTrace]) -> StepDistribution:
    """Mean, p50 and p95 of loop steps per run.

    A run's step count is the highest step index it reached, over calls and
    model turns alike -- a final turn that emits no tool call is still a step
    the run paid for.
    """
    counts: list[float] = []
    for trace in traces:
        steps = [c.step for c in trace.calls] + [t.step for t in trace.turns]
        counts.append(float(max(steps)) if steps else 0.0)
    n = len(counts)
    if not counts:
        return StepDistribution(
            mean=Metric("steps_to_completion_mean", None, 0, "steps"),
            p50=Metric("steps_to_completion_p50", None, 0, "steps"),
            p95=Metric("steps_to_completion_p95", None, 0, "steps"),
        )
    return StepDistribution(
        mean=Metric("steps_to_completion_mean", sum(counts) / n, n, "steps"),
        p50=Metric("steps_to_completion_p50", _percentile(counts, 0.50), n, "steps"),
        p95=Metric("steps_to_completion_p95", _percentile(counts, 0.95), n, "steps"),
    )


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def wasted_call_rate(traces: Sequence[RunTrace]) -> Metric:
    """Fraction of successful calls whose result never resurfaced.

    **Definition.** A call is *referenced* when its result contributes at least
    one token that later appears in the agent's own words. Precisely: let
    ``R`` be the set of lowercase alphanumeric runs of four or more characters
    in the call's ``result_text``, minus those already present in the call's own
    arguments -- an echoed query term proves nothing. The call is referenced if
    any token in ``R`` appears in the text of a model turn at a strictly later
    step, or anywhere in ``final_output``. Otherwise it is wasted.

    ``n`` is the number of *successful* calls. Failed calls are excluded: a call
    that errored produced no result to reference, and counting it as waste would
    double-charge the run, which is already measured by the error-recovery rate.

    **Limitations, stated rather than buried.** This is a lexical heuristic and
    it is wrong in both directions:

    - a result the agent correctly *paraphrased* scores as wasted;
    - a result that legitimately caused the agent to *not* make a claim -- a
      failed anchor check is the common case -- scores as wasted, even though
      it did its job;
    - coincidental shared vocabulary between an unread result and the final
      output scores as referenced;
    - it cannot see influence that never became text.

    Treat the number as an upper bound on waste with a known false-positive
    mode, not as a count of useless calls. It is reported because a run where
    60% of retrieved chunks are never mentioned is worth looking at even under
    a crude definition.
    """
    considered = 0
    wasted = 0
    for trace in traces:
        final_tokens = _tokens(trace.final_output)
        for call in trace.calls:
            if not call.ok:
                continue
            considered += 1
            argument_tokens = _tokens(json.dumps(dict(call.arguments), sort_keys=True))
            candidate = _tokens(call.result_text) - argument_tokens
            if not candidate:
                wasted += 1
                continue
            later = set(final_tokens)
            for turn in trace.turns:
                if turn.step > call.step:
                    later |= _tokens(turn.text)
            if not (candidate & later):
                wasted += 1
    value = wasted / considered if considered else None
    return Metric(name="wasted_call_rate", value=value, n=considered)


def error_recovery_rate(traces: Sequence[RunTrace]) -> Metric:
    """Fraction of failed calls followed by a later success of the same tool.

    ``n`` is the number of failed calls. A run with no failures contributes
    nothing to the denominator, so a suite that never provoked an error reports
    ``n=0`` rather than a flattering 100%. That distinction is the point: an
    unexercised recovery path is not a demonstrated one.
    """
    failures = 0
    recovered = 0
    for trace in traces:
        for index, call in enumerate(trace.calls):
            if call.ok:
                continue
            failures += 1
            if any(
                later.ok and later.name == call.name
                for later in trace.calls[index + 1 :]
            ):
                recovered += 1
    value = recovered / failures if failures else None
    return Metric(name="error_recovery_rate", value=value, n=failures)


def _bind_rate(traces: Sequence[RunTrace], kinds: Sequence[str], name: str) -> Metric:
    n = len(traces)
    if not n:
        return Metric(name=name, value=None, n=0)
    wanted = set(kinds)
    fired = sum(
        1
        for trace in traces
        if any(str(getattr(e.kind, "value", e.kind)) in wanted for e in trace.bind_events)
    )
    return Metric(name=name, value=fired / n, n=n)


def loop_detection_trigger_rate(traces: Sequence[RunTrace]) -> Metric:
    """Fraction of runs in which loop detection fired. Zero is published."""
    return _bind_rate(traces, LOOP_BIND_KINDS, "loop_detection_trigger_rate")


def step_budget_bind_rate(traces: Sequence[RunTrace]) -> Metric:
    """Fraction of runs that hit the step budget. Zero is published."""
    return _bind_rate(traces, ("step_budget",), "step_budget_bind_rate")


@dataclass(frozen=True)
class Distribution:
    """A set of mutually exclusive fractions sharing one ``n``."""

    metrics: tuple[Metric, ...]
    n: int

    def get(self, name: str) -> Metric | None:
        for metric in self.metrics:
            if metric.name == name:
                return metric
        return None


def termination_reason_distribution(traces: Sequence[RunTrace]) -> Distribution:
    """How runs ended, as one fraction per observed reason.

    Reasons are not enumerated in advance: an unexpected one -- ``"length"``,
    say -- must show up as its own row rather than being folded into "other",
    because "the model stopped because it was done" and "the model ran out of
    room" are the two outcomes it is most costly to confuse.
    """
    n = len(traces)
    counts: dict[str, int] = {}
    for trace in traces:
        reason = trace.termination_reason or "unknown"
        counts[reason] = counts.get(reason, 0) + 1
    metrics = tuple(
        Metric(name=f"termination:{reason}", value=counts[reason] / n if n else None, n=n)
        for reason in sorted(counts)
    )
    return Distribution(metrics=metrics, n=n)


def tokens_per_finding(traces: Sequence[RunTrace]) -> Metric:
    """Total model tokens divided by findings produced. The headline number.

    ``n`` is the number of findings, because that is the denominator: a run
    that produced two findings gives a far less reliable ratio than one that
    produced forty, and the reader needs to see which they are looking at.
    """
    findings = sum(len(trace.findings) for trace in traces)
    cost = cost_from_usages(u for trace in traces for u in trace.usages)
    tokens = cost.input_tokens + cost.output_tokens
    value = tokens / findings if findings else None
    return Metric(name="tokens_per_finding", value=value, n=findings, unit="tokens")


def cost_per_finding(traces: Sequence[RunTrace]) -> Metric:
    """Dollars per finding. Always a lower bound when any call went unpriced.

    The ``>=`` is not cosmetic. In the companion project a whole matcher's
    spend bypassed the ledger, which made every cost figure in the repo a floor
    with no way to correct it. Carrying ``lower_bound`` on the metric means the
    caveat travels with the number instead of living in a paragraph nobody
    reads.
    """
    findings = sum(len(trace.findings) for trace in traces)
    cost = cost_from_usages(u for trace in traces for u in trace.usages)
    value = cost.total_usd / findings if findings else None
    return Metric(
        name="cost_per_finding",
        value=value,
        n=findings,
        unit="usd",
        lower_bound=cost.is_lower_bound,
    )


def all_metrics(
    traces: Sequence[RunTrace],
    expected: Mapping[str, ExpectedTrajectory] | None = None,
) -> list[Metric]:
    """Every trajectory metric, flattened, ready to hand to a ``RunRecord``."""
    steps = steps_to_completion(traces)
    out = [
        tool_selection_accuracy(traces, expected or {}),
        *steps.as_tuple(),
        wasted_call_rate(traces),
        error_recovery_rate(traces),
        loop_detection_trigger_rate(traces),
        step_budget_bind_rate(traces),
        tokens_per_finding(traces),
        cost_per_finding(traces),
    ]
    out.extend(termination_reason_distribution(traces).metrics)
    return out


# ---------------------------------------------------------------------------
# Reference implementations of the seam
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Call:
    """Minimal ``ToolCallRecord``. See the module docstring for the contract."""

    step: int
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    ok: bool = True
    result_text: str = ""


@dataclass(frozen=True)
class Turn:
    """Minimal ``ModelTurn``."""

    step: int
    text: str = ""


@dataclass(frozen=True)
class Bind:
    """Minimal ``BindEventRecord``."""

    kind: str
    step: int = 0


@dataclass(frozen=True)
class Trace:
    """Minimal ``RunTrace``. Enough to compute every metric in this module."""

    draft_id: str
    calls: Sequence[Call] = ()
    turns: Sequence[Turn] = ()
    bind_events: Sequence[Bind] = ()
    final_output: str = ""
    termination_reason: str = "stop"
    usages: Sequence[Usage] = ()
    findings: Sequence[str] = ()


def from_run_trace(
    run_trace: Any,
    *,
    draft_id: str,
    findings: Sequence[str],
) -> Trace:
    """Flatten a ``harness.trace.RunTrace`` onto the seam these metrics read.

    ``draft_id`` and ``findings`` are arguments rather than reads because the
    loop genuinely does not have them: it is pointed at a domain, not at a
    manuscript id, and it does not parse its own final text into findings.
    Inventing either here would be the harness guessing at its own denominator,
    which is exactly the move that makes a per-finding metric untrustworthy.

    Step indices come from the enclosing ``StepRecord``, since a nested
    ``ToolCallRecord`` does not carry one. The "referenced later" rule in
    :func:`wasted_call_rate` therefore reads at step granularity: a result and
    the text of the same step are not treated as later than each other.
    """
    calls: list[Call] = []
    turns: list[Turn] = []
    usages: list[Usage] = []
    for step in run_trace.steps:
        turns.append(Turn(step=step.index, text=step.text))
        usages.append(step.usage)
        for call in step.tool_calls:
            calls.append(
                Call(
                    step=step.index,
                    name=call.name,
                    arguments=dict(call.arguments),
                    ok=bool(call.ok),
                    result_text=getattr(call, "observation", ""),
                )
            )
    binds = tuple(
        Bind(kind=str(getattr(e.kind, "value", e.kind)), step=e.step)
        for e in run_trace.bind_events
    )
    termination = run_trace.termination
    return Trace(
        draft_id=draft_id,
        calls=tuple(calls),
        turns=tuple(turns),
        bind_events=binds,
        final_output=run_trace.final_text,
        termination_reason=str(getattr(termination, "value", termination)),
        usages=tuple(usages),
        findings=tuple(findings),
    )
