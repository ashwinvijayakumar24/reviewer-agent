"""One scoped reviewer: a Phase-A loop that can only see its slice.

A worker is not a new kind of agent. It is ``harness.loop.run`` with three
things bolted on, and every one of them exists because of a specific, named
failure in the DAG this repo is measured against:

**1. Scope is enforced at the tool layer, not in the prompt.**
``ScopedToolbox`` sits between the loop and ``Toolbox`` and refuses
``draft.get_section`` for any section outside the assignment. Telling a model
"only read sections 3 and 4" is a suggestion with a compliance rate; refusing
the call is an invariant. The distinction matters because the entire technical
argument for multi-agent here is *context isolation*, and an isolation boundary
you cannot state as a property of the object graph is a boundary you are hoping
for. Noesis hands every one of its three reviewers the same manuscript excerpt
block (``reviewer_panel.py``: ``_section_excerpts`` over the whole draft, built
once and passed to all three), so its "panel" is three prompts over ~95%
identical context. There is no isolation to measure there because there is none.

**2. The context each worker was given is measured, not asserted.**
``WorkerResult.context_tokens_given`` is a ``ContextGiven`` record carrying its
own denominator: the tokens of the manuscript this worker could reach, the
tokens of the whole manuscript, the fixed prompt/tool overhead, and the name of
the tokenizer that produced all of them. ``isolation_ratio`` is then a number
with an ``n`` and a provenance rather than a claim in a README. The comparison
is deliberately unflattering to us: the numerator carries the system prompt,
task and tool schemas, and the denominator gives the same overhead to a
whole-manuscript reviewer, so the ratio understates the saving rather than
overstating it.

**3. A failed worker is visibly failed.**
Noesis's answer to a reviewer that times out or raises is
``_fallback_reviewer_output``: a synthetic ``ReviewerOutput`` with ``rating=5``,
``confidence=1`` and ``recommendation="major_revision"``, appended to
``reviewer_outputs`` alongside the real ones. It is structurally
indistinguishable from a reviewer that actually read the paper, and the
meta-review averages it in as a vote. The failure is not hidden by malice; it is
hidden because the fallback has the same *type* as a success.

The rule here is the inverse, and it is enforced by construction:
``WorkerResult.findings`` is empty for every non-usable status, and every
``Finding`` carries ``partial`` and the ``worker_id``/``sections`` it came from,
so a finding cannot be lifted out of a degraded result and lose its label on the
way. ``WorkerResult.is_usable`` is the single question synthesis asks; it never
has to infer realness from shape.

The seam with the orchestrator (B1)
-----------------------------------
``orchestrator.py`` did not exist when this was written, so ``WorkerPort`` below
is the interface this file *assumes* it will be asked for: one method,
``run(scope, budget) -> WorkerResult``. Scope and budget are passed per call
rather than bound at construction so that one ``Worker`` -- one domain, one
manuscript, one model -- can be re-run under a different scope on a reassign
without rebuilding the toolbox. If B1's ``WorkerPort`` differs, the adapter
belongs in ``orchestrator.py``; nothing in this module needs to change.

Retry, reassign and proceed-degraded are *recommended* here and *decided* there.
The worker knows why it failed; only the orchestrator knows what budget is left
and whether another worker already covers the concern. ``WorkerResult.action``
carries the recommendation; the per-class reasoning is on ``NextAction``.
"""

from __future__ import annotations

import dataclasses
import json
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from harness.context import ContextManager, TokenCounter
from harness.loop import LoopConfig, run as run_loop
from harness.model import BudgetExceeded, ModelPort, SpendGuard, ToolCall
from harness.ports import Domain, ToolError
from harness.tools import draft as draft_tools
from harness.tools.registry import Toolbox
from harness.trace import RunTrace, TerminationReason

__all__ = [
    "ContextGiven",
    "Finding",
    "NextAction",
    "ScopedToolbox",
    "Worker",
    "WorkerBudget",
    "WorkerPort",
    "WorkerResult",
    "WorkerScope",
    "WorkerStatus",
    "manuscript_tokens",
]


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkerScope:
    """What one worker is allowed to look at, and why it is looking.

    ``sections`` is the whole isolation boundary. It is a tuple of section
    titles as ``draft.list_sections`` reports them, and it is the *only* part of
    the manuscript this worker can reach -- not a preference, not an ordering
    hint. Everything else about a worker (its concern, its prompt) is prose the
    model may ignore; this is not.

    Matching is case-insensitive because the fixture titles are the PDF's own
    shouting ("EXPERIMENT") and making an orchestrator reproduce capitalisation
    is a source of bugs with no information in it. It is not fuzzy: a scope of
    "Methods" does not silently open "3 METHOD", for the same reason the draft
    adapter refuses to -- a boundary that resolves loosely is a boundary that
    leaks in the one case nobody tested.
    """

    worker_id: str
    concern: str
    sections: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.sections:
            raise ValueError(
                f"worker {self.worker_id!r} was given an empty section scope; a worker "
                "that can read nothing cannot produce a finding, and a scope of 'all "
                "sections' must be written out explicitly rather than left blank."
            )

    def permits(self, title: str) -> bool:
        folded = title.casefold()
        return any(folded == assigned.casefold() for assigned in self.sections)


@dataclass(frozen=True)
class WorkerBudget:
    """The ceilings one worker runs under. All four are separately observable.

    Four rather than one because they bind for different reasons and the fix is
    different in each case: steps bound when the scope is too broad for the
    allowance, dollars bind when the model is chattier than expected, the
    deadline binds when something upstream is slow, and the context ceiling
    binds when the sections themselves are large. Collapsing them into a single
    "budget" would make the termination reason uninterpretable, which is the
    same mistake the ``TerminationReason`` enum exists to prevent one level up.

    ``deadline_s`` is wall-clock from the start of ``Worker.run``. It is checked
    through the existing ``SpendGuard`` hook rather than a thread or a signal:
    the loop already calls ``guard.check()`` before every model call and after
    every step, which is precisely where a worker can be stopped without leaving
    a half-written trace behind. A timeout that needs a second control-flow
    mechanism would be a second loop, and a second loop is a defect.
    """

    max_steps: int = 8
    max_usd: float = 0.50
    max_calls: int = 40
    deadline_s: float | None = None
    ceiling_tokens: int | None = 16_000
    """Context ceiling for this worker. Smaller than a whole-manuscript agent's
    on purpose: a worker with a narrow scope that still needs a 100k window has
    not been isolated, it has been relabelled."""


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


class WorkerStatus(str, Enum):
    """Whether synthesis may use this result, and if not, why not.

    Ordered by the question that matters most downstream. The first two are
    usable and the rest are not; ``WorkerResult.is_usable`` is the boundary, and
    it is a property of the status rather than of the payload so that no
    consumer has to re-derive it from an empty list.

    The failure classes are the five the plan enumerates, kept distinct because
    they have different fixes and folding them into ``FAILED`` would make the
    worker failure *rate* -- a Phase B benchmark -- uninterpretable.
    """

    COMPLETE = "complete"
    """Ran to a clean stop and produced findings."""

    PARTIAL = "partial"
    """Produced findings but was cut off. Real, incomplete, labelled so."""

    EMPTY = "empty"
    """Finished, looked, found nothing. Evidence -- but never a finding."""

    MALFORMED = "malformed"
    """Finished with output that could not be read as findings."""

    BUDGET_EXHAUSTED = "budget_exhausted"
    """Steps, dollars, context or the loop guards stopped it with nothing to show."""

    TIMED_OUT = "timed_out"
    """The wall-clock deadline stopped it with nothing to show."""

    TOOL_FAILED = "tool_failed"
    """Its tools failed consistently enough that the loop gave up."""


class NextAction(str, Enum):
    """What the worker recommends the orchestrator do about it.

    A recommendation and not a decision: only the orchestrator knows the
    remaining budget and whether another worker already covers this concern.
    Recorded per result so that "we retried 4 of 11 workers" is a count over
    rows rather than a memory of the policy.

    Per class, and the argument for each:

    - ``COMPLETE``/``PARTIAL``/``EMPTY`` -> ``PROCEED``. A partial result is
      weighed, not repeated: re-running the same scope with the same budget
      reproduces the same truncation, and re-running it with a larger budget is
      a reassign, which is the orchestrator's call to make.
    - ``MALFORMED`` -> ``RETRY``. The model had the evidence and fumbled the
      output format. That is the one failure a second attempt at the identical
      scope genuinely fixes, and it is cheap because the tool calls are cached
      in nothing -- but it is bounded: ``attempt`` is on the result so the
      orchestrator can refuse a third.
    - ``TIMED_OUT`` -> ``RETRY``. Transient by definition. Same scope, fresh
      clock. If it times out twice the orchestrator should treat it as a
      reassign, which is why the recommendation carries ``attempt``.
    - ``BUDGET_EXHAUSTED`` -> ``REASSIGN``. The scope did not fit the budget.
      Repeating it burns the same budget for the same result; splitting the
      sections across two workers is the only thing that changes the outcome.
    - ``TOOL_FAILED`` -> ``PROCEED_DEGRADED``. The loop has already marked the
      capability down and a retry pays full price to rediscover that. The
      concern goes into the report as *uncovered*, which is the honest output
      and the one Noesis's rating-5 fallback destroys.
    """

    PROCEED = "proceed"
    RETRY = "retry"
    REASSIGN = "reassign"
    PROCEED_DEGRADED = "proceed_degraded"


_ACTIONS: dict[WorkerStatus, NextAction] = {
    WorkerStatus.COMPLETE: NextAction.PROCEED,
    WorkerStatus.PARTIAL: NextAction.PROCEED,
    WorkerStatus.EMPTY: NextAction.PROCEED,
    WorkerStatus.MALFORMED: NextAction.RETRY,
    WorkerStatus.TIMED_OUT: NextAction.RETRY,
    WorkerStatus.BUDGET_EXHAUSTED: NextAction.REASSIGN,
    WorkerStatus.TOOL_FAILED: NextAction.PROCEED_DEGRADED,
}

_USABLE = frozenset({WorkerStatus.COMPLETE, WorkerStatus.PARTIAL})


@dataclass(frozen=True)
class Finding:
    """One claim a worker is willing to stand behind, with its provenance.

    ``partial`` is on the finding and not only on the result. A synthesis step
    that iterates findings and forgets which result they came from is the
    obvious way for the partial label to be lost, and the cheapest defence is to
    make the label travel with the payload. Same argument for ``worker_id`` and
    ``sections``: "which worker said this, having read what" is the first
    question a reader of the final review asks, and reconstructing it by joining
    against the orchestrator's assignment table is a join that will eventually
    be wrong.

    ``quote`` is the one part of a finding that is decidable from outside the
    worker's context: ``anchor.verify`` answers "are these words on the page"
    with a substring search and no model call. It is optional, and the option is
    the point -- a worker required to produce a quote for every finding produces
    an invented quote for the findings it could not ground, which is precisely
    the failure the verifier exists to catch. ``None`` means "this worker did
    not offer an anchor", which synthesis treats differently from a quote that
    failed to verify.
    """

    text: str
    concern: str
    worker_id: str
    sections: tuple[str, ...]
    partial: bool = False
    quote: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "concern": self.concern,
            "worker_id": self.worker_id,
            "sections": list(self.sections),
            "partial": self.partial,
            "quote": self.quote,
        }


@dataclass(frozen=True)
class ContextGiven:
    """Exactly how much context this worker was handed, and against what.

    The isolation number, carrying its own denominator so it cannot be quoted
    without one. ``tokenizer`` is here for the same reason ``TokenCounter``
    publishes ``backend``: a ratio counted with ``tiktoken`` on one machine and
    the character estimator on another is two measurements, not one.

    Buckets are disjoint:

    ``system``               the worker's instructions
    ``task``                 the concern statement, the first user turn
    ``tools``                the tool catalogue, JSON schemas
    ``manuscript_reachable`` every token of every section this worker may read

    ``manuscript_reachable`` is a *ceiling*, not a consumption figure: it is
    what the worker could pull into its window if it read its whole scope, which
    is the right thing to compare against a DAG reviewer that is handed the
    whole manuscript whether it reads it or not. The tokens actually consumed
    are in the trace's per-step usage, and are always lower.
    """

    system: int
    task: int
    tools: int
    manuscript_reachable: int
    manuscript_full: int
    tokenizer: str

    @property
    def overhead(self) -> int:
        """The part that does not shrink with scope. Charged to both sides."""
        return self.system + self.task + self.tools

    @property
    def total(self) -> int:
        return self.overhead + self.manuscript_reachable

    @property
    def whole_manuscript_total(self) -> int:
        """What one reviewer given the entire manuscript would carry, same overhead."""
        return self.overhead + self.manuscript_full

    @property
    def isolation_ratio(self) -> float:
        """``total / whole_manuscript_total``. Lower is more isolated.

        Overhead is in both numerator and denominator on purpose. Excluding it
        would flatter this harness -- the prompt and schemas are real tokens the
        worker pays -- and the point of the number is to survive a hostile read.
        """
        denominator = self.whole_manuscript_total
        return self.total / denominator if denominator else 1.0

    @property
    def manuscript_ratio(self) -> float:
        """Manuscript tokens only. The isolation the *scope* bought, alone."""
        return (
            self.manuscript_reachable / self.manuscript_full
            if self.manuscript_full
            else 1.0
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "task": self.task,
            "tools": self.tools,
            "manuscript_reachable": self.manuscript_reachable,
            "manuscript_full": self.manuscript_full,
            "total": self.total,
            "whole_manuscript_total": self.whole_manuscript_total,
            "isolation_ratio": round(self.isolation_ratio, 6),
            "manuscript_ratio": round(self.manuscript_ratio, 6),
            "tokenizer": self.tokenizer,
        }


@dataclass(frozen=True)
class WorkerResult:
    """Everything the orchestrator and synthesis are allowed to know.

    The invariant, asserted in ``__post_init__`` because it is the whole point
    of the class: **findings are empty unless the status is usable.** There is
    no path through this module that produces a plausible-looking finding out of
    a failure, which is the exact hole ``_fallback_reviewer_output`` opens in the
    DAG. A synthesis step reading this object never has to ask whether a result
    is real; it reads one boolean.

    ``termination`` and ``failure_detail`` are carried on *every* result,
    including the successful ones, so nothing about the cause is lost when the
    status collapses several loop terminations into one class. ``trace`` is the
    full ``RunTrace``: the bind events, the per-step usage and every tool call,
    including the out-of-scope refusals.
    """

    scope: WorkerScope
    status: WorkerStatus
    findings: tuple[Finding, ...]
    context_tokens_given: ContextGiven
    trace: RunTrace
    termination: TerminationReason
    action: NextAction
    attempt: int = 1
    failure_detail: str = ""
    out_of_scope_refusals: int = 0
    wall_time_s: float = 0.0

    def __post_init__(self) -> None:
        if self.findings and self.status not in _USABLE:
            raise AssertionError(
                f"worker {self.scope.worker_id!r} produced {len(self.findings)} finding(s) "
                f"under non-usable status {self.status.value!r}. This is the "
                "_fallback_reviewer_output bug: a failed worker must not emit anything a "
                "synthesis step could mistake for a real result."
            )
        if self.status is WorkerStatus.COMPLETE and not self.findings:
            raise AssertionError(
                "COMPLETE with no findings is EMPTY; the two must not be confusable."
            )

    @property
    def is_usable(self) -> bool:
        """The one question synthesis asks. ``EMPTY`` is not usable as a finding
        source -- but it is not a failure either, and ``status`` keeps them
        apart for anyone weighing coverage."""
        return self.status in _USABLE

    @property
    def is_partial(self) -> bool:
        return self.status is WorkerStatus.PARTIAL

    @property
    def run_id(self) -> str:
        return self.trace.run_id

    def as_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.scope.worker_id,
            "concern": self.scope.concern,
            "sections": list(self.scope.sections),
            "status": self.status.value,
            "is_usable": self.is_usable,
            "is_partial": self.is_partial,
            "action": self.action.value,
            "attempt": self.attempt,
            "termination": self.termination.value,
            "failure_detail": self.failure_detail,
            "findings": [f.as_dict() for f in self.findings],
            "context_tokens_given": self.context_tokens_given.as_dict(),
            "out_of_scope_refusals": self.out_of_scope_refusals,
            "run_id": self.trace.run_id,
            "steps": self.trace.total_steps,
            "usage": {
                "input_tokens": self.trace.usage.input_tokens,
                "output_tokens": self.trace.usage.output_tokens,
                "cost_usd": self.trace.usage.cost_usd,
                "priced": self.trace.usage.priced,
            },
            "wall_time_s": round(self.wall_time_s, 6),
        }


# ---------------------------------------------------------------------------
# The isolation boundary
# ---------------------------------------------------------------------------


class ScopedToolbox:
    """A ``Toolbox`` that cannot read outside one worker's scope.

    Satisfies ``harness.loop.ToolboxPort`` by delegation, and intercepts exactly
    the two tools that address the manuscript:

    - ``draft.get_section`` for an unassigned title raises ``ToolError``. The
      message is prompt-shaped in the sense ``ports.ToolError`` means it -- it
      names what was refused, why, and what the model *can* read instead, so the
      recovery is one call and not a guess.
    - ``draft.list_sections`` returns only the assigned titles. This is the part
      that is easy to skip and wrong to skip: leaving the full list visible
      tells the worker about sections it will then spend budget being refused
      on, and, worse, lets it reason about a manuscript structure it was never
      given the text of. The listing is what defines the reachable world.

    The refusal is ``retryable=True``. Marking it non-retryable would make the
    loop take ``draft.get_section`` down for the rest of the run -- one
    mis-addressed section would cost the worker its only manuscript reader.
    Repeated out-of-scope requests are contained by the loop's own guards
    (identical-call detection, then the consecutive-all-failing-steps guard),
    which is where containment belongs.

    Not scoped, and deliberately: ``lit.search`` (the reference corpus is not
    the manuscript), ``anchor.verify`` (it answers yes/no about a quote the
    worker already has, and refusing it per-section would make a worker unable
    to check its own words) and ``cite.check``. ``anchor.verify`` is the one
    residual leak -- a worker could in principle probe for text outside its
    scope one guessed quote at a time -- and it is left open because closing it
    costs more than the leak is worth: guessing a verbatim sentence you have
    never read is not a practical exfiltration path, and the cost would be
    breaking grounding for every legitimate quote.
    """

    def __init__(self, inner: Toolbox, scope: WorkerScope) -> None:
        self._inner = inner
        self.scope = scope
        self.refusals = 0

    # -- ToolboxPort --------------------------------------------------------

    def catalogue(self) -> list[dict[str, Any]]:
        return self._inner.catalogue()

    def invoke(self, call: ToolCall) -> Any:
        if call.name == draft_tools.LIST_SECTIONS:
            return self._scoped_listing()
        if call.name == draft_tools.GET_SECTION:
            title = call.arguments.get("title")
            if isinstance(title, str) and not self.scope.permits(title):
                self.refusals += 1
                raise ToolError(
                    f"section {title!r} is outside this worker's assignment and cannot "
                    f"be read. This worker is assigned: "
                    f"{'; '.join(self.scope.sections)}. Another worker is reviewing the "
                    f"rest of the manuscript; do not attempt to cover it here. Call "
                    f"draft.get_section with one of the assigned titles."
                )
        return self._inner.invoke(call)

    # -- internals ----------------------------------------------------------

    def _scoped_listing(self) -> str:
        """The assigned titles, rendered like ``draft.list_sections`` renders.

        Written here rather than filtered out of the real tool's output, because
        filtering prose is fragile and because the closing instruction has to
        differ: this worker is being told these are the *only* titles that
        resolve, which is true for it and false for the unscoped tool.
        """
        lines = [
            f"draft.list_sections -> {len(self.scope.sections)} section(s) assigned to "
            f"this worker, document order:"
        ]
        lines.extend(
            f"{index}. {title}" for index, title in enumerate(self.scope.sections, start=1)
        )
        lines.append(
            'Read one with draft.get_section({"title": "<title above>", "page": 1}). '
            "These are the only sections this worker can read; the manuscript has "
            "others and they are another worker's assignment."
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Deadline
# ---------------------------------------------------------------------------


@dataclass
class _DeadlineGuard(SpendGuard):
    """``SpendGuard`` plus a wall clock.

    Subclassed rather than added alongside because the loop takes exactly one
    guard and calls it at exactly the two points a worker can be stopped
    cleanly. Raising ``BudgetExceeded`` from ``check()`` gets the loop's existing
    handling for free: a ``SPEND_BUDGET`` termination, a bind event, and -- the
    reason this shape was chosen -- the partial trace preserved. ``timed_out``
    is what lets the worker tell a clock stop from a dollar stop afterwards,
    since both arrive as the same termination reason.
    """

    deadline: float | None = None
    timed_out: bool = False

    def check(self) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.timed_out = True
            raise BudgetExceeded(
                f"wall-clock deadline reached after {self.calls} model call(s)"
            )
        super().check()


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM = """You are one worker on a review panel. You have been assigned ONE concern and \
ONLY the manuscript sections listed in your task. Other workers cover the rest; you must \
not try to cover it, and the tools will refuse you if you try.

Work by reading your assigned sections and checking what they claim. Use lit.search for \
prior work, anchor.verify to confirm a quote is verbatim before you rely on it, and \
cite.check sparingly -- it is the expensive one.

Report every finding on its own line, starting with the exact prefix FINDING:, as you \
establish it -- not only at the end. You may be stopped before you finish, and a finding \
you have already written down is kept while an unwritten one is lost.

FINDING: <one specific, checkable problem, in one sentence>
QUOTE: <the words from your assigned sections that show it, copied exactly>

The QUOTE line is optional and belongs on the line immediately after its FINDING. \
Copy it character for character from text you actually read -- a whole clause or \
sentence, specific enough that it could only have come from this paper. A handful \
of common words is not a quote and will not ground anything. One quote per line \
and one line per finding: two passages joined on one QUOTE line is not text that \
appears anywhere in the paper, and it will fail the check.

Omit the QUOTE line entirely when you cannot copy one. A finding with no quote is \
still a finding and is reported as such; a quote you reconstruct from memory or \
paraphrase will be checked against the manuscript, fail, and take its finding down \
with it. Never write a QUOTE line for words you did not read.

If you read your sections and there is nothing worth raising, reply with exactly:
NO FINDINGS

Do not summarise the paper. Do not rate it. Do not report a problem you could not check \
against text you actually read."""

_FINDING_PREFIX = "finding:"
_QUOTE_PREFIX = "quote:"
_NO_FINDINGS = "no findings"

#: Surrounding pairs stripped off a QUOTE line before it reaches ``anchor.verify``.
#: Models wrap quotations in quotation marks roughly half the time and the marks
#: are not in the manuscript's normalised text, so leaving them on would fail
#: verifications for a typographic reason and make the fabrication rate a lie.
_QUOTE_WRAPPERS = (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"))


# ---------------------------------------------------------------------------
# The worker
# ---------------------------------------------------------------------------


@runtime_checkable
class WorkerPort(Protocol):
    """What the orchestrator is assumed to need. One method.

    Documented as an assumption: ``harness/orchestrator.py`` was being written
    concurrently and had not landed. Scope and budget are per call so a
    reassign is a second ``run`` rather than a second ``Worker``.
    """

    def run(self, scope: WorkerScope, budget: WorkerBudget, *, attempt: int = 1) -> WorkerResult:
        ...


class Worker:
    """One model, one manuscript, many possible scopes.

    Construction binds everything that does not vary between workers on the same
    manuscript -- the domain, the draft, the model, the tokenizer -- so that
    per-worker cost is the loop and nothing else, and so that the
    whole-manuscript token count behind every isolation ratio is computed once
    and shared. ``run`` is re-entrant across scopes and each call gets its own
    toolbox, context and trace; nothing is carried between runs, which is what
    makes a retry a genuinely fresh attempt rather than a continuation.
    """

    def __init__(
        self,
        domain: Domain,
        draft_id: str,
        model: ModelPort,
        *,
        descriptions: str = "v2",
        counter: TokenCounter | None = None,
        config: LoopConfig | None = None,
        artifact_tool: Any | None = None,
    ) -> None:
        self.domain = domain
        self.draft_id = draft_id
        self.model = model
        self.descriptions = descriptions
        self.counter = counter or TokenCounter()
        self.config = config
        #: The one side-effecting tool, or ``None``. Default ``None``, and the
        #: default is the claim: Phase A and Phase B build this worker without
        #: touching this parameter, so their catalogue stays the five read-only
        #: tools and "the agent could not act" remains a fact about the object
        #: graph rather than an observation about its behaviour. ``Toolbox``
        #: already accepts and routes one (``registry.Toolbox(artifact_tool=)``);
        #: what was missing was any way for a caller to reach it, because the
        #: worker builds its toolbox internally. This is that seam and nothing
        #: more -- no policy, no actor, no store is constructed here. A caller
        #: that wants a write capability builds the bound tool itself, which
        #: keeps ``ArtifactWriteTool``'s required-policy argument the only way
        #: one can exist.
        self.artifact_tool = artifact_tool
        self._manuscript_tokens: int | None = None
        self._section_tokens: dict[str, int] = {}

    # -- WorkerPort ---------------------------------------------------------

    def run(
        self, scope: WorkerScope, budget: WorkerBudget, *, attempt: int = 1
    ) -> WorkerResult:
        """Run one scoped review to termination. Never raises for agent behaviour.

        The one exception is a scope naming a section the manuscript does not
        have: that is an orchestrator bug, not agent misbehaviour, and it fails
        loudly here rather than becoming a worker that spends its whole budget
        being refused by its own boundary.
        """
        self._check_scope(scope)
        started = time.perf_counter()

        toolbox = ScopedToolbox(
            Toolbox(
                self.domain,
                self.draft_id,
                descriptions=self.descriptions,
                counter=self.counter,
                artifact_tool=self.artifact_tool,
            ),
            scope,
        )
        task = self._task(scope)
        manager = ContextManager(
            _SYSTEM,
            tool_schemas=toolbox.catalogue(),
            ceiling_tokens=budget.ceiling_tokens,
            counter=self.counter,
        )
        manager.observe({"role": "user", "content": task})

        guard = _DeadlineGuard(
            max_usd=budget.max_usd,
            max_calls=budget.max_calls,
            deadline=(
                time.monotonic() + budget.deadline_s if budget.deadline_s is not None else None
            ),
        )
        config = dataclasses.replace(
            self.config or LoopConfig(), max_steps=budget.max_steps
        )

        trace = run_loop(
            model=self.model,
            toolbox=toolbox,
            context=manager.for_loop(),
            config=config,
            spend_guard=guard,
            domain_name=self.domain.name,
            run_id=f"{scope.worker_id}-{uuid.uuid4().hex[:8]}",
        )

        given = self._context_given(scope, task, toolbox)
        status, detail = self._classify(trace, guard)
        findings = (
            self._findings(trace, scope, partial=status is WorkerStatus.PARTIAL)
            if status in _USABLE
            else ()
        )
        return WorkerResult(
            scope=scope,
            status=status,
            findings=findings,
            context_tokens_given=given,
            trace=trace,
            termination=trace.termination,
            action=_ACTIONS[status],
            attempt=attempt,
            failure_detail=detail,
            out_of_scope_refusals=toolbox.refusals,
            wall_time_s=time.perf_counter() - started,
        )

    # -- scope --------------------------------------------------------------

    def _check_scope(self, scope: WorkerScope) -> None:
        available = self.domain.draft.list_sections(self.draft_id)
        folded = {title.casefold() for title in available}
        unknown = [t for t in scope.sections if t.casefold() not in folded]
        if unknown:
            raise ValueError(
                f"worker {scope.worker_id!r} was assigned section(s) that do not exist in "
                f"draft {self.draft_id!r}: {', '.join(repr(t) for t in unknown)}. "
                f"Available titles: {'; '.join(available)}."
            )

    def _task(self, scope: WorkerScope) -> str:
        titles = "\n".join(f"- {title}" for title in scope.sections)
        return (
            f"Your concern: {scope.concern}\n\n"
            f"Your assigned sections (the only ones you can read):\n{titles}\n\n"
            "Start with draft.list_sections to confirm what you have, then read."
        )

    # -- accounting ---------------------------------------------------------

    def _context_given(
        self, scope: WorkerScope, task: str, toolbox: ScopedToolbox
    ) -> ContextGiven:
        count = self.counter.count
        return ContextGiven(
            system=count(_SYSTEM),
            task=count(task),
            tools=sum(
                count(json.dumps(schema, sort_keys=True)) for schema in toolbox.catalogue()
            ),
            manuscript_reachable=sum(
                self._tokens_for(title) for title in scope.sections
            ),
            manuscript_full=self._full_tokens(),
            tokenizer=self.counter.backend,
        )

    def _tokens_for(self, title: str) -> int:
        """Every token of one section, memoised. Pages through the port.

        Counted from the section text rather than from what the worker actually
        read, because the number being defended is "how much of the manuscript
        was this worker *given access to*" -- the same question the DAG answers
        with "all of it".
        """
        key = title.casefold()
        if key not in self._section_tokens:
            self._section_tokens[key] = self.counter.count(
                _section_text(self.domain, self.draft_id, title)
            )
        return self._section_tokens[key]

    def _full_tokens(self) -> int:
        if self._manuscript_tokens is None:
            self._manuscript_tokens = manuscript_tokens(
                self.domain, self.draft_id, self.counter
            )
        return self._manuscript_tokens

    # -- classification -----------------------------------------------------

    def _classify(
        self, trace: RunTrace, guard: _DeadlineGuard
    ) -> tuple[WorkerStatus, str]:
        """Map a termination and an output onto one status.

        Precedence is deliberate and worth defending: **usability first, cause
        second.** A worker whose tools died after it had already written two
        findings is a ``PARTIAL`` worker, not a ``TOOL_FAILED`` one -- the
        findings are real and throwing them away to preserve a tidier taxonomy
        loses evidence. The cause is not lost either way: ``termination`` and
        ``failure_detail`` ride on every result. The distinct failure statuses
        answer "why is there nothing here", which is only a question when there
        is nothing here.
        """
        has_output = bool(self._raw_findings(trace))
        termination = trace.termination

        if termination is TerminationReason.MODEL_DONE:
            if has_output:
                return WorkerStatus.COMPLETE, ""
            text = trace.final_text.strip().casefold()
            if not text or text.startswith(_NO_FINDINGS):
                return WorkerStatus.EMPTY, "worker read its scope and raised nothing"
            return (
                WorkerStatus.MALFORMED,
                "final output contained no FINDING: line and was not the NO FINDINGS sentinel",
            )

        if has_output:
            return WorkerStatus.PARTIAL, f"stopped early: {termination.value}"

        if termination is TerminationReason.MODEL_LENGTH:
            return (
                WorkerStatus.MALFORMED,
                "model output was cut off by its own length limit before any FINDING: line",
            )
        if termination is TerminationReason.ERROR_FATAL:
            return (
                WorkerStatus.TOOL_FAILED,
                "tools failed on every call for consecutive steps; the loop stopped it",
            )
        if guard.timed_out:
            return WorkerStatus.TIMED_OUT, "wall-clock deadline reached"
        return (
            WorkerStatus.BUDGET_EXHAUSTED,
            f"stopped by {termination.value} with nothing to report",
        )

    # -- output parsing -----------------------------------------------------

    def _raw_findings(self, trace: RunTrace) -> list[tuple[str, str | None]]:
        """``FINDING:``/``QUOTE:`` pairs from every assistant turn, deduped.

        Every turn and not only the last one, because a worker that is stopped
        by its budget never gets to write a summary -- and "partial findings are
        legitimate" is only true if there is somewhere for them to have been
        recorded. The prompt asks for findings as they are established for
        exactly this reason.

        The quote is carried on its own line, attached to the FINDING line above
        it, rather than as a delimited field on the FINDING line itself. Two
        reasons, both about what a model actually emits: a quote is arbitrary
        manuscript prose and will contain any in-line delimiter one could pick
        (dashes, pipes, colons and brackets are all in these fixtures), whereas a
        line-start prefix cannot collide with prose that is being copied out of a
        paragraph; and an optional trailing field on a required line is the
        format models half-fill, while an optional whole line is one they either
        write or omit. A ``QUOTE:`` line with no FINDING above it is dropped
        rather than guessed at.

        Deduplication is exact-text and order-preserving. A model that restates
        the same finding on three turns has produced one finding, and counting
        it three times would inflate the per-worker yield that the whole cost
        comparison divides by. The one thing a restatement may add is a quote:
        the natural worker trajectory is to write a finding down, ground it with
        ``anchor.verify``, then repeat it with the quote attached, and dropping
        the second copy wholesale would discard the anchor the worker went and
        got. So a later restatement fills in a missing quote and never replaces
        one already recorded.
        """
        index_of: dict[str, int] = {}
        out: list[list[Any]] = []
        texts = [step.text for step in trace.steps]
        if trace.final_text and (not texts or texts[-1] != trace.final_text):
            texts.append(trace.final_text)
        last = -1
        for text in texts:
            for line in (text or "").splitlines():
                stripped = line.strip().lstrip("-*• ").strip()
                folded = stripped.casefold()
                if folded.startswith(_FINDING_PREFIX):
                    body = stripped[len(_FINDING_PREFIX) :].strip()
                    if not body:
                        continue
                    if body in index_of:
                        last = index_of[body]
                        continue
                    index_of[body] = len(out)
                    last = len(out)
                    out.append([body, None])
                elif folded.startswith(_QUOTE_PREFIX):
                    quote = _unwrap(stripped[len(_QUOTE_PREFIX) :].strip())
                    if quote and last >= 0 and out[last][1] is None:
                        out[last][1] = quote
                    last = -1
                elif stripped:
                    # Any other prose ends the pair; a QUOTE line two paragraphs
                    # below its finding is not an attribution anyone can audit.
                    last = -1
        return [(text, quote) for text, quote in out]

    def _findings(
        self, trace: RunTrace, scope: WorkerScope, *, partial: bool
    ) -> tuple[Finding, ...]:
        return tuple(
            Finding(
                text=text,
                concern=scope.concern,
                worker_id=scope.worker_id,
                sections=scope.sections,
                partial=partial,
                quote=quote,
            )
            for text, quote in self._raw_findings(trace)
        )


# ---------------------------------------------------------------------------
# Token helpers -- the denominator of the isolation ratio
# ---------------------------------------------------------------------------


def _unwrap(quote: str) -> str:
    """Strip one matching pair of quotation marks, and nothing else.

    One pair, not repeated stripping, and no punctuation trimming: everything
    inside the marks is what the worker claims it read, and silently editing it
    before ``anchor.verify`` sees it would mean the harness, not the worker,
    decided what was verbatim.
    """
    quote = quote.strip()
    for opening, closing in _QUOTE_WRAPPERS:
        if len(quote) >= 2 and quote.startswith(opening) and quote.endswith(closing):
            return quote[1:-1].strip()
    return quote


def _section_text(domain: Domain, draft_id: str, title: str) -> str:
    """Whole section text, assembled through the paginated port.

    Uses the port rather than reaching into an adapter's internals so the
    denominator is the same text the agent could have read, under any adapter.
    """
    first = domain.draft.get_section(draft_id, title, 1)
    parts = [first.text]
    for page in range(2, first.total_pages + 1):
        parts.append(domain.draft.get_section(draft_id, title, page).text)
    return "".join(parts)


def manuscript_tokens(
    domain: Domain, draft_id: str, counter: TokenCounter | None = None
) -> int:
    """Tokens in the whole manuscript: what a DAG reviewer is handed.

    The denominator of every isolation ratio in Phase B, exported so the
    orchestrator and the eval layer compute it the same way a worker does
    rather than approximating it twice.
    """
    counter = counter or TokenCounter()
    return sum(
        counter.count(_section_text(domain, draft_id, title))
        for title in domain.draft.list_sections(draft_id)
    )
