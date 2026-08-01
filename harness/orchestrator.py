"""Orchestration: decide how many workers, what each one may see, what it may spend.

Phase A is not orchestration. It is one actor with dynamic control flow — the
model picks tools and picks when to stop, which is a real property, and it is
still one context, one budget, one voice. Stopping there and calling the result
multi-agent is the specific overclaim this file exists to avoid, because it is
already on a resume about the companion project: three "reviewer agents" that
are three prompts, hardcoded at graph-build time, each handed the entire
manuscript. Three copies of the same context is one agent that ran three times.

So this module commits to two claims that are checkable from its output alone:

**1. Worker count is decided at runtime and is not a constant.**
   ``decide_worker_count`` takes four legible inputs off a cheap
   ``ManuscriptProfile`` plus the triage result, and every one of them can bind.
   Which one bound is written into the event log (``CAPACITY_BOUND``), so the
   claim is falsifiable from a run without reading this source. If the measured
   distribution across manuscripts has one value, that is a negative result and
   gets published as one — the fix is a better policy, not a wider clamp.

**2. Each worker sees a strict subset of the manuscript.**
   ``ScopeAssignment.context_share`` is the fraction of sections a worker may
   read. The baseline's value is 1.0 for every reviewer. Anything below 1.0 is
   the whole technical argument for multi-agent — parallel context isolation,
   not "specialists are smarter" — and it is reported as a number with its ``n``
   or not claimed at all. A one-section manuscript cannot satisfy it; that case
   emits ``SCOPE_NOT_ISOLATED`` rather than quietly reporting 1.0 as a success.

Triage must be cheap, and "cheap" is enforced rather than intended: at most
``TriageConfig.max_model_calls`` model calls (default 1), over the *profile*
only — never manuscript text. A triage pass that reads the paper has spent the
budget it exists to allocate, and its worker count is then a post-hoc
rationalisation of a read that already happened.

Two seams are left open for the rest of Phase B, declared here because the
orchestrator is their only consumer:

    ``WorkerPort``    given a scope and a budget, return findings + usage + trace
    ``SynthesisPort`` given worker results, return the final critique

Both ship with trivial stand-ins (``EchoWorker``, ``ConcatSynthesis``) so this
file is testable on its own. The stand-ins are not placeholders to delete: a
worker that does nothing but echo its scope is the control arm that separates
"the decomposition was good" from "the worker model was good".

``ScopedWorkerAdapter`` binds the real ``harness.worker.Worker`` onto that seam.
The adapter lives here rather than there because the consumer of an interface
should absorb its impedance, and because keeping the translation in one place
means the fold from the worker's seven statuses onto this module's three outcome
flags is a table one can read and argue with instead of a condition scattered
across call sites.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Protocol, Sequence, runtime_checkable

from harness.model import ModelPort, Usage
from harness.ports import Domain, ManuscriptProfile, ToolError

__all__ = [
    "Concern",
    "ConcernRule",
    "ConcatSynthesis",
    "Critique",
    "EchoWorker",
    "EventKind",
    "Finding",
    "Orchestration",
    "OrchestrationEvent",
    "Orchestrator",
    "OrchestratorConfig",
    "Plan",
    "ScopeAssignment",
    "ScopedWorkerAdapter",
    "SynthesisPort",
    "TriageConfig",
    "TriageResult",
    "WorkerBudget",
    "WorkerPort",
    "WorkerResult",
    "decide_worker_count",
]


# ---------------------------------------------------------------------------
# What triage produces
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Concern:
    """One thing worth reviewing, and the minimum needed to review it.

    ``section_titles`` is the load-bearing field. A concern that does not name
    the sections it needs cannot be scoped, and an unscoped concern degrades to
    "read the whole paper", which is the baseline's failure. Triage that returns
    a concern with no resolvable sections has that concern dropped and the drop
    recorded — silently widening its scope to the full manuscript would destroy
    the isolation claim in the one place nobody would look for it.

    ``priority`` in ``[0, 1]`` drives budget allocation, not worker count.
    Keeping those two decisions apart matters: how many workers is a question
    about the manuscript's shape, how much each may spend is a question about
    what is at stake in its concern, and collapsing them makes both unreadable.
    """

    label: str
    rationale: str
    priority: float
    section_titles: tuple[str, ...]

    def __post_init__(self) -> None:
        if not 0.0 <= self.priority <= 1.0:
            raise ValueError(f"priority must be in [0, 1], got {self.priority}")


@dataclass(frozen=True)
class TriageResult:
    """The output of the cheap pass, plus the receipts for how cheap it was.

    ``model_calls`` and ``usage`` are returned rather than inferred so that "the
    triage was cheap" is a measurement in the result object and not a claim in a
    docstring. ``source`` distinguishes a model-authored decomposition from the
    profile-only heuristic, because those two arms have different quality and
    conflating them would make the heuristic look as good as the model or the
    model look as cheap as the heuristic.
    """

    profile: ManuscriptProfile
    concerns: tuple[Concern, ...]
    source: str = "heuristic"
    model_calls: int = 0
    usage: Usage = field(default_factory=Usage)


# ---------------------------------------------------------------------------
# What the orchestrator decides
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkerBudget:
    """What one worker may spend.

    Steps and tokens rather than dollars: the worker is a loop, and the loop's
    own guards are step- and token-shaped. A dollar ceiling belongs to
    ``SpendGuard`` at the run level, where it can see calls this orchestrator
    never made.
    """

    max_steps: int
    max_tokens: int


@dataclass(frozen=True)
class ScopeAssignment:
    """One worker: one concern, the sections it needs, the budget it gets.

    ``section_titles`` is the *entire* manuscript access this worker will be
    granted. It is the isolation claim in data form, and ``context_share``
    turns it into the number that either beats the baseline's 1.0 or does not.
    """

    worker_id: str
    draft_id: str
    concern: Concern
    section_titles: tuple[str, ...]
    budget: WorkerBudget
    manuscript_section_count: int

    @property
    def context_share(self) -> float:
        """Fraction of the manuscript's sections this worker may read.

        Sections, not tokens, because sections are what the scope actually
        restricts; a token share would be a better number and would require
        reading the manuscript to compute, which triage is forbidden from doing.
        """
        if self.manuscript_section_count <= 0:
            return 1.0
        return len(self.section_titles) / self.manuscript_section_count

    @property
    def is_isolated(self) -> bool:
        """True when this worker sees strictly less than the whole manuscript."""
        return len(self.section_titles) < self.manuscript_section_count


class EventKind(str, Enum):
    """Orchestration-level guards, kept separate from ``trace.BindKind``.

    ``BindKind`` records what bound inside one loop. These record what bound
    across workers — a different scope with a different denominator, and mixing
    them would make "bind rate" ambiguous about which population it is over.
    """

    TRIAGE_MODEL_CALL = "triage_model_call"
    TRIAGE_FALLBACK = "triage_fallback"
    CAPACITY_BOUND = "capacity_bound"
    CONCERN_DEFERRED = "concern_deferred"
    CONCERN_DROPPED_NO_SECTIONS = "concern_dropped_no_sections"
    CONCERN_DROPPED_UNAFFORDABLE = "concern_dropped_unaffordable"
    WORKER_UNDERFUNDED = "worker_underfunded"
    SCOPE_TRUNCATED = "scope_truncated"
    SCOPE_NOT_ISOLATED = "scope_not_isolated"
    WORKER_BUDGET_EXHAUSTED = "worker_budget_exhausted"
    WORKER_OVERSPENT = "worker_overspent"
    WORKER_FAILED = "worker_failed"
    WORKER_EMPTY = "worker_empty"
    WORKER_RETRIED = "worker_retried"
    WORKER_REASSIGN_DECLINED = "worker_reassign_declined"


@dataclass(frozen=True)
class OrchestrationEvent:
    kind: EventKind
    subject: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind.value, "subject": self.subject, "detail": self.detail}


@dataclass(frozen=True)
class Plan:
    """The decomposition, decided before any worker runs.

    Separated from execution on purpose: "was the decomposition sensible before
    the first worker call?" is a hand-labelable eval dimension, and it is only
    labelable if the plan exists as an object that predates the results.
    """

    draft_id: str
    triage: TriageResult
    assignments: tuple[ScopeAssignment, ...]
    deferred: tuple[Concern, ...] = ()
    events: tuple[OrchestrationEvent, ...] = ()

    @property
    def worker_count(self) -> int:
        return len(self.assignments)

    @property
    def mean_context_share(self) -> float:
        """The isolation number. Report it with ``n = worker_count``, always."""
        if not self.assignments:
            return 0.0
        return sum(a.context_share for a in self.assignments) / len(self.assignments)

    @property
    def max_context_share(self) -> float:
        return max((a.context_share for a in self.assignments), default=0.0)


# ---------------------------------------------------------------------------
# Seams for the rest of Phase B
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    """One criticism, grounded or not, with the provenance to audit it.

    ``quote`` is optional and its absence is informative: a finding with no
    verbatim anchor is one the worker never grounded, and synthesis is expected
    to treat it differently rather than averaging it in.

    ``worker_id``, ``sections`` and ``partial`` travel with the payload rather
    than being reconstructed by joining against the plan. A synthesis step that
    iterates findings and forgets which result they came from is the obvious way
    for the partial label to be lost, and a lost partial label is a caveated
    claim promoted to a confident one. ``section`` is populated only when the
    finding is attributable to exactly one section, so it is never a lie about
    where the evidence came from; ``sections`` always carries the full scope.
    """

    concern: str
    text: str
    section: str | None = None
    quote: str | None = None
    confidence: float = 0.5
    worker_id: str = ""
    sections: tuple[str, ...] = ()
    partial: bool = False


@dataclass(frozen=True)
class WorkerResult:
    """What one worker returns. The orchestrator never sees its context.

    Three outcome flags, not two, and the third is the one that is easy to get
    wrong. ``harness.worker`` classifies into seven statuses; they fold onto
    these flags as follows, and the fold is a decision this module owns:

    ====================  ==========  ========  =======  ====================
    worker status         exhausted   failed    empty    reading
    ====================  ==========  ========  =======  ====================
    ``COMPLETE``          no          no        no       covered, findings
    ``PARTIAL``           **yes**     no        no       covered, incomplete
    ``EMPTY``             no          no        **yes**  covered, clean nil
    ``BUDGET_EXHAUSTED``  **yes**     no        no       not covered
    ``TIMED_OUT``         **yes**     no        no       not covered
    ``MALFORMED``         no          **yes**   no       not covered
    ``TOOL_FAILED``       no          **yes**   no       not covered
    ====================  ==========  ========  =======  ====================

    ``EMPTY`` is deliberately neither degraded nor failed. A worker that read
    its whole scope and honestly raised nothing has *covered its concern*; the
    absence of findings is its answer, not its failure. Folding it into
    ``failed`` would inflate the worker-failure rate — a published Phase B
    benchmark — with clean runs, and folding it into ``exhausted`` would make
    the final review report a concern as uninvestigated when it was investigated
    and came back clean. Both errors are invisible downstream because the
    finding list looks identical in all three cases. Hence the separate flag and
    ``Orchestration.uncovered_concerns``, which counts ``EMPTY`` as covered.

    ``status`` and ``action`` carry the worker's own vocabulary through verbatim
    (as plain strings, so this module does not import an implementation of its
    own seam). Nothing here fabricates a finding for a degraded worker: the
    named failure mode is the baseline's synthetic rating-5 vote, which enters
    aggregation indistinguishable from a real one.

    ``trace`` is whatever the worker's loop produced. Typed loosely so this
    module does not depend on the worker's internals; the orchestrator only ever
    forwards it.
    """

    worker_id: str
    concern_label: str
    findings: tuple[Finding, ...] = ()
    usage: Usage = field(default_factory=Usage)
    steps: int = 0
    trace: Any = None
    exhausted: bool = False
    failed: bool = False
    empty: bool = False
    error: str = ""
    status: str = ""
    """The worker's own status value, verbatim. Empty when the worker did not
    report one, which is the case for the stand-ins."""

    action: str = ""
    """The worker's ``NextAction`` recommendation, verbatim. A recommendation:
    the orchestrator decides (see ``Orchestrator.run``)."""

    attempt: int = 1
    isolation_ratio: float | None = None
    """Measured context share, in tokens, including prompt and schema overhead
    on both sides. ``None`` when the worker did not measure it — reported as
    unknown rather than as 1.0, because a missing measurement and a worker that
    saw everything are different facts."""

    @property
    def degraded(self) -> bool:
        """Ran out of allowance or broke. ``EMPTY`` is neither."""
        return self.exhausted or self.failed

    @property
    def covered_its_concern(self) -> bool:
        """True when this concern was actually investigated to a conclusion.

        A partial result counts: it read something and raised something. An
        empty result counts: it read its scope and raised nothing. A worker that
        stopped with nothing to show does not.
        """
        return bool(self.findings) or self.empty


@dataclass(frozen=True)
class Critique:
    """The final output, assembled from results the orchestrator never saw in full."""

    text: str
    findings: tuple[Finding, ...] = ()
    usage: Usage = field(default_factory=Usage)
    verifications: int = 0
    """How many times synthesis spent a step checking a worker's claim rather
    than trusting it. The actual lesson of orchestration is that this number is
    a decision, so it is reported instead of assumed to be zero."""


@runtime_checkable
class WorkerPort(Protocol):
    """One worker. Given a scope and a budget, return findings, usage and a trace.

    Contract, in full:

    - It may read **only** ``assignment.section_titles``, and in the shipped
      implementation this is enforced *below the prompt*: ``worker.ScopedToolbox``
      refuses ``draft.get_section`` for an unassigned title with a prompt-shaped
      ``ToolError``, and ``draft.list_sections`` returns only the assigned
      titles, so the reachable world is defined by the tool layer rather than
      requested by the system message. That upgrade matters to the claim being
      made: "we told the model not to" has a compliance rate, "the call raises"
      is an invariant, and only the second one supports an isolation number.

      One residual leak, documented rather than papered over: ``anchor.verify``
      is unscoped. A worker could in principle probe text outside its scope one
      guessed verbatim quote at a time. It is left open because closing it would
      break grounding for every legitimate quote, and because guessing a
      sentence you have never read is not a practical exfiltration path — but
      the isolation claim is "enforced for the reader, open for the verifier",
      not "airtight".

    - It must not exceed ``assignment.budget``. If it stops because it hit a
      ceiling it says so through ``status``/``exhausted`` with whatever partial
      findings it has — silence and exhaustion must be distinguishable. Token
      spend accumulated *across* steps is not something the worker's own guards
      can see, so the orchestrator checks it afterwards against the ledger and
      records ``WORKER_OVERSPENT``.

    - It may raise. The orchestrator catches, records ``WORKER_FAILED``, and
      proceeds degraded without retrying: an exception is a contract breach, not
      a fumbled output format.

    - ``attempt`` is passed by the orchestrator on a retry so the worker can
      carry it on its result. A worker that ignores it still works; a worker
      that records it makes "we retried 4 of 11 workers" a count over rows.
    """

    def run(self, assignment: ScopeAssignment, *, attempt: int = 1) -> WorkerResult:
        ...


@runtime_checkable
class SynthesisPort(Protocol):
    """Aggregate worker results into one critique.

    It receives the ``WorkerResult`` objects and the cheap ``ManuscriptProfile``
    — deliberately not the manuscript and not the workers' contexts. That is the
    hard part of orchestration and the part most easily skipped: deciding how
    much to trust a summary you cannot check without spending a step to check
    it. ``Critique.verifications`` is where that decision is reported.
    """

    def synthesize(
        self, profile: ManuscriptProfile, results: Sequence[WorkerResult]
    ) -> Critique:
        ...


class EchoWorker:
    """Stand-in ``WorkerPort``: one finding per scoped section, no model.

    Deterministic, free, and useful beyond bootstrapping — it is the control arm
    that isolates decomposition quality from worker quality, because its output
    is a pure function of the scope it was handed.
    """

    def __init__(self, *, per_section: int = 1) -> None:
        self.per_section = per_section
        self.seen: list[ScopeAssignment] = []

    def run(self, assignment: ScopeAssignment, *, attempt: int = 1) -> WorkerResult:
        self.seen.append(assignment)
        findings = tuple(
            Finding(
                concern=assignment.concern.label,
                text=f"{assignment.concern.label}: reviewed {title!r}",
                section=title,
                worker_id=assignment.worker_id,
                sections=assignment.section_titles,
            )
            for title in assignment.section_titles
            for _ in range(self.per_section)
        )
        return WorkerResult(
            worker_id=assignment.worker_id,
            concern_label=assignment.concern.label,
            findings=findings,
            steps=len(assignment.section_titles),
            status="complete",
            action="proceed",
            attempt=attempt,
        )


class ConcatSynthesis:
    """Stand-in ``SynthesisPort``: concatenate, trusting everything, verifying nothing.

    Its ``verifications=0`` is not a placeholder value, it is the honest reading
    of what it does, and it is the baseline any real synthesis has to beat.
    Degraded results are marked in the text rather than dropped, because a
    critique that silently omits a failed worker's section reads as complete.
    """

    def synthesize(
        self, profile: ManuscriptProfile, results: Sequence[WorkerResult]
    ) -> Critique:
        findings = tuple(f for r in results for f in r.findings)
        lines = [f"Critique of {profile.title!r} ({len(results)} workers)."]
        for result in results:
            note = ""
            if result.failed:
                note = " [worker failed; this concern is uncovered]"
            elif result.exhausted:
                note = " [budget exhausted; partial]"
            elif result.empty:
                note = " [investigated; nothing to raise]"
            lines.append(
                f"- {result.concern_label}: {len(result.findings)} finding(s){note}"
            )
        return Critique(text="\n".join(lines), findings=findings, verifications=0)


# ---------------------------------------------------------------------------
# The adapter onto harness.worker
# ---------------------------------------------------------------------------

#: The status fold, stated once as data so it can be read without tracing code.
#: See ``WorkerResult`` for the argument, in particular for why ``empty`` is a
#: third flag rather than a value of one of the other two.
EXHAUSTED_STATUSES = frozenset({"partial", "budget_exhausted", "timed_out"})
FAILED_STATUSES = frozenset({"malformed", "tool_failed"})
EMPTY_STATUSES = frozenset({"empty"})

#: Which worker recommendations this orchestrator is prepared to act on. See
#: ``Orchestrator.run`` for why ``reassign`` is not among them.
RETRYABLE_ACTIONS = frozenset({"retry"})


class ScopedWorkerAdapter:
    """Adapts ``harness.worker.Worker`` onto this module's ``WorkerPort``.

    The two halves of Phase B were built concurrently against a Protocol rather
    than against each other, so their type sets differ, and one of them owes the
    other an adapter. It lives here because the orchestrator owns the seam: the
    consumer defines the interface, and the consumer absorbs the impedance.

    Two things this deliberately does *not* do:

    - **It does not import ``harness.worker`` at module scope.** The import is
      inside ``run``. Importing an implementation of your own Protocol at module
      level inverts the dependency direction and would mean every consumer of
      ``orchestrator`` — including a synthesis module that never spawns a worker
      — transitively pulls in a loop, a toolbox and a tokenizer. Everything the
      adapter reads on the way back out is read as a *value*
      (``status.value``, ``action.value``), never as a type, so no isinstance
      check ties this file to that one.

    - **It does not re-derive anything the worker already measured.**
      ``isolation_ratio`` comes from ``ContextGiven``, which counts real tokens
      with a named tokenizer and charges prompt overhead to both sides of the
      ratio. The plan's ``context_share`` is a section count made before any
      text was read; keeping both is the point, because the second is a
      prediction and the first is a measurement, and a prediction that stops
      matching its measurement is a bug worth seeing.

    Budget translation is the one lossy step, and it is lossy in a stated
    direction. ``WorkerBudget.max_tokens`` here is a *cumulative* allowance
    across the worker's whole run; ``worker.WorkerBudget.ceiling_tokens`` is a
    *window* ceiling. Mapping one onto the other bounds any single window by the
    whole allowance, which is necessary but not sufficient: eight steps of 5k
    each stay under a 20k window while spending 40k. So the cumulative share is
    enforced after the fact, from the trace, as ``WORKER_OVERSPENT``. The
    alternative — inventing a per-step token guard inside a module I do not own
    — would be a second budget mechanism competing with the worker's own four.
    """

    def __init__(self, inner: Any, *, max_usd: float = 0.50) -> None:
        self.inner = inner
        self.max_usd = max_usd

    def run(self, assignment: ScopeAssignment, *, attempt: int = 1) -> WorkerResult:
        from harness.worker import WorkerBudget as _WorkerBudget, WorkerScope as _WorkerScope

        scope = _WorkerScope(
            worker_id=assignment.worker_id,
            concern=f"{assignment.concern.label}: {assignment.concern.rationale}",
            sections=tuple(assignment.section_titles),
        )
        budget = _WorkerBudget(
            max_steps=assignment.budget.max_steps,
            max_usd=self.max_usd,
            ceiling_tokens=assignment.budget.max_tokens,
        )
        result = self.inner.run(scope, budget, attempt=attempt)
        return self.translate(assignment, result)

    @staticmethod
    def translate(assignment: ScopeAssignment, result: Any) -> WorkerResult:
        """Fold a ``worker.WorkerResult`` onto the orchestrator's flags.

        Static and separate from ``run`` so the fold can be tested against a
        constructed result without standing up a loop, and so a different worker
        implementation that produces the same shape can reuse it.

        ``quote`` is carried through and never synthesised here. It is the only
        field on a ``Finding`` that synthesis can check without reading the
        manuscript, so a translation step that drops it leaves ``anchor.verify``
        with nothing to check on the real path while every hand-constructed
        finding in a test still carries one -- an inert verifier that measures
        as working.
        """
        status = _value(result.status)
        findings = tuple(
            Finding(
                concern=assignment.concern.label,
                text=f.text,
                section=f.sections[0] if len(f.sections) == 1 else None,
                quote=getattr(f, "quote", None),
                worker_id=f.worker_id,
                sections=tuple(f.sections),
                partial=f.partial,
            )
            for f in result.findings
        )
        trace = getattr(result, "trace", None)
        given = getattr(result, "context_tokens_given", None)
        return WorkerResult(
            worker_id=assignment.worker_id,
            concern_label=assignment.concern.label,
            findings=findings,
            usage=trace.usage if trace is not None else Usage(),
            steps=trace.total_steps if trace is not None else 0,
            trace=trace,
            exhausted=status in EXHAUSTED_STATUSES,
            failed=status in FAILED_STATUSES,
            empty=status in EMPTY_STATUSES,
            error=getattr(result, "failure_detail", ""),
            status=status,
            action=_value(getattr(result, "action", "")),
            attempt=getattr(result, "attempt", 1),
            isolation_ratio=given.isolation_ratio if given is not None else None,
        )


def _value(item: Any) -> str:
    """The string behind a ``str``-Enum member, without importing the Enum."""
    return getattr(item, "value", item) or ""


# ---------------------------------------------------------------------------
# Configuration -- every constant here is a defended default, not a taste
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TriageConfig:
    max_model_calls: int = 1
    """One call, over the profile only. Zero when no model is bound. A triage
    pass that costs several calls is competing with the workers it is supposed
    to fund."""

    max_concerns: int = 8
    """A hard stop on what triage may return before the worker-count policy even
    looks at it. A model asked for concerns will happily produce twenty; the cap
    keeps a runaway triage from turning into a runaway bill one layer down."""


@dataclass(frozen=True)
class OrchestratorConfig:
    """Bounds and rates. Each default is defended in its own docstring."""

    min_workers: int = 1
    """One, not zero. A manuscript always deserves a look; the degenerate case
    is a small N, never an empty plan."""

    max_workers: int = 6
    """Above six, synthesis is holding apart more independent claim sets than
    one call can keep straight, and the token multiplier stops paying for
    itself. Also honest: nothing here has been measured above six."""

    tokens_per_worker: int = 2500
    """Material floor. Roughly seven fixture pages. Below this a worker's whole
    scope fits in a couple of tool calls, so spawning it costs more in prompt
    and synthesis overhead than reading the text directly would have."""

    max_scope_fraction: float = 0.6
    """No worker may be granted more than this fraction of the sections. This is
    what makes ``is_isolated`` true by construction for any manuscript with two
    or more sections, rather than true by luck of how triage happened to
    resolve."""

    total_worker_steps: int = 40
    total_worker_tokens: int = 80_000
    """The pool split across all workers. Fixed at the orchestration level so
    that "N workers" is never a way to multiply the bill: adding a worker
    divides the same pool, which is also why worker count has to be a real
    decision rather than a maximum.

    Was 24/48_000, and that was too small to buy anything. Measured on the real
    ``gpt-5.2`` path, 3 fixture manuscripts × 2 replicates (n = 6
    orchestrations, n = 30 workers per arm): at 24 steps, **29 of 30 workers
    terminated on ``STEP_BUDGET`` having produced no output at all** — they
    spent every step paging through their scope and were cut off before the
    turn in which they would have written a finding. Steps used equalled steps
    allocated for 30 of 30. At 40, producers went 1/30 → 11/30, findings 5 →
    77, and cost per finding $0.0993 → $0.0123. The worker prompt is unchanged
    between the two arms and the quote fabrication rate is indistinguishable
    (0.0658, n = 76, against the 0.0476, n = 21 baseline; Fisher two-sided
    p = 1.0).

    40 is the measured floor and not a ceiling: 60 raised producers to 23/30,
    but on a quote population that had shifted from abstract prose into
    LaTeX-heavy derivations the unverified rate rose to 0.1399 (n = 143), which
    is not a difference this ``n`` can attribute. See ``docs/WORKER_YIELD.md``
    for both arms and for why the real fix is to allocate steps by scope size
    rather than by priority — this pool is blind to how much text a worker was
    given, so raising it over-funds the short scopes to bring the medium ones
    over the line and still cannot fund the longest."""

    min_worker_steps: int = 3
    """Read a section, ground a quote, report. Under three steps a worker cannot
    produce an anchored finding, so a fourth worker funded below the floor is
    strictly worse than three funded above it — which is why the floor also caps
    worker count.

    Note that three is a floor on *arithmetic*, not an adequate allowance: the
    measurement above found a worker needs ``ceil(pages / parallel_tool_width)
    + 2`` steps, which is 4–10 on this corpus. The floor stops a worker being
    funded at zero; it does not promise one funded at the floor can finish."""

    min_worker_tokens: int = 4_000

    assumed_parallel_reads: int = 2
    """How many ``get_section`` pages a worker is assumed to fetch per step,
    used only by size-aware allocation.

    Observed parallel tool width on the real ``gpt-5.2`` path was 1–4
    (``docs/WORKER_YIELD.md`` §1); the one worker that finished did 3 and 4.
    Two is deliberately at the pessimistic end of the observed range, because
    the error is not symmetric: over-funding a worker wastes steps it does not
    spend, while under-funding it by one step costs its entire output. A worker
    that reads its scope in wider batches than assumed simply arrives at its
    writing turn early."""

    steps_read_overhead: int = 2
    """The two steps that are not reading: one to ``list_sections`` and orient,
    one to write the findings. This is the ``+ 2`` in ``ceil(pages / width) +
    2``, and it is the term whose absence made the failure discontinuous — the
    step the budget took away was always the writing step."""

    max_worker_retries: int = 1
    """At most one extra attempt, and only for the two failure classes a second
    attempt can actually fix (see ``Orchestrator.run``). One rather than two
    because the second retry has never been observed to help in any failure
    class enumerated here, and because each attempt multiplies realised cost
    against a plan that was priced for one."""

    worker_max_usd: float = 0.50
    """A per-worker dollar backstop, passed through to the worker's own guard.
    Not an allocated share: the pool this orchestrator splits is steps and
    tokens, because a dollar figure cannot be divided at plan time without
    knowing the model's price, and a budget that silently assumes a price is how
    a spend ledger becomes fiction."""

    triage: TriageConfig = field(default_factory=TriageConfig)


# ---------------------------------------------------------------------------
# Heuristic triage: concerns that follow from structure alone
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConcernRule:
    """A concern that fires only when the manuscript has the material for it.

    Keyword matching over section titles, which is crude and deliberately so:
    the rule set is the *floor*, the thing that still works when the model is
    absent or returns nonsense. Its job is to be honest about what it can see,
    not to be clever. A rule whose sections do not exist does not fire, so a
    two-section note cannot manufacture five concerns.
    """

    label: str
    rationale: str
    priority: float
    keywords: tuple[str, ...]


CONCERN_RULES: tuple[ConcernRule, ...] = (
    ConcernRule(
        label="claims_vs_evidence",
        rationale="Do the reported results support the claims made for them?",
        priority=1.0,
        keywords=("experiment", "result", "evaluation", "empirical", "ablation"),
    ),
    ConcernRule(
        label="method_soundness",
        rationale="Is the method specified precisely enough to be wrong?",
        priority=0.8,
        keywords=("method", "approach", "model", "algorithm", "architecture", "training"),
    ),
    ConcernRule(
        label="reproducibility",
        rationale="Could someone else run this from what is written down?",
        priority=0.7,
        keywords=("appendix", "implementation", "detail", "supplement", "proof", "additional"),
    ),
    ConcernRule(
        label="related_work_coverage",
        rationale="Is the positioning against prior work complete and fair?",
        priority=0.6,
        keywords=("introduction", "related", "background", "motivation", "reference"),
    ),
    ConcernRule(
        label="framing_and_overclaim",
        rationale="Does the framing promise more than the body delivers?",
        priority=0.5,
        keywords=("abstract", "conclusion", "discussion", "summary"),
    ),
)


def _match_sections(profile: ManuscriptProfile, keywords: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        title
        for title in profile.section_titles
        if any(k in title.casefold() for k in keywords)
    )


def heuristic_concerns(
    profile: ManuscriptProfile, *, rules: Sequence[ConcernRule] = CONCERN_RULES
) -> tuple[Concern, ...]:
    """Concerns derivable from the profile with no model call at all."""
    concerns = []
    for rule in rules:
        sections = _match_sections(profile, rule.keywords)
        if not sections:
            continue
        concerns.append(
            Concern(
                label=rule.label,
                rationale=rule.rationale,
                priority=rule.priority,
                section_titles=sections,
            )
        )
    return tuple(concerns)


# ---------------------------------------------------------------------------
# The worker-count policy
# ---------------------------------------------------------------------------


def decide_worker_count(
    profile: ManuscriptProfile,
    concern_count: int,
    config: OrchestratorConfig,
) -> tuple[int, str]:
    """How many workers, and which input bound the answer.

    ``N = clamp(min(demand, capacity), min_workers, max_workers)`` where

    - **demand** is ``concern_count`` — triage found this many things to look at;
    - **capacity** is the smallest of three supplies:

      * ``total_tokens // tokens_per_worker`` — how many worker-sized pieces of
        manuscript actually exist. A short paper cannot keep six workers busy no
        matter how many concerns triage lists;
      * ``section_count`` — a worker with no section is not a worker, and scope
        assignment cannot hand out what is not there;
      * ``total_worker_steps // min_worker_steps`` — the budget pool. Funding a
        worker below the floor buys a worker that cannot finish, so the pool is
        a cap on count and not merely on spend.

    Every one of those is a property of *this* manuscript or *this* triage, and
    the second return value names which one bound so the log can be audited
    without re-deriving the arithmetic. If a measured distribution over
    manuscripts still comes out constant, the honest report is that this policy
    is not discriminative on that corpus — not a wider clamp.
    """
    section_count = len(profile.section_titles)
    supplies = {
        "demand": concern_count,
        "tokens": profile.total_tokens // max(1, config.tokens_per_worker),
        "sections": section_count,
        "budget": config.total_worker_steps // max(1, config.min_worker_steps),
        "max_workers": config.max_workers,
    }
    bound_by = min(supplies, key=lambda k: (supplies[k], k))
    n = max(config.min_workers, min(supplies.values()))
    if n >= config.max_workers:
        bound_by = "max_workers"
    elif n == config.min_workers and min(supplies.values()) < config.min_workers:
        bound_by = "min_workers"
    return n, bound_by


# ---------------------------------------------------------------------------
# Budget allocation
# ---------------------------------------------------------------------------


def _largest_remainder(total: int, weights: Sequence[float], floor: int) -> list[int]:
    """Split ``total`` into ``len(weights)`` parts that sum to exactly ``total``.

    Floor first, then distribute the remainder in proportion to weight, then
    hand out the rounding leftovers by largest fractional part.

    Why priority-weighted rather than an equal split, since that is a real
    choice: triage has already ranked the concerns, and an equal split throws
    that ranking away at the exact moment it is actionable — the same spend on
    "the central empirical claim is unsupported" as on "the notation in §2 is
    inconsistent". Why a floor rather than pure proportionality: a worker funded
    below the point where it can read a section and ground a quote returns
    nothing while still costing a synthesis slot, which is worse than not
    spawning it. Floor-then-weight keeps both properties, and the sum is exact
    so the pool is never quietly overspent by rounding.
    """
    n = len(weights)
    if n == 0:
        return []
    base = floor * n
    if base > total:  # pragma: no cover - prevented by decide_worker_count
        raise ValueError("floor budget exceeds the pool; worker count was not capped")
    remainder = total - base
    mass = sum(weights) or float(n)
    exact = [remainder * (w or 0.0) / mass for w in weights]
    parts = [int(math.floor(x)) for x in exact]
    leftover = remainder - sum(parts)
    order = sorted(range(n), key=lambda i: (-(exact[i] - parts[i]), i))
    for i in order[:leftover]:
        parts[i] += 1
    return [floor + p for p in parts]


# ---------------------------------------------------------------------------
# Size-aware allocation (flagged off; see SIZE_AWARE_STEP_ALLOCATION_ENV)
# ---------------------------------------------------------------------------

SIZE_AWARE_STEP_ALLOCATION_ENV = "SIZE_AWARE_STEP_ALLOCATION"
"""Off by default. The default is the behaviour measured in
``docs/WORKER_YIELD.md`` — a pool of 40 steps split by concern priority — and a
head-to-head benchmark is differenced against exactly that. Changing allocation
by default would move the system under test out from under a measurement in
flight, which is the failure mode this repo has hit more than once. Set
``SIZE_AWARE_STEP_ALLOCATION=1`` for the arm measured in
``docs/WORKER_YIELD_V2.md``."""


def size_aware_allocation_enabled() -> bool:
    """Whether the next ``plan`` allocates steps by scope size.

    Read per call rather than captured at import, so an A/B measurement can flip
    arms inside one process without reloading the module — which is also what
    makes the two arms share every other line of code.
    """
    return (os.getenv(SIZE_AWARE_STEP_ALLOCATION_ENV) or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def required_steps(pages: int, config: OrchestratorConfig) -> int:
    """Steps a worker needs to read ``pages`` and write one finding.

    ``ceil(pages / assumed_parallel_reads) + steps_read_overhead``, floored at
    ``min_worker_steps``. This is the requirement measured in
    ``docs/WORKER_YIELD.md`` §2 and not a new model of anything: 30 of 30
    workers spent exactly their allocation, and the one that finished was the
    one whose scope fit.

    A scope of unknown size (``pages == 0``, an adapter that does not publish
    ``section_pages``) returns the floor, so an adapter without sizes degrades
    to something no worse than the priority split rather than to zero.
    """
    if pages <= 0:
        return config.min_worker_steps
    width = max(1, config.assumed_parallel_reads)
    return max(
        config.min_worker_steps,
        math.ceil(pages / width) + config.steps_read_overhead,
    )


def _size_aware_steps(
    total: int,
    requirements: Sequence[int],
    weights: Sequence[float],
    floor: int,
) -> tuple[list[int], int]:
    """Fund requirements in order, dropping the tail rather than under-funding.

    Returns ``(steps, funded_count)``. ``requirements`` and ``weights`` must
    already be in the order the caller wants them funded — the orchestrator
    sorts by descending priority, so what gets dropped is the concern triage
    ranked last.

    **The design decision this function is.** When the pool cannot fund every
    scope to its requirement there are two options: N workers at a fraction of
    what they need, or fewer workers each fully funded. This picks the second,
    and the reason is that worker yield is a step function, not a ramp. From
    ``docs/WORKER_YIELD.md``: the loop returns on ``STEP_BUDGET`` *before*
    issuing the model call that would have written the text, so a worker one
    step short produces exactly what a worker five steps short produces —
    nothing. Under a step function, ``k`` funded workers beat ``N`` at
    ``k/N`` funding for every ``k < N``, because the second term is zero. An
    equal-fraction split is only defensible if partial funding buys partial
    output, and the measurement says it buys none.

    The cost is real and is not hidden: the dropped concerns go into
    ``Plan.deferred`` and therefore into ``uncovered_concerns``. Coverage is
    traded for yield, deliberately, and the trade is visible in the accounting
    rather than absorbed into a worker that silently returns nothing — which is
    what the priority split was already doing, minus the honesty.

    Whatever is left after every funded worker has its requirement is
    distributed by ``weights``. That is where priority survives: it no longer
    decides whether a worker can read at all, it buys depth above the read
    requirement. Ties and rounding go through ``_largest_remainder`` so the pool
    still sums exactly.
    """
    n = len(requirements)
    if n == 0:
        return [], 0

    funded = n
    while funded > 1 and sum(requirements[:funded]) > total:
        funded -= 1

    need = list(requirements[:funded])
    if sum(need) > total:
        # One worker whose scope is bigger than the whole pool. Hand it
        # everything -- there is nothing better available -- and let the caller
        # emit WORKER_UNDERFUNDED rather than pretend this is a funded plan.
        return [max(floor, total)], 1

    leftover = total - sum(need)
    bonus = _largest_remainder(leftover, list(weights[:funded]), 0)
    return [max(floor, need[i] + bonus[i]) for i in range(funded)], funded


# ---------------------------------------------------------------------------
# The orchestrator
# ---------------------------------------------------------------------------


_TRIAGE_SYSTEM = (
    "You are triaging a manuscript for peer review. You are shown only its "
    "structure, never its text. List the distinct concerns a reviewer should "
    "investigate, and for each, the section titles needed to investigate it. "
    'Reply with JSON: {"concerns": [{"label": ..., "rationale": ..., '
    '"priority": 0.0-1.0, "sections": [...]}]}. Name only titles from the list.'
)


class Orchestrator:
    """Triage, decompose, dispatch, synthesise.

    Holds no manuscript text. It reads a profile, hands out scopes, and receives
    summaries — which is the same information asymmetry a real orchestrator has
    and the reason synthesis is hard. Giving this object the manuscript "just
    for synthesis" would dissolve the whole experiment.
    """

    def __init__(
        self,
        *,
        domain: Domain,
        worker: WorkerPort,
        synthesis: SynthesisPort,
        config: OrchestratorConfig | None = None,
        model: ModelPort | None = None,
    ) -> None:
        self.domain = domain
        self.worker = worker
        self.synthesis = synthesis
        self.config = config or OrchestratorConfig()
        self.model = model

    # -- triage ------------------------------------------------------------

    def triage(self, draft_id: str) -> tuple[TriageResult, list[OrchestrationEvent]]:
        """The cheap pass: one profile read, at most one model call."""
        profile = self.domain.draft.profile(draft_id)
        events: list[OrchestrationEvent] = []
        fallback = heuristic_concerns(profile)

        if self.model is None or self.config.triage.max_model_calls < 1:
            return TriageResult(profile=profile, concerns=fallback), events

        prompt = json.dumps(
            {
                "title": profile.title,
                "sections": list(profile.section_titles),
                "approx_tokens": profile.total_tokens,
                "reference_count": profile.reference_count,
                "has_figures": profile.has_figures,
                "has_tables": profile.has_tables,
            }
        )
        response = self.model.complete(
            [
                {"role": "system", "content": _TRIAGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            [],
        )
        events.append(
            OrchestrationEvent(EventKind.TRIAGE_MODEL_CALL, draft_id, "profile-only triage")
        )
        concerns = _parse_concerns(response.text, profile, self.config.triage.max_concerns)
        if not concerns:
            events.append(
                OrchestrationEvent(
                    EventKind.TRIAGE_FALLBACK,
                    draft_id,
                    "model triage unusable; using structural rules",
                )
            )
            return (
                TriageResult(
                    profile=profile,
                    concerns=fallback,
                    source="heuristic_after_model",
                    model_calls=1,
                    usage=response.usage,
                ),
                events,
            )
        return (
            TriageResult(
                profile=profile,
                concerns=concerns,
                source="model",
                model_calls=1,
                usage=response.usage,
            ),
            events,
        )

    # -- planning ----------------------------------------------------------

    def plan(self, draft_id: str) -> Plan:
        """Decide worker count, scopes and budgets. No worker has run yet."""
        cfg = self.config
        triage, events = self.triage(draft_id)
        profile = triage.profile
        section_count = len(profile.section_titles)

        usable = []
        for concern in triage.concerns:
            scoped = _resolve_sections(concern, profile)
            if not scoped:
                events.append(
                    OrchestrationEvent(
                        EventKind.CONCERN_DROPPED_NO_SECTIONS,
                        concern.label,
                        "no section of this manuscript matched; not widened to the full text",
                    )
                )
                continue
            usable.append(replace(concern, section_titles=scoped))

        usable.sort(key=lambda c: (-c.priority, c.label))

        n, bound_by = decide_worker_count(profile, len(usable), cfg)
        n = min(n, len(usable)) if usable else 0
        events.append(
            OrchestrationEvent(
                EventKind.CAPACITY_BOUND,
                bound_by,
                f"N={n} from concerns={len(usable)} sections={section_count} "
                f"tokens={profile.total_tokens}",
            )
        )

        chosen, deferred = usable[:n], tuple(usable[n:])
        for concern in deferred:
            events.append(
                OrchestrationEvent(
                    EventKind.CONCERN_DEFERRED,
                    concern.label,
                    f"capacity {n} reached; concern not covered by any worker",
                )
            )

        cap = max(1, int(cfg.max_scope_fraction * section_count))

        # The sections each chosen worker will actually be given, decided before
        # allocation so that a scope is sized on what will be read rather than
        # on what triage asked for. The SCOPE_TRUNCATED event is still emitted
        # in the assignment loop below, so the event order is unchanged.
        final_sections = [c.section_titles[:cap] for c in chosen]

        if size_aware_allocation_enabled():
            requirements = [
                required_steps(profile.pages_for(s), cfg) for s in final_sections
            ]
            steps, funded = _size_aware_steps(
                cfg.total_worker_steps,
                requirements,
                [c.priority for c in chosen],
                cfg.min_worker_steps,
            )
            if funded < len(chosen):
                for concern, need in zip(chosen[funded:], requirements[funded:]):
                    events.append(
                        OrchestrationEvent(
                            EventKind.CONCERN_DROPPED_UNAFFORDABLE,
                            concern.label,
                            f"needs {need} steps; pool {cfg.total_worker_steps} "
                            f"funds {funded} worker(s) adequately. An under-funded "
                            "worker is cut off before it writes anything, so this "
                            "is dropped rather than everyone being starved.",
                        )
                    )
                deferred = deferred + tuple(chosen[funded:])
                chosen = chosen[:funded]
                final_sections = final_sections[:funded]
                requirements = requirements[:funded]
            for concern, granted, need in zip(chosen, steps, requirements):
                if granted < need:
                    events.append(
                        OrchestrationEvent(
                            EventKind.WORKER_UNDERFUNDED,
                            concern.label,
                            f"granted {granted} steps against a requirement of "
                            f"{need}; its scope is larger than the whole pool",
                        )
                    )
            # Tokens follow steps, not priority. A worker granted more steps is
            # a worker that will read more text, and funding it on the priority
            # split would relocate the bind from STEP_BUDGET onto CONTEXT_LIMIT.
            tokens = _largest_remainder(
                cfg.total_worker_tokens, [float(s) for s in steps], cfg.min_worker_tokens
            )
        else:
            steps = _largest_remainder(
                cfg.total_worker_steps, [c.priority for c in chosen], cfg.min_worker_steps
            )
            tokens = _largest_remainder(
                cfg.total_worker_tokens, [c.priority for c in chosen], cfg.min_worker_tokens
            )

        assignments = []
        for i, concern in enumerate(chosen):
            sections = concern.section_titles
            if len(sections) > cap:
                events.append(
                    OrchestrationEvent(
                        EventKind.SCOPE_TRUNCATED,
                        concern.label,
                        f"{len(sections)} sections cut to {cap} "
                        f"(max_scope_fraction={cfg.max_scope_fraction})",
                    )
                )
                sections = sections[:cap]
            assignment = ScopeAssignment(
                worker_id=f"w{i + 1}-{concern.label}",
                draft_id=draft_id,
                concern=replace(concern, section_titles=sections),
                section_titles=sections,
                budget=WorkerBudget(max_steps=steps[i], max_tokens=tokens[i]),
                manuscript_section_count=section_count,
            )
            if not assignment.is_isolated:
                events.append(
                    OrchestrationEvent(
                        EventKind.SCOPE_NOT_ISOLATED,
                        assignment.worker_id,
                        f"scope is the whole manuscript ({section_count} section(s)); "
                        "no isolation claim holds for this run",
                    )
                )
            assignments.append(assignment)

        return Plan(
            draft_id=draft_id,
            triage=triage,
            assignments=tuple(assignments),
            deferred=deferred,
            events=tuple(events),
        )

    # -- execution ---------------------------------------------------------

    def run(self, draft_id: str) -> "Orchestration":
        """Plan, dispatch every worker, synthesise.

        **The degradation policy, stated once and implemented literally.** It
        started as a blanket "never retry" and was narrowed after the worker
        landed with a per-failure-class recommendation that argues better than
        the blanket rule did. What survived the revision, and why:

        1. **Retry, but only where a second attempt can change the outcome.**
           The worker recommends ``RETRY`` for exactly two classes.
           ``MALFORMED`` is a model that had the evidence and fumbled the output
           format — the one failure an identical second attempt genuinely fixes.
           ``TIMED_OUT`` is transient by definition: same scope, fresh clock.
           Both are adopted, bounded by ``max_worker_retries``.

        2. **The retry re-issues the *same* budget, never a larger one.** This
           is what preserves the original objection's substance. The pool is a
           planning device that makes per-worker allowance comparable across
           worker counts; growing a budget on retry would make "24 steps split
           N ways" false as a description of what ran. What a retry *does*
           change is realised cost — a run with ``r`` retries can spend up to
           ``(N + r) / N`` of the plan. So the pool stays the planning unit and
           the ledger stays the cost unit: ``Orchestration.attempt_count`` and
           the summed usage are what any cost-per-finding figure divides, never
           the planned pool. That distinction was the real content of the
           no-retry rule, and it is kept without keeping the rule.

        3. **``BUDGET_EXHAUSTED`` is not retried and its ``REASSIGN`` is
           declined.** Repeating it spends the same budget for the same result;
           the worker is right that splitting the scope is the only thing that
           would change the outcome. But splitting a scope mid-run would change
           the worker count *after* the plan, and the plan's value is that it is
           a pre-run artifact a human can label for decomposition quality. So
           the recommendation is recorded as declined rather than silently
           ignored, and it is the strongest argument for a second planning pass
           that this design does not yet have.

        4. **``TOOL_FAILED`` proceeds degraded**, per the worker's own
           reasoning: the loop already marked the capability down, and a retry
           pays full price to rediscover that.

        5. **Partial findings are always kept, and nothing is ever fabricated.**
           A worker that raises gets an empty result and ``WORKER_FAILED``; the
           run degrades, it does not crash, and no synthetic finding fills the
           gap. The failure mode being avoided by name is the baseline's
           synthetic mid-scale rating that enters aggregation as a real vote.
        """
        plan = self.plan(draft_id)
        events = list(plan.events)
        results: list[WorkerResult] = []

        for assignment in plan.assignments:
            attempt = 1
            while True:
                result = self._attempt(assignment, attempt, events)
                if (
                    result.action in RETRYABLE_ACTIONS
                    and attempt <= self.config.max_worker_retries
                ):
                    events.append(
                        OrchestrationEvent(
                            EventKind.WORKER_RETRIED,
                            assignment.worker_id,
                            f"attempt {attempt} returned {result.status!r}; "
                            f"re-running the same scope on the same budget",
                        )
                    )
                    attempt += 1
                    continue
                break
            results.append(result)

        critique = self.synthesis.synthesize(plan.triage.profile, results)
        return Orchestration(
            plan=plan,
            results=tuple(results),
            critique=critique,
            events=tuple(events),
        )

    def _attempt(
        self,
        assignment: ScopeAssignment,
        attempt: int,
        events: list[OrchestrationEvent],
    ) -> WorkerResult:
        """One dispatch, with every outcome turned into a recorded event.

        An exception is caught and *not* retried: a worker that raises has
        breached its contract rather than fumbled its output, and the contract
        will be breached again on the second call for the same reason.
        """
        try:
            result = self.worker.run(assignment, attempt=attempt)
        except (ToolError, RuntimeError, ValueError) as exc:
            events.append(
                OrchestrationEvent(EventKind.WORKER_FAILED, assignment.worker_id, str(exc))
            )
            return WorkerResult(
                worker_id=assignment.worker_id,
                concern_label=assignment.concern.label,
                failed=True,
                error=str(exc),
                status="raised",
                attempt=attempt,
            )

        if result.attempt != attempt:
            # The dispatch count is the orchestrator's fact, not the worker's
            # report of it. A worker that does not echo ``attempt`` back would
            # silently under-count retries, and the number of attempts is a
            # denominator in every realised cost figure.
            result = replace(result, attempt=attempt)

        if result.exhausted:
            events.append(
                OrchestrationEvent(
                    EventKind.WORKER_BUDGET_EXHAUSTED,
                    assignment.worker_id,
                    f"status {result.status or 'exhausted'!r}; kept "
                    f"{len(result.findings)} partial finding(s), fabricated none",
                )
            )
        if result.failed:
            events.append(
                OrchestrationEvent(
                    EventKind.WORKER_FAILED,
                    assignment.worker_id,
                    f"status {result.status or 'failed'!r}: {result.error}",
                )
            )
        if result.empty:
            # Not a failure. Recorded so that "this concern was investigated and
            # came back clean" is legible in the log rather than inferred from
            # an absence, which is how a covered concern gets read as a gap.
            events.append(
                OrchestrationEvent(
                    EventKind.WORKER_EMPTY,
                    assignment.worker_id,
                    "read its scope and raised nothing; concern covered, no findings",
                )
            )
        if result.action == "reassign":
            events.append(
                OrchestrationEvent(
                    EventKind.WORKER_REASSIGN_DECLINED,
                    assignment.worker_id,
                    "scope did not fit the budget; splitting it would change worker "
                    "count after planning, so the concern is reported uncovered",
                )
            )

        spent = result.usage.input_tokens + result.usage.output_tokens
        if result.steps > assignment.budget.max_steps or spent > assignment.budget.max_tokens:
            events.append(
                OrchestrationEvent(
                    EventKind.WORKER_OVERSPENT,
                    assignment.worker_id,
                    f"steps {result.steps}/{assignment.budget.max_steps}, "
                    f"tokens {spent}/{assignment.budget.max_tokens}",
                )
            )
        return result


@dataclass(frozen=True)
class Orchestration:
    """One complete orchestrated run: the plan, the results, the critique, the log."""

    plan: Plan
    results: tuple[WorkerResult, ...]
    critique: Critique
    events: tuple[OrchestrationEvent, ...]

    @property
    def usage(self) -> Usage:
        total = self.plan.triage.usage + self.critique.usage
        for result in self.results:
            total = total + result.usage
        return total

    @property
    def degraded_worker_count(self) -> int:
        """Workers that ran out of allowance or broke. ``EMPTY`` is not one."""
        return sum(1 for r in self.results if r.degraded)

    @property
    def attempt_count(self) -> int:
        """Dispatches actually made, retries included.

        The denominator for any realised cost figure. ``worker_count`` is what
        was planned; this is what ran, and after retries were adopted the two
        are no longer the same number.
        """
        return sum(r.attempt for r in self.results)

    @property
    def uncovered_concerns(self) -> tuple[str, ...]:
        """Concerns nobody reached a conclusion on: deferred, or worker-degraded.

        A concern whose worker came back ``EMPTY`` is **not** here. It was
        investigated and the answer was "nothing" — reporting it as uncovered
        would tell a reader to go look at something that has already been looked
        at, which is a more expensive error than it sounds.
        """
        return tuple(
            [c.label for c in self.plan.deferred]
            + [r.concern_label for r in self.results if not r.covered_its_concern]
        )

    @property
    def mean_isolation_ratio(self) -> float | None:
        """Measured token-level context share, or ``None`` if nobody measured.

        Report it with ``n`` = the number of results that carried one. ``None``
        is returned rather than a default, because a missing measurement and a
        worker that saw the whole manuscript are different facts and only one of
        them is a failure.
        """
        ratios = [r.isolation_ratio for r in self.results if r.isolation_ratio is not None]
        return sum(ratios) / len(ratios) if ratios else None

    def events_of(self, kind: EventKind) -> tuple[OrchestrationEvent, ...]:
        return tuple(e for e in self.events if e.kind is kind)


# ---------------------------------------------------------------------------
# Parsing model triage -- defensively, because it is a language model
# ---------------------------------------------------------------------------


def _parse_concerns(
    text: str, profile: ManuscriptProfile, max_concerns: int
) -> tuple[Concern, ...]:
    """Read the triage JSON, keeping only what is usable.

    Returns empty on anything malformed rather than raising: triage failing is a
    routine event that must degrade to the structural rules, not an exception
    that takes down a run before it starts.
    """
    try:
        payload = json.loads(_strip_fence(text))
    except (json.JSONDecodeError, TypeError):
        return ()
    raw = payload.get("concerns") if isinstance(payload, dict) else payload
    if not isinstance(raw, list):
        return ()

    known = {t.casefold(): t for t in profile.section_titles}
    concerns: list[Concern] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip()
        if not label or label in seen:
            continue
        sections = tuple(
            known[str(s).casefold()]
            for s in item.get("sections", [])
            if str(s).casefold() in known
        )
        if not sections:
            continue
        try:
            priority = min(1.0, max(0.0, float(item.get("priority", 0.5))))
        except (TypeError, ValueError):
            priority = 0.5
        seen.add(label)
        concerns.append(
            Concern(
                label=label,
                rationale=str(item.get("rationale", "")),
                priority=priority,
                section_titles=sections,
            )
        )
        if len(concerns) >= max_concerns:
            break
    return tuple(concerns)


def _strip_fence(text: str) -> str:
    stripped = (text or "").strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[-1]
        if stripped.endswith("```"):
            stripped = stripped[: -3]
    return stripped.strip()


def _resolve_sections(concern: Concern, profile: ManuscriptProfile) -> tuple[str, ...]:
    """Keep only the titles this manuscript actually has, in document order."""
    wanted = {t.casefold() for t in concern.section_titles}
    return tuple(t for t in profile.section_titles if t.casefold() in wanted)
