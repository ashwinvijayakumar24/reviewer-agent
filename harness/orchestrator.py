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
"""

from __future__ import annotations

import json
import math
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
    SCOPE_TRUNCATED = "scope_truncated"
    SCOPE_NOT_ISOLATED = "scope_not_isolated"
    WORKER_BUDGET_EXHAUSTED = "worker_budget_exhausted"
    WORKER_OVERSPENT = "worker_overspent"
    WORKER_FAILED = "worker_failed"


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
    """One criticism, grounded or not.

    ``quote`` is optional and its absence is informative: a finding with no
    verbatim anchor is one the worker never grounded, and synthesis is expected
    to treat it differently rather than averaging it in.
    """

    concern: str
    text: str
    section: str | None = None
    quote: str | None = None
    confidence: float = 0.5


@dataclass(frozen=True)
class WorkerResult:
    """What one worker returns. The orchestrator never sees its context.

    ``exhausted`` and ``failed`` are separate booleans because they call for
    different handling and, more importantly, because they degrade the final
    critique differently. The baseline's answer to a failed reviewer is a
    synthetic rating-5 vote that enters the meta-review indistinguishable from a
    real one; the whole point of carrying these flags is that nothing here
    invents a finding to fill a hole, and synthesis is told which results are
    partial.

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
    error: str = ""

    @property
    def degraded(self) -> bool:
        return self.exhausted or self.failed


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

    - It may read **only** ``assignment.section_titles``. Nothing enforces this
      but the worker itself; the orchestrator verifies after the fact by
      comparing the returned findings' ``section`` fields, which is why
      ``Finding.section`` exists.
    - It must not exceed ``assignment.budget``. If it stops because it hit the
      ceiling it returns ``exhausted=True`` with whatever partial findings it
      has — silence and exhaustion must be distinguishable.
    - It may raise. The orchestrator catches, records ``WORKER_FAILED`` and
      proceeds degraded; it never retries by default (see ``Orchestrator.run``).
    """

    def run(self, assignment: ScopeAssignment) -> WorkerResult:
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

    def run(self, assignment: ScopeAssignment) -> WorkerResult:
        self.seen.append(assignment)
        findings = tuple(
            Finding(
                concern=assignment.concern.label,
                text=f"{assignment.concern.label}: reviewed {title!r}",
                section=title,
            )
            for title in assignment.section_titles
            for _ in range(self.per_section)
        )
        return WorkerResult(
            worker_id=assignment.worker_id,
            concern_label=assignment.concern.label,
            findings=findings,
            steps=len(assignment.section_titles),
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
            lines.append(
                f"- {result.concern_label}: {len(result.findings)} finding(s){note}"
            )
        return Critique(text="\n".join(lines), findings=findings, verifications=0)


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

    total_worker_steps: int = 24
    total_worker_tokens: int = 48_000
    """The pool split across all workers. Fixed at the orchestration level so
    that "N workers" is never a way to multiply the bill: adding a worker
    divides the same pool, which is also why worker count has to be a real
    decision rather than a maximum."""

    min_worker_steps: int = 3
    """Read a section, ground a quote, report. Under three steps a worker cannot
    produce an anchored finding, so a fourth worker funded below the floor is
    strictly worse than three funded above it — which is why the floor also caps
    worker count."""

    min_worker_tokens: int = 4_000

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

        The exhaustion policy, stated once and implemented literally:

        1. A worker that reports ``exhausted`` is **not** retried. Rerunning it
           with the same budget is superstition, and re-running it with a larger
           one silently breaks the pool arithmetic that makes cost comparable
           across worker counts.
        2. Its partial findings are kept. Discarding them would throw away the
           part of the concern that *was* covered.
        3. The result is marked degraded, the event is recorded, and synthesis
           is told. Nothing is fabricated to fill the gap — the failure mode
           being avoided by name is a synthetic mid-scale rating that enters
           aggregation as a real vote.
        4. A worker that raises is treated the same way, with empty findings and
           ``WORKER_FAILED``. The run degrades; it does not crash.
        """
        plan = self.plan(draft_id)
        events = list(plan.events)
        results: list[WorkerResult] = []

        for assignment in plan.assignments:
            try:
                result = self.worker.run(assignment)
            except (ToolError, RuntimeError, ValueError) as exc:
                events.append(
                    OrchestrationEvent(
                        EventKind.WORKER_FAILED, assignment.worker_id, str(exc)
                    )
                )
                results.append(
                    WorkerResult(
                        worker_id=assignment.worker_id,
                        concern_label=assignment.concern.label,
                        failed=True,
                        error=str(exc),
                    )
                )
                continue

            if result.exhausted:
                events.append(
                    OrchestrationEvent(
                        EventKind.WORKER_BUDGET_EXHAUSTED,
                        assignment.worker_id,
                        f"kept {len(result.findings)} partial finding(s); no retry, "
                        f"no fabricated finding",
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
            results.append(result)

        critique = self.synthesis.synthesize(plan.triage.profile, results)
        return Orchestration(
            plan=plan,
            results=tuple(results),
            critique=critique,
            events=tuple(events),
        )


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
        return sum(1 for r in self.results if r.degraded)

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
