"""Synthesis: assemble a critique from summaries of text you never read.

This is the part of orchestration that is easy to skip, and skipping it is what
makes a "multi-agent" system a concatenation with extra steps. The orchestrator
handed each worker a slice of the manuscript and got back a handful of
sentences. It cannot re-read the slice. So for every sentence it must answer a
question the baseline never asks:

    do I believe this, and is it worth a step to find out?

``ConcatSynthesis`` answers "yes, and no" for everything and honestly reports
``verifications=0``. It is the control arm. This module is the treatment arm,
and the only thing that justifies its existence is that the two disagree on a
case where the disagreement is checkable -- see ``tests/test_synthesis.py``.

**The information asymmetry is enforced, not intended.** ``VerifyingSynthesis``
is constructed with an ``AnchorPort`` and nothing else. Not a ``Domain``, which
carries ``draft`` and would let it page in the very sections the workers were
scoped away from; not the manuscript text, which is not a parameter of any
method here. ``__init__`` refuses a port that exposes a manuscript-reading
attribute, so "it accidentally saw everything" is a ``TypeError`` at wiring time
rather than a footnote in a results table. The asymmetry is the experiment; a
synthesizer that reads the paper is measuring something else.

**The trust policy, in full.** Per finding, in this order:

1. *Source gate.* A finding from a result that is not usable -- failed, timed
   out, malformed, tool-down, exhausted with nothing to show -- is rejected
   outright, whatever it says. This is the ``_fallback_reviewer_output`` bug one
   layer up: the companion DAG answers a failed reviewer with a synthetic
   rating-5 vote that enters the meta-review indistinguishable from a real one.
   Weighting a failed worker's output like a complete worker's reproduces that
   bug in the place nobody audits.
2. *Quoted -> verify.* A quote is the one thing in a worker's summary that is
   decidable from outside its context, and ``anchor.verify`` decides it with a
   string search and no model call. Highest-consequence error (a misquotation
   attributed to the author) meets the cheapest available check; that is where a
   verification budget belongs. Verified quotes are accepted and marked
   grounded; unverified quotes are rejected, because a finding whose evidence
   does not exist is worse than no finding.
3. *Unquoted, complete source -> accept, ungrounded.* There is nothing to check.
   Semantic verification would require reading the section, which this object
   structurally cannot do, so the honest move is to accept and label. Silently
   presenting these beside grounded findings is the lie; labelling them is not.
4. *Unquoted, partial source -> accept only if corroborated.* A partial worker
   was cut off mid-scope, so its unanchored claims rest on a read that did not
   finish, and nothing here can tell which half it finished. Corroboration by a
   differently-scoped worker is the only substitute for a check that is
   available at this layer. This is the rule that makes B2's ``PARTIAL`` label
   pay for itself; drop it and the label is decoration.

**Corroboration is evidence, not redundancy.** Workers hold disjoint scopes, so
two of them arriving at the same finding did so from different text. That is a
cross-cutting issue and the merged finding records who agreed, rather than
appearing twice and inflating a count.

**Cost.** This synthesizer makes no model call. Its spend is ``verifications``
tool calls, each a substring search, and ``Critique.usage`` is therefore zero by
construction rather than by omission. If the trust policy turns out to reject
nothing on a corpus, that is a negative result -- cost without benefit -- and
``SynthesisReport`` is shaped to make it visible instead of arguable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from harness.model import Usage
from harness.orchestrator import Critique, Finding
from harness.ports import AnchorPort, ManuscriptProfile, ToolError

__all__ = [
    "Coverage",
    "CoverageStatus",
    "Judgement",
    "Route",
    "SynthesisCritique",
    "SynthesisReport",
    "TrustPolicy",
    "VerifyingSynthesis",
]


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrustPolicy:
    """The knobs, each with the argument for its default.

    Deliberately four numbers. A policy with twenty is not a policy, it is a
    surface to tune until the result looks good.
    """

    max_verifications: int = 16
    """A ceiling on steps spent checking. ``anchor.verify`` is cheap but not
    free, and an unbounded verify-everything rule makes synthesis cost scale
    with worker verbosity -- exactly the failure mode that gets a synthesis step
    deleted. Sixteen is above the quoted-finding count any fixture run has
    produced, so on this corpus the ceiling does not bind; it exists so that a
    chatty real model cannot turn synthesis into the expensive stage. When it
    binds, ``SynthesisReport.unverified_for_budget`` says so rather than the run
    quietly reporting a lower verification rate."""

    corroboration_threshold: float = 0.6
    """Jaccard overlap of content words above which two findings from *different*
    workers are the same finding. Word-set overlap and not an embedding, because
    synthesis must stay model-free for its cost claim to hold, and because a
    threshold that can be recomputed by hand from the output is auditable. 0.6
    is strict enough that two findings about different sections do not merge and
    loose enough that "the ablation is missing" survives rewording."""

    trust_unquoted_from_complete: bool = True
    """Rule 3. Turning this off rejects every unanchored finding, which sounds
    rigorous and mostly deletes real criticism -- most reviewer comments are not
    quotations. Exposed so the ablation is one line, not a fork."""

    require_corroboration_for_partial: bool = True
    """Rule 4. The whole reason the worker layer distinguishes PARTIAL from
    COMPLETE. Off, this synthesizer treats a cut-off worker like a finished one
    and the distinction buys nothing."""


class Route(str, Enum):
    """How a finding reached its verdict. The audit trail, per finding."""

    VERIFIED = "verified"
    """Carried a quote; ``anchor.verify`` confirmed it. Grounded."""

    TRUSTED = "trusted"
    """Unquoted, from a complete worker. Accepted and labelled ungrounded."""

    CORROBORATED = "corroborated"
    """Unquoted and from a partial worker, but an independently-scoped worker
    said the same thing. Accepted on that evidence alone."""

    UNVERIFIED = "unverified"
    """Carried a quote that was never checked -- budget spent or the anchor port
    is down. Falls back to rules 3/4; counted separately so a run cannot claim
    a verification it did not perform."""

    REJECTED = "rejected"


class CoverageStatus(str, Enum):
    """What happened to a concern. The output must say this out loud.

    ``UNCOVERED`` and ``EXAMINED_NO_FINDINGS`` are different facts about the
    world -- "nobody looked" versus "somebody looked and found nothing" -- and
    a critique that renders both as silence is the one that reads as complete
    when it is not.
    """

    COVERED = "covered"
    EXAMINED_NO_FINDINGS = "examined_no_findings"
    UNSUPPORTED = "unsupported"
    """A worker looked and reported, but every finding failed the trust policy.
    Not the same as finding nothing, and not the same as coverage."""

    UNCOVERED = "uncovered"


# ---------------------------------------------------------------------------
# What synthesis produces about its own reasoning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Judgement:
    """One finding, one verdict, one reason. Kept even when rejected.

    The rejected rows are the interesting ones: they are the only evidence that
    the policy did anything, and a report that keeps only what it accepted
    cannot be distinguished from ``ConcatSynthesis`` after the fact.
    """

    finding: Finding
    worker_id: str
    route: Route
    accepted: bool
    reason: str = ""
    corroborated_by: tuple[str, ...] = ()
    verified: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.finding.text,
            "concern": self.finding.concern,
            "worker_id": self.worker_id,
            "route": self.route.value,
            "accepted": self.accepted,
            "reason": self.reason,
            "corroborated_by": list(self.corroborated_by),
            "verified": self.verified,
        }


@dataclass(frozen=True)
class Coverage:
    """Per-concern coverage, carried structurally so it cannot be lost in prose."""

    concern: str
    worker_id: str
    status: CoverageStatus
    detail: str = ""

    accepted_findings: int = 0
    """Findings this worker *reported* that survived the trust policy. Counted
    before the cross-worker merge, so summing this column can exceed the number
    of findings presented -- two workers corroborating one issue are two covered
    concerns and one printed finding, and both facts are true."""

    @property
    def is_covered(self) -> bool:
        return self.status is CoverageStatus.COVERED

    def as_dict(self) -> dict[str, Any]:
        return {
            "concern": self.concern,
            "worker_id": self.worker_id,
            "status": self.status.value,
            "detail": self.detail,
            "accepted_findings": self.accepted_findings,
        }


@dataclass(frozen=True)
class SynthesisReport:
    """Every number this module would want to claim, with its denominator.

    Rates are properties over stored counts rather than stored floats, so a
    rate can never disagree with the ``n`` printed next to it.
    """

    findings_in: int = 0
    accepted: int = 0
    rejected: int = 0
    rejections_by_reason: dict[str, int] = field(default_factory=dict)

    verification_candidates: int = 0
    """Findings carrying a quote, from a usable source: the population the
    verification budget is spent over."""

    verifications: int = 0
    verified_ok: int = 0
    verified_rejected: int = 0
    """What verification *bought*. If this is zero across a corpus, the step is
    cost without benefit and should be reported as such."""

    unverified_for_budget: int = 0
    unverified_for_capability: int = 0

    corroborated_clusters: int = 0
    corroborated_findings: int = 0
    """Input findings that were merged into a cluster spanning 2+ workers."""

    coverage: tuple[Coverage, ...] = ()
    judgements: tuple[Judgement, ...] = ()

    accepted_indices: tuple[int, ...] = ()
    """Positions in ``judgements`` the reader is actually shown, after merging.

    Stored rather than recomputed because ``accepted`` counts *presented*
    findings while ``judgements`` counts *reported* ones, and a corroborated
    pair is two of the second and one of the first. A renderer that re-derives
    this by filtering on ``accepted`` prints the merged finding twice and
    silently disagrees with the count above it."""

    @property
    def verification_rate(self) -> float:
        """Verifications per input finding. ``n = findings_in``."""
        return self.verifications / self.findings_in if self.findings_in else 0.0

    @property
    def verification_yield(self) -> float:
        """Fraction of verifications that rejected something. ``n = verifications``."""
        return self.verified_rejected / self.verifications if self.verifications else 0.0

    @property
    def corroboration_rate(self) -> float:
        """Input findings that were corroborated. ``n = findings_in``."""
        return self.corroborated_findings / self.findings_in if self.findings_in else 0.0

    @property
    def uncovered(self) -> tuple[Coverage, ...]:
        return tuple(c for c in self.coverage if c.status is CoverageStatus.UNCOVERED)

    def as_dict(self) -> dict[str, Any]:
        return {
            "findings_in": self.findings_in,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "rejections_by_reason": dict(self.rejections_by_reason),
            "verification_candidates": self.verification_candidates,
            "verifications": self.verifications,
            "verification_rate": round(self.verification_rate, 6),
            "verified_ok": self.verified_ok,
            "verified_rejected": self.verified_rejected,
            "verification_yield": round(self.verification_yield, 6),
            "unverified_for_budget": self.unverified_for_budget,
            "unverified_for_capability": self.unverified_for_capability,
            "corroborated_clusters": self.corroborated_clusters,
            "corroborated_findings": self.corroborated_findings,
            "corroboration_rate": round(self.corroboration_rate, 6),
            "concerns_total": len(self.coverage),
            "concerns_covered": sum(1 for c in self.coverage if c.is_covered),
            "uncovered_concerns": [c.concern for c in self.uncovered],
            "coverage": [c.as_dict() for c in self.coverage],
            "accepted_indices": list(self.accepted_indices),
            "judgements": [j.as_dict() for j in self.judgements],
        }


@dataclass(frozen=True)
class SynthesisCritique(Critique):
    """A ``Critique`` that also carries how it was decided.

    A subclass rather than instance state on the synthesizer: the reasoning
    belongs to the artifact, and a synthesizer whose last report lives on
    ``self`` is one concurrent run away from reporting another run's numbers.
    """

    report: SynthesisReport = field(default_factory=SynthesisReport)


# ---------------------------------------------------------------------------
# Reading worker results without depending on one worker implementation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Source:
    """A worker result, normalised.

    Two ``WorkerResult`` shapes exist in this repo -- the port type declared in
    ``orchestrator``, which ``ScopedWorkerAdapter`` folds seven worker statuses
    onto, and the richer one ``harness.worker.Worker`` returns -- and synthesis
    must not care which it is handed, because the day it does is the day the
    fixture arm and the real arm stop being the same code path. Read
    structurally rather than by ``isinstance``, and note the asymmetry in the
    defaults: an unrecognised shape is read as *usable and complete* only when
    it says nothing to the contrary, but ``covered`` falls back to "did it
    actually produce something", which is the conservative direction. Guessing
    wrong about trust costs a rejected finding; guessing wrong about coverage
    tells a reader a concern was reviewed when nobody reviewed it.
    """

    worker_id: str
    concern: str
    status: str
    usable: bool
    """May its findings be considered at all. False for the failure classes."""

    partial: bool
    """It produced findings but did not finish reading its scope."""

    covered: bool
    """True when this concern was investigated to a conclusion -- including the
    honest nil, where the worker read its scope and raised nothing. False is
    what makes a concern *uncovered* in the output rather than merely quiet."""

    empty: bool
    detail: str
    findings: tuple[Finding, ...]


#: Worker vocabulary that means "stopped with nothing to show". Kept as strings
#: because ``orchestrator`` deliberately passes the worker's own status through
#: as a string rather than importing its enum, and this module copies that
#: choice rather than reaching across the seam to type it.
_FAILED_STATUSES = frozenset({"failed", "malformed", "tool_failed"})
_STOPPED_STATUSES = frozenset({"budget_exhausted", "timed_out"})


def _read_source(result: Any) -> _Source:
    scope = getattr(result, "scope", None)
    worker_id = getattr(result, "worker_id", None) or getattr(scope, "worker_id", "?")
    concern = (
        getattr(result, "concern_label", None) or getattr(scope, "concern", None) or "?"
    )
    findings = tuple(
        _read_finding(f, concern) for f in getattr(result, "findings", ()) or ()
    )

    # ``status`` is the worker's own word for what happened; the booleans are the
    # orchestrator's fold of it. Prefer the word, fall back to the fold, because
    # the fold is lossy on purpose (``PARTIAL`` and ``TIMED_OUT`` are both
    # ``exhausted``) and the lost distinction is one this module needs.
    raw_status = getattr(result, "status", None)
    status = str(getattr(raw_status, "value", raw_status) or "")
    failed = bool(getattr(result, "failed", False)) or status in _FAILED_STATUSES
    empty = bool(getattr(result, "empty", False)) or status == "empty"
    exhausted = bool(getattr(result, "exhausted", False)) or status in (
        _STOPPED_STATUSES | {"partial"}
    )
    if not status:
        status = (
            "failed" if failed else "empty" if empty
            else "partial" if exhausted else "complete"
        )

    usable = getattr(result, "is_usable", None)
    if usable is None:
        usable = not failed
    # A worker that was stopped *and* produced nothing did not cover anything;
    # one that was stopped mid-scope having already raised something did.
    partial = getattr(result, "is_partial", None)
    if partial is None:
        partial = exhausted and bool(findings)

    covered = getattr(result, "covered_its_concern", None)
    if covered is None:
        covered = bool(findings) or empty

    detail = getattr(result, "failure_detail", "") or getattr(result, "error", "")
    return _Source(
        worker_id=str(worker_id),
        concern=str(concern),
        status=status,
        usable=bool(usable) and not failed,
        partial=bool(partial),
        covered=bool(covered) and not failed,
        empty=bool(empty),
        detail=str(detail),
        findings=findings,
    )


def _read_finding(raw: Any, concern: str) -> Finding:
    """Coerce whatever a worker calls a finding into the port's ``Finding``.

    ``sections`` is preserved and ``section`` is filled from it only when the
    scope was a single section, which is the port's own rule: a ``section`` on a
    multi-section finding would be a precise-looking claim about where the
    evidence came from that nobody checked.
    """
    sections = tuple(getattr(raw, "sections", ()) or ())
    section = getattr(raw, "section", None)
    if section is None and len(sections) == 1:
        section = sections[0]
    return Finding(
        concern=str(getattr(raw, "concern", None) or concern),
        text=str(getattr(raw, "text", raw)),
        section=section,
        quote=getattr(raw, "quote", None),
        confidence=float(getattr(raw, "confidence", 0.5)),
        worker_id=str(getattr(raw, "worker_id", "") or ""),
        sections=sections,
        partial=bool(getattr(raw, "partial", False)),
    )


# ---------------------------------------------------------------------------
# Corroboration
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")

# Removed before comparison. Small on purpose: a long stoplist starts deciding
# which findings are the same, which is the threshold's job.
_STOP = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "has", "have", "in", "is", "it", "its", "no", "not", "of", "on", "or",
        "that", "the", "there", "this", "to", "was", "were", "with",
    }
)


def _bag(text: str) -> frozenset[str]:
    return frozenset(w for w in _WORD.findall(text.casefold()) if w not in _STOP)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _cluster(
    indices: Sequence[int],
    finding_of: dict[int, Finding],
    source_of: dict[int, "_Source"],
    threshold: float,
) -> list[list[int]]:
    """Group findings that say the same thing, across different workers.

    Greedy and order-stable: each finding joins the first existing cluster it
    matches, otherwise starts its own. Deliberately *not* transitive-closure
    clustering, which on a threshold this loose chains unrelated findings
    together through a middle one. Findings from the same worker never merge:
    a worker repeating itself is not two sources agreeing, and treating it as
    corroboration would let one verbose worker manufacture consensus.
    """
    clusters: list[list[int]] = []
    bags: list[frozenset[str]] = []
    owners: list[set[str]] = []

    for i in indices:
        bag = _bag(finding_of[i].text)
        worker_id = source_of[i].worker_id
        for c, (rep, owner) in enumerate(zip(bags, owners)):
            if worker_id in owner:
                continue
            if _jaccard(bag, rep) >= threshold:
                clusters[c].append(i)
                owner.add(worker_id)
                break
        else:
            clusters.append([i])
            bags.append(bag)
            owners.append({worker_id})
    return clusters


# ---------------------------------------------------------------------------
# The synthesizer
# ---------------------------------------------------------------------------

# Attributes that would mean the object handed in can reach manuscript text.
# Checked at construction so the isolation claim is a wiring-time error rather
# than a caveat in a results table.
_MANUSCRIPT_ATTRS = ("draft", "get_section", "list_sections", "search", "sections", "text")


class VerifyingSynthesis:
    """``SynthesisPort`` that decides, per finding, whether to trust or check.

    Holds an ``AnchorPort`` and a policy. That is the entire dependency list,
    and it is short for a reason: ``anchor.verify`` answers "are these words on
    the page" without returning the page, so it is the one capability that lets
    synthesis check a claim without dissolving the context isolation the
    workers were built to have.
    """

    def __init__(self, anchor: AnchorPort, *, policy: TrustPolicy | None = None) -> None:
        if not callable(getattr(anchor, "verify", None)):
            raise TypeError(
                "VerifyingSynthesis needs an AnchorPort (an object with .verify); "
                f"got {type(anchor).__name__}."
            )
        leaks = [a for a in _MANUSCRIPT_ATTRS if hasattr(anchor, a)]
        if leaks:
            raise TypeError(
                f"{type(anchor).__name__} exposes {leaks!r}, which can reach manuscript "
                "text. Synthesis must see worker summaries and an anchor check, nothing "
                "else -- pass domain.anchor, not the Domain."
            )
        self.anchor = anchor
        self.policy = policy or TrustPolicy()

    # -- the port ----------------------------------------------------------
    def synthesize(
        self, profile: ManuscriptProfile, results: Sequence[WorkerResultLike]
    ) -> SynthesisCritique:
        """Judge every finding, merge the duplicates, and say what went uncovered.

        Note what is *not* a parameter: the manuscript, a section, a worker's
        context, a ``Domain``. ``profile`` is the same cheap structural read
        triage used. There is no argument through which the full text could
        arrive, which is the point.

        Findings are keyed by a flat input index throughout, so a judgement, its
        cluster and its source can never drift apart -- the bug that would turn
        this from a trust policy into a plausible-looking shuffle.
        """
        policy = self.policy
        sources = [_read_source(r) for r in results]

        finding_of: dict[int, Finding] = {}
        source_of: dict[int, _Source] = {}
        verdict_of: dict[int, Judgement] = {}
        live: list[int] = []

        # -- rule 1: the source gate --------------------------------------
        for source in sources:
            for finding in source.findings:
                index = len(finding_of)
                finding_of[index] = finding
                source_of[index] = source
                if source.usable:
                    live.append(index)
                else:
                    verdict_of[index] = Judgement(
                        finding=finding,
                        worker_id=source.worker_id,
                        route=Route.REJECTED,
                        accepted=False,
                        reason=f"unusable_source:{source.status}",
                    )
        findings_in = len(finding_of)

        # -- corroboration: rule 4's input, and evidence in its own right --
        clusters = _cluster(live, finding_of, source_of, policy.corroboration_threshold)
        corroborators: dict[int, tuple[str, ...]] = {}
        corroborated_clusters = 0
        corroborated_findings = 0
        for members in clusters:
            workers = tuple(dict.fromkeys(source_of[i].worker_id for i in members))
            if len(workers) < 2:
                continue
            corroborated_clusters += 1
            corroborated_findings += len(members)
            for i in members:
                corroborators[i] = workers

        # -- rule 2: verification, risk-ordered, under a budget ------------
        # Riskiest first -- partial sources, then low confidence. A budget spent
        # on the safest claims first is a budget that buys nothing.
        candidates = sorted(
            (i for i in live if _has_quote(finding_of[i])),
            key=lambda i: (not source_of[i].partial, finding_of[i].confidence, i),
        )
        checked: dict[int, bool] = {}
        capability_down = ""
        verifications = 0
        for i in candidates:
            if verifications >= policy.max_verifications or capability_down:
                break
            try:
                result = self.anchor.verify(profile.draft_id, str(finding_of[i].quote))
            except ToolError as exc:
                if not exc.retryable:
                    # The capability is down, not the claim wrong. Rejecting the
                    # rest here would blame workers for an infrastructure fault.
                    capability_down = str(exc)
                    break
                # Retryable: the quote is unanchorable -- too short to be
                # evidence. That is a fact about the claim, so it counts as a
                # verification and it fails.
                verifications += 1
                checked[i] = False
                continue
            verifications += 1
            checked[i] = bool(result.verified)

        # -- rules 2-4: the verdicts --------------------------------------
        unverified_budget = 0
        unverified_capability = 0
        for index in live:
            finding = finding_of[index]
            source = source_of[index]
            corroboration = corroborators.get(index, ())

            if index in checked:
                verified = checked[index]
                verdict_of[index] = Judgement(
                    finding=finding,
                    worker_id=source.worker_id,
                    route=Route.VERIFIED if verified else Route.REJECTED,
                    accepted=verified,
                    reason="quote verified verbatim" if verified else "quote_unverified",
                    corroborated_by=corroboration,
                    verified=verified,
                )
                continue

            quoted = _has_quote(finding)
            if quoted:
                if capability_down:
                    unverified_capability += 1
                else:
                    unverified_budget += 1

            # ``Finding.partial`` is checked as well as the result's status
            # because B2 puts the label on the payload precisely so a synthesis
            # step iterating findings cannot lose it.
            if (source.partial or finding.partial) and policy.require_corroboration_for_partial:
                verdict_of[index] = Judgement(
                    finding=finding,
                    worker_id=source.worker_id,
                    route=Route.CORROBORATED if corroboration else Route.REJECTED,
                    accepted=bool(corroboration),
                    reason=(
                        f"partial source, corroborated by {len(corroboration)} workers"
                        if corroboration
                        else "partial_uncorroborated"
                    ),
                    corroborated_by=corroboration,
                )
                continue

            if not policy.trust_unquoted_from_complete:
                verdict_of[index] = Judgement(
                    finding=finding,
                    worker_id=source.worker_id,
                    route=Route.REJECTED,
                    accepted=False,
                    reason="ungrounded",
                )
                continue

            verdict_of[index] = Judgement(
                finding=finding,
                worker_id=source.worker_id,
                route=Route.UNVERIFIED if quoted else Route.TRUSTED,
                accepted=True,
                reason=(
                    "quote not checked (budget or anchor unavailable)"
                    if quoted
                    else "unquoted; nothing checkable from outside the worker's context"
                ),
                corroborated_by=corroboration,
            )

        judgements = tuple(verdict_of[i] for i in range(findings_in))
        kept = _dedupe(clusters, verdict_of)
        accepted = tuple(_merge_finding(verdict_of[i]) for i in kept)

        rejections: dict[str, int] = {}
        for judgement in judgements:
            if not judgement.accepted:
                key = judgement.reason.split(":")[0]
                rejections[key] = rejections.get(key, 0) + 1

        report = SynthesisReport(
            findings_in=findings_in,
            accepted=len(accepted),
            rejected=sum(1 for j in judgements if not j.accepted),
            rejections_by_reason=rejections,
            verification_candidates=len(candidates),
            verifications=verifications,
            verified_ok=sum(1 for v in checked.values() if v),
            verified_rejected=sum(1 for v in checked.values() if not v),
            unverified_for_budget=unverified_budget,
            unverified_for_capability=unverified_capability,
            corroborated_clusters=corroborated_clusters,
            corroborated_findings=corroborated_findings,
            coverage=_coverage(sources, judgements),
            judgements=judgements,
            accepted_indices=tuple(kept),
        )
        return SynthesisCritique(
            text=_render(profile, report, accepted, capability_down),
            findings=accepted,
            usage=Usage(),  # no model call; the spend is `verifications` tool calls
            verifications=verifications,
            report=report,
        )


# ``WorkerResultLike`` is intentionally ``Any``: this module reads worker results
# structurally (see ``_read_source``) so that it works against both the port type
# declared in ``orchestrator`` and the richer one ``Worker`` returns, without
# importing either one's internals or needing an edit when a third appears.
WorkerResultLike = Any


def _has_quote(finding: Finding) -> bool:
    return bool(finding.quote and str(finding.quote).strip())


def _dedupe(
    clusters: Sequence[Sequence[int]], verdict_of: dict[int, Judgement]
) -> list[int]:
    """One representative per corroborated cluster; singletons pass through.

    The representative is the *most grounded* accepted member -- a verified
    member beats a trusted one -- so merging can never downgrade the evidence a
    reader is shown. Order follows input index, so the output is stable.
    """
    kept: list[int] = []
    for members in clusters:
        accepted = [i for i in members if verdict_of[i].accepted]
        if not accepted:
            continue
        kept.append(min(accepted, key=lambda i: (_ROUTE_RANK[verdict_of[i].route], i)))
    kept.sort()
    return kept


#: How each route is labelled to the reader. Every accepted finding is labelled
#: with how much checking stands behind it, because an ungrounded finding
#: printed beside a verified one, unlabelled, is the presentation that makes a
#: trust policy pointless.
_MARK = {
    Route.VERIFIED: "grounded",
    Route.CORROBORATED: "corroborated",
    Route.TRUSTED: "ungrounded",
    Route.UNVERIFIED: "unchecked quote",
}

_ROUTE_RANK = {
    Route.VERIFIED: 0,
    Route.CORROBORATED: 1,
    Route.TRUSTED: 2,
    Route.UNVERIFIED: 3,
    Route.REJECTED: 4,
}


def _merge_finding(judgement: Judgement) -> Finding:
    """Fold corroboration into the finding a reader sees.

    Recorded in the text because ``Finding`` is a port type this module does not
    own and must not widen. The structured form survives in
    ``Judgement.corroborated_by``.
    """
    finding = judgement.finding
    if len(judgement.corroborated_by) < 2:
        return finding
    others = ", ".join(judgement.corroborated_by)
    return Finding(
        concern=finding.concern,
        text=f"{finding.text} [corroborated independently by {others}]",
        section=finding.section,
        quote=finding.quote,
        confidence=finding.confidence,
        worker_id=finding.worker_id,
        sections=finding.sections,
        partial=finding.partial,
    )


def _coverage(
    sources: Sequence[_Source], judgements: Sequence[Judgement]
) -> tuple[Coverage, ...]:
    """Per-concern outcome, including the concerns nothing covered.

    Built from the results rather than from the surviving findings, because a
    concern whose findings were all rejected leaves no trace in the findings
    list -- and that silence is exactly what this function exists to break.
    """
    accepted_by_worker: dict[str, int] = {}
    reported_by_worker: dict[str, int] = {}
    for judgement in judgements:
        reported_by_worker[judgement.worker_id] = (
            reported_by_worker.get(judgement.worker_id, 0) + 1
        )
        if judgement.accepted:
            accepted_by_worker[judgement.worker_id] = (
                accepted_by_worker.get(judgement.worker_id, 0) + 1
            )

    coverage: list[Coverage] = []
    for source in sources:
        accepted = accepted_by_worker.get(source.worker_id, 0)
        reported = reported_by_worker.get(source.worker_id, 0)
        if not source.covered:
            status = CoverageStatus.UNCOVERED
            detail = (
                f"worker {source.worker_id} stopped with nothing to show "
                f"({source.status})"
                + (f": {source.detail}" if source.detail else "")
                + "; no finding is offered for this concern"
            )
        elif accepted:
            status = CoverageStatus.COVERED
            detail = "partial read; findings incomplete" if source.partial else ""
        elif reported:
            status = CoverageStatus.UNSUPPORTED
            detail = (
                f"{reported} reported finding(s), none survived the trust policy; "
                "the concern was examined but nothing here is supported"
            )
        else:
            status = CoverageStatus.EXAMINED_NO_FINDINGS
            detail = "the worker read its scope and honestly raised nothing"
        coverage.append(
            Coverage(
                concern=source.concern,
                worker_id=source.worker_id,
                status=status,
                detail=detail,
                accepted_findings=accepted,
            )
        )
    return tuple(coverage)


def _render(
    profile: ManuscriptProfile,
    report: SynthesisReport,
    presented: Sequence[Finding],
    capability_down: str,
) -> str:
    """The critique a human reads. Coverage first, because coverage is the claim.

    Every number here carries its denominator inline. A reviewer report that
    says "5 findings" without saying "over 4 concerns, 1 of which nobody
    covered" is the format that made the baseline look complete.
    """
    covered = sum(1 for c in report.coverage if c.is_covered)
    lines = [
        f"Critique of {profile.title!r}",
        "",
        f"COVERAGE: {covered}/{len(report.coverage)} concern(s) covered by an "
        f"accepted finding.",
    ]
    for entry in report.coverage:
        suffix = f" -- {entry.detail}" if entry.detail else ""
        lines.append(
            f"  [{entry.status.value}] {entry.concern} ({entry.worker_id}, "
            f"{entry.accepted_findings} accepted){suffix}"
        )

    lines += [
        "",
        f"TRUST: {report.accepted} accepted / {report.rejected} rejected of "
        f"{report.findings_in} reported finding(s).",
        f"  verified {report.verifications} of {report.verification_candidates} "
        f"quoted claim(s); {report.verified_rejected} rejected on verification.",
        f"  corroborated {report.corroborated_findings} finding(s) across "
        f"{report.corroborated_clusters} cross-worker cluster(s).",
    ]
    if report.unverified_for_budget:
        lines.append(
            f"  {report.unverified_for_budget} quoted claim(s) went unchecked: "
            "verification budget exhausted."
        )
    if capability_down:
        lines.append(f"  anchor check unavailable: {capability_down}")
    for reason, count in sorted(report.rejections_by_reason.items()):
        lines.append(f"  rejected {count} for {reason}")

    lines += ["", "FINDINGS"]
    if not presented:
        lines.append("  (none survived the trust policy)")
    for n, (index, finding) in enumerate(zip(report.accepted_indices, presented), 1):
        mark = _MARK[report.judgements[index].route]
        lines.append(f"  {n}. [{mark}] ({finding.concern}) {finding.text}")

    uncovered = report.uncovered
    if uncovered:
        lines += ["", "UNCOVERED -- stated rather than silently omitted"]
        for entry in uncovered:
            lines.append(f"  - {entry.concern}: {entry.detail}")
    return "\n".join(lines)
