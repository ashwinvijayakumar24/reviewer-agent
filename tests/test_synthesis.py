"""Tests for synthesis, written to falsify the reason the module exists.

The module's whole justification is that it disagrees with ``ConcatSynthesis``
on a case where the disagreement is checkable. So the load-bearing test here is
``test_beats_concat_synthesis_on_a_planted_unverifiable_finding``: plant a
finding whose quote is not in the manuscript, and assert the baseline keeps it
and this one does not. If that test ever passes trivially -- because nothing is
ever rejected -- the honest conclusion is that the verification step is cost
without benefit, and ``test_measured_rates_over_the_fixture_corpus`` prints the
numbers that would say so.

Two structural tests carry more weight than their length suggests:

- ``test_synthesis_cannot_be_given_the_manuscript`` checks the *signature*, not
  the behaviour. "It does not read the manuscript" is a claim about a code path
  that could be added tomorrow; "there is no parameter through which the
  manuscript could arrive" is a property of the interface.
- ``test_a_failed_workers_findings_are_never_promoted`` is the one-layer-up form
  of the baseline's synthetic rating-5 vote. It passes by rejecting, not by
  the failed worker happening to be empty.

Everything runs against the bundled fixture domain and stubs: no network, no
key, no Noesis checkout. Rates are printed with their ``n`` so a ``-s`` run
reports the measurement rather than merely asserting it.
"""

from __future__ import annotations

import inspect

import pytest

from adapters.fixture import FIXTURE_DRAFT_IDS, build_domain
from harness.model import ModelResponse, ScriptedModel
from harness.orchestrator import (
    ConcatSynthesis,
    EchoWorker,
    Finding,
    Orchestrator,
    WorkerResult,
)
from harness.ports import AnchorResult, ManuscriptProfile, ToolError
from harness.synthesis import (
    CoverageStatus,
    Route,
    TrustPolicy,
    VerifyingSynthesis,
)

DRAFT = "10eQ4Cfh8p"

#: Verbatim from the fixture manuscript's abstract. Verified by the real
#: ``FixtureAnchor``, so these tests exercise the actual tool rather than a
#: mock that agrees with them by construction.
REAL_QUOTE = "a generative model that produces problem solutions stepwise"

#: Plausible, well-formed, and nowhere in the manuscript. This is the failure
#: mode worth catching: a worker summarising from memory rather than from text.
FAKE_QUOTE = "we tuned the learning rate with a grid search over fifty values"


@pytest.fixture(scope="module")
def domain():
    return build_domain()


@pytest.fixture(scope="module")
def profile(domain) -> ManuscriptProfile:
    return domain.draft.profile(DRAFT)


def worker(
    worker_id: str,
    concern: str,
    *findings: Finding,
    status: str = "complete",
    exhausted: bool = False,
    failed: bool = False,
    empty: bool = False,
    error: str = "",
) -> WorkerResult:
    return WorkerResult(
        worker_id=worker_id,
        concern_label=concern,
        findings=findings,
        status=status,
        exhausted=exhausted,
        failed=failed,
        empty=empty,
        error=error,
    )


class DeadAnchor:
    """An anchor port whose capability is down, not whose answer is 'no'."""

    def verify(self, draft_id: str, quote: str) -> AnchorResult:
        raise ToolError("anchor index unavailable", retryable=False)


class CountingAnchor:
    """Records every quote it was asked about. Verifies exactly one of them."""

    def __init__(self, verified: set[str]) -> None:
        self.verified = verified
        self.calls: list[str] = []

    def verify(self, draft_id: str, quote: str) -> AnchorResult:
        self.calls.append(quote)
        return AnchorResult(quote=quote, verified=quote in self.verified)


# ---------------------------------------------------------------------------
# Structural: the manuscript cannot get in
# ---------------------------------------------------------------------------


def test_synthesis_cannot_be_given_the_manuscript(domain):
    """No parameter, anywhere, through which full text could arrive.

    Asserted on the signature rather than on behaviour, because behaviour is
    what a future edit changes and a signature is what it has to change
    *visibly*. Two workers reviewing sections nobody in this object ever read is
    the experiment; a synthesizer holding a ``DraftPort`` is a different one.
    """
    params = list(inspect.signature(VerifyingSynthesis.synthesize).parameters)
    assert params == ["self", "profile", "results"]

    banned = ("manuscript", "text", "section", "draft", "domain", "body")
    assert not [p for p in params if any(b in p for b in banned)]

    # And the wiring-time guard: passing the whole Domain, or anything that can
    # page in a section, is a TypeError rather than a quiet capability upgrade.
    with pytest.raises(TypeError):
        VerifyingSynthesis(domain)
    with pytest.raises(TypeError):
        VerifyingSynthesis(domain.draft)


def test_a_port_that_can_read_sections_is_refused(domain):
    class LeakyAnchor:
        def verify(self, draft_id, quote):  # pragma: no cover - never reached
            raise AssertionError

        def get_section(self, draft_id, title, page=1):  # pragma: no cover
            raise AssertionError

    with pytest.raises(TypeError, match="get_section"):
        VerifyingSynthesis(LeakyAnchor())


def test_synthesis_makes_no_model_call(domain, profile):
    """Its cost is tool calls, so ``Critique.usage`` is zero by construction.

    Worth pinning: the moment a composer model appears, every cost number in the
    Phase B table changes and this assertion is where that gets noticed.
    """
    critique = VerifyingSynthesis(domain.anchor).synthesize(
        profile, [worker("w1", "claims", Finding("claims", "Ungrounded but plausible."))]
    )
    assert critique.usage.input_tokens == 0
    assert critique.usage.output_tokens == 0
    assert critique.usage.cost_usd == 0.0


# ---------------------------------------------------------------------------
# Rule 1: a failed worker contributes nothing
# ---------------------------------------------------------------------------


def test_a_failed_workers_findings_are_never_promoted(domain, profile):
    """A failed worker that *did* emit something must still contribute nothing.

    The port type permits findings on a failed result, which is exactly why this
    is tested here rather than assumed from the worker's invariant: synthesis is
    the last place the distinction can be lost, and losing it is the baseline's
    synthetic-vote bug wearing a different hat.
    """
    fake = Finding("related", "The related work omits Kipf & Welling.", quote=REAL_QUOTE)
    results = [
        worker("w1", "claims", Finding("claims", "Real finding.", quote=REAL_QUOTE)),
        worker("w2", "related", fake, failed=True, status="tool_failed", error="down"),
    ]
    critique = VerifyingSynthesis(domain.anchor).synthesize(profile, results)

    assert fake.text not in critique.text
    assert all(f.text != fake.text for f in critique.findings)

    verdicts = {j.worker_id: j for j in critique.report.judgements}
    assert verdicts["w2"].accepted is False
    assert verdicts["w2"].reason.startswith("unusable_source")
    # Rejected on its source, not on its (perfectly good) quote: the gate runs
    # first, so no verification step is spent on a result that cannot be used.
    assert verdicts["w2"].verified is None
    assert critique.report.verifications == 1


def test_an_uncovered_concern_is_reported_as_uncovered(domain, profile):
    """N-1 concerns must never be presented as if N were planned."""
    results = [
        worker("w1", "claims", Finding("claims", "Something.", quote=REAL_QUOTE)),
        worker("w2", "reproducibility", failed=True, status="tool_failed", error="down"),
    ]
    critique = VerifyingSynthesis(domain.anchor).synthesize(profile, results)

    assert "UNCOVERED" in critique.text
    assert "reproducibility" in critique.text
    uncovered = critique.report.uncovered
    assert [c.concern for c in uncovered] == ["reproducibility"]
    assert uncovered[0].status is CoverageStatus.UNCOVERED


def test_empty_is_covered_and_uncovered_is_not(domain, profile):
    """"Looked and found nothing" and "nobody looked" are different sentences.

    Folding them together is the error that makes a review read as complete: a
    clean nil is an answer, a dead worker is a hole.
    """
    results = [
        worker("w1", "framing", empty=True, status="empty"),
        worker("w2", "method", failed=True, status="malformed"),
        worker("w3", "budget", exhausted=True, status="budget_exhausted"),
    ]
    report = VerifyingSynthesis(domain.anchor).synthesize(profile, results).report
    statuses = {c.concern: c.status for c in report.coverage}
    assert statuses["framing"] is CoverageStatus.EXAMINED_NO_FINDINGS
    assert statuses["method"] is CoverageStatus.UNCOVERED
    assert statuses["budget"] is CoverageStatus.UNCOVERED


# ---------------------------------------------------------------------------
# Rule 2: verification actually fires, and discriminates
# ---------------------------------------------------------------------------


def test_verification_rejects_a_fabricated_quote_and_keeps_a_real_one(domain, profile):
    real = Finding("claims", "The abstract promises two coupled models.", quote=REAL_QUOTE)
    fabricated = Finding("method", "The paper claims a grid search.", quote=FAKE_QUOTE)
    critique = VerifyingSynthesis(domain.anchor).synthesize(
        profile, [worker("w1", "claims", real), worker("w2", "method", fabricated)]
    )
    report = critique.report

    assert report.verifications == 2, "both quoted findings were checked"
    assert report.verified_ok == 1
    assert report.verified_rejected == 1
    assert critique.verifications == 2, "the port's own counter agrees"

    texts = [f.text for f in critique.findings]
    assert real.text in texts
    assert fabricated.text not in texts
    assert report.rejections_by_reason == {"quote_unverified": 1}

    print(
        f"\nverification: {report.verifications} of {report.findings_in} findings "
        f"(rate {report.verification_rate:.2f}, n={report.findings_in}); "
        f"rejected {report.verified_rejected} of {report.verifications} verified "
        f"(yield {report.verification_yield:.2f}, n={report.verifications})"
    )


def test_an_unanchorable_quote_counts_as_a_failed_verification(domain, profile):
    """A quote too short to be evidence is a fact about the claim, not an outage.

    ``FixtureAnchor`` raises a *retryable* ``ToolError`` under twelve
    characters. Treating that as an infrastructure failure would let a worker
    launder an ungrounded claim through a two-word "quote".
    """
    stub = Finding("claims", "Grounded, allegedly.", quote="we show")
    report = (
        VerifyingSynthesis(domain.anchor)
        .synthesize(profile, [worker("w1", "claims", stub)])
        .report
    )
    assert report.verifications == 1
    assert report.verified_rejected == 1
    assert report.accepted == 0


def test_an_anchor_outage_does_not_blame_the_workers(profile):
    """Capability down is not evidence against a claim.

    Rejecting on an outage would make the harness's own reliability read as the
    manuscript's quality, which is the sort of confound that survives into a
    results table unnoticed.
    """
    quoted = Finding("claims", "A claim with a quote.", quote=REAL_QUOTE)
    critique = VerifyingSynthesis(DeadAnchor()).synthesize(
        profile, [worker("w1", "claims", quoted)]
    )
    report = critique.report
    assert report.verifications == 0
    assert report.unverified_for_capability == 1
    assert report.accepted == 1
    assert report.judgements[0].route is Route.UNVERIFIED
    assert "anchor check unavailable" in critique.text


def test_the_verification_budget_binds_riskiest_first(profile):
    """Under a budget of one, the partial worker's claim is the one checked.

    A budget spent on the safest claim first is a budget that buys nothing, so
    the ordering is the policy and not an implementation detail.
    """
    anchor = CountingAnchor(verified={REAL_QUOTE})
    safe = Finding("claims", "From a complete worker.", quote=REAL_QUOTE)
    risky = Finding("method", "From a partial worker.", quote=FAKE_QUOTE)
    critique = VerifyingSynthesis(anchor, policy=TrustPolicy(max_verifications=1)).synthesize(
        profile,
        [
            worker("w1", "claims", safe),
            worker("w2", "method", risky, exhausted=True, status="partial"),
        ],
    )
    assert anchor.calls == [FAKE_QUOTE]
    report = critique.report
    assert report.verifications == 1
    assert report.verification_candidates == 2
    assert report.unverified_for_budget == 1
    assert "verification budget exhausted" in critique.text


# ---------------------------------------------------------------------------
# Rules 3 and 4: partial results are weighted differently
# ---------------------------------------------------------------------------


def test_the_same_finding_is_kept_from_a_complete_worker_and_dropped_from_a_partial_one(
    domain, profile
):
    """The point of B2's PARTIAL label, made to pay for itself.

    Identical text, identical absence of a quote, different source status ->
    different verdict. If this test fails, the label is decoration and synthesis
    has reproduced the baseline's bug one layer up.
    """
    text = "The ablation over the improvement model is missing."
    synthesis = VerifyingSynthesis(domain.anchor)

    complete = synthesis.synthesize(
        profile, [worker("w1", "repro", Finding("repro", text))]
    )
    partial = synthesis.synthesize(
        profile,
        [worker("w1", "repro", Finding("repro", text), exhausted=True, status="partial")],
    )

    assert [f.text for f in complete.findings] == [text]
    assert complete.report.judgements[0].route is Route.TRUSTED
    assert partial.findings == ()
    assert partial.report.rejections_by_reason == {"partial_uncorroborated": 1}


def test_a_partial_finding_survives_when_another_worker_corroborates_it(domain, profile):
    """Corroboration is the only substitute for a check available at this layer."""
    a = Finding("repro", "The ablation over the improvement model is missing.", partial=True)
    b = Finding("framing", "The ablation over the improvement model is missing entirely.")
    critique = VerifyingSynthesis(domain.anchor).synthesize(
        profile,
        [
            worker("w1", "repro", a, exhausted=True, status="partial"),
            worker("w2", "framing", b),
        ],
    )
    assert critique.report.corroborated_clusters == 1
    assert critique.report.judgements[0].route is Route.CORROBORATED
    assert len(critique.findings) == 1, "merged, not printed twice"


# ---------------------------------------------------------------------------
# Cross-worker aggregation
# ---------------------------------------------------------------------------


def test_corroboration_across_workers_is_detected_and_recorded(domain, profile):
    """Disjoint scopes reaching the same finding is evidence, not redundancy."""
    a = Finding("claims", "The reported speedup is not compared against a tuned baseline.")
    b = Finding("method", "The speedup reported is never compared against any tuned baseline.")
    c = Finding("framing", "Figure 3 is unreadable at print size.")
    critique = VerifyingSynthesis(domain.anchor).synthesize(
        profile,
        [worker("w1", "claims", a), worker("w2", "method", b), worker("w3", "framing", c)],
    )
    report = critique.report

    assert report.corroborated_clusters == 1
    assert report.corroborated_findings == 2
    assert report.judgements[0].corroborated_by == ("w1", "w2")
    assert len(critique.findings) == 2, "3 reported, 2 presented after the merge"
    assert "corroborated independently by w1, w2" in critique.text
    print(
        f"\ncorroboration: {report.corroborated_findings} of {report.findings_in} "
        f"findings in {report.corroborated_clusters} cluster(s) "
        f"(rate {report.corroboration_rate:.2f}, n={report.findings_in})"
    )


def test_one_worker_repeating_itself_is_not_corroboration(domain, profile):
    """Otherwise a verbose worker manufactures its own consensus."""
    text = "The reported speedup is not compared against a tuned baseline."
    critique = VerifyingSynthesis(domain.anchor).synthesize(
        profile,
        [worker("w1", "claims", Finding("claims", text), Finding("claims", text + " Again."))],
    )
    assert critique.report.corroborated_clusters == 0
    assert len(critique.findings) == 2


# ---------------------------------------------------------------------------
# The test that justifies the module existing
# ---------------------------------------------------------------------------


def test_beats_concat_synthesis_on_a_planted_unverifiable_finding(domain, profile):
    """The head-to-head. Same inputs, same port, one rejects and one does not.

    Without this, ``VerifyingSynthesis`` is a more expensive ``ConcatSynthesis``
    with a nicer report. The planted finding is well-formed and plausible; the
    only thing wrong with it is that its evidence does not exist, which is
    precisely what a synthesizer that never checks cannot notice.
    """
    planted = Finding("method", "The authors claim a 50-value grid search.", quote=FAKE_QUOTE)
    results = [
        worker("w1", "claims", Finding("claims", "Grounded.", quote=REAL_QUOTE)),
        worker("w2", "method", planted),
    ]

    baseline = ConcatSynthesis().synthesize(profile, results)
    treatment = VerifyingSynthesis(domain.anchor).synthesize(profile, results)

    assert planted in baseline.findings, "the baseline trusts everything, by design"
    assert baseline.verifications == 0
    assert planted not in treatment.findings
    assert treatment.verifications == 2
    assert treatment.report.verified_rejected == 1

    print(
        f"\nhead-to-head (n=2 findings): ConcatSynthesis kept "
        f"{len(baseline.findings)}/{len(baseline.findings)} with 0 verifications; "
        f"VerifyingSynthesis kept {len(treatment.findings)} after "
        f"{treatment.verifications} verification(s)"
    )


# ---------------------------------------------------------------------------
# Measurement, including the negative result if that is what it is
# ---------------------------------------------------------------------------


def test_end_to_end_through_the_orchestrator(domain):
    """The real seam: ``Orchestrator`` -> ``EchoWorker`` -> ``VerifyingSynthesis``.

    ``EchoWorker`` quotes nothing, so this run's verification rate is 0/n *by
    construction*. That is the control arm, and it is reported rather than
    hidden: a verification step costs nothing when there is nothing quoted to
    verify, and every accepted finding is labelled ungrounded rather than being
    presented as checked.
    """
    model = ScriptedModel([ModelResponse(text="not json")], on_exhausted="stop")
    orchestration = Orchestrator(
        domain=domain,
        worker=EchoWorker(),
        synthesis=VerifyingSynthesis(domain.anchor),
        model=model,
    ).run(DRAFT)

    report = orchestration.critique.report
    assert report.findings_in > 0
    assert report.verification_candidates == 0
    assert report.verifications == 0
    assert all(j.route is Route.TRUSTED for j in report.judgements if j.accepted)
    assert "COVERAGE" in orchestration.critique.text
    print(
        f"\nEchoWorker control arm: {report.findings_in} findings over "
        f"{len(report.coverage)} concerns, verification rate "
        f"{report.verification_rate:.2f} (n={report.findings_in}) -- "
        "nothing quoted, so nothing checkable"
    )


def test_measured_rates_over_the_fixture_corpus(domain):
    """The numbers this module is allowed to claim, each with its ``n``.

    One synthetic worker set per fixture manuscript, mixing grounded, fabricated,
    partial and failed results, so the rates below are over a population and not
    over one hand-picked case. The assertion is deliberately weak -- that the
    policy rejected *something* -- because the interesting failure is the one
    where it rejects nothing, and that is a negative result to publish rather
    than a test to tune until it goes green.
    """
    totals = {"in": 0, "verified": 0, "rejected_by_verification": 0, "corroborated": 0}
    per_draft = []
    for draft_id in FIXTURE_DRAFT_IDS:
        profile = domain.draft.profile(draft_id)
        first = domain.draft.get_section(draft_id, profile.section_titles[0])
        real = " ".join(first.text.split()[:12])
        results = [
            worker("w1", "claims", Finding("claims", "A grounded claim.", quote=real)),
            worker("w2", "method", Finding("method", "Fabricated.", quote=FAKE_QUOTE)),
            worker("w3", "repro", Finding("repro", "The evaluation lacks a tuned baseline.")),
            worker("w4", "framing", Finding("framing", "The evaluation lacks any tuned baseline.")),
            worker("w5", "related", failed=True, status="tool_failed", error="down"),
        ]
        report = VerifyingSynthesis(domain.anchor).synthesize(profile, results).report
        totals["in"] += report.findings_in
        totals["verified"] += report.verifications
        totals["rejected_by_verification"] += report.verified_rejected
        totals["corroborated"] += report.corroborated_findings
        per_draft.append((draft_id, report))
        assert report.uncovered, "a failed worker must leave a visible hole"

    n = totals["in"]
    print(f"\n--- synthesis over the fixture corpus (n={n} findings, {len(per_draft)} drafts)")
    print(f"verification rate       {totals['verified'] / n:.2f}  (n={n})")
    print(
        f"rejected by verification {totals['rejected_by_verification']} of "
        f"{totals['verified']} verified  (yield "
        f"{totals['rejected_by_verification'] / totals['verified']:.2f}, "
        f"n={totals['verified']})"
    )
    print(f"corroboration rate      {totals['corroborated'] / n:.2f}  (n={n})")

    if totals["rejected_by_verification"] == 0:  # pragma: no cover - the negative result
        pytest.fail(
            f"NEGATIVE RESULT: {totals['verified']} verifications over n={n} findings "
            "rejected nothing. The step is cost without benefit on this corpus and "
            "should be reported as such, not tuned until it looks useful."
        )
    assert totals["corroborated"] > 0


# ---------------------------------------------------------------------------
# The standing guard
# ---------------------------------------------------------------------------


def test_the_real_worker_path_delivers_quotes_and_verification_runs(domain):
    """The guard against an inert verifier, asserted as a property of the path.

    Every other test in this file hands ``VerifyingSynthesis`` a ``Finding``
    constructed by hand, and a hand-constructed finding always carries whatever
    quote the test wrote on it. The real path is worker prompt -> ``FINDING:``
    parser -> ``harness.worker.Finding`` -> ``ScopedWorkerAdapter.translate`` ->
    ``orchestrator.Finding`` -> here, and for as long as any link in it dropped
    the quote, this module performed zero verifications on every real run while
    the fixture-constructed tests reported a verification rate of 0.50. The
    published figure described the fixtures, not the system.

    So this drives the whole chain with a model that does what the prompt asks
    -- read the assigned section, copy a clause out of what came back -- and
    asserts the two properties that were false: the quote-carrying population is
    non-empty, and verification actually ran. Written against the properties
    rather than against the fields that happened to be missing, so the next way
    to break the chain fails here too.
    """
    from harness.model import CallableModel, ToolCall
    from harness.orchestrator import ScopedWorkerAdapter
    from harness.worker import Worker, WorkerBudget, WorkerScope

    profile = domain.draft.profile(DRAFT)
    titles = profile.section_titles[:2]

    def read_then_quote(messages, tools):
        """Read the section, then quote a clause out of what the tool returned."""
        returned = [m["content"] for m in messages if m.get("role") == "tool"]
        if not returned:
            # Read what this worker was assigned, off its own task message. A
            # stand-in that reaches for a title from outside its scope gets a
            # refusal back and would then "quote" the refusal.
            task = next(m["content"] for m in messages if m.get("role") == "user")
            assigned = next(
                line[2:].strip() for line in task.splitlines() if line.startswith("- ")
            )
            return ModelResponse(
                text="reading my section",
                tool_calls=(
                    ToolCall(
                        name="draft.get_section",
                        arguments={"title": assigned, "page": 1},
                        call_id="c1",
                    ),
                ),
            )
        # The observation renders the section page around its text; a real model
        # copies out of the prose, so the stand-in does too rather than slicing
        # blindly across the wrapper and grounding on nothing.
        body = " ".join(str(returned[-1]).split("\n", 1)[-1].split())
        clause = " ".join(body.split(" ")[4:24])
        return ModelResponse(
            text=(
                "FINDING: the section asserts this without support.\n"
                f"QUOTE: {clause}\n"
                "FINDING: and a second issue I could not anchor anywhere."
            ),
            finish_reason="stop",
        )

    model = CallableModel(read_then_quote)
    assignments = [
        _assignment(worker_id=f"w{n}", draft_id=DRAFT, concern_label=f"c{n}", titles=(title,))
        for n, title in enumerate(titles, start=1)
    ]
    results = [
        ScopedWorkerAdapter.translate(
            assignment,
            Worker(domain, DRAFT, model).run(
                WorkerScope(assignment.worker_id, assignment.concern.label, (title,)),
                WorkerBudget(max_steps=4),
            ),
        )
        for assignment, title in zip(assignments, titles)
    ]

    quoted = [f for r in results for f in r.findings if f.quote]
    total = [f for r in results for f in r.findings]
    assert quoted, (
        "no finding reached synthesis carrying a quote, so anchor.verify has "
        "nothing to check and this module is inert on the real path"
    )

    report = VerifyingSynthesis(domain.anchor).synthesize(profile, results).report
    assert report.verification_candidates == len(quoted)
    assert report.verifications > 0, (
        "quotes reached synthesis but no verification ran; the only external "
        "check this module performs did not happen"
    )
    assert report.verified_ok > 0, "a clause copied verbatim out of the section did not verify"
    print(
        f"\nreal path: {len(quoted)}/{len(total)} findings carried a quote, "
        f"{report.verifications} verification(s) run, {report.verified_ok} confirmed"
    )


def _assignment(*, worker_id, draft_id, concern_label, titles):
    from harness.orchestrator import Concern, ScopeAssignment
    from harness.orchestrator import WorkerBudget as OrchestratorBudget

    return ScopeAssignment(
        worker_id=worker_id,
        draft_id=draft_id,
        concern=Concern(concern_label, "rationale", 0.5, titles),
        section_titles=titles,
        budget=OrchestratorBudget(max_steps=4, max_tokens=8_000),
        manuscript_section_count=8,
    )
