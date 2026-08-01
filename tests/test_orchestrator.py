"""Tests for the orchestrator, written to falsify its own claims.

Two of these tests exist to be able to fail loudly rather than to pass quietly:

- ``test_worker_count_is_not_a_constant`` asserts the *distribution* of worker
  counts has more than one value across manuscripts of genuinely different
  shape. A policy that always returns three is exactly the thing this phase was
  built to avoid, and if that is what the policy does, this is where it gets
  caught and published as a negative result rather than tuned until it looks
  dynamic.
- ``test_worker_scopes_are_strict_subsets`` asserts the isolation claim. The
  baseline hands every reviewer the entire manuscript, so its context share is
  1.0 by construction; anything here at 1.0 is the same system with more moving
  parts.

Everything runs against stub ports and ``ScriptedModel``: no network, no key,
no Noesis checkout. Distributions are printed with their ``n`` so a ``-s`` run
reports the numbers instead of merely asserting them.
"""

from __future__ import annotations

from collections import Counter

import pytest

from adapters.fixture import FIXTURE_DRAFT_IDS, build_domain
from harness.model import CallableModel, ModelResponse, ScriptedModel, ToolCall, Usage
from harness.orchestrator import (
    ConcatSynthesis,
    Concern,
    EchoWorker,
    EventKind,
    Finding,
    Orchestrator,
    OrchestratorConfig,
    ScopedWorkerAdapter,
    TriageResult,
    WorkerResult,
    decide_worker_count,
    heuristic_concerns,
)
from harness.ports import Domain, ManuscriptProfile, ToolError
from harness.trace import RunTrace, TerminationReason

# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------


class _Forbidden:
    """A port the orchestrator must never touch.

    Standing in for search/anchor/citation: the orchestrator allocates work, it
    does not do work. Any attribute access here is a design regression.
    """

    def __getattr__(self, name: str):  # pragma: no cover - only fires on a bug
        raise AssertionError(f"orchestrator touched a worker-only port: {name}")


class StubDraft:
    """A ``DraftPort`` that serves profiles and refuses to serve text.

    ``get_section`` raising is the point. Triage is supposed to be cheap because
    it reads structure only; if a future change makes the orchestrator peek at
    the manuscript, the cost claim quietly becomes false and no assertion about
    worker counts would notice. This makes it a hard failure.
    """

    def __init__(self, *profiles: ManuscriptProfile) -> None:
        self._profiles = {p.draft_id: p for p in profiles}

    def profile(self, draft_id: str) -> ManuscriptProfile:
        return self._profiles[draft_id]

    def list_sections(self, draft_id: str) -> list[str]:
        return list(self._profiles[draft_id].section_titles)

    def get_section(self, draft_id: str, title: str, page: int = 1):
        raise AssertionError("the orchestrator must not read manuscript text")


def stub_domain(*profiles: ManuscriptProfile) -> Domain:
    return Domain(
        search=_Forbidden(),
        draft=StubDraft(*profiles),
        anchor=_Forbidden(),
        citation=_Forbidden(),
        name="stub",
    )


def orchestrator(
    *profiles: ManuscriptProfile,
    worker=None,
    config: OrchestratorConfig | None = None,
    model=None,
) -> Orchestrator:
    return Orchestrator(
        domain=stub_domain(*profiles),
        worker=worker or EchoWorker(),
        synthesis=ConcatSynthesis(),
        config=config,
        model=model,
    )


# ---------------------------------------------------------------------------
# A corpus of genuinely different shapes
# ---------------------------------------------------------------------------


def profile(draft_id, titles, tokens, refs=20) -> ManuscriptProfile:
    return ManuscriptProfile(
        draft_id=draft_id,
        title=draft_id.replace("_", " "),
        section_titles=tuple(titles),
        total_tokens=tokens,
        reference_count=refs,
    )


ONE_PAGE_NOTE = profile("one_page_note", ["ABSTRACT"], 400, refs=2)

WORKSHOP_PAPER = profile(
    "workshop_paper",
    ["ABSTRACT", "1 INTRODUCTION", "2 METHOD", "3 EXPERIMENTS"],
    5_200,
    refs=14,
)

POSITION_PAPER = profile(
    "position_paper",
    ["ABSTRACT", "1 INTRODUCTION", "2 BACKGROUND", "3 DISCUSSION", "REFERENCES"],
    9_000,
    refs=61,
)

THESIS = profile(
    "thesis",
    ["ABSTRACT", "1 INTRODUCTION", "2 BACKGROUND", "3 RELATED WORK"]
    + [f"{i} METHOD PART {i}" for i in range(4, 9)]
    + [f"{i} EXPERIMENTS {i}" for i in range(9, 15)]
    + ["15 DISCUSSION", "16 CONCLUSION", "REFERENCES"]
    + [f"{c} APPENDIX {c}" for c in "ABCDEF"],
    90_000,
    refs=180,
)

SYNTHETIC = (ONE_PAGE_NOTE, WORKSHOP_PAPER, POSITION_PAPER, THESIS)


@pytest.fixture(scope="module")
def fixture_profiles() -> list[ManuscriptProfile]:
    """The three real ICLR manuscripts, through the fixture adapter."""
    domain = build_domain()
    return [domain.draft.profile(draft_id) for draft_id in FIXTURE_DRAFT_IDS]


# ---------------------------------------------------------------------------
# Claim 1: worker count is decided at runtime and is not a constant
# ---------------------------------------------------------------------------


def test_worker_count_is_not_a_constant(fixture_profiles):
    """The whole thesis of Phase B, as a falsifiable assertion.

    Failure here is not a broken test, it is a negative result about the policy.
    """
    cfg = OrchestratorConfig()
    corpus = list(SYNTHETIC) + fixture_profiles
    counts = {}
    for p in corpus:
        n, bound_by = decide_worker_count(p, len(heuristic_concerns(p)), cfg)
        counts[p.draft_id] = (n, bound_by)

    distribution = Counter(n for n, _ in counts.values())
    print(f"\nworker-count distribution (n={len(corpus)} manuscripts): {dict(sorted(distribution.items()))}")
    for draft_id, (n, bound_by) in counts.items():
        print(f"  {draft_id:24s} N={n} bound_by={bound_by}")

    assert len(distribution) > 1, (
        f"worker count is degenerate: every manuscript got {distribution}. "
        "Report this as a negative result; do not widen the clamp."
    )
    assert min(distribution) >= cfg.min_workers
    assert max(distribution) <= cfg.max_workers


def test_real_fixture_manuscripts_report_their_own_distribution(fixture_profiles):
    """The three real manuscripts, separately from the synthetic shapes.

    Kept apart on purpose: synthetic profiles are chosen to span shapes, so a
    distribution computed over them flatters the policy. Only this one is
    evidence about real papers, and its ``n`` is three.
    """
    cfg = OrchestratorConfig()
    counts = [
        decide_worker_count(p, len(heuristic_concerns(p)), cfg)[0] for p in fixture_profiles
    ]
    distribution = Counter(counts)
    print(
        f"\nreal-fixture worker counts (n={len(counts)}): "
        f"{dict(sorted(distribution.items()))}"
    )
    assert len(counts) == 3
    assert all(cfg.min_workers <= n <= cfg.max_workers for n in counts)


def test_every_capacity_input_can_bind():
    """Each input named in the policy docstring actually binds on some input.

    An input that never binds is documentation, not policy.
    """
    cfg = OrchestratorConfig()
    bound = {
        decide_worker_count(p, len(heuristic_concerns(p)), cfg)[1] for p in SYNTHETIC
    }
    # tokens binds on the short papers, demand on the long one.
    assert "tokens" in bound
    assert "demand" in bound


def test_worker_count_responds_to_length_with_everything_else_held_fixed():
    """Same section titles, different length: a controlled one-variable check."""
    cfg = OrchestratorConfig()
    titles = WORKSHOP_PAPER.section_titles
    short = decide_worker_count(profile("s", titles, 2_600), 4, cfg)[0]
    long = decide_worker_count(profile("l", titles, 40_000), 4, cfg)[0]
    assert short < long


# ---------------------------------------------------------------------------
# Claim 2: per-worker context isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("p", [WORKSHOP_PAPER, POSITION_PAPER, THESIS], ids=lambda p: p.draft_id)
def test_worker_scopes_are_strict_subsets(p):
    plan = orchestrator(p).plan(p.draft_id)
    total = len(p.section_titles)
    for assignment in plan.assignments:
        assert assignment.section_titles, "a worker with no sections is not a worker"
        assert set(assignment.section_titles) < set(p.section_titles)
        assert assignment.is_isolated
        assert assignment.context_share < 1.0
    print(
        f"\n{p.draft_id}: n={plan.worker_count} workers, "
        f"mean context share {plan.mean_context_share:.2f} of {total} sections "
        f"(baseline: 1.00)"
    )
    assert plan.max_context_share <= OrchestratorConfig().max_scope_fraction


def test_isolation_holds_on_the_real_manuscripts(fixture_profiles):
    shares = []
    for p in fixture_profiles:
        plan = orchestrator(p).plan(p.draft_id)
        shares.extend(a.context_share for a in plan.assignments)
    print(
        f"\nper-worker context share on real fixtures (n={len(shares)} workers): "
        f"mean {sum(shares) / len(shares):.2f}, max {max(shares):.2f}"
    )
    assert max(shares) < 1.0


def test_scope_union_covers_the_concerns_that_were_planned():
    p = THESIS
    plan = orchestrator(p).plan(p.draft_id)
    planned = [a.concern.label for a in plan.assignments]
    assert len(set(planned)) == len(planned), "one concern per worker, no duplicates"

    # Every concern triage raised is either covered by a worker or explicitly
    # deferred with an event. Silently dropping one is the failure mode.
    raised = {c.label for c in plan.triage.concerns}
    deferred = {c.label for c in plan.deferred}
    assert raised == set(planned) | deferred

    union: set[str] = set()
    for assignment in plan.assignments:
        # The concern carried on the assignment is the *granted* scope, not the
        # requested one. If truncation happened, the concern says so, so a
        # worker can never be told it is covering a section it may not read.
        assert assignment.concern.section_titles == assignment.section_titles
        assert set(assignment.section_titles) <= set(p.section_titles)
        union |= set(assignment.section_titles)
    assert union, "no section of the manuscript is covered by any worker"


def test_a_concern_naming_no_real_section_is_dropped_not_widened():
    """The isolation claim's back door, closed and asserted.

    Widening an unresolvable concern to "read everything" would be the natural
    lenient choice and would destroy isolation in the one place nobody audits.
    """
    p = WORKSHOP_PAPER
    orch = orchestrator(p)
    bogus = Concern("ghost", "names a section that does not exist", 0.9, ("APPENDIX Z",))
    orch.triage = lambda draft_id: (  # type: ignore[assignment]
        TriageResult(profile=p, concerns=(bogus,) + heuristic_concerns(p)),
        [],
    )
    plan = orch.plan(p.draft_id)
    assert "ghost" not in {a.concern.label for a in plan.assignments}
    assert any(e.kind is EventKind.CONCERN_DROPPED_NO_SECTIONS for e in plan.events)


# ---------------------------------------------------------------------------
# Budget allocation
# ---------------------------------------------------------------------------


def test_budget_sums_to_the_pool_and_nobody_exceeds_their_share():
    cfg = OrchestratorConfig()
    for p in (WORKSHOP_PAPER, POSITION_PAPER, THESIS):
        plan = orchestrator(p, config=cfg).plan(p.draft_id)
        steps = [a.budget.max_steps for a in plan.assignments]
        tokens = [a.budget.max_tokens for a in plan.assignments]
        assert sum(steps) == cfg.total_worker_steps
        assert sum(tokens) == cfg.total_worker_tokens
        assert min(steps) >= cfg.min_worker_steps
        assert min(tokens) >= cfg.min_worker_tokens
        assert max(steps) < cfg.total_worker_steps  # no worker gets the whole pool


def test_budget_is_priority_weighted_not_equally_split():
    """The allocation rule is a decision, so it has to be visible in the output."""
    plan = orchestrator(THESIS).plan(THESIS.draft_id)
    ordered = [(a.concern.priority, a.budget.max_steps) for a in plan.assignments]
    priorities = [p for p, _ in ordered]
    steps = [s for _, s in ordered]
    assert priorities == sorted(priorities, reverse=True)
    assert steps[0] > steps[-1], f"equal split detected: {ordered}"


def test_worker_count_is_capped_by_the_budget_floor():
    """The pool caps count, not just spend: four workers cannot fit in nine steps."""
    cfg = OrchestratorConfig(total_worker_steps=9, min_worker_steps=3)
    n, bound_by = decide_worker_count(THESIS, 5, cfg)
    assert n == 3
    assert bound_by == "budget"


# ---------------------------------------------------------------------------
# Triage cost
# ---------------------------------------------------------------------------


def test_triage_makes_no_model_call_when_no_model_is_bound():
    plan = orchestrator(WORKSHOP_PAPER).plan(WORKSHOP_PAPER.draft_id)
    assert plan.triage.model_calls == 0
    assert plan.triage.source == "heuristic"
    assert plan.assignments


def test_triage_makes_at_most_one_model_call():
    model = ScriptedModel(
        [
            ModelResponse(
                text=(
                    '{"concerns": [{"label": "evidence", "rationale": "r", '
                    '"priority": 0.9, "sections": ["3 EXPERIMENTS"]}, '
                    '{"label": "framing", "rationale": "r", "priority": 0.4, '
                    '"sections": ["ABSTRACT"]}]}'
                ),
                usage=Usage(input_tokens=120, output_tokens=60),
            )
        ]
    )
    orch = orchestrator(WORKSHOP_PAPER, model=model)
    plan = orch.plan(WORKSHOP_PAPER.draft_id)

    cfg = OrchestratorConfig()
    assert model.call_count <= cfg.triage.max_model_calls == 1
    assert plan.triage.model_calls == 1
    assert plan.triage.source == "model"
    assert {c.label for c in plan.triage.concerns} == {"evidence", "framing"}
    # The prompt carried structure, never text.
    sent = model.calls[0][0][-1]["content"]
    assert "3 EXPERIMENTS" in sent and len(sent) < 1_000


def test_unusable_model_triage_falls_back_to_structure():
    model = ScriptedModel([ModelResponse(text="I'd rather not answer in JSON.")])
    plan = orchestrator(WORKSHOP_PAPER, model=model).plan(WORKSHOP_PAPER.draft_id)
    assert plan.triage.source == "heuristic_after_model"
    assert plan.assignments, "a failed triage must degrade, not empty the plan"
    assert any(e.kind is EventKind.TRIAGE_FALLBACK for e in plan.events)


# ---------------------------------------------------------------------------
# Degradation: exhaustion and failure
# ---------------------------------------------------------------------------


class ExhaustedWorker:
    """Returns one partial finding and reports that it ran out of budget."""

    def __init__(self) -> None:
        self.runs = 0

    def run(self, assignment, *, attempt: int = 1):
        self.runs += 1
        return WorkerResult(
            worker_id=assignment.worker_id,
            concern_label=assignment.concern.label,
            findings=(Finding(assignment.concern.label, "partial finding"),),
            steps=assignment.budget.max_steps,
            exhausted=True,
            status="partial",
            action="proceed",
            attempt=attempt,
        )


def test_exhaustion_is_recorded_kept_partial_and_never_retried():
    """A ``PARTIAL`` worker is weighed, not repeated.

    Retry was adopted for two failure classes, and this is not one of them:
    re-running the same scope on the same budget reproduces the same truncation.
    """
    worker = ExhaustedWorker()
    run = orchestrator(WORKSHOP_PAPER, worker=worker).run(WORKSHOP_PAPER.draft_id)

    n = run.plan.worker_count
    assert worker.runs == n, "a partial worker was retried; that buys the same truncation"
    assert run.attempt_count == n
    exhaustion_events = run.events_of(EventKind.WORKER_BUDGET_EXHAUSTED)
    assert len(exhaustion_events) == n
    assert run.degraded_worker_count == n
    # Partial findings survive, and nothing was invented to fill the gap.
    assert len(run.critique.findings) == n
    assert "partial" in run.critique.text


def test_a_raising_worker_degrades_the_run_without_fabricating_a_finding():
    class BrokenWorker:
        def __init__(self) -> None:
            self.runs = 0

        def run(self, assignment, *, attempt: int = 1):
            self.runs += 1
            raise ToolError("the section reader is down")

    worker = BrokenWorker()
    run = orchestrator(POSITION_PAPER, worker=worker).run(POSITION_PAPER.draft_id)
    assert run.events_of(EventKind.WORKER_FAILED)
    assert all(r.failed and not r.findings for r in run.results)
    assert run.critique.findings == ()
    assert "uncovered" in run.critique.text
    # An exception is a contract breach, not a fumbled output format: no retry.
    assert worker.runs == run.plan.worker_count
    assert set(run.uncovered_concerns) == {r.concern_label for r in run.results}


def test_a_worker_that_overspends_is_caught_by_the_ledger():
    class GreedyWorker:
        def run(self, assignment, *, attempt: int = 1):
            return WorkerResult(
                worker_id=assignment.worker_id,
                concern_label=assignment.concern.label,
                steps=assignment.budget.max_steps + 5,
                usage=Usage(input_tokens=assignment.budget.max_tokens * 2),
            )

    run = orchestrator(WORKSHOP_PAPER, worker=GreedyWorker()).run(WORKSHOP_PAPER.draft_id)
    assert len(run.events_of(EventKind.WORKER_OVERSPENT)) == run.plan.worker_count


# ---------------------------------------------------------------------------
# The degenerate input
# ---------------------------------------------------------------------------


def test_one_section_manuscript_yields_a_small_n_and_an_honest_isolation_flag():
    plan = orchestrator(ONE_PAGE_NOTE).plan(ONE_PAGE_NOTE.draft_id)
    assert plan.worker_count == 1
    only = plan.assignments[0]
    assert only.section_titles == ("ABSTRACT",)
    # It cannot be isolated, and it says so rather than reporting 1.0 as success.
    assert not only.is_isolated
    assert any(e.kind is EventKind.SCOPE_NOT_ISOLATED for e in plan.events)
    assert only.budget.max_steps == OrchestratorConfig().total_worker_steps


def test_a_manuscript_with_no_recognisable_structure_plans_nothing_and_says_so():
    blank = profile("blank", ["§1", "§2"], 6_000)
    plan = orchestrator(blank).plan("blank")
    assert plan.worker_count == 0
    assert plan.triage.concerns == ()
    run = orchestrator(blank).run("blank")
    assert run.results == ()
    assert run.critique.findings == ()


# ---------------------------------------------------------------------------
# The adapter onto harness.worker
# ---------------------------------------------------------------------------


def worker_result(status, *, findings=(), action=None, detail=""):
    """A real ``harness.worker.WorkerResult`` in a given status.

    Built from the real types rather than a duck-typed double: the fold is the
    one place the two halves of Phase B meet, and testing it against a stand-in
    would leave the actual meeting point untested.
    """
    from harness import worker as w

    scope = w.WorkerScope("w1-x", "concern", ("2 METHOD",))
    return w.WorkerResult(
        scope=scope,
        status=status,
        findings=tuple(
            w.Finding(text=t, concern="c", worker_id="w1-x", sections=("2 METHOD",),
                      partial=status is w.WorkerStatus.PARTIAL)
            for t in findings
        ),
        context_tokens_given=w.ContextGiven(
            system=100, task=50, tools=250, manuscript_reachable=1_200,
            manuscript_full=12_000, tokenizer="test",
        ),
        trace=RunTrace(run_id="r1", domain="stub", model="test"),
        termination=TerminationReason.MODEL_DONE,
        action=action or w.NextAction.PROCEED,
        failure_detail=detail,
    )


def test_the_status_fold_is_exactly_the_documented_table():
    """Seven worker statuses onto three orchestrator flags, asserted one by one."""
    from harness import worker as w

    expected = {
        w.WorkerStatus.COMPLETE: (False, False, False),
        w.WorkerStatus.PARTIAL: (True, False, False),
        w.WorkerStatus.EMPTY: (False, False, True),
        w.WorkerStatus.BUDGET_EXHAUSTED: (True, False, False),
        w.WorkerStatus.TIMED_OUT: (True, False, False),
        w.WorkerStatus.MALFORMED: (False, True, False),
        w.WorkerStatus.TOOL_FAILED: (False, True, False),
    }
    assert set(expected) == set(w.WorkerStatus), "a status was added and not folded"

    plan = orchestrator(WORKSHOP_PAPER).plan(WORKSHOP_PAPER.draft_id)
    assignment = plan.assignments[0]
    for status, (exhausted, failed, empty) in expected.items():
        findings = ("a finding",) if status in {w.WorkerStatus.COMPLETE, w.WorkerStatus.PARTIAL} else ()
        folded = ScopedWorkerAdapter.translate(assignment, worker_result(status, findings=findings))
        assert (folded.exhausted, folded.failed, folded.empty) == (exhausted, failed, empty), status
        assert folded.status == status.value


def test_empty_is_covered_not_degraded():
    """The decision the whole fold turns on.

    A worker that read its scope and raised nothing has answered its concern.
    Folding that into ``failed`` would inflate the published worker-failure rate
    with clean runs; folding it into ``exhausted`` would report an investigated
    concern as uninvestigated. Both are invisible downstream, because the
    finding list looks the same in all three cases.
    """
    from harness import worker as w

    class EmptyWorker:
        def run(self, assignment, *, attempt: int = 1):
            return ScopedWorkerAdapter.translate(
                assignment, worker_result(w.WorkerStatus.EMPTY)
            )

    run = orchestrator(WORKSHOP_PAPER, worker=EmptyWorker()).run(WORKSHOP_PAPER.draft_id)
    assert run.degraded_worker_count == 0
    # The only uncovered concerns are the ones capacity deferred before any
    # worker ran. No worker contributed a gap by coming back clean.
    assert set(run.uncovered_concerns) == {c.label for c in run.plan.deferred}
    assert all(r.covered_its_concern and not r.findings for r in run.results)
    assert len(run.events_of(EventKind.WORKER_EMPTY)) == run.plan.worker_count
    assert "nothing to raise" in run.critique.text


def test_the_adapter_carries_the_measured_isolation_ratio_through():
    from harness import worker as w

    plan = orchestrator(WORKSHOP_PAPER).plan(WORKSHOP_PAPER.draft_id)
    folded = ScopedWorkerAdapter.translate(
        plan.assignments[0], worker_result(w.WorkerStatus.COMPLETE, findings=("f",))
    )
    # (400 overhead + 1200 reachable) / (400 + 12000): the prompt and schema
    # overhead is charged to both sides, which understates the saving on purpose.
    assert folded.isolation_ratio == pytest.approx(1_600 / 12_400)
    assert folded.findings[0].sections == ("2 METHOD",)
    assert folded.findings[0].worker_id == "w1-x"


def test_a_result_with_no_measurement_reports_unknown_not_one():
    run = orchestrator(WORKSHOP_PAPER).run(WORKSHOP_PAPER.draft_id)
    assert all(r.isolation_ratio is None for r in run.results)
    assert run.mean_isolation_ratio is None


# ---------------------------------------------------------------------------
# The retry decision
# ---------------------------------------------------------------------------


class FumblingWorker:
    """Malformed on the first attempt, clean on the second."""

    def __init__(self, status) -> None:
        self.status = status
        self.attempts: list[int] = []

    def run(self, assignment, *, attempt: int = 1):
        self.attempts.append(attempt)
        from harness import worker as w

        if attempt == 1:
            return ScopedWorkerAdapter.translate(
                assignment, worker_result(self.status, action=w.NextAction.RETRY)
            )
        return ScopedWorkerAdapter.translate(
            assignment, worker_result(w.WorkerStatus.COMPLETE, findings=("recovered",))
        )


@pytest.mark.parametrize("status_name", ["MALFORMED", "TIMED_OUT"])
def test_retry_is_adopted_for_the_two_classes_a_second_attempt_can_fix(status_name):
    from harness import worker as w

    worker = FumblingWorker(getattr(w.WorkerStatus, status_name))
    run = orchestrator(WORKSHOP_PAPER, worker=worker).run(WORKSHOP_PAPER.draft_id)

    n = run.plan.worker_count
    assert worker.attempts == [1, 2] * n
    assert len(run.events_of(EventKind.WORKER_RETRIED)) == n
    assert run.degraded_worker_count == 0
    assert set(run.uncovered_concerns) == {c.label for c in run.plan.deferred}
    # The consequence for cost: more dispatches ran than the plan priced.
    assert run.attempt_count == 2 * n > n


def test_retry_is_bounded_and_the_same_budget_is_re_issued():
    """The pool arithmetic survives retry because the budget does not grow."""
    from harness import worker as w

    class AlwaysFumbling:
        def __init__(self) -> None:
            self.budgets = []

        def run(self, assignment, *, attempt: int = 1):
            self.budgets.append(assignment.budget)
            return ScopedWorkerAdapter.translate(
                assignment, worker_result(w.WorkerStatus.MALFORMED, action=w.NextAction.RETRY)
            )

    worker = AlwaysFumbling()
    cfg = OrchestratorConfig(max_worker_retries=1)
    run = orchestrator(WORKSHOP_PAPER, worker=worker, config=cfg).run(WORKSHOP_PAPER.draft_id)

    n = run.plan.worker_count
    assert len(worker.budgets) == 2 * n, "retry was not bounded by max_worker_retries"
    assert len({(b.max_steps, b.max_tokens) for b in worker.budgets}) == n, (
        "a retry was given a different budget; the planned pool no longer describes the run"
    )
    # Still unusable after the allowed retry: reported, not hidden.
    assert run.degraded_worker_count == n


def test_a_reassign_recommendation_is_declined_and_recorded():
    """Overriding the worker in the one place its advice cannot be taken."""
    from harness import worker as w

    class StarvedWorker:
        def run(self, assignment, *, attempt: int = 1):
            return ScopedWorkerAdapter.translate(
                assignment,
                worker_result(w.WorkerStatus.BUDGET_EXHAUSTED, action=w.NextAction.REASSIGN),
            )

    run = orchestrator(THESIS, worker=StarvedWorker()).run(THESIS.draft_id)
    n = run.plan.worker_count
    assert len(run.events_of(EventKind.WORKER_REASSIGN_DECLINED)) == n
    assert run.events_of(EventKind.WORKER_RETRIED) == ()
    assert run.attempt_count == n
    assert len(run.uncovered_concerns) == n


# ---------------------------------------------------------------------------
# Integration: a real Worker, end to end, through the adapter
# ---------------------------------------------------------------------------


def test_a_real_worker_runs_end_to_end_through_the_orchestrator():
    """The two halves of Phase B, joined, on a real manuscript.

    Deterministic despite being end-to-end: the model is a ``CallableModel``
    that lists its sections, deliberately reaches for one it was not assigned,
    and then reports. That middle step is the point — it asserts the isolation
    boundary is enforced by the tool layer on the real path, not just in the
    unit test for ``ScopedToolbox``.
    """
    from harness.worker import Worker

    domain = build_domain()
    draft_id = FIXTURE_DRAFT_IDS[0]
    profile = domain.draft.profile(draft_id)
    forbidden = "REFERENCES"

    def reviewer(messages, tools):
        turn = sum(1 for m in messages if m.get("role") == "assistant")
        if turn == 0:
            return ModelResponse(
                tool_calls=(ToolCall("draft.list_sections", {}, "c0"),),
                finish_reason="tool_calls",
            )
        if turn == 1:
            return ModelResponse(
                tool_calls=(
                    ToolCall("draft.get_section", {"title": forbidden, "page": 1}, "c1"),
                ),
                finish_reason="tool_calls",
            )
        return ModelResponse(
            text="FINDING: the reported gain is within the reported variance.",
            finish_reason="stop",
        )

    orch = Orchestrator(
        domain=domain,
        worker=ScopedWorkerAdapter(Worker(domain, draft_id, CallableModel(reviewer))),
        synthesis=ConcatSynthesis(),
    )
    run = orch.run(draft_id)

    n = run.plan.worker_count
    assert n > 1
    assert len(run.results) == n
    assert run.degraded_worker_count == 0
    assert run.uncovered_concerns == ()
    assert len(run.critique.findings) == n

    # Every finding carries its provenance across the adapter boundary.
    for finding in run.critique.findings:
        assert finding.worker_id and finding.sections
        assert not finding.partial

    # The refusal happened, at the tool layer, on the real path.
    refusals = sum(
        1
        for r in run.results
        for call in r.trace.tool_calls()
        if call.name == "draft.get_section" and not call.ok
    )
    assert refusals >= 1, "the out-of-scope read was allowed through"

    ratios = [r.isolation_ratio for r in run.results]
    assert all(x is not None and x < 1.0 for x in ratios)
    print(
        f"\nintegration ({draft_id}, {len(profile.section_titles)} sections): "
        f"n={n} workers, measured isolation ratio mean "
        f"{run.mean_isolation_ratio:.2f}, max {max(ratios):.2f} "
        f"(whole-manuscript reviewer = 1.00), {refusals} out-of-scope refusal(s)"
    )


def test_the_adapter_translates_the_assignment_into_the_workers_own_types():
    """Scope and budget cross the seam intact, including the lossy token step."""
    from harness.worker import Worker

    domain = build_domain()
    draft_id = FIXTURE_DRAFT_IDS[0]
    seen = []

    class Recording(Worker):
        def run(self, scope, budget, *, attempt=1):
            seen.append((scope, budget))
            return super().run(scope, budget, attempt=attempt)

    orch = Orchestrator(
        domain=domain,
        worker=ScopedWorkerAdapter(
            Recording(domain, draft_id, CallableModel(lambda m, t: ModelResponse(text="NO FINDINGS")))
        ),
        synthesis=ConcatSynthesis(),
    )
    plan = orch.plan(draft_id)
    orch.run(draft_id)

    assert len(seen) == plan.worker_count
    for assignment, (scope, budget) in zip(plan.assignments, seen):
        assert scope.worker_id == assignment.worker_id
        assert scope.sections == assignment.section_titles
        assert assignment.concern.label in scope.concern
        assert budget.max_steps == assignment.budget.max_steps
        # The cumulative token share becomes a window ceiling: necessary, not
        # sufficient, which is why WORKER_OVERSPENT exists.
        assert budget.ceiling_tokens == assignment.budget.max_tokens


def test_an_end_to_end_run_reports_its_own_isolation_number():
    run = orchestrator(THESIS).run(THESIS.draft_id)
    n = run.plan.worker_count
    assert n > 1
    assert run.critique.findings
    assert run.degraded_worker_count == 0
    print(
        f"\nthesis run: n={n} workers, mean context share "
        f"{run.plan.mean_context_share:.2f}, "
        f"{len(run.critique.findings)} findings"
    )


def test_the_adapter_carries_the_quote_across_the_seam():
    """The one field synthesis can check from outside a worker's context.

    ``VerifyingSynthesis`` grounds a finding by handing ``Finding.quote`` to
    ``anchor.verify``; it has no other external check. This translation dropped
    the quote, so the real path delivered zero quote-carrying findings and the
    verifier performed zero verifications on every run while hand-constructed
    findings in the synthesis tests still carried quotes. Asserted as a property
    of the fold -- every quote in, the same quote out, and ``None`` preserved as
    ``None`` rather than becoming an empty string that reads as a quote.
    """
    from dataclasses import replace as dc_replace

    from harness import worker as w

    plan = orchestrator(WORKSHOP_PAPER).plan(WORKSHOP_PAPER.draft_id)
    result = worker_result(w.WorkerStatus.COMPLETE, findings=("grounded", "ungrounded"))
    quotes = ("a full clause copied out of the method section", None)
    result = dc_replace(
        result,
        findings=tuple(
            dc_replace(f, quote=q) for f, q in zip(result.findings, quotes)
        ),
    )

    folded = ScopedWorkerAdapter.translate(plan.assignments[0], result)
    assert tuple(f.quote for f in folded.findings) == quotes


# ---------------------------------------------------------------------------
# The step pool, against what a worker measurably needs
# ---------------------------------------------------------------------------


def test_the_default_step_pool_funds_a_full_slate_above_the_read_requirement():
    """The pool is a measurement, not a taste, and this pins it to the number.

    Measured on the real ``gpt-5.2`` path (``docs/WORKER_YIELD.md``, n = 6
    orchestrations / 30 workers per arm): a worker needs one step to list, one
    per batch of pages it reads, and one to write. Under the previous pool of
    24 that came to 4.8 steps a worker against a median 9-page scope, and 29 of
    30 workers were cut off by ``STEP_BUDGET`` before writing anything at all --
    not a thin result, *no* result, because the step the loop takes away is the
    one that would have produced the text.

    Six is the smallest allowance under which any worker in that measurement
    finished. Asserted at ``max_workers``, which is the worst case for the
    split, so a future pool change that funds a full slate below the point of
    being able to finish fails here rather than in a benchmark three weeks
    later.
    """
    cfg = OrchestratorConfig()
    floor = cfg.total_worker_steps // cfg.max_workers
    assert floor >= 6, (
        f"a full slate of {cfg.max_workers} workers is funded at {floor} steps each; "
        "the measured requirement is list + read + write, >= 6 on this corpus"
    )


def test_step_allocation_is_blind_to_scope_size():
    """A known defect, asserted so that fixing it is visible.

    Budget is split by concern *priority* and never looks at how much text the
    scope contains, so two workers with the same priority and wildly different
    scopes are funded identically. That is why the same concerns came back empty
    on every manuscript in the yield measurement: the concern whose rule
    keywords select ABSTRACT and CONCLUSION gets the smallest budget and the
    only scope that fits inside it.

    The fix needs per-section sizes on ``ManuscriptProfile`` -- the orchestrator
    is forbidden from reading manuscript text and ``StubDraft`` above enforces
    it -- so it is out of scope here. When that lands, this test should flip to
    asserting the opposite and its docstring should go with it.
    """
    p = profile("lopsided", ["ABSTRACT", "1 METHOD", "2 EXPERIMENTS", "REFERENCES"], 20_000)
    equal_priority = (
        Concern("short_scope", "one short section", 0.7, ("ABSTRACT",)),
        Concern("long_scope", "two long sections", 0.7, ("1 METHOD", "2 EXPERIMENTS")),
    )
    orch = orchestrator(p)
    orch.triage = lambda draft_id: (  # type: ignore[assignment]
        TriageResult(profile=p, concerns=equal_priority),
        [],
    )
    steps = {a.concern.label: a.budget.max_steps for a in orch.plan(p.draft_id).assignments}
    assert steps["short_scope"] == steps["long_scope"], (
        "allocation has become scope-aware; update docs/WORKER_YIELD.md and "
        f"invert this assertion. Got {steps}."
    )
