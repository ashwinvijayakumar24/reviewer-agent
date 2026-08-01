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
from harness.model import ModelResponse, ScriptedModel, Usage
from harness.orchestrator import (
    ConcatSynthesis,
    Concern,
    EchoWorker,
    EventKind,
    Finding,
    Orchestrator,
    OrchestratorConfig,
    TriageResult,
    WorkerResult,
    decide_worker_count,
    heuristic_concerns,
)
from harness.ports import Domain, ManuscriptProfile, ToolError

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

    def run(self, assignment):
        self.runs += 1
        return WorkerResult(
            worker_id=assignment.worker_id,
            concern_label=assignment.concern.label,
            findings=(Finding(assignment.concern.label, "partial finding"),),
            steps=assignment.budget.max_steps,
            exhausted=True,
        )


def test_exhaustion_is_recorded_kept_partial_and_never_retried():
    worker = ExhaustedWorker()
    run = orchestrator(WORKSHOP_PAPER, worker=worker).run(WORKSHOP_PAPER.draft_id)

    n = run.plan.worker_count
    assert worker.runs == n, "an exhausted worker was retried; the pool no longer sums"
    exhaustion_events = run.events_of(EventKind.WORKER_BUDGET_EXHAUSTED)
    assert len(exhaustion_events) == n
    assert run.degraded_worker_count == n
    # Partial findings survive, and nothing was invented to fill the gap.
    assert len(run.critique.findings) == n
    assert "partial" in run.critique.text


def test_a_raising_worker_degrades_the_run_without_fabricating_a_finding():
    class BrokenWorker:
        def run(self, assignment):
            raise ToolError("the section reader is down")

    run = orchestrator(POSITION_PAPER, worker=BrokenWorker()).run(POSITION_PAPER.draft_id)
    assert run.events_of(EventKind.WORKER_FAILED)
    assert all(r.failed and not r.findings for r in run.results)
    assert run.critique.findings == ()
    assert "uncovered" in run.critique.text


def test_a_worker_that_overspends_is_caught_by_the_ledger():
    class GreedyWorker:
        def run(self, assignment):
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
