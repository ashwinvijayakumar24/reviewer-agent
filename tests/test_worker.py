"""Worker tests: the isolation boundary, and the failure taxonomy that replaces
a synthetic fallback.

Two claims are under test, and they are the two Phase B is graded on.

**Isolation is a property of the object graph.** ``test_out_of_scope_section_is_
refused_at_the_tool_layer`` drives a model that asks, repeatedly, for sections it
was not assigned, and asserts that the manuscript text never reaches it. Nothing
here tests the prompt: a prompt-level boundary would pass a test that asserted
the model complied, and that is a compliance rate, not a boundary.

**A failed worker cannot be mistaken for a working one.** Every failure class is
driven to its distinct status, and every one of them is asserted to carry no
findings -- the anti-``_fallback_reviewer_output`` test. Noesis's failed reviewer
returns ``rating=5, confidence=1, recommendation="major_revision"``, a value of
the same type as a success, into the list the meta-review averages. The
equivalent mistake is unrepresentable here and this file is where that is
checked.

Everything runs on ``ScriptedModel``/``CallableModel`` over the committed
fixture domain: no network, no key, no Noesis checkout.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from adapters.fixture import build_domain
from harness.context import TokenCounter
from harness.model import CallableModel, ModelResponse, ScriptedModel, ToolCall, Usage
from harness.ports import ToolError
from harness.trace import BindKind, RunTrace, TerminationReason
from harness.worker import (
    ContextGiven,
    NextAction,
    ScopedToolbox,
    Worker,
    WorkerBudget,
    WorkerPort,
    WorkerScope,
    WorkerStatus,
    manuscript_tokens,
)

DRAFT_ID = "10eQ4Cfh8p"
ASSIGNED = ("BACKGROUND", "GENERALIZATION-IMPROVING MODEL")
FORBIDDEN = ("EXPERIMENT", "INTRODUCTION", "CONCLUSION AND DISCUSSION")


@pytest.fixture(scope="module")
def domain():
    return build_domain([DRAFT_ID])


@pytest.fixture
def scope():
    return WorkerScope(
        worker_id="w-method",
        concern="Is the proposed model justified by the background it claims to build on?",
        sections=ASSIGNED,
    )


def call(name: str, **arguments: Any) -> ModelResponse:
    return ModelResponse(
        text=f"calling {name}",
        tool_calls=(ToolCall(name=name, arguments=arguments, call_id="c1"),),
        usage=Usage(input_tokens=100, output_tokens=20, cost_usd=0.0005),
    )


def says(text: str) -> ModelResponse:
    return ModelResponse(text=text, finish_reason="stop", usage=Usage(cost_usd=0.0005))


def worker(domain, model, **kwargs) -> Worker:
    return Worker(domain, DRAFT_ID, model, **kwargs)


# ---------------------------------------------------------------------------
# The seam
# ---------------------------------------------------------------------------


def test_worker_satisfies_the_assumed_orchestrator_seam(domain):
    """``WorkerPort`` is this file's assumption about B1's orchestrator. If it
    stops holding, the adapter is owed in ``orchestrator.py`` and this is where
    that is noticed."""
    assert isinstance(worker(domain, ScriptedModel([])), WorkerPort)


# ---------------------------------------------------------------------------
# Isolation, enforced below the prompt
# ---------------------------------------------------------------------------


def test_out_of_scope_section_is_refused_at_the_tool_layer(domain, scope):
    """A model that asks for three unassigned sections gets three refusals, and
    not one character of their text.

    The titles differ so the loop's identical-call detector cannot be what stops
    it -- the refusal has to come from the scope, on every distinct call.
    """
    script = [call("draft.get_section", title=title, page=1) for title in FORBIDDEN]
    script.append(says("FINDING: the background section overstates prior results."))
    model = ScriptedModel(script)
    result = worker(domain, model).run(scope, WorkerBudget(max_steps=8))

    assert result.out_of_scope_refusals == 3

    observations = [
        record.observation for record in result.trace.tool_calls()
    ]
    refusals = [o for o in observations if "outside this worker's assignment" in o]
    assert len(refusals) == 3
    # Prompt-shaped: names what was refused, and what it may read instead.
    for title, message in zip(FORBIDDEN, refusals):
        assert repr(title) in message
        assert all(assigned in message for assigned in ASSIGNED)
        assert "draft.get_section" in message

    # The evidence the boundary held: no forbidden section's text reached the
    # model, on any turn.
    transcript = "\n".join(str(m.get("content", "")) for turn in model.calls for m in turn[0])
    for title in FORBIDDEN:
        body = domain.draft.get_section(DRAFT_ID, title, 1).text
        assert body[:200] not in transcript


def test_refusal_does_not_take_the_reader_down_for_the_run(domain, scope):
    """An out-of-scope title is a recoverable mistake, not a dead capability.

    Marking the refusal non-retryable would make the loop suppress
    ``draft.get_section`` for the rest of the run: one mis-addressed section
    would cost the worker its only manuscript reader.
    """
    model = ScriptedModel(
        [
            call("draft.get_section", title="EXPERIMENT", page=1),
            call("draft.get_section", title="BACKGROUND", page=1),
            says("FINDING: background cites no post-2020 work."),
        ]
    )
    result = worker(domain, model).run(scope, WorkerBudget(max_steps=6))
    records = list(result.trace.tool_calls())
    assert records[0].ok is False and records[0].retryable is True
    assert records[1].ok is True
    assert result.status is WorkerStatus.COMPLETE


def test_list_sections_shows_only_the_assignment(domain, scope):
    """The reachable world is what the listing says it is.

    Leaving the full list visible would tell the worker about sections it will
    then spend budget being refused on, and let it reason about structure it was
    never given the text of.
    """
    model = ScriptedModel([call("draft.list_sections"), says("NO FINDINGS")])
    result = worker(domain, model).run(scope, WorkerBudget(max_steps=4))
    listing = next(result.trace.tool_calls()).observation
    for title in ASSIGNED:
        assert title in listing
    for title in FORBIDDEN:
        assert title not in listing
    assert "REFERENCES" not in listing


def test_scoped_toolbox_refuses_independently_of_the_loop(domain, scope):
    """The boundary is in the toolbox, so it holds for any caller."""
    from harness.tools.registry import Toolbox

    box = ScopedToolbox(Toolbox(domain, DRAFT_ID), scope)
    with pytest.raises(ToolError) as excinfo:
        box.invoke(ToolCall("draft.get_section", {"title": "EXPERIMENT", "page": 1}))
    assert "outside this worker's assignment" in str(excinfo.value)
    assert excinfo.value.retryable is True
    # And the in-scope call goes straight through, unmodified.
    assert "GENERALIZATION-IMPROVING MODEL" in box.invoke(
        ToolCall("draft.get_section", {"title": "GENERALIZATION-IMPROVING MODEL", "page": 1})
    )


def test_non_manuscript_tools_are_not_scoped(domain, scope):
    """``lit.search`` is the reference corpus, not the manuscript. Scoping it
    would be scoping the wrong thing, and this pins the decision."""
    from harness.tools.registry import Toolbox

    box = ScopedToolbox(Toolbox(domain, DRAFT_ID), scope)
    assert box.invoke(ToolCall("lit.search", {"query": "generalization bounds"})) is not None


def test_scope_naming_a_missing_section_fails_loudly(domain):
    """An orchestrator bug, not agent misbehaviour, and it must not present as a
    worker that spends its whole budget being refused by its own boundary."""
    bogus = WorkerScope("w-x", "clarity", ("7 FUTURE WORK",))
    with pytest.raises(ValueError) as excinfo:
        worker(domain, ScriptedModel([])).run(bogus, WorkerBudget())
    assert "7 FUTURE WORK" in str(excinfo.value)
    assert "INTRODUCTION" in str(excinfo.value)


def test_empty_scope_is_rejected_at_construction():
    with pytest.raises(ValueError):
        WorkerScope("w-x", "clarity", ())


# ---------------------------------------------------------------------------
# The isolation number
# ---------------------------------------------------------------------------


def test_context_tokens_given_are_recorded_and_smaller_than_the_manuscript(domain, scope):
    model = ScriptedModel([says("NO FINDINGS")])
    result = worker(domain, model).run(scope, WorkerBudget(max_steps=3))
    given = result.context_tokens_given

    assert isinstance(given, ContextGiven)
    assert given.tokenizer == TokenCounter().backend
    # Buckets are disjoint and sum to the total.
    assert given.total == given.system + given.task + given.tools + given.manuscript_reachable
    assert given.manuscript_full == manuscript_tokens(domain, DRAFT_ID)
    # The claim.
    assert given.manuscript_reachable < given.manuscript_full
    assert given.total < given.whole_manuscript_total
    assert 0.0 < given.isolation_ratio < 1.0


def test_isolation_ratio_over_a_realistic_decomposition(domain):
    """The headline number, with its n, computed the way the report must.

    Three workers over one manuscript, disjoint scopes, no section read twice --
    the shape a triage pass produces. The assertion is deliberately loose (each
    worker under half the manuscript) because the exact ratio is data, reported
    by the eval layer; what is pinned here is that the ratio is well under 1,
    which is the property the DAG comparison rests on.
    """
    scopes = [
        WorkerScope("w-1", "framing", ("ABSTRACT", "INTRODUCTION")),
        WorkerScope("w-2", "method", ("BACKGROUND", "GENERALIZATION-IMPROVING MODEL")),
        WorkerScope("w-3", "evidence", ("ALGORITHM AND TRAINING", "EXPERIMENT")),
    ]
    w = worker(domain, ScriptedModel([says("NO FINDINGS")], on_exhausted="repeat"))
    givens = [w.run(s, WorkerBudget(max_steps=2)).context_tokens_given for s in scopes]

    for given in givens:
        assert given.isolation_ratio < 0.5
    mean = sum(g.isolation_ratio for g in givens) / len(givens)
    assert 0.0 < mean < 0.5
    # No worker's scope overlaps another's: the isolation is real, not nominal.
    seen: set[str] = set()
    for s in scopes:
        assert not seen & set(s.sections)
        seen |= set(s.sections)


def test_reachable_tokens_are_the_ceiling_not_the_consumption(domain, scope):
    """``manuscript_reachable`` counts what the worker *could* read, because
    that is the quantity a DAG reviewer is handed unconditionally. A worker that
    read one page must still report the full reachable figure."""
    model = ScriptedModel([call("draft.get_section", title="BACKGROUND", page=1), says("NO FINDINGS")])
    result = worker(domain, model).run(scope, WorkerBudget(max_steps=4))
    counter = TokenCounter()
    one_page = counter.count(domain.draft.get_section(DRAFT_ID, "BACKGROUND", 1).text)
    assert result.context_tokens_given.manuscript_reachable > one_page


# ---------------------------------------------------------------------------
# The failure taxonomy
# ---------------------------------------------------------------------------


def test_complete_worker(domain, scope):
    model = ScriptedModel(
        [
            call("draft.get_section", title="BACKGROUND", page=1),
            says("FINDING: the background omits the closest prior method.\nDone."),
        ]
    )
    result = worker(domain, model).run(scope, WorkerBudget(max_steps=5))
    assert result.status is WorkerStatus.COMPLETE
    assert result.action is NextAction.PROCEED
    assert result.is_usable and not result.is_partial
    (finding,) = result.findings
    assert finding.text == "the background omits the closest prior method."
    assert finding.worker_id == "w-method"
    assert finding.sections == ASSIGNED
    assert finding.partial is False


def test_empty_is_distinct_from_malformed(domain, scope):
    """"Read it, nothing to raise" and "produced something unreadable" are
    different facts about a worker and must not collapse."""
    empty = worker(domain, ScriptedModel([says("NO FINDINGS")])).run(scope, WorkerBudget())
    assert empty.status is WorkerStatus.EMPTY
    assert empty.action is NextAction.PROCEED

    malformed = worker(
        domain, ScriptedModel([says("The paper is broadly convincing and well written.")])
    ).run(scope, WorkerBudget())
    assert malformed.status is WorkerStatus.MALFORMED
    assert malformed.action is NextAction.RETRY


def test_budget_exhaustion_with_nothing_to_show(domain, scope):
    """Distinct calls each step so the loop's repetition detector is not what
    stops it -- the step budget must be the binding constraint."""
    pages = iter(range(1, 50))

    def keep_reading(messages, tools):
        return call("draft.get_section", title="BACKGROUND", page=next(pages))

    result = worker(domain, CallableModel(keep_reading)).run(scope, WorkerBudget(max_steps=3))
    assert result.termination is TerminationReason.STEP_BUDGET
    assert result.status is WorkerStatus.BUDGET_EXHAUSTED
    assert result.action is NextAction.REASSIGN
    assert result.findings == ()


def test_budget_exhaustion_with_findings_is_partial_and_labelled(domain, scope):
    """Partial findings are legitimate. They are also labelled, twice: on the
    result and on every finding, so the label cannot be lost by a synthesis step
    that iterates findings and forgets where they came from."""
    pages = iter(range(1, 50))

    def read_and_note(messages, tools):
        page = next(pages)
        response = call("draft.get_section", title="BACKGROUND", page=page)
        return dataclasses.replace(
            response, text=f"FINDING: page {page} asserts a bound it does not prove."
        )

    result = worker(domain, CallableModel(read_and_note)).run(scope, WorkerBudget(max_steps=3))
    assert result.status is WorkerStatus.PARTIAL
    assert result.is_usable and result.is_partial
    assert result.action is NextAction.PROCEED
    assert len(result.findings) == 3
    assert all(f.partial for f in result.findings)


def test_timeout_is_distinct_from_budget_exhaustion(domain, scope):
    """Both arrive at the loop as ``SPEND_BUDGET``; the worker must still tell
    them apart, because one is worth retrying and the other is not."""
    result = worker(domain, ScriptedModel([says("NO FINDINGS")])).run(
        scope, WorkerBudget(max_steps=5, deadline_s=0.0)
    )
    assert result.status is WorkerStatus.TIMED_OUT
    assert result.action is NextAction.RETRY
    assert result.termination is TerminationReason.SPEND_BUDGET
    assert result.trace.total_steps == 0
    assert result.findings == ()


def test_consistently_failing_tool(domain, scope):
    """Distinct queries, so this is the tool failing and not the model looping."""
    queries = iter(f"query {i}" for i in range(50))

    class Broken:
        def search(self, query: str, k: int = 5):
            raise ToolError("the index is unreachable; this capability is down.")

    broken = dataclasses.replace(domain, search=Broken())

    def keep_searching(messages, tools):
        return call("lit.search", query=next(queries))

    result = worker(broken, CallableModel(keep_searching)).run(scope, WorkerBudget(max_steps=8))
    assert result.termination is TerminationReason.ERROR_FATAL
    assert result.status is WorkerStatus.TOOL_FAILED
    assert result.action is NextAction.PROCEED_DEGRADED
    assert result.findings == ()


def test_model_cut_off_mid_output_is_malformed(domain, scope):
    result = worker(
        domain,
        ScriptedModel([ModelResponse(text="I was about to say", finish_reason="length")]),
    ).run(scope, WorkerBudget())
    assert result.termination is TerminationReason.MODEL_LENGTH
    assert result.status is WorkerStatus.MALFORMED
    assert result.findings == ()


# ---------------------------------------------------------------------------
# The anti-Noesis invariant
# ---------------------------------------------------------------------------


FAILURE_STATUSES = (
    WorkerStatus.EMPTY,
    WorkerStatus.MALFORMED,
    WorkerStatus.BUDGET_EXHAUSTED,
    WorkerStatus.TIMED_OUT,
    WorkerStatus.TOOL_FAILED,
)


def test_no_failure_path_returns_anything_synthesis_could_mistake_for_a_finding(
    domain, scope
):
    """Every failure class, driven for real, asserted to carry nothing usable.

    This is the test that would fail on the DAG. ``_fallback_reviewer_output``
    returns a ``ReviewerOutput`` with ``rating=5, confidence=1,
    recommendation="major_revision"`` -- same type as a success, appended to the
    same list, averaged into the meta-review as a vote. Here the failure classes
    have no payload at all, and ``is_usable`` answers the question directly
    rather than leaving it to be inferred from an empty list.
    """
    pages = iter(range(1, 50))
    queries = iter(f"q{i}" for i in range(50))

    class Broken:
        def search(self, query: str, k: int = 5):
            raise ToolError("index unreachable.")

    cases = {
        WorkerStatus.EMPTY: lambda: worker(domain, ScriptedModel([says("NO FINDINGS")])).run(
            scope, WorkerBudget()
        ),
        WorkerStatus.MALFORMED: lambda: worker(
            domain, ScriptedModel([says("Looks fine to me.")])
        ).run(scope, WorkerBudget()),
        WorkerStatus.BUDGET_EXHAUSTED: lambda: worker(
            domain,
            CallableModel(
                lambda m, t: call("draft.get_section", title="BACKGROUND", page=next(pages))
            ),
        ).run(scope, WorkerBudget(max_steps=2)),
        WorkerStatus.TIMED_OUT: lambda: worker(domain, ScriptedModel([says("NO FINDINGS")])).run(
            scope, WorkerBudget(deadline_s=0.0)
        ),
        WorkerStatus.TOOL_FAILED: lambda: worker(
            dataclasses.replace(domain, search=Broken()),
            CallableModel(lambda m, t: call("lit.search", query=next(queries))),
        ).run(scope, WorkerBudget(max_steps=8)),
    }

    for expected, make in cases.items():
        result = make()
        assert result.status is expected, f"{expected} case produced {result.status}"
        assert result.findings == ()
        assert result.is_usable is False
        assert result.is_partial is False
        # And the cause survives the collapse into a status.
        assert result.failure_detail
        assert result.termination is not None

    assert set(cases) == set(FAILURE_STATUSES)


def test_the_invariant_is_enforced_by_construction(domain, scope):
    """Not merely observed in the cases above: unrepresentable.

    Constructing the Noesis mistake -- a failed result carrying something that
    looks like a real finding -- raises. That is the difference between a bug
    that was fixed and a bug that cannot recur.
    """
    good = worker(
        domain,
        ScriptedModel([says("FINDING: the model is not compared to the obvious baseline.")]),
    ).run(scope, WorkerBudget())
    assert good.status is WorkerStatus.COMPLETE

    with pytest.raises(AssertionError, match="_fallback_reviewer_output"):
        dataclasses.replace(good, status=WorkerStatus.TIMED_OUT)

    with pytest.raises(AssertionError, match="COMPLETE with no findings"):
        dataclasses.replace(good, findings=())


def test_every_status_has_a_declared_next_action():
    """A status without a policy is a failure nobody decided what to do about."""
    for status in WorkerStatus:
        result_action = {
            WorkerStatus.COMPLETE: NextAction.PROCEED,
            WorkerStatus.PARTIAL: NextAction.PROCEED,
            WorkerStatus.EMPTY: NextAction.PROCEED,
            WorkerStatus.MALFORMED: NextAction.RETRY,
            WorkerStatus.TIMED_OUT: NextAction.RETRY,
            WorkerStatus.BUDGET_EXHAUSTED: NextAction.REASSIGN,
            WorkerStatus.TOOL_FAILED: NextAction.PROCEED_DEGRADED,
        }[status]
        assert isinstance(result_action, NextAction)


# ---------------------------------------------------------------------------
# The trace
# ---------------------------------------------------------------------------


def test_worker_trace_is_a_real_run_trace_with_its_bind_events(domain, scope):
    """A worker is a Phase-A loop, so it must produce Phase-A evidence: the same
    ``RunTrace``, the same bind events, serialisable the same way. If a worker
    invented its own record the Phase B numbers could not be compared to the
    Phase A ones."""
    pages = iter(range(1, 50))
    result = worker(
        domain,
        CallableModel(
            lambda m, t: call("draft.get_section", title="BACKGROUND", page=next(pages))
        ),
    ).run(scope, WorkerBudget(max_steps=3))

    trace = result.trace
    assert isinstance(trace, RunTrace)
    assert trace.domain == "fixture"
    assert trace.run_id.startswith("w-method-")
    assert trace.bound(BindKind.STEP_BUDGET)
    assert trace.total_steps == 3
    assert RunTrace.from_json(trace.to_json()).bind_events == trace.bind_events


def test_out_of_scope_refusals_appear_in_the_trace(domain, scope):
    """The refusal count is a claim; the bind events are its evidence."""
    result = worker(
        domain,
        ScriptedModel(
            [call("draft.get_section", title="EXPERIMENT", page=1), says("NO FINDINGS")]
        ),
    ).run(scope, WorkerBudget(max_steps=4))
    binds = result.trace.binds(BindKind.ERROR_RECOVERY)
    assert [e.subject for e in binds] == ["draft.get_section"]
    assert result.out_of_scope_refusals == 1


def test_result_serialises_with_the_isolation_number_and_the_status(domain, scope):
    result = worker(domain, ScriptedModel([says("NO FINDINGS")])).run(scope, WorkerBudget())
    payload = result.as_dict()
    assert payload["status"] == "empty"
    assert payload["is_usable"] is False
    assert payload["findings"] == []
    assert payload["context_tokens_given"]["tokenizer"]
    assert 0.0 < payload["context_tokens_given"]["isolation_ratio"] < 1.0


# ---------------------------------------------------------------------------
# The quote line
#
# ``VerifyingSynthesis`` grounds a finding by handing its ``quote`` to
# ``anchor.verify``. That is its only external check. Before these tests the
# worker prompt never asked for a quote and ``Finding`` had nowhere to put one,
# so the real path produced zero quote-carrying findings and the verifier
# performed zero verifications on every run -- while every hand-constructed
# finding in ``test_synthesis.py`` carried a quote and made it look alive.
#
# The contract is a whole optional line rather than a delimited field on the
# FINDING line, and these tests are written against that choice: a quote is
# copied manuscript prose and will contain any in-line delimiter one could pick,
# while a line-start prefix cannot collide with the text being copied.
# ---------------------------------------------------------------------------


def test_a_quote_line_is_parsed_and_attached_to_the_finding_above_it(domain, scope):
    result = worker(
        domain,
        ScriptedModel(
            [
                says(
                    "FINDING: the background omits the closest prior method.\n"
                    "QUOTE: existing methods are mainly divided into two categories"
                )
            ]
        ),
    ).run(scope, WorkerBudget())
    (finding,) = result.findings
    assert finding.text == "the background omits the closest prior method."
    assert finding.quote == "existing methods are mainly divided into two categories"
    assert result.as_dict()["findings"][0]["quote"] == finding.quote


def test_a_finding_without_a_quote_is_still_a_finding(domain, scope):
    """The graceful-degradation half of the contract, and the load-bearing half.

    Requiring a quote per finding would make the model invent one for every
    finding it could not ground -- the exact failure ``anchor.verify`` exists to
    catch. ``quote=None`` is a distinct fact from a quote that failed to verify,
    and synthesis routes them differently.
    """
    result = worker(
        domain,
        ScriptedModel([says("FINDING: no ablation isolates the proposed component.")]),
    ).run(scope, WorkerBudget())
    (finding,) = result.findings
    assert finding.quote is None
    assert result.status is WorkerStatus.COMPLETE


def test_quotes_are_matched_per_finding_not_pooled(domain, scope):
    result = worker(
        domain,
        ScriptedModel(
            [
                says(
                    "FINDING: first problem.\n"
                    "QUOTE: the first quoted clause from the section\n"
                    "FINDING: second problem, ungrounded.\n"
                    "FINDING: third problem.\n"
                    "QUOTE: the third quoted clause from the section"
                )
            ]
        ),
    ).run(scope, WorkerBudget())
    assert [(f.text, f.quote) for f in result.findings] == [
        ("first problem.", "the first quoted clause from the section"),
        ("second problem, ungrounded.", None),
        ("third problem.", "the third quoted clause from the section"),
    ]


def test_a_quote_containing_delimiters_survives_intact(domain, scope):
    """Why the contract is a line and not a field.

    Every in-line delimiter a format could have picked -- colon, dash, pipe,
    bracket -- occurs in manuscript prose, so any of them would have truncated
    this quote and turned a verbatim anchor into a near miss.
    """
    messy = "we optimise J(x; theta) -- see Eq. 3 | subject to: t in [0, T]"
    result = worker(
        domain, ScriptedModel([says(f"FINDING: the objective is underspecified.\nQUOTE: {messy}")])
    ).run(scope, WorkerBudget())
    assert result.findings[0].quote == messy


def test_surrounding_quotation_marks_are_stripped(domain, scope):
    """Models wrap quotations about half the time; the marks are not in the text.

    Leaving them on would fail verifications for a typographic reason and make
    the fabrication rate report paraphrase where there was none.
    """
    for wrapped, expected in [
        ('"a full clause copied from the paper"', "a full clause copied from the paper"),
        ("“a full clause copied from the paper”", "a full clause copied from the paper"),
        ("'a full clause copied from the paper'", "a full clause copied from the paper"),
    ]:
        result = worker(
            domain, ScriptedModel([says(f"FINDING: an issue.\nQUOTE: {wrapped}")])
        ).run(scope, WorkerBudget())
        assert result.findings[0].quote == expected


def test_a_quote_line_with_no_finding_above_it_is_dropped(domain, scope):
    """An unattached quote is not a finding and must not manufacture one."""
    result = worker(
        domain,
        ScriptedModel(
            [
                says(
                    "QUOTE: an orphan quote with nobody to ground\n"
                    "FINDING: the claim rests on an unstated assumption."
                )
            ]
        ),
    ).run(scope, WorkerBudget())
    (finding,) = result.findings
    assert finding.quote is None


def test_prose_between_a_finding_and_its_quote_breaks_the_attachment(domain, scope):
    """Attribution has to be auditable by reading two adjacent lines."""
    result = worker(
        domain,
        ScriptedModel(
            [
                says(
                    "FINDING: the bound is asserted, not proved.\n"
                    "I will now check the appendix for a proof.\n"
                    "QUOTE: some words that are not this finding's evidence"
                )
            ]
        ),
    ).run(scope, WorkerBudget())
    assert result.findings[0].quote is None


def test_a_restatement_fills_in_a_missing_quote_but_never_replaces_one(domain, scope):
    """The trajectory the prompt actually produces.

    A worker writes a finding down as it establishes it, grounds it with
    ``anchor.verify``, then restates it with the quote attached. Deduplicating
    the restatement wholesale would throw away the anchor the worker spent a
    step going to get -- so a later copy may add a quote and may never overwrite
    one already recorded.
    """
    def notes(text: str, name: str, **arguments: Any) -> ModelResponse:
        """A turn that says something *and* keeps going, as a real worker does."""
        return dataclasses.replace(call(name, **arguments), text=text)

    result = worker(
        domain,
        ScriptedModel(
            [
                notes(
                    "FINDING: the closest prior method is not compared against.",
                    "anchor.verify",
                    quote="existing methods are mainly divided",
                ),
                notes(
                    "FINDING: the closest prior method is not compared against.\n"
                    "QUOTE: the grounded clause found by the anchor check\n"
                    "FINDING: a second, already-grounded issue.\n"
                    "QUOTE: the first quote for the second finding",
                    "draft.list_sections",
                ),
                says(
                    "FINDING: a second, already-grounded issue.\n"
                    "QUOTE: a later, different quote that must not win"
                ),
            ]
        ),
    ).run(scope, WorkerBudget(max_steps=6))
    assert [(f.text, f.quote) for f in result.findings] == [
        (
            "the closest prior method is not compared against.",
            "the grounded clause found by the anchor check",
        ),
        ("a second, already-grounded issue.", "the first quote for the second finding"),
    ]


def test_the_system_prompt_asks_for_a_quote_and_says_it_is_optional(domain):
    """The contract has to be *asked for*, which is the defect this fixes.

    Asserted as two properties rather than as prompt wording: the worker must
    request the QUOTE line, and it must tell the model that omitting it is
    allowed. Drop the first and the verifier goes inert again; drop the second
    and the model fabricates a quote for every ungrounded finding.
    """
    from harness.worker import _SYSTEM

    assert "QUOTE:" in _SYSTEM
    lowered = _SYSTEM.lower()
    assert "optional" in lowered
    assert "omit" in lowered
