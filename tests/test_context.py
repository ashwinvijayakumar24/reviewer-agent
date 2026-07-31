"""Tests that make compaction an observed capability rather than a claimed one.

The house rule is "a capability not observed firing in the logs is not a
capability". These tests are the log. Every one is deterministic, none touches
the network, and none needs an API key: the only model that appears is
``ScriptedModel``, and it appears in exactly the one test where compaction is
allowed to cost money.

The headline test is ``test_compaction_fires_at_32k_ceiling``. If it ever stops
observing a compaction, the compactor has silently become decoration again and
the rest of this file is measuring nothing.
"""

from __future__ import annotations

import pytest

from harness.context import (
    CompactionError,
    ContextManager,
    LoopContext,
    TokenCounter,
)
from harness.model import ModelResponse, ScriptedModel, Usage

SYSTEM = (
    "You are a manuscript reviewer. Read the manuscript section by section "
    "through get_draft_section, verify every quote with verify_anchor, and "
    "record confirmed findings as you go."
)

TOOL_SCHEMAS = [
    {
        "name": "get_draft_section",
        "description": "Return one page of one section of the manuscript.",
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "page": {"type": "integer"}},
        },
    },
    {
        "name": "verify_anchor",
        "description": "Check whether a quote appears verbatim in the manuscript.",
        "parameters": {"type": "object", "properties": {"quote": {"type": "string"}}},
    },
]

# A thesis, not an eight-page paper. This is forcing function #1 made concrete:
# 20 sections x 10 pages is 200 paginated reads, so the manuscript alone costs
# ~90k tokens to walk. On a short paper the numbers below never reach any
# ceiling worth having, which is exactly why compaction "never happens".
SECTIONS = [
    "Abstract",
    "Introduction",
    "Background",
    "Related Work",
    "Preliminaries",
    "Problem Statement",
    "Method",
    "Architecture",
    "Training Objective",
    "Implementation",
    "Datasets",
    "Experimental Setup",
    "Results",
    "Ablations",
    "Scaling Analysis",
    "Error Analysis",
    "Limitations",
    "Broader Impact",
    "Discussion",
    "Conclusion",
]
PAGES_PER_SECTION = 10


def _page_text(section: str, page: int) -> str:
    """~2000 characters of plausible manuscript prose, deterministic per page."""
    body = (
        f"{section}, page {page}. The authors report that the proposed gating term "
        f"improves over the baseline on the held-out split, though the margin in "
        f"Table {page} is within the reported standard deviation. Hyperparameters "
        f"for this configuration are deferred to the appendix, and the ablation "
        f"described here does not isolate the contribution of the term under study. "
    )
    return (body * 8)[:2000]


def _counters() -> list[TokenCounter]:
    """Every tokenizer backend available on this machine.

    tiktoken is an optional extra, so CI after ``pip install -e ".[dev]"`` runs
    the estimator and a developer machine with the ``noesis`` extra runs both.
    The properties under test must hold under either -- if compaction only fires
    with one tokenizer, the ceiling is not really a ceiling.
    """
    counters = [TokenCounter(prefer_tiktoken=False)]
    real = TokenCounter()
    if real.backend != "chars":
        counters.append(real)
    return counters


COUNTERS = _counters()
COUNTER_IDS = [c.backend for c in COUNTERS]


def _long_horizon_run(
    ceiling: int | None,
    counter: TokenCounter,
    *,
    take_notes: bool = True,
    keep_recent_turns: int = 1,
) -> ContextManager:
    """Drive a section-by-section critique through the paginated reader.

    Forcing function #1 from the plan, in miniature: 12 sections x 5 pages is 60
    tool calls, so reading the manuscript alone is dozens of observations. This
    is what a short-paper, 4-tool loop never does, and it is why compaction on
    that shape of run never fires.
    """
    ctx = ContextManager(
        SYSTEM,
        tool_schemas=TOOL_SCHEMAS,
        ceiling_tokens=ceiling,
        counter=counter,
        keep_recent_turns=keep_recent_turns,
    )
    ctx.observe("user", "Review draft 'graph-attention-2024' and list every weakness.")

    for section in SECTIONS:
        for page in range(1, PAGES_PER_SECTION + 1):
            ctx.observe(
                "assistant",
                f"Reading {section} page {page}.",
                tool_calls=[{"name": "get_draft_section", "arguments": {"title": section, "page": page}}],
            )
            ctx.observe("tool", _page_text(section, page), name="get_draft_section")
            if ceiling is not None and ctx.should_compact():
                ctx.compact()
                assert ctx.total_tokens() <= ceiling
        if take_notes:
            ctx.record_note(
                f"{section}: claim on page 1 is unsupported by the reported variance.",
                section=section,
            )
    return ctx


# ---------------------------------------------------------------------------
# The headline: compaction actually fires
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("counter", COUNTERS, ids=COUNTER_IDS)
def test_compaction_fires_at_32k_ceiling(counter: TokenCounter, capsys) -> None:
    ctx = _long_horizon_run(32_000, counter)

    assert ctx.compaction_count > 0, "compaction never fired -- the ceiling is decoration"
    for record in ctx.compactions:
        assert record.tokens_after < record.tokens_before
        assert record.tokens_after <= 32_000
        assert record.dropped_messages > 0
    assert ctx.total_tokens() <= 32_000

    # Printed so the measured numbers land in the test log, which is where the
    # house rule says a capability has to be observable.
    with capsys.disabled():
        first, last = ctx.compactions[0], ctx.compactions[-1]
        print(
            f"\n[{counter.backend}] compactions={ctx.compaction_count} "
            f"first {first.tokens_before}->{first.tokens_after} "
            f"last {last.tokens_before}->{last.tokens_after} "
            f"final_total={ctx.total_tokens()} notes={len(ctx.notes())}"
        )


# ---------------------------------------------------------------------------
# The durability guarantee
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("counter", COUNTERS, ids=COUNTER_IDS)
def test_notes_survive_compaction_verbatim(counter: TokenCounter) -> None:
    """The single most important property: findings outlive the history."""
    finding = (
        "Results, Table 3: the 2.1-point gain over the baseline is reported without "
        "a standard deviation, while Table 2 gives one for every other row."
    )
    ctx = ContextManager(
        SYSTEM, tool_schemas=TOOL_SCHEMAS, ceiling_tokens=16_000, counter=counter
    )
    ctx.observe("user", "Review the draft.")
    ctx.record_note(finding, section="Results")

    # Bury it under enough reading to force at least one compaction.
    for section in SECTIONS:
        for page in range(1, PAGES_PER_SECTION + 1):
            ctx.observe("assistant", f"Reading {section} page {page}.")
            ctx.observe("tool", _page_text(section, page), name="get_draft_section")
            if ctx.should_compact():
                ctx.compact()

    assert ctx.compaction_count > 0
    assert any(note.text == finding for note in ctx.notes())
    rendered = "\n".join(str(m["content"]) for m in ctx.messages())
    assert finding in rendered, "the finding was paraphrased or lost by compaction"
    for record in ctx.compactions:
        assert record.notes_retained >= 1


@pytest.mark.parametrize("counter", COUNTERS, ids=COUNTER_IDS)
def test_system_prompt_and_most_recent_turn_are_never_dropped(counter: TokenCounter) -> None:
    ctx = _long_horizon_run(16_000, counter)
    messages = ctx.messages()

    assert messages[0] == {"role": "system", "content": SYSTEM}
    # The task statement is pinned too: an agent that forgets the objective is
    # worse than one that forgets evidence.
    assert any("list every weakness" in str(m["content"]) for m in messages)

    last_section, last_page = SECTIONS[-1], PAGES_PER_SECTION
    assert str(messages[-1]["content"]).startswith(f"{last_section}, page {last_page}")
    assert any(
        str(m["content"]) == f"Reading {last_section} page {last_page}."
        for m in messages
        if m["role"] == "assistant"
    )


# ---------------------------------------------------------------------------
# The ceiling is a dial, not a constant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ceiling", [16_000, 32_000, 64_000])
def test_ceiling_is_honoured_at_each_swept_value(ceiling: int) -> None:
    ctx = _long_horizon_run(ceiling, COUNTERS[0])
    assert ctx.compaction_count > 0
    assert ctx.total_tokens() <= ceiling
    assert all(r.tokens_after <= ceiling for r in ctx.compactions)


def test_uncapped_never_compacts() -> None:
    """The control arm of the sweep. If it compacted it would not be one."""
    ctx = _long_horizon_run(None, COUNTERS[0])
    assert ctx.compaction_count == 0
    assert ctx.should_compact() is False
    assert ctx.total_tokens() > 64_000, "the uncapped run must actually be long"


def test_compact_on_uncapped_manager_fails_specifically() -> None:
    ctx = ContextManager("sys", ceiling_tokens=None)
    ctx.observe("user", "hello")
    with pytest.raises(CompactionError, match="uncapped"):
        ctx.compact()


def test_higher_ceiling_compacts_less_often() -> None:
    """The sweep has to be monotone or it is not measuring the ceiling."""
    counts = [_long_horizon_run(c, COUNTERS[0]).compaction_count for c in (16_000, 32_000, 64_000)]
    assert counts[0] >= counts[1] >= counts[2] > 0


# ---------------------------------------------------------------------------
# Accounting
# ---------------------------------------------------------------------------


def test_token_accounting_matches_a_hand_computed_value() -> None:
    """Pinned to the character estimator so the arithmetic is checkable by hand.

    system : "SYS" -> ceil(3/4)=1, +4 framing            =  5
    tools  : '{"name": "t"}' is 13 chars -> ceil(13/4)   =  4
    history: "abcdefgh" -> ceil(8/4)=2, +4 framing       =  6
                                                     total = 15
    """
    counter = TokenCounter(prefer_tiktoken=False)
    ctx = ContextManager(
        "SYS", tool_schemas=[{"name": "t"}], ceiling_tokens=None, counter=counter
    )
    ctx.observe("user", "abcdefgh")

    breakdown = ctx.breakdown()
    assert breakdown.system == 5
    assert breakdown.tools == 4
    assert breakdown.history == 6
    assert breakdown.observations == 0
    assert breakdown.notes == 0
    assert breakdown.total == 15


def test_token_accounting_is_monotone_under_appends() -> None:
    ctx = ContextManager(SYSTEM, tool_schemas=TOOL_SCHEMAS, ceiling_tokens=None)
    totals = [ctx.total_tokens()]
    for section in SECTIONS:
        ctx.observe("assistant", f"Reading {section}.")
        totals.append(ctx.total_tokens())
        ctx.observe("tool", _page_text(section, 1), name="get_draft_section")
        totals.append(ctx.total_tokens())
        ctx.record_note(f"{section}: needs a variance figure.", section=section)
        totals.append(ctx.total_tokens())
    assert all(b > a for a, b in zip(totals, totals[1:]))


def test_buckets_are_disjoint_and_sum_to_total() -> None:
    ctx = _long_horizon_run(None, COUNTERS[0])
    b = ctx.breakdown()
    assert b.total == b.system + b.tools + b.history + b.observations + b.notes
    assert b.observations > b.history, "tool results are the bucket that grows"
    assert b.notes > 0


def test_counter_backend_is_named_not_guessed() -> None:
    assert TokenCounter(prefer_tiktoken=False).backend == "chars"
    backend = TokenCounter().backend
    assert backend == "chars" or backend.startswith("tiktoken:")


# ---------------------------------------------------------------------------
# Observability, and the cost of compaction itself
# ---------------------------------------------------------------------------


def test_records_carry_before_after_and_cost() -> None:
    """When compaction costs a model call, that cost is returned, not hidden."""
    summariser = ScriptedModel(
        [
            ModelResponse(
                text="Sections 1-4 read; no unsupported claims found before Method.",
                usage=Usage(input_tokens=4_000, output_tokens=60, cost_usd=0.0123),
            )
        ],
        on_exhausted="repeat",
    )
    ctx = ContextManager(
        SYSTEM,
        tool_schemas=TOOL_SCHEMAS,
        ceiling_tokens=16_000,
        counter=COUNTERS[0],
        model=summariser,
    )
    ctx.observe("user", "Review the draft.")
    for section in SECTIONS:
        for page in range(1, PAGES_PER_SECTION + 1):
            ctx.observe("assistant", f"Reading {section} page {page}.")
            ctx.observe("tool", _page_text(section, page), name="get_draft_section")
            if ctx.should_compact():
                ctx.compact()

    assert ctx.compaction_count > 0
    for record in ctx.compactions:
        assert record.strategy == "summarize"
        assert record.tokens_before > record.tokens_after
        assert record.tokens_reclaimed > 0
        assert record.usage.cost_usd == pytest.approx(0.0123)
        assert record.dropped_labels
        assert "tool:get_draft_section" in record.dropped_labels
    assert summariser.call_count == ctx.compaction_count
    assert ctx.compaction_usage().cost_usd == pytest.approx(0.0123 * ctx.compaction_count)

    trace = ctx.trace()
    assert len(trace) == ctx.compaction_count
    assert trace[0]["tokens_before"] > trace[0]["tokens_after"]
    assert trace[0]["cost_usd"] == pytest.approx(0.0123)
    assert trace[0]["before"]["total"] == trace[0]["tokens_before"]
    assert trace[0]["after"]["total"] == trace[0]["tokens_after"]


def test_truncation_strategy_costs_nothing() -> None:
    ctx = _long_horizon_run(16_000, COUNTERS[0])
    assert all(r.strategy == "truncate" for r in ctx.compactions)
    assert ctx.compaction_usage().cost_usd == 0.0
    assert ctx.compaction_usage().input_tokens == 0


# ---------------------------------------------------------------------------
# The pathological case
# ---------------------------------------------------------------------------


def test_uncompactable_history_fails_loudly_and_specifically() -> None:
    """One message bigger than the ceiling must raise, not return over budget.

    The silent alternative is the dangerous one: a permissive provider that
    truncates from the front deletes the system prompt and the task while the
    run appears to continue normally.
    """
    ctx = ContextManager(
        SYSTEM, tool_schemas=TOOL_SCHEMAS, ceiling_tokens=16_000, counter=COUNTERS[0]
    )
    ctx.observe("user", "Review the draft.")
    ctx.observe("assistant", "Reading the whole appendix in one call.")
    ctx.observe("tool", "x" * 400_000, name="get_draft_section")

    assert ctx.should_compact()
    with pytest.raises(CompactionError) as excinfo:
        ctx.compact()

    message = str(excinfo.value)
    assert "cannot compact below the ceiling" in message
    assert "16000" in message
    # The message must name the buckets and a remedy, not just report failure.
    assert "observations=" in message
    assert "paginate" in message

    # And it must not have pretended to succeed.
    assert ctx.compaction_count == 0
    assert ctx.total_tokens() > 16_000


# ---------------------------------------------------------------------------
# The seam with harness/loop.py
# ---------------------------------------------------------------------------


def test_loop_adapter_converts_the_hard_failure_into_a_falsy_return() -> None:
    """The one point where this file's contract and the loop's disagree.

    The library raises; ``ContextPort.compact()`` is documented to return falsy
    so the loop can terminate with ``CONTEXT_LIMIT``. The adapter converts, and
    keeps the exception rather than discarding it.
    """
    ctx = ContextManager(SYSTEM, ceiling_tokens=16_000, counter=COUNTERS[0])
    adapter = ctx.for_loop()
    adapter.observe({"role": "user", "content": "Review the draft."})
    adapter.observe({"role": "assistant", "content": "Reading everything at once."})
    adapter.observe(
        {"role": "tool", "name": "get_draft_section", "call_id": "c1", "content": "x" * 400_000}
    )

    assert adapter.should_compact() is True
    assert adapter.compact() is None
    assert isinstance(adapter.last_error, CompactionError)
    assert "cannot compact below the ceiling" in str(adapter.last_error)


def test_loop_adapter_returns_a_truthy_record_on_success() -> None:
    ctx = ContextManager(
        SYSTEM, tool_schemas=TOOL_SCHEMAS, ceiling_tokens=16_000, counter=COUNTERS[0]
    )
    adapter = LoopContext(ctx)
    adapter.observe({"role": "user", "content": "Review the draft."})
    adapter.record_note("Method: the loss is never written down.", section="Method")
    for section in SECTIONS[:8]:
        for page in range(1, PAGES_PER_SECTION + 1):
            adapter.observe({"role": "assistant", "content": f"Reading {section} p{page}."})
            adapter.observe(
                {
                    "role": "tool",
                    "name": "get_draft_section",
                    "call_id": f"{section}-{page}",
                    "content": _page_text(section, page),
                }
            )
            if adapter.should_compact():
                assert adapter.compact()

    assert len(adapter.compactions) > 0
    assert adapter.last_error is None
    assert any("the loss is never written down" in str(m["content"]) for m in adapter.messages())


def test_loop_adapter_matches_the_declared_protocol_if_loop_has_landed() -> None:
    """Structural conformance, skipped until ``harness/loop.py`` exists.

    Skipped rather than asserted-away so that a fresh clone without the loop is
    still green, and so that the day the loop lands this starts checking the
    seam for real instead of silently passing.
    """
    loop = pytest.importorskip("harness.loop")
    port = getattr(loop, "ContextPort", None)
    if port is None:
        pytest.skip("harness.loop declares no ContextPort")
    assert isinstance(ContextManager("s", ceiling_tokens=None).for_loop(), port)
