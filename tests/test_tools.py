"""Tests for the tool layer.

Two properties get most of the attention here, because they are the two that
turn into wasted paid runs when they are wrong:

- **no malformed call may produce a Python exception the model cannot read.**
  Every validation test asserts the message names the offending argument *and*
  contains no ``Traceback``. A ``TypeError`` from ``handler(**arguments)`` would
  crash the run and be recorded as agent misbehaviour.
- **truncation is visible.** A response cut to fit the cap must say so, or the
  model reasons confidently about a page it only half received and nothing
  downstream can tell that apart from a bad model.

Everything runs against the fixture domain: no key, no network, sub-second.
"""

from __future__ import annotations

import json
import re

import pytest

from adapters.fixture import FIXTURE_DRAFT_IDS, build_domain
from harness.loop import LoopConfig, ToolboxPort, run
from harness.model import ModelResponse, ScriptedModel, ToolCall
from harness.ports import ToolError
from harness.tools import Toolbox
from harness.trace import TerminationReason

DRAFT_ID = FIXTURE_DRAFT_IDS[0]

#: One valid call per declared tool. Kept as data so "every declared tool
#: dispatches" is a loop over the catalogue rather than five hand-written tests
#: that can silently fall out of sync with the registry.
VALID_CALLS: dict[str, dict] = {
    "lit.search": {"query": "reinforcement learning scheduling"},
    "draft.list_sections": {},
    "draft.get_section": {"title": "ABSTRACT", "page": 1},
    "anchor.verify": {"quote": "we propose a scheduling method"},
    "cite.check": {"claim": "deep reinforcement learning solves job shop scheduling",
                   "reference_id": None},  # filled in by the fixture below
}


@pytest.fixture(scope="module")
def domain():
    return build_domain()


@pytest.fixture(scope="module")
def toolbox(domain):
    return Toolbox(domain, DRAFT_ID)


@pytest.fixture(scope="module")
def a_reference_id(domain) -> str:
    """A doc_id that really exists, so ``cite.check`` is exercised on the happy path."""
    return domain.search.doc_ids[0]


def assert_prompt_shaped(message: str, *, names: str) -> None:
    """A ToolError message must name the thing and read like an instruction."""
    assert "Traceback" not in message
    assert re.search(names, message), f"message does not name {names!r}: {message}"
    assert message.strip().endswith((".", "?")), f"not a sentence: {message}"


# ---------------------------------------------------------------------------
# Shape
# ---------------------------------------------------------------------------


def test_toolbox_satisfies_the_loops_port(toolbox):
    assert isinstance(toolbox, ToolboxPort)


def test_catalogue_is_a_valid_function_schema(toolbox):
    catalogue = toolbox.catalogue()
    assert len(catalogue) == 5
    # Serialisable, because the provider and the token counter both need it to be.
    json.dumps(catalogue)

    for entry in catalogue:
        assert entry["type"] == "function"
        function = entry["function"]
        assert function["name"]
        assert function["description"].strip()
        parameters = function["parameters"]
        assert parameters["type"] == "object"
        assert parameters["additionalProperties"] is False
        assert isinstance(parameters["properties"], dict)
        assert set(parameters["required"]) <= set(parameters["properties"])
        for name, spec in parameters["properties"].items():
            assert spec["type"] in {"string", "integer"}, name
            assert spec["description"].strip(), f"{function['name']}.{name} undescribed"
            if "enum" in spec:
                assert spec.get("default") in spec["enum"]


def test_every_declared_tool_dispatches(toolbox, a_reference_id):
    """The catalogue is a promise; this is the test that it is kept."""
    names = {entry["function"]["name"] for entry in toolbox.catalogue()}
    assert names == set(VALID_CALLS)

    for name in names:
        arguments = dict(VALID_CALLS[name])
        if name == "cite.check":
            arguments["reference_id"] = a_reference_id
        result = toolbox.invoke(ToolCall(name, arguments))
        assert isinstance(result, (str, list))


# ---------------------------------------------------------------------------
# Argument validation -- every branch is a prompt
# ---------------------------------------------------------------------------


def test_unknown_tool_names_the_alternatives(toolbox):
    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall("lit.serch", {"query": "x"}))
    message = str(excinfo.value)
    assert_prompt_shaped(message, names=r"lit\.serch")
    assert "lit.search" in message  # the suggestion, and the full list


def test_missing_required_argument_names_it_and_the_shape(toolbox):
    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall("lit.search", {"k": 3}))
    message = str(excinfo.value)
    assert_prompt_shaped(message, names=r"'query'")
    assert "string" in message


def test_wrong_type_names_the_argument_and_the_expected_type(toolbox):
    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall("lit.search", {"query": "x", "k": "five"}))
    message = str(excinfo.value)
    assert_prompt_shaped(message, names=r"'k'")
    assert "integer" in message


def test_booleans_are_not_integers(toolbox):
    """``True`` is an ``int`` in Python and is never what a model meant."""
    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall("draft.get_section", {"title": "ABSTRACT", "page": True}))
    assert_prompt_shaped(str(excinfo.value), names=r"'page'")


def test_extra_argument_is_rejected_and_named(toolbox):
    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall("lit.search", {"query": "x", "topK": 3}))
    message = str(excinfo.value)
    assert_prompt_shaped(message, names=r"'topK'")
    assert "Accepted arguments" in message


def test_out_of_range_k_names_the_range(toolbox):
    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall("lit.search", {"query": "x", "k": 500}))
    assert_prompt_shaped(str(excinfo.value), names=r"'k'")
    assert "20" in str(excinfo.value)


def test_bad_enum_lists_the_options(toolbox):
    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall("lit.search", {"query": "x", "format": "verbose"}))
    message = str(excinfo.value)
    assert_prompt_shaped(message, names=r"'format'")
    assert "'brief'" in message and "'full'" in message


def test_non_object_arguments_do_not_crash(toolbox):
    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall("lit.search", ["query"]))  # type: ignore[arg-type]
    assert_prompt_shaped(str(excinfo.value), names=r"JSON object")


def test_no_arg_tool_still_rejects_arguments(toolbox):
    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall("draft.list_sections", {"page": 2}))
    assert_prompt_shaped(str(excinfo.value), names=r"'page'")


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------


def _paginated_section(toolbox) -> str:
    """A section long enough to have more than one page. Fails loudly if none."""
    listing = toolbox.invoke(ToolCall("draft.list_sections", {}))
    for line in listing.splitlines():
        match = re.match(r"^\d+\. (.+)$", line)
        if not match:
            continue
        title = match.group(1)
        page = toolbox.invoke(ToolCall("draft.get_section", {"title": title, "page": 1}))
        if "MORE:" in page:
            return title
    raise AssertionError("no multi-page section in the fixture; pagination is untestable")


def test_first_page_signals_more_and_names_the_next_call(toolbox):
    title = _paginated_section(toolbox)
    page = toolbox.invoke(ToolCall("draft.get_section", {"title": title, "page": 1}))
    assert "page 1 of " in page
    assert "MORE:" in page
    assert '"page": 2' in page


def test_last_page_signals_the_end(toolbox):
    title = _paginated_section(toolbox)
    first = toolbox.invoke(ToolCall("draft.get_section", {"title": title, "page": 1}))
    total = int(re.search(r"page 1 of (\d+)", first).group(1))
    last = toolbox.invoke(ToolCall("draft.get_section", {"title": title, "page": total}))
    assert "END:" in last
    assert "MORE:" not in last


def test_page_past_the_end_gives_the_valid_range(toolbox):
    title = _paginated_section(toolbox)
    first = toolbox.invoke(ToolCall("draft.get_section", {"title": title, "page": 1}))
    total = int(re.search(r"page 1 of (\d+)", first).group(1))
    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall("draft.get_section", {"title": title, "page": total + 1}))
    message = str(excinfo.value)
    assert "Traceback" not in message
    assert str(total) in message


def test_page_zero_is_caught_before_the_adapter(toolbox):
    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall("draft.get_section", {"title": "ABSTRACT", "page": 0}))
    assert_prompt_shaped(str(excinfo.value), names=r"'page'")


def test_unknown_section_enumerates_the_real_titles(toolbox):
    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall("draft.get_section", {"title": "Methodology"}))
    message = str(excinfo.value)
    assert "Traceback" not in message
    assert "ABSTRACT" in message


# ---------------------------------------------------------------------------
# No results is not an error
# ---------------------------------------------------------------------------


def test_empty_search_is_a_result_not_an_error(toolbox):
    """Returned empty, so the loop's no-result channel -- not its error channel."""
    result = toolbox.invoke(ToolCall("lit.search", {"query": "the of and to with"}))
    assert result == []


def test_the_loop_records_an_empty_search_as_a_successful_call(toolbox):
    model = ScriptedModel(
        [
            ModelResponse(
                text="looking",
                tool_calls=[ToolCall("lit.search", {"query": "the of and to with"}, "c1")],
            ),
            ModelResponse(text="nothing there", finish_reason="stop"),
        ]
    )
    trace = run(model=model, toolbox=toolbox, domain_name="fixture")
    record = trace.steps[0].tool_calls[0]
    assert record.ok is True
    assert record.empty is True
    assert record.error is None
    assert trace.termination is TerminationReason.MODEL_DONE


# ---------------------------------------------------------------------------
# Response budget
# ---------------------------------------------------------------------------


def test_oversized_response_is_truncated_with_a_visible_marker(domain):
    tight = Toolbox(domain, DRAFT_ID, max_response_tokens=150)
    result = tight.invoke(ToolCall("draft.get_section", {"title": "ABSTRACT", "page": 1}))
    assert "[TRUNCATED:" in result
    assert "150-token" in result
    assert tight.counter.count(result) <= 150
    # And the marker is the *only* difference: the head is a real prefix of the
    # untruncated response, not a paraphrase of it.
    full = Toolbox(domain, DRAFT_ID).invoke(
        ToolCall("draft.get_section", {"title": "ABSTRACT", "page": 1})
    )
    head = result.split("\n[TRUNCATED:")[0]
    assert full.startswith(head)


def test_a_response_under_the_cap_is_untouched(domain):
    roomy = Toolbox(domain, DRAFT_ID, max_response_tokens=4000)
    result = roomy.invoke(ToolCall("draft.list_sections", {}))
    assert "[TRUNCATED:" not in result


def test_a_cap_smaller_than_the_marker_still_says_something(domain):
    """Degrade to "you were told nothing, and told that", never to a crash."""
    absurd = Toolbox(domain, DRAFT_ID, max_response_tokens=1)
    result = absurd.invoke(ToolCall("draft.get_section", {"title": "ABSTRACT"}))
    assert result.startswith("[TRUNCATED:")


# ---------------------------------------------------------------------------
# Response-format enum
# ---------------------------------------------------------------------------


def test_brief_is_the_default_and_is_cheaper_than_full(toolbox):
    query = {"query": "reinforcement learning scheduling", "k": 5}
    default = toolbox.invoke(ToolCall("lit.search", dict(query)))
    brief = toolbox.invoke(ToolCall("lit.search", {**query, "format": "brief"}))
    full = toolbox.invoke(ToolCall("lit.search", {**query, "format": "full"}))

    assert default == brief, "the default must be the cheap arm"
    assert toolbox.counter.count(brief) < toolbox.counter.count(full)


def test_the_schema_advertises_brief_as_the_default(toolbox):
    entry = next(
        e for e in toolbox.catalogue() if e["function"]["name"] == "lit.search"
    )
    assert entry["function"]["parameters"]["properties"]["format"]["default"] == "brief"


# ---------------------------------------------------------------------------
# Inside the real loop
# ---------------------------------------------------------------------------


def test_a_scripted_review_runs_end_to_end(toolbox, a_reference_id):
    """The toolbox works where it has to work: inside ``harness.loop.run``."""
    script = [
        ModelResponse(text="orienting", tool_calls=[ToolCall("draft.list_sections", {}, "1")]),
        ModelResponse(
            text="reading",
            tool_calls=[ToolCall("draft.get_section", {"title": "ABSTRACT", "page": 1}, "2")],
        ),
        ModelResponse(
            text="checking a quote",
            tool_calls=[ToolCall("anchor.verify", {"quote": "this quote is invented"}, "3")],
        ),
        ModelResponse(
            text="looking for prior work",
            tool_calls=[ToolCall("lit.search", {"query": "job shop scheduling"}, "4")],
        ),
        ModelResponse(
            text="checking a citation",
            tool_calls=[
                ToolCall(
                    "cite.check",
                    {"claim": "deep learning schedules job shops", "reference_id": a_reference_id},
                    "5",
                )
            ],
        ),
        ModelResponse(text="Review complete.", finish_reason="stop"),
    ]
    trace = run(
        model=ScriptedModel(script),
        toolbox=toolbox,
        config=LoopConfig(max_steps=10),
        domain_name="fixture",
    )
    assert trace.termination is TerminationReason.MODEL_DONE
    assert len(trace.steps) == 6
    called = [record.name for step in trace.steps for record in step.tool_calls]
    assert called == [
        "draft.list_sections",
        "draft.get_section",
        "anchor.verify",
        "lit.search",
        "cite.check",
    ]
    assert all(record.ok for step in trace.steps for record in step.tool_calls)


def test_a_bad_call_is_recovered_from_inside_the_loop(toolbox):
    """The error message reaches the model verbatim and the run continues."""
    script = [
        ModelResponse(
            text="guessing a title",
            tool_calls=[ToolCall("draft.get_section", {"title": "Methodology"}, "1")],
        ),
        ModelResponse(text="corrected", tool_calls=[ToolCall("draft.list_sections", {}, "2")]),
        ModelResponse(text="done", finish_reason="stop"),
    ]
    trace = run(model=ScriptedModel(script), toolbox=toolbox, domain_name="fixture")
    first = trace.steps[0].tool_calls[0]
    assert first.ok is False
    assert "Traceback" not in first.observation
    assert "ABSTRACT" in first.observation
    assert trace.steps[1].tool_calls[0].ok is True
    assert trace.termination is TerminationReason.MODEL_DONE
