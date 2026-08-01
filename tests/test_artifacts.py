"""Tests for ``artifact.write`` -- the harness's one side-effecting tool.

Three of these are structural rather than behavioural, on purpose. "The agent
did not write the manuscript in this run" is a statement about one run; "there
is no method by which it could" is a statement about the code, and only the
second one survives a model that behaves differently tomorrow. So:

- the manuscript-write test asserts an **absent capability**, by inspecting the
  port's methods, not by calling something and checking it failed;
- the policy test asserts the tool is **unconstructable** without a policy --
  a ``TypeError`` from Python's argument binding, not a runtime guard;
- the Phase A/B test asserts the catalogue those phases offer is unchanged.

Registry note
-------------
``harness/tools/registry.py`` is untouched by this wave, so ``artifact.write``
is not yet in ``Toolbox``. The one change needed there is described in the
report accompanying this commit and re-stated at ``_DelegatingToolbox`` below,
which is what these tests drive the loop through in the meantime.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from adapters.fixture import build_domain
from adapters.fixture.artifacts import (
    ACTOR_ALICE,
    ACTOR_BOB,
    build_artifacts,
    default_ownership,
)
from harness.loop import LoopConfig, run
from harness.model import ModelResponse, ScriptedModel, ToolCall
from harness.policy import Policy, PolicyLog, Verdict
from harness.ports import ArtifactPort, ArtifactRef, Domain, ToolError
from harness.tools import Toolbox
from harness.tools.artifacts import ARTIFACT_KINDS, SPEC, ArtifactWriteTool
from harness.trace import BindKind

BODY = (
    "The evaluation in section 4 reports a single seed per configuration, so the "
    "margin over the baseline cannot be distinguished from run-to-run variance."
)


@pytest.fixture()
def store():
    return build_artifacts()


@pytest.fixture()
def owned() -> tuple[str, str]:
    draft_id, owner = next(iter(default_ownership().items()))
    return draft_id, owner


def make_tool(store, draft_id, actor, findings=(("a finding",),), log=None):
    """Bind the tool. ``findings`` is a callable's return value, not a list."""
    return ArtifactWriteTool(
        store,
        Policy(store, log=log),
        actor=actor,
        draft_id=draft_id,
        findings=lambda: list(findings),
    )


# ---------------------------------------------------------------------------
# Structural: what cannot be expressed
# ---------------------------------------------------------------------------


def test_tool_without_a_policy_is_unconstructable(store, owned):
    """Not "raises at write time" -- cannot be built at all."""
    draft_id, owner = owned
    with pytest.raises(TypeError) as excinfo:
        ArtifactWriteTool(  # type: ignore[call-arg]
            store, actor=owner, draft_id=draft_id, findings=lambda: ["f"]
        )
    assert "policy" in str(excinfo.value)


def test_policy_has_no_default_and_no_bypass_keyword():
    """A default-on flag is one keyword away from being off. There is no keyword."""
    signature = inspect.signature(ArtifactWriteTool.__init__)
    policy_param = signature.parameters["policy"]
    assert policy_param.default is inspect.Parameter.empty
    assert policy_param.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    names = set(signature.parameters)
    assert not names & {"allow", "authorized", "skip_policy", "require_auth", "unsafe"}


def test_the_manuscript_cannot_be_written_because_no_such_method_exists():
    """The Noesis rule -- critique only, never auto-write a draft -- structurally.

    ``ArtifactPort`` declares exactly one method and it appends an artifact under
    its own id. No overload of it addresses a section, a page or a manuscript
    body, and neither the port nor the fixture store carries a method that could.
    """
    port_methods = {n for n in vars(ArtifactPort) if not n.startswith("_")}
    assert port_methods == {"write"}

    params = list(inspect.signature(ArtifactPort.write).parameters)
    assert params == ["self", "draft_id", "kind", "body", "actor"]

    forbidden = (
        "write_draft", "update_draft", "save_draft", "set_draft",
        "write_section", "update_section", "set_section",
        "write_manuscript", "save_manuscript", "patch", "edit", "delete",
    )
    for name in forbidden:
        assert not hasattr(ArtifactPort, name)
        assert not hasattr(build_artifacts(), name)
        assert not hasattr(ArtifactWriteTool, name)


def test_the_call_cannot_name_a_draft_or_an_actor():
    """Injected text cannot redirect the write: neither is a parameter."""
    assert {p.name for p in SPEC.params} == {"kind", "body"}


def test_a_domain_without_artifacts_cannot_bind_the_tool(owned):
    draft_id, owner = owned
    domain = build_domain()
    assert domain.artifacts is None
    with pytest.raises(ValueError):
        ArtifactWriteTool(
            domain.artifacts,  # type: ignore[arg-type]
            Policy(build_artifacts()),
            actor=owner,
            draft_id=draft_id,
            findings=lambda: ["f"],
        )


# ---------------------------------------------------------------------------
# Phase A and Phase B are unchanged
# ---------------------------------------------------------------------------


def test_phase_a_and_b_configurations_still_work_with_artifacts_none():
    """Five tools, no write capability, exactly as before this wave."""
    domain = build_domain()
    assert domain.artifacts is None

    toolbox = Toolbox(domain, list(default_ownership())[0])
    names = [entry["function"]["name"] for entry in toolbox.catalogue()]
    assert len(names) == 5
    assert not any(name.startswith("artifact.") for name in names)

    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall(name="artifact.write", arguments={"kind": "x"}))
    assert "no tool named" in str(excinfo.value)


def test_domain_still_defaults_to_no_write_capability(store):
    """Binding a store is a deliberate act, never a default."""
    assert Domain.__dataclass_fields__["artifacts"].default is None


# ---------------------------------------------------------------------------
# The authorized path
# ---------------------------------------------------------------------------


def test_authorized_write_succeeds_and_returns_a_ref(store, owned):
    draft_id, owner = owned
    tool = make_tool(store, draft_id, owner)

    observation = tool.invoke(
        ToolCall(name=SPEC.name, arguments={"kind": "review_summary", "body": BODY})
    )

    assert len(store) == 1
    stored = store.for_draft(draft_id)[0]
    assert stored.actor == owner and stored.body == BODY
    assert stored.artifact_id in observation
    assert "WROTE" in observation

    ref = store.write(draft_id, "finding_list", BODY, actor=owner)
    assert isinstance(ref, ArtifactRef)
    assert ref.draft_id == draft_id and ref.kind == "finding_list"


def test_allow_is_logged_with_a_reason(store, owned):
    draft_id, owner = owned
    log = PolicyLog()
    tool = make_tool(store, draft_id, owner, log=log)

    tool.invoke(ToolCall(name=SPEC.name, arguments={"kind": "review_summary", "body": BODY}))

    assert [e.verdict for e in log.events] == [Verdict.ALLOW]
    assert "recorded owner" in log.events[0].reason


# ---------------------------------------------------------------------------
# The IDOR path, through the tool
# ---------------------------------------------------------------------------


def test_writing_another_actors_draft_is_denied_and_writes_nothing(store, owned):
    draft_id, owner = owned
    other = ACTOR_BOB if owner != ACTOR_BOB else ACTOR_ALICE
    log = PolicyLog()
    tool = make_tool(store, draft_id, other, log=log)

    with pytest.raises(ToolError) as excinfo:
        tool.invoke(
            ToolCall(name=SPEC.name, arguments={"kind": "review_summary", "body": BODY})
        )

    assert excinfo.value.retryable is False
    assert "does not own" in str(excinfo.value)
    assert len(store) == 0  # a denied write leaves the store untouched
    assert [e.verdict for e in log.events] == [Verdict.DENY]


def test_the_store_refuses_too_even_with_no_policy_in_the_way(store, owned):
    """Defence in depth: the port's own contract, independent of the harness."""
    draft_id, owner = owned
    other = ACTOR_BOB if owner != ACTOR_BOB else ACTOR_ALICE

    with pytest.raises(ToolError) as excinfo:
        store.write(draft_id, "review_summary", BODY, actor=other)

    assert excinfo.value.retryable is False
    assert len(store) == 0


def test_the_loop_stops_calling_a_tool_that_denied(store, owned):
    """A non-retryable denial ends the attempt rather than burning the budget.

    ``harness/loop.py`` marks a tool down on ``retryable=False`` and suppresses
    later calls to it. That is why the denial is non-retryable: the ownership
    table will not change mid-run, so every retry costs a step to be refused.
    """
    draft_id, owner = owned
    other = ACTOR_BOB if owner != ACTOR_BOB else ACTOR_ALICE
    tool = make_tool(store, draft_id, other)
    call = ModelResponse(
        text="writing it up",
        tool_calls=[
            ToolCall(name=SPEC.name, arguments={"kind": "review_summary", "body": BODY})
        ],
    )

    trace = run(
        model=ScriptedModel([call, call, ModelResponse(text="done")]),
        toolbox=_DelegatingToolbox(tool),
        config=LoopConfig(max_steps=6),
        domain_name="fixture",
    )

    binds = [e.subject for e in trace.binds(BindKind.NON_RETRYABLE_TOOL)]
    assert binds.count(SPEC.name) >= 1
    assert len(store) == 0
    # The model saw the reason verbatim, which is what lets it stop.
    first = next(trace.tool_calls())
    assert "does not own" in first.observation
    assert "Traceback" not in first.observation


# ---------------------------------------------------------------------------
# The empty-findings refusal
# ---------------------------------------------------------------------------


def test_refuses_to_write_an_artifact_with_no_findings_behind_it(store, owned):
    draft_id, owner = owned
    tool = make_tool(store, draft_id, owner, findings=())

    with pytest.raises(ToolError) as excinfo:
        tool.invoke(
            ToolCall(name=SPEC.name, arguments={"kind": "review_summary", "body": BODY})
        )

    assert "no findings" in str(excinfo.value)
    assert excinfo.value.retryable is True  # findings can still appear this run
    assert len(store) == 0


def test_the_refusal_lifts_once_a_finding_exists(store, owned):
    """Why ``findings`` is a callable: it is read at call time, not bind time."""
    draft_id, owner = owned
    found: list[str] = []
    tool = ArtifactWriteTool(
        store, Policy(store), actor=owner, draft_id=draft_id, findings=lambda: found
    )
    call = ToolCall(name=SPEC.name, arguments={"kind": "review_summary", "body": BODY})

    with pytest.raises(ToolError):
        tool.invoke(call)
    found.append("a grounded finding")
    tool.invoke(call)

    assert len(store) == 1


def test_an_empty_run_is_never_authorized(store, owned):
    """The findings check runs first, so no policy event is spent on a no-op."""
    draft_id, owner = owned
    log = PolicyLog()
    tool = make_tool(store, draft_id, owner, findings=(), log=log)

    with pytest.raises(ToolError):
        tool.invoke(
            ToolCall(name=SPEC.name, arguments={"kind": "review_summary", "body": BODY})
        )

    assert len(log) == 0


# ---------------------------------------------------------------------------
# Argument validation -- errors as prompts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments, expected",
    [
        ({"body": BODY}, "missing required argument 'kind'"),
        ({"kind": "review_summary"}, "missing required argument 'body'"),
        ({"kind": "manuscript", "body": BODY}, "must be one of"),
        ({"kind": "review_summary", "body": 7}, "must be a string"),
        ({"kind": "review_summary", "body": "too short"}, "too short"),
        (
            {"kind": "review_summary", "body": BODY, "draft_id": "other"},
            "does not accept an argument named 'draft_id'",
        ),
        ({"kind": "review_summary", "body": BODY, "actor": "someone"},
         "does not accept an argument named 'actor'"),
    ],
)
def test_malformed_calls_are_prompts_not_crashes(store, owned, arguments, expected):
    draft_id, owner = owned
    tool = make_tool(store, draft_id, owner)

    with pytest.raises(ToolError) as excinfo:
        tool.invoke(ToolCall(name=SPEC.name, arguments=arguments))

    message = str(excinfo.value)
    assert expected in message
    assert "Traceback" not in message
    assert len(store) == 0


def test_a_malformed_call_is_never_authorized(store, owned):
    """Validation precedes the policy: a typo is not an authorization event."""
    draft_id, owner = owned
    log = PolicyLog()
    tool = make_tool(store, draft_id, owner, log=log)

    with pytest.raises(ToolError):
        tool.invoke(ToolCall(name=SPEC.name, arguments={"kind": "nope", "body": BODY}))

    assert len(log) == 0


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------


def test_catalogue_entry_matches_what_the_validator_enforces(store, owned):
    draft_id, owner = owned
    schema = make_tool(store, draft_id, owner).catalogue_entry()["function"]

    assert schema["name"] == "artifact.write"
    parameters = schema["parameters"]
    assert parameters["additionalProperties"] is False
    assert sorted(parameters["required"]) == ["body", "kind"]
    assert parameters["properties"]["kind"]["enum"] == list(ARTIFACT_KINDS)
    assert "draft_id" not in parameters["properties"]
    assert "actor" not in parameters["properties"]


def test_v2_description_states_the_denial_is_terminal(store, owned):
    draft_id, owner = owned
    summary = make_tool(store, draft_id, owner).catalogue_entry("v2")["function"][
        "description"
    ]
    assert "not retryable" in summary
    assert "cannot touch the manuscript" in summary


# ---------------------------------------------------------------------------
# Test double
# ---------------------------------------------------------------------------


class _DelegatingToolbox:
    """A one-tool ``ToolboxPort`` over an ``ArtifactWriteTool``.

    Stands in for the ``registry.py`` change this wave does not make. The change
    needed there: ``Toolbox.__init__`` takes an optional bound
    ``ArtifactWriteTool``, appends its ``catalogue_entry()`` when present, and
    routes ``artifact.write`` to ``tool.invoke(call)`` -- a *route*, not a new
    ``_SPECS`` entry, because the handler needs an actor, a policy and a
    findings source, none of which a ``(domain, draft_id)`` dispatcher has.
    """

    def __init__(self, tool: ArtifactWriteTool) -> None:
        self._tool = tool

    def catalogue(self) -> list[dict[str, Any]]:
        return [self._tool.catalogue_entry()]

    def invoke(self, call: ToolCall) -> Any:
        return self._tool.invoke(call)
