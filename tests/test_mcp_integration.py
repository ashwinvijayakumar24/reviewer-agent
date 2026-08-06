"""End-to-end MCP: a real subprocess, real pipes, real JSON-RPC framing.

``tests/test_mcp_server.py`` tests the handlers. It cannot tell you the server
starts, negotiates, or survives a malformed call, because it never leaves the
process. Everything genuinely new in this build lives in the part those unit
tests skip, so these run ``python -m mcp_server`` for real and speak to it over
stdin/stdout.

Offline and free: ``--adapter fixture`` binds the committed bundle, so there is
no ``NOESIS_PATH``, no key and no network. One module-scoped session, because a
handshake per test would be most of the runtime -- and because "the server is
still serving after a bad call" is only assertable on a shared session.

``VALID_CALLS`` is imported from ``tests/test_tools.py`` rather than copied.
There is no ``conftest.py`` in this repo and none is added here; pytest's
default ``prepend`` import mode puts ``tests/`` on ``sys.path``, which is what
makes the plain ``import`` below work. Importing rather than mirroring is
deliberate: a tool that gains a required argument should break this file too.
"""

from __future__ import annotations

import json

import pytest

from adapters.fixture import build_domain

pytest.importorskip(
    "mcp",
    reason="the MCP surface needs the `mcp` extra: pip install -e '.[mcp]'",
)

from mcp_server.client import HarnessMCPClient, server_command  # noqa: E402
from mcp_server.server import (  # noqa: E402
    DEFAULT_DRAFT_ID,
    REVIEW_PROMPT_NAME,
    SERVER_NAME,
    harness_name,
    profile_uri,
    wire_name,
)
from test_tools import DRAFT_ID, VALID_CALLS  # noqa: E402

pytestmark = pytest.mark.mcp


@pytest.fixture(scope="module")
def a_reference_id() -> str:
    return build_domain().search.doc_ids[0]


@pytest.fixture(scope="module")
def mcp():
    with HarnessMCPClient(server_command(adapter="fixture", draft_id=DRAFT_ID)) as client:
        yield client


def _arguments(name: str, reference_id: str) -> dict:
    arguments = dict(VALID_CALLS[name])
    if name == "cite.check":
        arguments["reference_id"] = reference_id
    return arguments


# ---------------------------------------------------------------------------
# Handshake
# ---------------------------------------------------------------------------


def test_the_default_draft_is_the_one_the_tool_tests_use():
    """If these two ever diverge, the integration suite stops covering the demo path."""
    assert DEFAULT_DRAFT_ID == DRAFT_ID


def test_initialize_reports_this_server(mcp):
    info = mcp.server_info()
    assert info is not None
    assert info.name == SERVER_NAME


def test_all_three_primitives_are_advertised(mcp):
    capabilities = mcp.server_capabilities()
    assert capabilities.tools is not None
    assert capabilities.resources is not None
    assert capabilities.prompts is not None


def test_the_three_listings_succeed(mcp):
    assert len(mcp.list_tools().tools) == 5
    assert len(mcp.list_resources().resources) == 1
    assert len(mcp.list_prompts().prompts) == 1


def test_listed_tool_names_are_the_wire_spelling(mcp):
    names = {tool.name for tool in mcp.list_tools().tools}
    assert names == {wire_name(name) for name in VALID_CALLS}
    assert {harness_name(name) for name in names} == set(VALID_CALLS)


# ---------------------------------------------------------------------------
# Tools, over the wire
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(VALID_CALLS))
def test_every_tool_answers_over_the_transport(mcp, a_reference_id, name):
    result = mcp.call_tool(wire_name(name), _arguments(name, a_reference_id))
    assert result.is_error is False, result.content[0].text
    assert result.content[0].type == "text"
    assert result.content[0].text.strip()


def test_a_malformed_call_is_an_error_result_not_a_crash(mcp):
    result = mcp.call_tool("lit__search", {"query": "x", "k": "five"})
    assert result.is_error is True
    assert "'k'" in result.content[0].text
    assert "integer" in result.content[0].text
    assert "Traceback" not in result.content[0].text
    assert result.structured_content == {"retryable": True}


def test_an_unknown_tool_name_reaches_the_validator(mcp):
    """Not a JSON-RPC method error: the model gets the did-you-mean sentence."""
    result = mcp.call_tool("lit__serch", {"query": "x"})
    assert result.is_error is True
    assert "lit.search" in result.content[0].text


def test_the_server_keeps_serving_after_a_bad_call(mcp, a_reference_id):
    """The reason the session is module-scoped."""
    bad = mcp.call_tool("lit__search", {"query": "x", "k": "five"})
    assert bad.is_error is True

    good = mcp.call_tool("draft__list_sections", {})
    assert good.is_error is False
    assert good.content[0].text.strip()

    still_listing = mcp.list_tools()
    assert len(still_listing.tools) == 5


# ---------------------------------------------------------------------------
# Resource and prompt, over the wire
# ---------------------------------------------------------------------------


def test_the_profile_resource_reads(mcp):
    uri = profile_uri(DRAFT_ID)
    assert [resource.uri for resource in mcp.list_resources().resources] == [uri]

    result = mcp.read_resource(uri)
    payload = json.loads(result.contents[0].text)
    assert payload["draft_id"] == DRAFT_ID
    assert payload["section_titles"]
    assert payload["total_pages"] >= 1


def test_the_review_prompt_renders(mcp):
    assert [prompt.name for prompt in mcp.list_prompts().prompts] == [REVIEW_PROMPT_NAME]

    result = mcp.get_prompt(REVIEW_PROMPT_NAME, {"draft_id": DRAFT_ID})
    assert len(result.messages) == 2
    assert result.messages[0].content.text.startswith("You are reviewing a manuscript")
    assert DRAFT_ID in result.messages[1].content.text
