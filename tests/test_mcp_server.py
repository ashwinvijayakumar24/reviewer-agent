"""Unit tests for the MCP surface. No subprocess, no socket, no network.

The property under test throughout is that ``mcp_server`` **declares nothing**.
Every name, description and JSON Schema on the MCP wire has to be traceable back
to ``harness/tools/registry.py``, byte for byte. A second source of truth for
tool schemas is the failure mode this whole module exists to avoid: it does not
break loudly, it drifts, and the drift shows up as a model calling a parameter
that the validator rejects.

The other property is the error boundary. ``Toolbox.invoke`` guarantees
``ToolError`` is the only exception type that leaves it. The MCP handler leans on
that guarantee -- there is no ``except Exception`` in the dispatch path -- so the
guarantee is asserted here rather than assumed.

Everything runs against the fixture domain: no key, no network, sub-second.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from adapters.fixture import FIXTURE_DRAFT_IDS, build_domain
from harness.loop import NO_RESULTS_TEMPLATE
from harness.model import ToolCall
from harness.policy import WRITE_ARTIFACT
from harness.ports import ToolError
from harness.tools import Toolbox
from harness.tools.registry import _SPECS

mcp_server = pytest.importorskip(
    "mcp_server.server",
    reason="the MCP surface needs the `mcp` extra: pip install -e '.[mcp]'",
)

DRAFT_ID = FIXTURE_DRAFT_IDS[0]
REPO_ROOT = Path(__file__).resolve().parent.parent

#: The four malformed calls ``tests/test_tools.py`` already pins, restated here as
#: data. Each one is a different branch of ``Toolbox._validate``; the point of
#: driving all four through the MCP boundary is that the mapping is not
#: special-cased per branch -- one ``except ToolError`` covers the family.
BAD_CALLS: dict[str, tuple[str, dict]] = {
    "unknown_tool": ("lit__serch", {"query": "x"}),
    "unknown_argument": ("lit__search", {"query": "x", "kk": 3}),
    "missing_required": ("lit__search", {"k": 3}),
    "wrong_type": ("lit__search", {"query": "x", "k": "five"}),
}


@pytest.fixture(scope="module")
def domain():
    return build_domain()


@pytest.fixture(scope="module")
def toolbox(domain):
    return Toolbox(domain, DRAFT_ID)


@pytest.fixture(scope="module")
def tools(toolbox):
    return mcp_server.mcp_tools(toolbox)


class _StubArtifactTool:
    """Just enough of ``ArtifactWriteTool`` to appear in a catalogue.

    A real one needs an ``ArtifactPort``, a ``Policy`` and an actor. None of that
    is under test here -- what is under test is that a toolbox which *does* carry
    a writer still produces a read-only MCP surface.
    """

    def catalogue_entry(self, descriptions: str) -> dict:
        return {
            "type": "function",
            "function": {
                "name": WRITE_ARTIFACT,
                "description": "Write a review artifact.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }


# ---------------------------------------------------------------------------
# The tool list is the catalogue, re-enveloped
# ---------------------------------------------------------------------------


def test_five_tools_and_no_more(tools):
    assert len(tools) == 5


def test_wire_names_map_back_onto_the_catalogue(toolbox, tools):
    catalogue_names = {entry["function"]["name"] for entry in toolbox.catalogue()}
    assert {mcp_server.harness_name(tool.name) for tool in tools} == catalogue_names


def test_wire_names_carry_no_dot(tools):
    """The constraint that forced transliteration in the first place."""
    import re

    for tool in tools:
        assert re.fullmatch(r"[a-zA-Z0-9_-]+", tool.name), tool.name


def test_wire_names_round_trip(toolbox):
    for entry in toolbox.catalogue():
        name = entry["function"]["name"]
        assert mcp_server.harness_name(mcp_server.wire_name(name)) == name


@pytest.mark.parametrize("name", ["search", "list_sections", "verify", "already__wired"])
def test_transliteration_is_a_no_op_without_a_dot(name):
    assert mcp_server.wire_name(name) == name


def test_hallucinated_names_pass_through_unrepaired():
    """The validator's did-you-mean message is the recovery path, not this layer."""
    assert mcp_server.harness_name("lit__serch") == "lit.serch"
    assert mcp_server.harness_name("nonsense") == "nonsense"


def test_input_schema_is_the_catalogue_schema(toolbox, tools):
    """The single-source-of-truth guarantee, stated as an equality.

    Not "compatible with", not "derived from" -- equal. The transform is a key
    rename and a move of one level, and if it ever becomes more than that this
    assertion is what says so.
    """
    by_name = {mcp_server.harness_name(tool.name): tool for tool in tools}
    for entry in toolbox.catalogue():
        function = entry["function"]
        assert by_name[function["name"]].input_schema == function["parameters"]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_descriptions_come_from_the_spec_table(domain, version):
    toolbox = Toolbox(domain, DRAFT_ID, descriptions=version)
    by_name = {
        mcp_server.harness_name(tool.name): tool for tool in mcp_server.mcp_tools(toolbox)
    }
    for spec in _SPECS:
        expected = spec.descriptions[version].summary
        assert expected.strip()
        assert by_name[spec.name].description == expected


# ---------------------------------------------------------------------------
# The writer is not on this surface
# ---------------------------------------------------------------------------


def test_the_write_capability_is_the_excluded_one():
    """Assert on the policy constant, not on a string typed into this file."""
    assert mcp_server.EXCLUDED_TOOLS == frozenset({WRITE_ARTIFACT})


def test_a_bound_writer_is_still_filtered_out(domain):
    """Structural absence is not enough on its own; the filter is the second lock."""
    toolbox = Toolbox(domain, DRAFT_ID, artifact_tool=_StubArtifactTool())
    assert len(toolbox.catalogue()) == 6  # the writer really is in there

    names = {mcp_server.harness_name(tool.name) for tool in mcp_server.mcp_tools(toolbox)}
    assert WRITE_ARTIFACT not in names
    assert mcp_server.wire_name(WRITE_ARTIFACT) not in {
        tool.name for tool in mcp_server.mcp_tools(toolbox)
    }
    assert len(names) == 5


def test_the_default_toolbox_binds_no_writer():
    toolbox = mcp_server.build_toolbox(DRAFT_ID, adapter="fixture")
    assert toolbox.artifact_tool is None
    assert toolbox.domain.artifacts is None


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(BAD_CALLS))
def test_tool_errors_become_error_results_verbatim(toolbox, case):
    wire, arguments = BAD_CALLS[case]

    with pytest.raises(ToolError) as excinfo:
        toolbox.invoke(ToolCall(mcp_server.harness_name(wire), arguments))
    expected = str(excinfo.value)

    result = mcp_server.tool_result(toolbox, wire, arguments)
    assert result.is_error is True
    # Verbatim. These messages are written to be read by a model deciding what
    # to do next; a prefix or a reformat degrades an instruction into a report.
    assert result.content[0].text == expected
    assert "Traceback" not in result.content[0].text
    assert result.structured_content == {"retryable": excinfo.value.retryable}


def test_retryable_false_survives_the_boundary(toolbox, monkeypatch):
    """``retryable`` is carried, not assumed. The loop's stop/retry split rides on it."""

    def explode(call):
        raise ToolError("this capability is down; stop calling it.", retryable=False)

    monkeypatch.setattr(toolbox, "invoke", explode)
    result = mcp_server.tool_result(toolbox, "lit__search", {"query": "x"})
    assert result.is_error is True
    assert result.structured_content == {"retryable": False}


def test_only_tool_error_is_mapped(toolbox, monkeypatch):
    """Anything else is a harness bug and must not masquerade as a tool result.

    A broad ``except`` here would convert a crash into a plausible-looking error
    the model would try to recover from, and the trace would blame the model.
    """

    def explode(call):
        raise RuntimeError("harness bug")

    monkeypatch.setattr(toolbox, "invoke", explode)
    with pytest.raises(RuntimeError):
        mcp_server.tool_result(toolbox, "lit__search", {"query": "x"})


def test_empty_result_is_a_success_carrying_the_loops_wording(toolbox):
    result = mcp_server.tool_result(
        toolbox, "lit__search", {"query": "zzzz no such topic exists in this corpus"}
    )
    assert result.is_error is False
    assert result.content[0].text == NO_RESULTS_TEMPLATE.format(name="lit.search")
    # The dotted name, not the wire name: what the model reads is the harness's
    # own vocabulary, and only the transport spells it with underscores.
    assert "lit.search" in result.content[0].text


def test_every_declared_tool_answers_through_the_boundary(domain, toolbox, tools):
    """The catalogue is a promise; this is the MCP-side test that it is kept."""
    valid = {
        "lit.search": {"query": "reinforcement learning scheduling"},
        "draft.list_sections": {},
        "draft.get_section": {"title": "ABSTRACT", "page": 1},
        "anchor.verify": {"quote": "we propose a scheduling method"},
        "cite.check": {
            "claim": "deep reinforcement learning solves job shop scheduling",
            "reference_id": domain.search.doc_ids[0],
        },
    }
    for tool in tools:
        arguments = valid[mcp_server.harness_name(tool.name)]
        result = mcp_server.tool_result(toolbox, tool.name, arguments)
        assert result.is_error is False, result.content[0].text
        assert result.content[0].text.strip()


# ---------------------------------------------------------------------------
# Resource and prompt
# ---------------------------------------------------------------------------


def test_the_profile_resource_is_the_ports_profile(toolbox):
    import json

    payload = json.loads(mcp_server._profile_payload(toolbox))
    profile = toolbox.domain.draft.profile(DRAFT_ID)
    assert payload["draft_id"] == DRAFT_ID
    assert payload["section_titles"] == list(profile.section_titles)
    assert payload["section_pages"] == dict(profile.section_pages)
    assert payload["total_pages"] == profile.total_pages


def test_the_review_prompt_is_the_benchmarked_one():
    from eval.run_benchmarks import SINGLE_AGENT_SYSTEM, SINGLE_AGENT_TASK

    messages = mcp_server._review_prompt_messages(DRAFT_ID)
    assert messages[0].content.text == SINGLE_AGENT_SYSTEM
    assert messages[1].content.text.startswith(SINGLE_AGENT_TASK)
    assert DRAFT_ID in messages[1].content.text


# ---------------------------------------------------------------------------
# Import safety
# ---------------------------------------------------------------------------


def test_package_imports_without_the_sdk_or_noesis():
    """``import mcp_server`` must cost nothing and raise nothing.

    Run in a subprocess with ``NOESIS_PATH`` stripped and with the ``mcp``
    package shadowed by an import hook, because the point is that neither is
    needed to *name* the package -- the same guarantee
    ``tests/test_ports_conformance.py`` makes for ``harness``.
    """
    script = (
        "import sys\n"
        "class Block:\n"
        "    def find_module(self, name, path=None):\n"
        "        return self if name in ('mcp', 'mcp_types') else None\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name in ('mcp', 'mcp_types'):\n"
        "            raise ImportError(name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Block())\n"
        "import mcp_server\n"
        "assert 'mcp' not in sys.modules and 'mcp_types' not in sys.modules\n"
        "print('ok')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "NOESIS_PATH"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert "ok" in completed.stdout
