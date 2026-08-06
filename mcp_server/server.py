"""The harness's five read-only tools, spoken over the Model Context Protocol.

Why this exists
---------------
``harness/tools/registry.py`` already emits provider-shaped function schemas and
already validates every argument before a handler sees it. MCP is a *second*
consumer of that same table -- a different transport, a different envelope, the
same tools. So the rule this module is built around is: **the registry is the
only place a tool is declared.** Nothing here re-states a name, a parameter, a
type or a description. ``Toolbox.catalogue()`` is read and re-enveloped, and
``tests/test_mcp_server.py`` asserts the re-envelope is lossless.

Three primitives, and why each one is the primitive it is
---------------------------------------------------------
MCP separates *tools* (model-invoked actions), *resources* (application-
controlled context) and *prompts* (user-controlled templates). The harness has
one of each already; it just never had a name for the distinction.

- **Tools** are the five reads the model chooses between. They are tools because
  the choice is the thing under study: which one, with what arguments, in what
  order. That is exactly "model-invoked action".
- **Resources** are the manuscript profile. ``ManuscriptProfile`` takes no
  arguments beyond the draft already bound to this server, costs no LLM call,
  and never varies within a session. Nothing about it is a decision. Making it a
  tool would put a zero-choice read into the catalogue, spend catalogue tokens
  advertising it, and invite the model to "call" something the host could simply
  have handed it. As a resource it is fetched by the *application* and pasted
  into context, which is what the orchestrator already does with it
  (``harness/orchestrator.py`` triages from the profile before spending
  anything). The primitive matches the existing control flow instead of
  contradicting it.
- **Prompts** are the review instruction. It is user-controlled: a human picks
  "review this manuscript" and the draft id. The text is not re-authored here --
  it is ``eval.run_benchmarks.SINGLE_AGENT_SYSTEM`` and ``SINGLE_AGENT_TASK``,
  the exact strings every published single-agent number was measured under.
  A prompt surfaced over MCP that drifted from the benchmarked wording would
  make the two incomparable, which is the whole reason ``PROMPT_VERSION`` exists.

The dot problem
---------------
``BENCHMARKS.md`` records that OpenAI rejects ``lit.search``: function names must
match ``^[a-zA-Z0-9_-]+$``. MCP's own schema is more permissive, but a server
whose tool names cannot survive the most common downstream host is a server that
works until someone plugs it into one. ``eval/run_benchmarks.py`` solved this at
the transport boundary with ``_wire_name``/``_harness_name`` and changed nothing
in the registry; this module does the identical thing for the identical reason.
The toolbox, the trace and every published number keep the dotted name. Only the
bytes on the wire differ, and the mapping is a pure round-trip
(``tests/test_mcp_server.py::test_wire_names_round_trip``).

What is deliberately absent
---------------------------
``artifact.write``. It is the one side-effecting capability the harness has, it
is not in ``_SPECS``, and it is routed separately. This server binds no artifact
port and additionally filters :data:`EXCLUDED_TOOLS` out of the catalogue, so
its absence is enforced twice: once structurally (nothing to write through) and
once by policy (the name is denied even if a future caller binds one). An MCP
server is, by construction, something a stranger points a host at. A read-only
surface is the only version of that which is safe to hand out.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import Any, Mapping

import mcp_types as types
from mcp.server import NotificationOptions, Server
from mcp.server.context import ServerRequestContext

from adapters.fixture import FIXTURE_DRAFT_IDS
from harness.loop import NO_RESULTS_TEMPLATE, _is_empty
from harness.model import ToolCall
from harness.policy import WRITE_ARTIFACT
from harness.ports import Domain, ToolError
from harness.tools import Toolbox

__all__ = [
    "DEFAULT_DRAFT_ID",
    "EXCLUDED_TOOLS",
    "PROFILE_URI_TEMPLATE",
    "REVIEW_PROMPT_NAME",
    "SERVER_NAME",
    "SERVER_VERSION",
    "build_domain_for",
    "build_server",
    "build_toolbox",
    "harness_name",
    "initialization_options",
    "mcp_tools",
    "profile_uri",
    "serve_stdio",
    "tool_result",
    "wire_name",
]

SERVER_NAME = "reviewer-agent"
SERVER_VERSION = "0.1.0"

#: Names this server refuses to expose regardless of what the toolbox was bound
#: with. Sourced from ``harness.policy`` rather than spelled as a literal: the
#: policy layer owns what "the side-effecting capability" is called, and a second
#: copy of the string here is a second thing to forget to update.
EXCLUDED_TOOLS: frozenset[str] = frozenset({WRITE_ARTIFACT})

#: The default manuscript, taken from the committed fixture bundle in index
#: order -- the same one ``tests/test_tools.py`` reviews.
DEFAULT_DRAFT_ID = FIXTURE_DRAFT_IDS[0]

PROFILE_URI_TEMPLATE = "draft://{draft_id}/profile"

REVIEW_PROMPT_NAME = "review_manuscript"


def profile_uri(draft_id: str) -> str:
    return PROFILE_URI_TEMPLATE.format(draft_id=draft_id)


# ---------------------------------------------------------------------------
# Wire names
# ---------------------------------------------------------------------------

#: See the module docstring. Transliteration happens here and nowhere else.
_WIRE_SEP = "__"


def wire_name(name: str) -> str:
    """``lit.search`` -> ``lit__search``. Names without a dot pass through."""
    return name.replace(".", _WIRE_SEP, 1)


def harness_name(name: str) -> str:
    """Invert :func:`wire_name`. Unknown names pass through untouched.

    A hallucinated name must reach the toolbox verbatim so the validator can
    answer with its own did-you-mean message. Repairing it here would hide a
    schema-adherence failure the error-recovery measurement depends on seeing.
    """
    return name.replace(_WIRE_SEP, ".", 1) if _WIRE_SEP in name else name


# ---------------------------------------------------------------------------
# Binding
# ---------------------------------------------------------------------------


def build_domain_for(adapter: str = "auto") -> Domain:
    """Pick a ``Domain``. ``auto`` prefers Noesis and falls back to fixture.

    ``NoesisUnavailable`` is allowed to propagate. It is not a ``ToolError`` and
    must never be dressed up as one: there is no next tool call a model could
    make that would repair a missing checkout. It is an operator's problem, and
    an operator reads it on stderr at startup, before a host has connected.
    """
    if adapter not in {"auto", "fixture", "noesis"}:
        raise ValueError(f"adapter must be auto, fixture or noesis; got {adapter!r}")

    if adapter == "fixture":
        from adapters.fixture import build_domain

        return build_domain()

    from adapters.noesis import runtime as noesis_runtime

    if adapter == "auto" and not noesis_runtime.available():
        from adapters.fixture import build_domain

        return build_domain()

    from adapters.noesis import build_domain as build_noesis_domain

    return build_noesis_domain()


def build_toolbox(
    draft_id: str = DEFAULT_DRAFT_ID,
    *,
    adapter: str = "auto",
    descriptions: str = "v2",
    domain: Domain | None = None,
) -> Toolbox:
    """A read-only ``Toolbox``. ``artifact_tool`` is left unbound, deliberately."""
    return Toolbox(
        domain if domain is not None else build_domain_for(adapter),
        draft_id,
        descriptions=descriptions,
    )


# ---------------------------------------------------------------------------
# Catalogue -> MCP tool list
# ---------------------------------------------------------------------------


def mcp_tools(toolbox: Toolbox) -> list[types.Tool]:
    """Re-envelope ``Toolbox.catalogue()`` as MCP tools. No schema is authored here.

    The provider envelope is ``{"type": "function", "function": {name,
    description, parameters}}``; MCP's is ``{name, description, inputSchema}``.
    The transformation is a rename of two keys and a move of one level, and the
    JSON Schema object itself is passed through by identity -- not rebuilt, not
    normalised, not "fixed up". ``test_input_schema_is_the_catalogue_schema``
    asserts the equality that makes that claim checkable.
    """
    tools: list[types.Tool] = []
    for entry in toolbox.catalogue():
        function = entry["function"]
        if function["name"] in EXCLUDED_TOOLS:
            continue
        tools.append(
            types.Tool(
                name=wire_name(function["name"]),
                description=function["description"],
                input_schema=function["parameters"],
            )
        )
    return tools


# ---------------------------------------------------------------------------
# Invocation -> MCP tool result
# ---------------------------------------------------------------------------


def _render(result: Any) -> str:
    """Tool results reach MCP as text. Strings pass through untouched.

    Handlers return rendered prose; the one non-string case in the tool layer is
    the empty list a no-result search returns, and that never reaches here
    because :func:`tool_result` intercepts it. The JSON branch is the safety net
    for a future handler that returns structure, not a path in use today.
    """
    if isinstance(result, str):
        return result
    if is_dataclass(result) and not isinstance(result, type):
        return json.dumps(asdict(result), indent=2, sort_keys=True)
    return json.dumps(result, indent=2, sort_keys=True, default=str)


def tool_result(toolbox: Toolbox, name: str, arguments: Mapping[str, Any] | None) -> types.CallToolResult:
    """Invoke one tool and map its three outcomes onto MCP's result shape.

    The three outcomes, and the mapping:

    - **``ToolError``** -> ``is_error=True``, ``str(exc)`` verbatim as the text.
      Verbatim is load-bearing: those messages are written to be read by a model
      deciding what to do next ("no section titled 'Methodology'; available
      titles are ..."), and reformatting them into "Error: ..." would degrade an
      instruction into a complaint. ``retryable`` goes into ``structuredContent``
      rather than into the prose, because it is for the host's retry policy and
      the model is meant to see only the sentence.
    - **empty** -> a *successful* result carrying the loop's own no-result
      wording. An empty list is information, not a failure; marking it
      ``isError`` would make "nothing matched" indistinguishable from "the tool
      is down", which is the exact distinction error recovery is measured on.
    - **anything else** -> the rendered text, ``is_error=False``.

    No ``except Exception``. ``Toolbox.invoke`` guarantees ``ToolError`` is the
    only exception type that leaves it, and that guarantee is worth more than a
    server that never crashes: a broad catch here would convert a harness bug
    into a plausible-looking tool error and the trace would blame the model.
    """
    call = ToolCall(harness_name(name), dict(arguments or {}))
    try:
        result = toolbox.invoke(call)
    except ToolError as exc:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=str(exc))],
            structured_content={"retryable": exc.retryable},
            is_error=True,
        )

    if _is_empty(result):
        text = NO_RESULTS_TEMPLATE.format(name=call.name)
    else:
        text = _render(result)
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=False)


# ---------------------------------------------------------------------------
# Resource
# ---------------------------------------------------------------------------


def _profile_payload(toolbox: Toolbox) -> str:
    profile = toolbox.domain.draft.profile(toolbox.draft_id)
    payload = {
        "draft_id": profile.draft_id,
        "title": profile.title,
        "section_titles": list(profile.section_titles),
        "total_tokens": profile.total_tokens,
        "has_figures": profile.has_figures,
        "has_tables": profile.has_tables,
        "reference_count": profile.reference_count,
        "section_pages": dict(profile.section_pages),
        # A derived field, included because it is the number a planner actually
        # budgets in: "this manuscript is N get_section calls".
        "total_pages": profile.total_pages,
    }
    return json.dumps(payload, indent=2, sort_keys=True)


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


def _review_prompt_messages(draft_id: str) -> list[types.PromptMessage]:
    """The benchmarked review instruction, not a new one.

    Imported from ``eval.run_benchmarks`` at call time rather than at module
    import: that module pulls in the whole eval stack, and a host that only ever
    lists tools should not pay for it.

    MCP prompt messages carry only ``user``/``assistant`` roles -- there is no
    ``system`` role in the primitive. The system text is therefore emitted as the
    first user message, unmodified. Rewriting it to read naturally as a user turn
    would be exactly the drift the module docstring forbids.
    """
    from eval.run_benchmarks import SINGLE_AGENT_SYSTEM, SINGLE_AGENT_TASK

    return [
        types.PromptMessage(role="user", content=types.TextContent(type="text", text=SINGLE_AGENT_SYSTEM)),
        types.PromptMessage(
            role="user",
            content=types.TextContent(
                type="text",
                text=f"{SINGLE_AGENT_TASK}\n\nThe manuscript under review is {draft_id}.",
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# The server
# ---------------------------------------------------------------------------


def build_server(toolbox: Toolbox) -> Server[Any]:
    """Bind one ``Toolbox`` to one MCP server.

    One manuscript per server, for the reason ``Toolbox`` binds one: a model
    that cannot address a second draft cannot drift onto one, and a per-
    manuscript result row cannot be assembled out of mixed calls.
    """
    draft_id = toolbox.draft_id
    uri = profile_uri(draft_id)

    async def on_list_tools(
        ctx: ServerRequestContext[Any], params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=mcp_tools(toolbox))

    async def on_call_tool(
        ctx: ServerRequestContext[Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        return tool_result(toolbox, params.name, params.arguments)

    async def on_list_resources(
        ctx: ServerRequestContext[Any], params: types.PaginatedRequestParams | None
    ) -> types.ListResourcesResult:
        return types.ListResourcesResult(
            resources=[
                types.Resource(
                    name="manuscript_profile",
                    title="Manuscript profile",
                    uri=uri,
                    description=(
                        "Structural summary of the manuscript under review: title, section "
                        "titles, per-section page counts, token total, reference count. "
                        "No model call. Fetch this before deciding what to read."
                    ),
                    mime_type="application/json",
                )
            ]
        )

    async def on_read_resource(
        ctx: ServerRequestContext[Any], params: types.ReadResourceRequestParams
    ) -> types.ReadResourceResult:
        if params.uri != uri:
            # Operator-facing, not model-facing: a host asked for a manuscript
            # this server is not bound to, which is a wiring mistake rather than
            # a call a model can repair. Raising is right; the SDK turns it into
            # a JSON-RPC error rather than a tool result.
            raise ValueError(f"unknown resource {params.uri!r}; this server serves only {uri!r}")
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(uri=uri, mime_type="application/json", text=_profile_payload(toolbox))
            ]
        )

    async def on_list_prompts(
        ctx: ServerRequestContext[Any], params: types.PaginatedRequestParams | None
    ) -> types.ListPromptsResult:
        return types.ListPromptsResult(
            prompts=[
                types.Prompt(
                    name=REVIEW_PROMPT_NAME,
                    title="Review a manuscript",
                    description=(
                        "The single-agent review instruction this harness is benchmarked "
                        "under (eval.run_benchmarks.SINGLE_AGENT_SYSTEM, prompt version "
                        "single_agent_v1), followed by its task turn."
                    ),
                    arguments=[
                        types.PromptArgument(
                            name="draft_id",
                            description=(
                                f"Manuscript to review. This server is bound to {draft_id!r}; "
                                f"omit to use it."
                            ),
                            required=False,
                        )
                    ],
                )
            ]
        )

    async def on_get_prompt(
        ctx: ServerRequestContext[Any], params: types.GetPromptRequestParams
    ) -> types.GetPromptResult:
        if params.name != REVIEW_PROMPT_NAME:
            raise ValueError(f"unknown prompt {params.name!r}; this server serves only {REVIEW_PROMPT_NAME!r}")
        requested = (params.arguments or {}).get("draft_id") or draft_id
        return types.GetPromptResult(
            description=f"Single-agent review instruction for {requested}.",
            messages=_review_prompt_messages(requested),
        )

    return Server(
        SERVER_NAME,
        version=SERVER_VERSION,
        title="Reviewer agent tools",
        instructions=(
            "Five read-only tools over one manuscript and a corpus of related papers. "
            "Nothing here can modify the manuscript or write anywhere."
        ),
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
        on_list_resources=on_list_resources,
        on_read_resource=on_read_resource,
        on_list_prompts=on_list_prompts,
        on_get_prompt=on_get_prompt,
    )


def initialization_options(server: Server[Any]):
    return server.create_initialization_options(NotificationOptions())


async def serve_stdio(server: Server[Any]) -> None:
    """Serve one stdio connection until the client closes it."""
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, initialization_options(server))
