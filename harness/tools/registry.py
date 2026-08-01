"""``Toolbox`` -- the ``ToolboxPort`` implementation the loop is handed.

Namespacing
-----------
Tools are named ``family.verb``: ``lit.search``, ``draft.get_section``,
``draft.list_sections``, ``anchor.verify``, ``cite.check``.

What it buys:

- **The family is the routing key.** Every name maps to exactly one port, so
  adding a second reader (``draft.get_figure``) or a second retriever
  (``lit.search_web``) cannot collide with an existing name, and nothing in the
  dispatch table has to be renamed when it lands.
- **The prefix is a cue the model reads for free.** ``draft.*`` is the
  manuscript under review and ``lit.*`` is everybody else's papers. That
  distinction is the single most common confusion in a critique agent -- asking
  the reference corpus about the manuscript's own methods -- and a bare
  ``search``/``get_section`` pair does nothing to prevent it. The ``v2``
  descriptions still say it in words, because a prefix is a hint and not an
  instruction, but the hint is on every line of the trace at no extra cost.
- **Traces group without a lookup table.** "spent 60% of its calls in ``draft.*``"
  is a string prefix, not a join.

What it costs, measured with ``cl100k_base`` on this exact tool set (n=5 tools):
the dotted names tokenize to **12 tokens against 7** for their unprefixed
equivalents (``search``, ``list_sections``, ``get_section``, ``verify``,
``check``) -- 5 tokens per catalogue, plus roughly 1 token on each tool call the
model emits and each tool-result message the history carries. Against the v2
catalogue's 1,546 tokens that is 0.3%. Report it anyway: an unmeasured overhead
is how a "negligible" cost becomes a real one at fifty tools.

Response budget
---------------
Every response passes through ``_cap``. A response over the cap is truncated and
an explicit marker is appended naming the cap, how much was shown, and the
concrete call that retrieves the rest (``ToolSpec.more_hint``). Silent
truncation is forbidden here for the same reason it is forbidden in the context
manager: a model that cannot tell it was handed a partial page will reason
confidently about a section it only half read, and nothing downstream can
distinguish that from a model that read it all and got it wrong.

Validation before invocation
----------------------------
``invoke`` never reaches a handler with unvalidated arguments. The loop's input
is a dict produced by a language model; ``handler(**arguments)`` on that dict
converts a hallucinated parameter name into a ``TypeError``, i.e. a harness
crash charged to the agent. Instead the unknown-tool, missing-argument,
unexpected-argument, wrong-type, bad-enum and out-of-range cases each raise a
``ToolError`` whose message names the argument and states the expected shape.
The only exception type that leaves this module is ``ToolError``.
"""

from __future__ import annotations

import difflib
import json
from typing import Any, Mapping

from harness.context import TokenCounter
from harness.model import ToolCall
from harness.ports import Domain, ToolError
from harness.tools import DESCRIPTION_VERSIONS, Param, ToolSpec
from harness.tools import anchors, citations, draft as draft_tools, literature

__all__ = ["Toolbox", "catalogue_token_report"]

#: Default per-response token ceiling. A manuscript page is ~375 tokens and five
#: ``format="full"`` search hits are ~1,750, so this sits above the former and
#: below the latter on purpose: reading a page is never truncated, and asking for
#: five full chunks is where the model starts paying visibly for its choice.
DEFAULT_MAX_RESPONSE_TOKENS = 800

_SPECS: tuple[ToolSpec, ...] = (
    literature.SPEC,
    draft_tools.LIST_SECTIONS_SPEC,
    draft_tools.GET_SECTION_SPEC,
    anchors.SPEC,
    citations.SPEC,
)


def _artifact_tool_name() -> str:
    """The one tool name that is routed rather than dispatched from ``_SPECS``.

    Imported inside the function, not at module scope, on purpose. ``registry``
    is the read-only tool layer and is imported by Phase A and Phase B, neither
    of which can act; a module-level import of the side-effecting tool would
    make every read-only run pull in the artifact store and the policy engine.
    The dependency points the way it should: the side-effecting layer knows
    about the registry, and the registry learns its name only when one is bound.
    """
    from harness.tools.artifacts import NAME

    return NAME


class Toolbox:
    """The five tools, bound to one ``Domain`` and one manuscript.

    Satisfies ``harness.loop.ToolboxPort``: ``catalogue()`` and ``invoke(call)``.

    ``draft_id`` is bound here rather than passed per call so that the model
    cannot address a manuscript it was not given, cannot drift onto a second one
    mid-run, and does not spend tokens restating an identifier that never varies.
    Reviewing two manuscripts is two ``Toolbox`` instances, which is also what
    keeps a per-manuscript result row from being assembled out of mixed calls.

    ``descriptions`` selects the description set: ``"v1"`` (terse) or ``"v2"``
    (states cost, when to use and when not, an example call, and the failure
    modes). Nothing else differs between the two -- same names, same parameters,
    same validation, same rendering, same cap -- which is what makes a
    steps-to-completion difference between them attributable to the prose.
    """

    def __init__(
        self,
        domain: Domain,
        draft_id: str,
        *,
        descriptions: str = "v2",
        max_response_tokens: int = DEFAULT_MAX_RESPONSE_TOKENS,
        counter: TokenCounter | None = None,
        artifact_tool: Any | None = None,
    ) -> None:
        if descriptions not in DESCRIPTION_VERSIONS:
            raise ValueError(
                f"descriptions must be one of {DESCRIPTION_VERSIONS}, got {descriptions!r}"
            )
        if max_response_tokens <= 0:
            raise ValueError("max_response_tokens must be positive")
        self.domain = domain
        self.draft_id = draft_id
        self.descriptions = descriptions
        self.max_response_tokens = max_response_tokens
        self.counter = counter or TokenCounter()
        # Default None, so Phase A and Phase B catalogues are byte-identical to
        # what they were before side effects existed. "The agent could not act"
        # stays a structural fact about those phases rather than a claim about
        # its behaviour -- there is no tool to call, not a tool it declined.
        self.artifact_tool = artifact_tool
        self._specs: dict[str, ToolSpec] = {spec.name: spec for spec in _SPECS}

    # -- ToolboxPort --------------------------------------------------------

    def catalogue(self) -> list[dict[str, Any]]:
        """Provider-shaped function schemas, one per tool.

        The OpenAI/Anthropic ``{"type": "function", "function": {...}}`` envelope
        with a JSON Schema ``parameters`` object. ``additionalProperties: False``
        is set because the validator enforces it: a schema that permits what the
        dispatcher rejects trains the model into errors it was told were legal.
        """
        entries = [self._schema(spec) for spec in _SPECS]
        if self.artifact_tool is not None:
            entries.append(self.artifact_tool.catalogue_entry(self.descriptions))
        return entries

    def invoke(self, call: ToolCall) -> Any:
        """Validate, dispatch, render, cap. Raises only ``ToolError``."""
        # Routed rather than added to _SPECS. The five read-only handlers have
        # the signature (domain, draft_id, **arguments) and this dispatcher
        # holds all of that state. A side-effecting handler additionally needs
        # an actor, a policy and a live findings source -- state that belongs to
        # a bound instance, not to a module-level spec table. Flattening it into
        # _SPECS would mean the dispatcher carrying an actor and a policy for
        # every call, including the five that must never have one.
        if self.artifact_tool is not None and call.name == _artifact_tool_name():
            return self.artifact_tool.invoke(call)
        spec = self._resolve(call.name)
        arguments = self._validate(spec, call.arguments)
        result = spec.handler(self.domain, self.draft_id, **arguments)
        if isinstance(result, str):
            return self._cap(result, spec)
        # Non-strings reach the loop untouched. In practice that is only the
        # empty list a no-result search returns, which the loop has its own
        # channel for; capping it would be meaningless anyway.
        return result

    # -- schema -------------------------------------------------------------

    def _schema(self, spec: ToolSpec) -> dict[str, Any]:
        description = spec.descriptions[self.descriptions]
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param in spec.params:
            entry: dict[str, Any] = {
                "type": param.json_type,
                "description": description.params.get(param.name, ""),
            }
            if param.enum:
                entry["enum"] = list(param.enum)
            if param.default is not None:
                entry["default"] = param.default
            if param.minimum is not None:
                entry["minimum"] = param.minimum
            if param.maximum is not None:
                entry["maximum"] = param.maximum
            properties[param.name] = entry
            if param.required:
                required.append(param.name)
        return {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": description.summary,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    # -- validation ---------------------------------------------------------

    def _resolve(self, name: str) -> ToolSpec:
        spec = self._specs.get(name)
        if spec is not None:
            return spec
        available = ", ".join(sorted(self._specs))
        close = difflib.get_close_matches(name, sorted(self._specs), n=1, cutoff=0.5)
        suggestion = f" Did you mean {close[0]!r}?" if close else ""
        raise ToolError(
            f"no tool named {name!r}.{suggestion} Available tools: {available}. "
            f"Call one of those."
        )

    def _validate(self, spec: ToolSpec, arguments: Any) -> dict[str, Any]:
        """Return a keyword dict safe to splat, or raise a prompt-shaped error.

        Every branch names the offending argument and the shape expected of it,
        because the message is the model's only instruction for the retry.
        """
        if not isinstance(arguments, Mapping):
            raise ToolError(
                f"{spec.name} arguments must be a JSON object, got "
                f"{type(arguments).__name__}. Expected shape: {spec.signature_hint()}."
            )

        known = {param.name for param in spec.params}
        for key in arguments:
            if key in known:
                continue
            close = difflib.get_close_matches(str(key), sorted(known), n=1, cutoff=0.5)
            suggestion = f" Did you mean {close[0]!r}?" if close else ""
            accepted = ", ".join(param.shape() for param in spec.params) or "none"
            raise ToolError(
                f"{spec.name} does not accept an argument named {key!r}.{suggestion} "
                f"Accepted arguments: {accepted}. Drop {key!r} and call again."
            )

        validated: dict[str, Any] = {}
        for param in spec.params:
            if param.name not in arguments:
                if param.required:
                    raise ToolError(
                        f"{spec.name} is missing required argument {param.name!r} "
                        f"({param.json_type}). Expected shape: {spec.signature_hint()}. "
                        f"Add {param.name!r} and call again."
                    )
                continue
            validated[param.name] = self._coerce(spec, param, arguments[param.name])
        return validated

    def _coerce(self, spec: ToolSpec, param: Param, value: Any) -> Any:
        """Type, enum and range checks for one argument.

        Numeric strings are rejected rather than coerced. Coercion would hide the
        fact that the model emitted the wrong JSON type, and hiding it is how a
        provider-side schema-adherence problem becomes invisible in the trace --
        the tool layer is where that has to be measurable.
        """
        if param.json_type == "string":
            if not isinstance(value, str):
                raise ToolError(
                    f"{spec.name} argument {param.name!r} must be a string, got "
                    f"{type(value).__name__} ({value!r}). Expected: {param.shape()}."
                )
        elif param.json_type == "integer":
            # ``bool`` is an ``int`` in Python and never what was meant here.
            if isinstance(value, bool) or not isinstance(value, int):
                raise ToolError(
                    f"{spec.name} argument {param.name!r} must be an integer, got "
                    f"{type(value).__name__} ({value!r}). Expected: {param.shape()}. "
                    f'Pass a bare number, e.g. {{"{param.name}": '
                    f"{param.default if param.default is not None else 1}}}."
                )
        else:  # pragma: no cover - no other JSON type is declared
            raise ToolError(
                f"{spec.name} argument {param.name!r} has an unsupported declared "
                f"type {param.json_type!r}; this is a harness bug, not a call error."
            )

        if param.enum and value not in param.enum:
            options = ", ".join(repr(option) for option in param.enum)
            raise ToolError(
                f"{spec.name} argument {param.name!r} must be one of {options}; got "
                f"{value!r}. Re-send with {param.name}={param.default!r} unless you "
                f"need the other."
            )
        if param.minimum is not None and value < param.minimum:
            raise ToolError(
                f"{spec.name} argument {param.name!r} must be at least "
                f"{param.minimum}; got {value!r}. Expected: {param.shape()}."
            )
        if param.maximum is not None and value > param.maximum:
            raise ToolError(
                f"{spec.name} argument {param.name!r} must be at most {param.maximum}; "
                f"got {value!r}. Expected: {param.shape()}."
            )
        return value

    # -- response budget ----------------------------------------------------

    def _cap(self, text: str, spec: ToolSpec) -> str:
        """Truncate an oversized response, visibly.

        The marker is appended, not prepended, so the model reads the content and
        then learns it is partial -- and so that a response which fits is byte-for
        -byte what the renderer produced, with no envelope tax on the common case.

        The invariant is ``total tokens <= cap`` whenever the cap is at least as
        large as the marker, which every usable configuration is. Below that the
        marker is emitted alone and *over* the cap: the one thing that must never
        be truncated is the notice that truncation happened, because a truncation
        the model cannot read is a silent truncation. A badly configured cap
        degrades to "you were told nothing, and told that you were told nothing",
        not to a crash in a paid run.
        """
        total = self.counter.count(text)
        if total <= self.max_response_tokens:
            return text

        marker = (
            "\n[TRUNCATED: this response was {shown} of {total} tokens; the tail was "
            "cut to stay under this run's {cap}-token per-response cap. The cut part "
            "is not lost -- to reach it, {hint}.]"
        )
        rendered = marker.format(
            shown=self.max_response_tokens, total=total, cap=self.max_response_tokens,
            hint=spec.more_hint,
        )
        marker_tokens = self.counter.count(rendered)
        room = self.max_response_tokens - marker_tokens
        if room <= 0:
            return rendered.lstrip("\n")

        head = self._trim_to(text, room)
        return head + rendered

    def _trim_to(self, text: str, budget: int) -> str:
        """Longest prefix of ``text`` costing at most ``budget`` tokens.

        Binary search over characters rather than tokenizing incrementally: the
        counter may be ``tiktoken`` or the character estimator, and only the
        former has a stable token/character mapping. Searching over characters is
        correct under both, and ``log2(50_000)`` counter calls is 16.
        """
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if self.counter.count(text[:mid]) <= budget:
                low = mid
            else:
                high = mid - 1
        return text[:low].rstrip()


def catalogue_token_report(toolbox: Toolbox) -> dict[str, int]:
    """Token cost of each catalogue entry, plus the total, for this toolbox.

    The input to the description A/B and to any claim about what tool schemas
    cost in the window. Counted the same way ``harness/context.py`` counts them
    -- ``json.dumps(schema, sort_keys=True)`` -- so the number here and the
    ``tools`` bucket in a ``TokenBreakdown`` are the same measurement, not two
    approximations of one.

    Values are token counts only; the tokenizer that produced them is
    ``toolbox.counter.backend``, and a report published without it is not
    comparable across machines.
    """
    report: dict[str, int] = {}
    for schema in toolbox.catalogue():
        name = schema["function"]["name"]
        report[name] = toolbox.counter.count(json.dumps(schema, sort_keys=True))
    report["_total"] = sum(report.values())
    return report
