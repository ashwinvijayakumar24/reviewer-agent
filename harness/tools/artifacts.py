"""``artifact.write`` -- the one tool in this harness that changes anything.

Every other tool reads. This one persists a review artifact, and three
properties of how it is built are the actual Phase B.5 content:

1. **It cannot be constructed without a policy.** ``policy`` is the second
   *positional, required* parameter of :class:`ArtifactWriteTool`. Not a
   keyword with a default, not a ``require_auth=True`` flag, not a check inside
   ``invoke``: an unauthorized configuration of this tool is not expressible.
   ``ArtifactWriteTool(store)`` is a ``TypeError`` from Python's own argument
   binding, before a line of this module runs. A default-on flag would leave the
   unsafe configuration one keyword away and one refactor from being the default
   again; removing the parameter removes the branch.

2. **It cannot write the manuscript.** ``ArtifactPort`` exposes one method and
   it appends an artifact under its own id. There is no method on the port, and
   none here, that mutates a draft. Noesis's standing rule -- *no auto-writing
   user drafts; critique/reviewer behaviour only* -- is kept by the absence of
   the capability rather than by a guard that a later change could relax.

3. **It is opt-in.** Phase A and Phase B bind ``Domain.artifacts=None`` and
   never build this object. Nothing in ``harness/tools/registry.py`` references
   it, so those phases keep a five-tool catalogue byte-for-byte unchanged, and
   "the agent could not act" stays a fact about the object graph.

None of this is sandboxing. Writing a blob to storage through an authorized
client is an authorized API call. Constraining *arbitrary code* -- filesystem
isolation, egress policy, syscall filtering, resource limits, escape resistance
-- is a different build, needs a code-execution tool, and is not in this repo.

The empty-findings refusal
--------------------------
The tool refuses to write when the run has produced no findings. A review
artifact assembled from nothing is a fabricated artifact: it has a real id, a
real owner and a real timestamp in a real store, and nothing behind it. The
downstream reader cannot tell it from a reviewed one, which makes it worse than
no artifact. So the write is refused and the model is told to go and find
something first.

That refusal is ``retryable=True``, and the asymmetry with the authorization
denial is deliberate. Ownership will not change during a run, so a permission
denial must be terminal or the model spends its remaining budget being refused.
Findings *do* change during a run -- the next tool call may produce one -- so
marking the tool down over an empty-at-this-moment run would permanently
disable a capability that was about to become legitimate.
"""

from __future__ import annotations

import difflib
from typing import Any, Callable, Mapping, Sequence

from harness.model import ToolCall
from harness.policy import WRITE_ARTIFACT, Policy
from harness.ports import ArtifactPort, ArtifactRef, ToolError
from harness.tools import Param, ToolDescription, ToolSpec

__all__ = ["ARTIFACT_KINDS", "ArtifactWriteTool", "NAME", "SPEC"]

NAME = WRITE_ARTIFACT

#: The artifact kinds a reviewer may produce. An enum rather than free text for
#: the reason every other enum in the tool layer is one: the model is told the
#: closed set in the schema and the validator enforces exactly that set, so a
#: hallucinated kind is a one-step recoverable error instead of a new artifact
#: category appearing in the store forever.
ARTIFACT_KINDS: tuple[str, ...] = ("review_summary", "finding_list")

PARAMS: tuple[Param, ...] = (
    Param("kind", "string", required=True, enum=ARTIFACT_KINDS),
    Param("body", "string", required=True),
)

#: Below this, the "artifact" is a sentence and not a review. Cheap guard, and
#: it is stated in the description so the model is not surprised by it.
MIN_BODY_CHARS = 40


class ArtifactWriteTool:
    """``artifact.write``, bound to one actor, one draft, and one policy.

    ``artifacts`` and ``policy`` are both positional and both required. See the
    module docstring for why the policy is not a keyword with a default.

    ``actor`` and ``draft_id`` are bound at construction and are **not** tool
    parameters. This is the same argument ``registry.Toolbox`` makes for
    ``draft_id`` -- an identifier the model never varies should not cost a token
    on every call, and one it cannot supply is one it cannot hallucinate -- but
    here it is also the security argument: a model-supplied ``draft_id`` would
    let injected text in a third-party abstract name a draft the run was never
    scoped to. The policy would still deny it, and the denial would still be
    logged, but the strongest version of the defence is that the parameter does
    not exist. ``actor`` likewise is bound by the harness, never claimed by the
    call; an actor a caller can set is a claim, and authorizing a claim is the
    IDOR this module exists to avoid.

    ``findings`` is a zero-argument callable rather than a list, because it is
    read at *call* time. Findings accumulate as the run progresses, and a list
    captured at bind time would be permanently empty -- which would turn the
    empty-findings refusal from a real check into an unconditional one.
    """

    def __init__(
        self,
        artifacts: ArtifactPort,
        policy: Policy,
        *,
        actor: str,
        draft_id: str,
        findings: Callable[[], Sequence[Any]],
    ) -> None:
        if artifacts is None:
            raise ValueError(
                "artifact.write cannot be bound to a Domain with artifacts=None; "
                "Phase A and Phase B bind no write capability, and this tool is "
                "not to be constructed in those configurations"
            )
        self.artifacts = artifacts
        self.policy = policy
        self.actor = actor
        self.draft_id = draft_id
        self._findings = findings

    # -- catalogue ----------------------------------------------------------

    def catalogue_entry(self, descriptions: str = "v2") -> dict[str, Any]:
        """The provider-shaped schema for this one tool.

        Same envelope and same ``additionalProperties: False`` discipline as
        ``registry.Toolbox.catalogue`` -- a schema that permits what the
        validator rejects trains the model into errors it was told were legal.
        """
        description = SPEC.descriptions[descriptions]
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param in SPEC.params:
            entry: dict[str, Any] = {
                "type": param.json_type,
                "description": description.params.get(param.name, ""),
            }
            if param.enum:
                entry["enum"] = list(param.enum)
            properties[param.name] = entry
            if param.required:
                required.append(param.name)
        return {
            "type": "function",
            "function": {
                "name": SPEC.name,
                "description": description.summary,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    # -- invocation ---------------------------------------------------------

    def invoke(self, call: ToolCall) -> str:
        """Validate, authorize, write. Raises only ``ToolError``.

        The order is not negotiable: arguments are checked first so a malformed
        call is not recorded as an authorization event, then the policy decides,
        then -- and only then -- the side effect happens. Authorizing after
        writing would make the log a description of what already happened.
        """
        if call.name != SPEC.name:
            raise ToolError(
                f"{SPEC.name} was handed a call named {call.name!r}; this tool "
                f"answers only to {SPEC.name!r}."
            )
        arguments = _validate(call.arguments)
        return self.write(**arguments)

    def write(self, *, kind: str, body: str) -> str:
        """The handler. Validated arguments in, one rendered line out."""
        findings = list(self._findings())
        if not findings:
            raise ToolError(
                "refusing to write a review artifact: this run has recorded no "
                "findings yet, and an artifact assembled from none of them would "
                "be indistinguishable from a reviewed one to whoever reads it. "
                "Produce at least one grounded finding first, then write.",
                retryable=True,
            )

        # The lookup. ``self.actor`` was bound by the harness and the ownership
        # answer comes from the policy's ownership table -- neither is taken
        # from the call.
        self.policy.authorize(self.actor, self.draft_id, SPEC.name)

        ref = self.artifacts.write(self.draft_id, kind, body, actor=self.actor)
        return _render(ref, len(findings))


def _render(ref: ArtifactRef, finding_count: int) -> str:
    """One line. The model needs the id to refer to it later and nothing else.

    Echoing the body back would double its token cost for no decision the model
    could make differently, which is the response-budget rule from
    ``harness/tools/__init__.py`` applied to the one tool whose input is large.
    """
    return (
        f"WROTE {ref.kind} artifact {ref.artifact_id!r} for draft {ref.draft_id!r} "
        f"({finding_count} finding(s) behind it). Refer to it by that id; do not "
        f"write it again."
    )


def _validate(arguments: Any) -> dict[str, str]:
    """Argument checks for this tool's two parameters, as prompts.

    A narrower copy of ``registry.Toolbox._validate`` rather than a call into
    it: that validator is a method on the five-tool dispatcher and this tool is
    not in that dispatcher yet (see the registry note in the module docstring of
    ``tests/test_artifacts.py``). The messages follow the same rules -- name the
    offending argument, state the expected shape, say what to do next -- because
    they are read by the same model. When the registry grows a route for this
    tool, its validator supersedes this one and this function goes away.
    """
    if not isinstance(arguments, Mapping):
        raise ToolError(
            f"{SPEC.name} arguments must be a JSON object, got "
            f"{type(arguments).__name__}. Expected shape: {SPEC.signature_hint()}."
        )

    known = {param.name for param in SPEC.params}
    for key in arguments:
        if key in known:
            continue
        close = difflib.get_close_matches(str(key), sorted(known), n=1, cutoff=0.5)
        suggestion = f" Did you mean {close[0]!r}?" if close else ""
        accepted = ", ".join(param.shape() for param in SPEC.params)
        raise ToolError(
            f"{SPEC.name} does not accept an argument named {key!r}.{suggestion} "
            f"Accepted arguments: {accepted}. Drop {key!r} and call again."
        )

    validated: dict[str, str] = {}
    for param in SPEC.params:
        if param.name not in arguments:
            raise ToolError(
                f"{SPEC.name} is missing required argument {param.name!r} "
                f"({param.json_type}). Expected shape: {SPEC.signature_hint()}. "
                f"Add {param.name!r} and call again."
            )
        value = arguments[param.name]
        if not isinstance(value, str):
            raise ToolError(
                f"{SPEC.name} argument {param.name!r} must be a string, got "
                f"{type(value).__name__} ({value!r}). Expected: {param.shape()}."
            )
        if param.enum and value not in param.enum:
            options = ", ".join(repr(option) for option in param.enum)
            raise ToolError(
                f"{SPEC.name} argument {param.name!r} must be one of {options}; got "
                f"{value!r}. Re-send with one of those."
            )
        validated[param.name] = value

    if len(validated["body"].strip()) < MIN_BODY_CHARS:
        raise ToolError(
            f"{SPEC.name} argument 'body' is too short to be a review artifact "
            f"({len(validated['body'].strip())} characters; at least "
            f"{MIN_BODY_CHARS} are required). Write the finding out in full, then "
            f"call again."
        )
    return validated


DESCRIPTIONS = {
    "v1": ToolDescription(
        summary=(
            "Write a review artifact for the manuscript under review. Writes a "
            "review document, never the manuscript itself."
        ),
        params={
            "kind": "Which kind of artifact to write.",
            "body": "The artifact text.",
        },
    ),
    "v2": ToolDescription(
        summary=(
            "Persist a REVIEW ARTIFACT for the manuscript under review. This is the "
            "only tool here that changes anything.\n"
            "COST: one storage write, and it is not undoable -- there is no delete.\n"
            "USE WHEN: you are finished and have at least one grounded finding to "
            "record. Once, at the end of the run.\n"
            "DO NOT USE: to take notes mid-run, to write more than one artifact, or "
            "to edit the manuscript -- it cannot touch the manuscript, and no "
            "argument here addresses one. The draft and the author identity are "
            "fixed by the harness and are not yours to supply.\n"
            "EXAMPLE: artifact.write({\"kind\": \"review_summary\", \"body\": \"The "
            "evaluation in section 4 reports no variance across seeds ...\"})\n"
            "FAILS BY: refusing when the run has produced no findings (find one, then "
            "retry); refusing a body under 40 characters; and refusing outright, "
            "permanently, if this run's actor does not own this draft -- that denial "
            "is not retryable and the tool will not be offered again."
        ),
        params={
            "kind": (
                "One of 'review_summary' (the reviewer's overall assessment) or "
                "'finding_list' (the enumerated findings). Nothing else resolves."
            ),
            "body": (
                "The full artifact text, at least 40 characters. Written once and "
                "not editable afterwards, so send the finished version."
            ),
        },
    ),
}

SPEC = ToolSpec(
    name=NAME,
    params=PARAMS,
    handler=ArtifactWriteTool.write,
    descriptions=DESCRIPTIONS,
    more_hint=(
        "nothing to retrieve -- the response is a single line naming the artifact id; "
        "if it was truncated, the write still happened"
    ),
)
"""The declared shape of this tool, in the same ``ToolSpec`` form as the other five.

``handler`` is the unbound method rather than a module-level function, and that
is the whole registry problem in one line: the other five handlers are
``(domain, draft_id, **arguments)`` and can be called by the dispatcher with
state it already has, while this one additionally needs an actor, a policy and
a findings source -- state that belongs to a *bound instance*, not to a
``Domain``. Which is why registering it is a routing change in ``registry.py``
and not a new entry in ``_SPECS``. See ``tests/test_artifacts.py``.
"""
