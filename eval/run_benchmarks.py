"""The measurement harness: run the agent for real, and publish what happened.

This module adds no capability. Everything it measures was built and unit-tested
elsewhere; the job here is to point a real model at it, count what fired, and
write the counts to an append-only sink keyed by config hash.

Four things about its shape are load-bearing.

**The model port is implemented here, not in ``harness/``.** ``harness/model.py``
declares ``ModelPort`` and ships two deterministic stubs, on the argument that
control-flow tests must not inherit provider variance. :class:`OpenAIModel` is
the other side of that seam and it lives in ``eval/`` because it is a
*measurement* dependency: the harness must stay runnable, and testable, with no
API key. A fresh clone still has no paid code path in ``harness/``.

**One spend guard, at the model, for the whole session.** ``SpendGuard`` is
normally per run. That is not enough here: ``harness.worker.Worker`` builds its
own per-run guard internally, so a session-wide ceiling enforced only at the
loop would miss every worker call and every orchestrator triage call.
:class:`OpenAIModel` therefore checks and records against a single shared guard
on every completion. ``BudgetExceeded`` raised from ``complete()`` is caught by
``harness.loop.run``'s existing handler, so the ceiling terminates a run cleanly
with its partial trace intact rather than losing the evidence. It raises. It
never truncates silently.

**The single-agent arm is composed here rather than reusing ``Worker``.** A
``Worker`` given every section is not the same object as an unscoped agent: its
``ScopedToolbox`` rewrites ``draft.list_sections``, and its system prompt tells
the model that other workers cover the rest of the manuscript. Both would be
false for the Phase A baseline and both would change what is being measured. So
Phase A composes ``Toolbox`` + ``ContextManager`` + ``loop.run`` directly with
its own prompt, whose version string is part of the config hash. Phase B uses
``Worker`` and ``Orchestrator`` unchanged, because there the scoping is the
point.

**Quality against the labels is reported as a proxy, and named as one.** There
is no semantic matcher in this repo and building one would mean an LLM judge --
a second model, a second prompt, a second source of variance, and a materially
larger bill than the ceiling allows. So ``label_overlap_proxy`` is a lexical
Jaccard over content words, it is wrong in both directions (paraphrase scores as
a miss, shared jargon scores as a hit), and semantic ``recall@k`` is published
as **unknown** rather than as this number wearing that name.

Dry run
-------
``--dry-run`` swaps in a scripted model that reads the tool catalogue and plays
a plausible reviewer. It exercises every arm, every sink write and every metric
for $0.0000, which is what makes this file testable without spending.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from adapters.fixture import FIXTURE_DRAFT_IDS, build_domain
from harness.context import ContextManager, TokenCounter
from harness.loop import LoopConfig, run as run_loop
from harness.model import (
    BudgetExceeded,
    ModelResponse,
    SpendGuard,
    ToolCall,
    Usage,
)
from harness.ports import (
    AnchorResult,
    CitationVerdict,
    Domain,
    ManuscriptProfile,
    SearchHit,
    SectionPage,
    ToolError,
)
from harness.tools.registry import Toolbox, catalogue_token_report
from harness.trace import BindKind, RunTrace, TerminationReason
from eval import labels as labels_mod
from eval import trajectory as traj
from eval.report import Metric, ResultSink, RunConfig, RunRecord, cost_from_usages

__all__ = [
    "OpenAIModel",
    "bundle_fingerprint",
    "orchestrator_identity",
    "load_fixture_labels",
    "SingleAgentRun",
    "SINGLE_AGENT_SYSTEM",
    "PROMPT_VERSION",
    "GPT52_PRICE",
    "build_faulty_domain",
    "main",
    "single_agent_run",
]

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "eval" / "results"

#: Transcribed from the companion project's ``app/core/llm_budget.py``, which
#: cites https://developers.openai.com/api/docs/models/gpt-5.2 retrieved
#: 2026-07-30. USD per 1M tokens: (input, output, cached input). List prices
#: change without notice; a call whose model is absent from this table is
#: recorded ``priced=False`` and drags every cost figure derived from it to a
#: ``>=``, which is the only behaviour that survives price drift honestly.
GPT52_PRICE = (1.75, 14.00, 0.175)
_PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-5.2": GPT52_PRICE,
    "gpt-5.2-chat-latest": GPT52_PRICE,
    "gpt-5-mini": (0.25, 2.00, 0.025),
}

#: Bumped whenever :data:`SINGLE_AGENT_SYSTEM` or the task template changes.
#: It is part of the config hash, so a prompt edit can never be differenced
#: against measurements taken under the old wording.
PROMPT_VERSION = "single_agent_v1"

SINGLE_AGENT_SYSTEM = """You are reviewing a manuscript for a machine-learning conference. \
You have not read it. You have tools that let you read it a page at a time, search a \
corpus of related papers, check that a quote you intend to use is verbatim, and check \
whether a reference supports a claim.

Nothing tells you which tool to use or in what order. Decide for yourself, and stop when \
you have enough to write a review that would survive the authors' rebuttal.

Report every finding on its own line, starting with the exact prefix FINDING:, as soon as \
you establish it -- not only at the end. You may be stopped before you finish, and a \
finding you have already written down is kept while an unwritten one is lost.

FINDING: <one specific, checkable problem with this manuscript, in one sentence>

Do not summarise the paper. Do not rate it. Do not raise a problem you could not check \
against text you actually read. If you read the manuscript and there is genuinely nothing \
worth raising, reply with exactly:
NO FINDINGS"""

#: The matched-comparison prompt. Identical to :data:`SINGLE_AGENT_SYSTEM`
#: except that it asks for the same optional ``QUOTE:`` line
#: ``harness/worker.py`` asks for, in the same format and with the same
#: "omit it rather than reconstruct it" instruction.
#:
#: It exists because the single-agent and orchestrated arms could not otherwise
#: be compared. ``single_agent_v1`` never asks for a quote, so its findings are
#: 0% quote-carrying and their fabrication rate is not measurable at all; the
#: orchestrated findings are 98.7% quote-carrying with a measured unverified
#: rate. Dividing dollars by each and taking a ratio would treat a checkable
#: artifact and an uncheckable one as the same unit.
PROMPT_VERSION_QUOTE = "single_agent_v2_quote"

SINGLE_AGENT_SYSTEM_QUOTE = SINGLE_AGENT_SYSTEM.replace(
    "FINDING: <one specific, checkable problem with this manuscript, in one sentence>",
    """FINDING: <one specific, checkable problem with this manuscript, in one sentence>
QUOTE: <the exact words from the manuscript that show it>

The QUOTE line is optional and belongs on the line immediately after its FINDING. \
Copy it verbatim from text you actually read -- a paraphrase, a reconstruction from \
memory, or a string of common words is not a quote and will not ground anything. \
Omit the QUOTE line entirely when you cannot copy one. A finding with no quote is \
still a finding and is reported as such.""",
)

SINGLE_AGENT_TASK = (
    "Review the manuscript now. Start by finding out what sections it has, then read the "
    "ones that carry its central claim, then check that claim. Write each FINDING: line as "
    "you establish it."
)

_FINDING_PREFIX = "finding:"
_WORD = re.compile(r"[a-z][a-z0-9]{3,}")
_STOPWORDS = frozenset(
    """this that with from have been they their there which will would could should
    about into more than then some other such only also because paper method methods
    model models result results section sections authors author work works using used
    does doing done what when where while very much many most make makes made
    figure table appendix based show shows shown given like both each between""".split()
)


# ---------------------------------------------------------------------------
# What the agent was actually shown
# ---------------------------------------------------------------------------


def load_fixture_labels(draft_ids: Sequence[str]) -> Any:
    """Build the label snapshot from the committed bundle.

    ``eval.labels.load_snapshot`` walks ``fixtures/<draft_id>/review_units.json``.
    The bundle that actually shipped puts every manuscript's units inside
    ``fixtures/manuscripts/<draft_id>.json``, so that loader finds nothing and
    returns ``n=0`` -- which is a legitimate value for it to return (its
    docstring says so: it was written before the bundle existed) but is a silent
    zero denominator for anything measured here. Every recall-shaped number
    would have been computed against no labels at all, and the config hash would
    have carried the snapshot id of the empty set.

    So the units are read through the bundle's own accessor and handed to
    ``eval.labels.snapshot_from_units``, which is the supported in-memory
    constructor. Nothing in ``eval/labels.py`` is modified.

    One honest loss: the bundle carries no per-review rating or confidence, so
    ``compute_severity_weight`` cannot run and every unit keeps the default
    weight. Severity is therefore not used for anything published here.
    """
    from adapters.fixture.bundle import load_manuscript

    units: list[Any] = []
    for draft_id in sorted(draft_ids):
        manuscript = load_manuscript(draft_id)
        per_reviewer: dict[str, int] = {}
        for raw in manuscript.review_units:
            reviewer = getattr(raw, "reviewer", "anon") or "anon"
            index = per_reviewer.get(reviewer, 0) + 1
            per_reviewer[reviewer] = index
            text = (getattr(raw, "text", "") or "").strip()
            if not text:
                continue
            units.append(
                labels_mod.ReviewUnit(
                    unit_id=f"{draft_id}::{reviewer}::{index:02d}",
                    draft_id=draft_id,
                    kind=getattr(raw, "kind", "weakness") or "weakness",
                    text=text,
                    reviewer=reviewer,
                )
            )
    return labels_mod.snapshot_from_units(units)


def bundle_fingerprint(domain: Domain, draft_ids: Sequence[str]) -> str:
    """A hash over everything about the corpus the agent can perceive.

    Not a hash of ``fixtures/`` on disk, deliberately. What biases a measurement
    is not the bytes in the bundle but *what reaches the model*, and that is a
    joint property of the data and the adapter code above it. Two defects found
    during this measurement wave make the distinction concrete:

    - ``ManuscriptProfile.extra`` carried ``review_unit_count`` -- the
      ground-truth label count -- so a fixture-backed agent could read how many
      concerns to look for before it had found one. The bytes on disk did not
      change when that was removed; what the agent saw did.
    - section titles were renormalised, which changes which
      ``draft.get_section`` calls resolve and therefore the tool-error rate.

    So the fingerprint is taken over the profile dict and the section-title list
    for every manuscript in the run. It goes into the config hash, which means a
    pre-fix run and a post-fix run land under different hashes and
    ``eval/report.py`` will not let them be differenced. That is the same
    failure that has already cost this project a published result once.
    """
    payload: list[Any] = []
    for draft_id in sorted(draft_ids):
        profile = domain.draft.profile(draft_id)
        payload.append(
            {
                "draft_id": profile.draft_id,
                "title": profile.title,
                "sections": list(profile.section_titles),
                "total_tokens": profile.total_tokens,
                "reference_count": profile.reference_count,
                "has_figures": profile.has_figures,
                "has_tables": profile.has_tables,
                "extra_keys": sorted(profile.extra),
                "extra": {k: str(profile.extra[k]) for k in sorted(profile.extra)},
            }
        )
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# The real model
# ---------------------------------------------------------------------------


class ProviderError(RuntimeError):
    """A provider failure that survived retries. Distinct from agent behaviour."""


#: OpenAI validates function names against ``^[a-zA-Z0-9_-]+$``. The harness
#: names tools ``family.verb`` (``lit.search``) and defends the dot at length in
#: ``harness/tools/registry.py``: the family is the routing key, the prefix is a
#: free cue to the model, and traces group by string prefix. All of that still
#: holds -- but the dot cannot go on the wire, and the request is rejected with a
#: 400 before a token is spent. So it is transliterated at the transport boundary
#: and nowhere else: the toolbox, the trace, the bind events and every published
#: number keep the dotted name, and only the bytes OpenAI sees differ.
#:
#: This is a measured cost of the naming scheme and it belongs in the writeup:
#: any provider with a stricter name grammar than the harness's forces a mapping
#: layer, and a mapping layer is a place where a name can be lost.
_WIRE_SEP = "__"


def _wire_name(name: str) -> str:
    return name.replace(".", _WIRE_SEP, 1)


def _harness_name(name: str) -> str:
    """Invert :func:`_wire_name`. Unknown names pass through untouched.

    A hallucinated name must reach the toolbox verbatim so the validator can
    answer with its own did-you-mean message. Repairing it here would hide a
    schema-adherence failure that the error-recovery measurement depends on
    seeing.
    """
    return name.replace(_WIRE_SEP, ".", 1) if _WIRE_SEP in name else name


class OpenAIModel:
    """``ModelPort`` over OpenAI chat completions, with the ceiling wired in.

    Three details that are easy to get wrong and expensive to get wrong:

    - **``max_completion_tokens``, never ``max_tokens``.** ``gpt-5.2`` rejects
      the old parameter. Sending it wastes budget on 400s.
    - **No ``temperature``, no seed.** The parameter is stripped for
      ``gpt-5.2*`` upstream, so passing it would advertise a determinism this
      run does not have. Variance is real and is reported, not suppressed.
    - **Usage is read off the response, never inferred.** ``prompt_tokens``
      includes cached input, which is priced differently, so the cached portion
      is subtracted before the uncached rate is applied. A response with no
      usage block is recorded ``priced=False`` and turns every cost that
      contains it into a lower bound.

    The shared :class:`~harness.model.SpendGuard` is checked *before* the
    request and recorded *after* it, which is the only ordering that cannot
    overspend by one call at the boundary.
    """

    def __init__(
        self,
        *,
        model: str = "gpt-5.2",
        api_key: str,
        guard: SpendGuard,
        max_completion_tokens: int = 2000,
        max_retries: int = 4,
        client: Any = None,
    ) -> None:
        self.name = model
        self.model = model
        self.guard = guard
        self.max_completion_tokens = max_completion_tokens
        self.max_retries = max_retries
        self.calls = 0
        self.usages: list[Usage] = []
        if client is not None:
            self._client = client
        else:  # pragma: no cover - requires the SDK and a key
            from openai import OpenAI

            self._client = OpenAI(api_key=api_key, timeout=180.0, max_retries=0)

    # -- ModelPort ----------------------------------------------------------

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> ModelResponse:
        self.guard.check()
        payload = _to_openai_messages(messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": payload,
            "max_completion_tokens": self.max_completion_tokens,
        }
        if tools:
            kwargs["tools"] = [_wire_tool(t) for t in tools]
            kwargs["tool_choice"] = "auto"

        raw = self._request(kwargs)
        response = _from_openai_response(raw, self.model)
        self.calls += 1
        self.usages.append(response.usage)
        self.guard.record(response.usage)
        return response

    # -- transport ----------------------------------------------------------

    def _request(self, kwargs: dict[str, Any]) -> Any:  # pragma: no cover - network
        delay = 2.0
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001 - provider taxonomy is wide
                last = exc
                if not _transient(exc) or attempt == self.max_retries - 1:
                    raise ProviderError(f"{type(exc).__name__}: {exc}") from exc
                time.sleep(delay + random.random())
                delay *= 2
        raise ProviderError(str(last))


def _wire_tool(schema: Mapping[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(schema))
    function = out.get("function")
    if isinstance(function, dict) and isinstance(function.get("name"), str):
        function["name"] = _wire_name(function["name"])
    return out


def _transient(exc: Exception) -> bool:  # pragma: no cover - network
    name = type(exc).__name__
    if name in {"RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError"}:
        return True
    status = getattr(exc, "status_code", None)
    return status in {408, 409, 429, 500, 502, 503, 504}


def _price_call(model: str, usage: Any) -> Usage:
    """Fold a provider usage block into a priced :class:`Usage`.

    Reasoning tokens are billed as output and already appear in
    ``completion_tokens``; they are not added again. ``cached_tokens`` is
    subtracted from the input before the uncached rate applies -- counting it at
    full price would overstate spend, and counting it at zero would understate
    it, and both are wrong in ways that compound over a few hundred calls.
    """
    if usage is None:
        return Usage(priced=False)
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    cached = min(cached, prompt)

    price = _PRICES.get(model)
    if price is None:
        return Usage(
            input_tokens=prompt,
            output_tokens=completion,
            cached_input_tokens=cached,
            cost_usd=0.0,
            priced=False,
        )
    in_rate, out_rate, cache_rate = price
    cost = (prompt - cached) * in_rate / 1_000_000
    cost += cached * cache_rate / 1_000_000
    cost += completion * out_rate / 1_000_000
    return Usage(
        input_tokens=prompt,
        output_tokens=completion,
        cached_input_tokens=cached,
        cost_usd=cost,
        priced=True,
    )


def _from_openai_response(raw: Any, model: str) -> ModelResponse:
    choice = raw.choices[0]
    message = choice.message
    calls: list[ToolCall] = []
    for index, call in enumerate(getattr(message, "tool_calls", None) or ()):
        function = getattr(call, "function", None)
        if function is None:
            continue
        try:
            arguments = json.loads(function.arguments or "{}")
        except (ValueError, TypeError):
            # A malformed argument blob is agent behaviour, not a transport
            # failure. It is passed through as a dict the toolbox validator will
            # reject with a prompt-shaped ToolError, which is exactly the error
            # recovery path being measured.
            arguments = {"__unparsed__": function.arguments}
        if not isinstance(arguments, dict):
            arguments = {"__unparsed__": function.arguments}
        calls.append(
            ToolCall(
                name=_harness_name(function.name or ""),
                arguments=arguments,
                call_id=getattr(call, "id", "") or f"call_{index}",
            )
        )
    return ModelResponse(
        text=message.content or "",
        tool_calls=tuple(calls),
        usage=_price_call(model, getattr(raw, "usage", None)),
        finish_reason=str(getattr(choice, "finish_reason", "stop") or "stop"),
    )


def _to_openai_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Translate harness message shape to the provider's, and repair orphans.

    Two translations and one repair.

    The harness carries an assistant turn's calls as
    ``{"name", "arguments", "call_id"}``; the provider wants
    ``{"id", "type", "function": {"name", "arguments": <json string>}}``. And
    the harness spells a tool result's identifier ``tool_call_id`` after the
    context manager normalises it, which the provider agrees with.

    The repair is the part that matters in a paid run. Compaction evicts old
    messages oldest-first, and it does not know that an assistant turn and the
    tool results answering it are a unit. Either half can survive alone, and the
    provider rejects both orphan shapes with a 400 -- mid-run, after the
    expensive turns have already been paid for. So: an assistant turn whose tool
    results are all gone keeps its text and loses its ``tool_calls``, and a tool
    result whose assistant turn is gone is re-roled as a user message that says
    where it came from. Nothing is dropped; the content the model already paid
    to produce stays in the window, and only the structural link is rewritten.
    """
    answered: set[str] = set()
    for message in messages:
        if message.get("role") == "tool":
            call_id = message.get("tool_call_id") or message.get("call_id")
            if call_id:
                answered.add(str(call_id))

    issued: set[str] = set()
    out: list[dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role", "user"))
        content = message.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, sort_keys=True)

        if role == "assistant":
            raw_calls = list(message.get("tool_calls") or ())
            kept = [c for c in raw_calls if str(c.get("call_id") or c.get("id") or "") in answered]
            entry: dict[str, Any] = {"role": "assistant", "content": content or None}
            if kept:
                entry["tool_calls"] = [
                    {
                        "id": str(c.get("call_id") or c.get("id")),
                        "type": "function",
                        "function": {
                            "name": _wire_name(str(c.get("name", ""))),
                            "arguments": json.dumps(c.get("arguments") or {}, sort_keys=True),
                        },
                    }
                    for c in kept
                ]
                issued.update(str(c.get("call_id") or c.get("id")) for c in kept)
            elif not content:
                # An assistant turn with neither text nor a surviving call is
                # not a message the provider will accept.
                continue
            out.append(entry)
            continue

        if role == "tool":
            call_id = str(message.get("tool_call_id") or message.get("call_id") or "")
            if call_id and call_id in issued:
                out.append({"role": "tool", "tool_call_id": call_id, "content": content})
            else:
                name = message.get("name") or "a tool"
                out.append(
                    {
                        "role": "user",
                        "content": f"[earlier result from {name}]\n{content}",
                    }
                )
            continue

        out.append({"role": role, "content": content})
    return out


# ---------------------------------------------------------------------------
# The dry-run model
# ---------------------------------------------------------------------------


class RehearsalModel:
    """A free stand-in that plays a plausible reviewer against the real tools.

    Not a mock of the loop -- it drives the actual ``Toolbox``, the actual
    ``ContextManager`` and the actual metric code, so ``--dry-run`` exercises
    every line this file will execute against the paid model. Its ``Usage`` is
    all zeros and ``priced=True``: the run genuinely cost nothing, and marking it
    unpriced would put a spurious ``>=`` on a figure that is exactly $0.0000.
    """

    name = "rehearsal"

    def __init__(self, *, findings: int = 3, steps_before_stop: int = 5) -> None:
        self.findings = findings
        self.steps_before_stop = steps_before_stop
        self.call_count = 0

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> ModelResponse:
        self.call_count += 1
        step = self.call_count
        names = [t["function"]["name"] for t in tools]
        history = "\n".join(str(m.get("content") or "") for m in messages)

        if step >= self.steps_before_stop or not names:
            lines = [
                f"FINDING: rehearsal finding {i} about the evaluation protocol and its baselines"
                for i in range(1, self.findings + 1)
            ]
            return ModelResponse(text="\n".join(lines), usage=Usage(), finish_reason="stop")

        if step == 1 and "draft.list_sections" in names:
            call = ToolCall("draft.list_sections", {}, call_id=f"c{step}")
        elif "draft.get_section" in names:
            title = _first_listed_title(history) or "Introduction"
            call = ToolCall(
                "draft.get_section", {"title": title, "page": 1}, call_id=f"c{step}"
            )
        else:
            call = ToolCall("lit.search", {"query": "baseline comparison"}, call_id=f"c{step}")
        return ModelResponse(
            text=f"FINDING: rehearsal observation at step {step}" if step == 3 else "",
            tool_calls=(call,),
            usage=Usage(),
            finish_reason="tool_calls",
        )


def _first_listed_title(history: str) -> str | None:
    for line in history.splitlines():
        match = re.match(r"\s*\d+\.\s+(.+?)\s*$", line)
        if match:
            return match.group(1)
    return None


# ---------------------------------------------------------------------------
# Fault injection
# ---------------------------------------------------------------------------


@dataclass
class _BrokenSearch:
    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        raise ToolError(
            "the literature index is unavailable for this run and will not recover. "
            "Do not call lit.search again; work from the manuscript text instead.",
            retryable=False,
        )


@dataclass
class _BrokenDraft:
    """Reads fail; structure still resolves.

    ``list_sections`` and ``profile`` are left working on purpose. Breaking them
    would stop the run before a single tool call, which measures the harness's
    setup path rather than the agent's recovery, and the arm is called *error
    recovery on the real path*.
    """

    inner: Any

    def profile(self, draft_id: str) -> ManuscriptProfile:
        return self.inner.profile(draft_id)

    def list_sections(self, draft_id: str) -> list[str]:
        return self.inner.list_sections(draft_id)

    def get_section(self, draft_id: str, title: str, page: int = 1) -> SectionPage:
        raise ToolError(
            f"the manuscript store cannot return {title!r} page {page}: the reader is "
            "down for this run. Section text is unavailable; do not retry draft.get_section.",
            retryable=False,
        )


@dataclass
class _BrokenAnchor:
    def verify(self, draft_id: str, quote: str) -> AnchorResult:
        raise ToolError(
            "the grounding checker is unavailable. anchor.verify cannot confirm any "
            "quote in this run; rely only on text you have read directly.",
            retryable=False,
        )


@dataclass
class _BrokenCitation:
    def check(self, claim: str, reference_id: str) -> CitationVerdict:
        raise ToolError(
            "the citation checker is unavailable and will not recover in this run. "
            "Do not call cite.check again.",
            retryable=False,
        )


BREAKABLE = ("search", "draft", "anchor", "citation")


def build_faulty_domain(domain: Domain, port: str) -> Domain:
    """A copy of ``domain`` with one port replaced by a failing stub.

    ``retryable=False`` throughout, which is the harder and more interesting
    case: the loop marks the capability down after the first failure and the
    model must complete the review without it, rather than being handed a free
    second attempt at the same call.
    """
    if port not in BREAKABLE:
        raise ValueError(f"port must be one of {BREAKABLE}, got {port!r}")
    if port == "search":
        return replace(domain, search=_BrokenSearch(), name=f"{domain.name}+broken:search")
    if port == "draft":
        return replace(
            domain, draft=_BrokenDraft(domain.draft), name=f"{domain.name}+broken:draft"
        )
    if port == "anchor":
        return replace(domain, anchor=_BrokenAnchor(), name=f"{domain.name}+broken:anchor")
    return replace(domain, citation=_BrokenCitation(), name=f"{domain.name}+broken:citation")


# ---------------------------------------------------------------------------
# The single-agent arm
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SingleAgentRun:
    """One unscoped review: its trace, what it found, and what it was given."""

    draft_id: str
    trace: RunTrace
    findings: tuple[str, ...]
    catalogue_tokens: int
    compactions: int
    context_ceiling: int | None
    descriptions: str
    broken_port: str | None = None
    quote_pairs: tuple[tuple[str, str | None], ...] = ()

    @property
    def completed(self) -> bool:
        """Reached a clean model-decided stop. The completion-rate numerator."""
        return self.trace.termination is TerminationReason.MODEL_DONE


def parse_findings(trace: RunTrace) -> tuple[str, ...]:
    """``FINDING:`` lines from every assistant turn, deduped, in order.

    Every turn rather than only the last, because a run stopped by its step
    budget never writes a summary and its already-established findings are real.
    Exact-text dedup: a model that restates a finding three times produced one
    finding, and counting it three times would deflate every per-finding cost.
    """
    seen: set[str] = set()
    out: list[str] = []
    texts = [step.text for step in trace.steps]
    if trace.final_text and (not texts or texts[-1] != trace.final_text):
        texts.append(trace.final_text)
    for text in texts:
        for line in (text or "").splitlines():
            stripped = line.strip().lstrip("-*• ").strip()
            if not stripped.casefold().startswith(_FINDING_PREFIX):
                continue
            body = stripped[len(_FINDING_PREFIX) :].strip().rstrip("*").strip()
            if body and body not in seen:
                seen.add(body)
                out.append(body)
    return tuple(out)


_QUOTE_PREFIX = "quote:"
_QUOTE_WRAPPERS = (('"', '"'), ("'", "'"), ("\u201c", "\u201d"), ("\u2018", "\u2019"))


def _unwrap_quote(quote: str) -> str:
    """One matching pair of quotation marks, stripped. Mirrors ``worker._unwrap``."""
    quote = quote.strip()
    for opening, closing in _QUOTE_WRAPPERS:
        if len(quote) >= 2 and quote.startswith(opening) and quote.endswith(closing):
            return quote[1:-1].strip()
    return quote


def parse_findings_with_quotes(trace: RunTrace) -> list[tuple[str, str | None]]:
    """``(finding, quote)`` pairs, using ``harness/worker.py``'s exact rule.

    Deliberately a mirror and not an approximation: if the single-agent arm
    parsed findings by a different rule than the orchestrated arm, the
    comparison between them would be partly an artifact of two parsers. A
    ``QUOTE:`` must be on the line immediately after its ``FINDING:``; any other
    prose breaks the pair; a later restatement may fill in a missing quote but
    never replaces one already recorded.
    """
    index_of: dict[str, int] = {}
    out: list[list[Any]] = []
    texts = [step.text for step in trace.steps]
    if trace.final_text and (not texts or texts[-1] != trace.final_text):
        texts.append(trace.final_text)
    last = -1
    for text in texts:
        for line in (text or "").splitlines():
            stripped = line.strip().lstrip("-*\u2022 ").strip()
            folded = stripped.casefold()
            if folded.startswith(_FINDING_PREFIX):
                body = stripped[len(_FINDING_PREFIX) :].strip().rstrip("*").strip()
                if not body:
                    continue
                if body in index_of:
                    last = index_of[body]
                    continue
                index_of[body] = len(out)
                last = len(out)
                out.append([body, None])
            elif folded.startswith(_QUOTE_PREFIX):
                quote = _unwrap_quote(stripped[len(_QUOTE_PREFIX) :].strip())
                if quote and last >= 0 and out[last][1] is None:
                    out[last][1] = quote
                last = -1
            elif stripped:
                last = -1
    return [(text, quote) for text, quote in out]


def verify_quotes(
    domain: Domain, draft_id: str, pairs: Sequence[tuple[str, str | None]]
) -> tuple[int, int]:
    """``(quotes_offered, quotes_that_failed)`` via ``anchor.verify``.

    The same external check ``harness/synthesis.py`` applies to worker findings,
    applied to single-agent findings so the two fabrication rates are the same
    measurement. A quote the checker cannot confirm is counted as unverified;
    that is not the same as "invented" -- W1 found most failures on one
    manuscript were the model re-rendering mathematics it had genuinely read --
    and ``anchor.verify`` cannot tell the difference, so neither does this.
    """
    offered = 0
    failed = 0
    for _text, quote in pairs:
        if not quote:
            continue
        offered += 1
        try:
            if not domain.anchor.verify(draft_id, quote).verified:
                failed += 1
        except ToolError:
            failed += 1
    return offered, failed


def single_agent_run(
    *,
    model: Any,
    domain: Domain,
    draft_id: str,
    descriptions: str = "v2",
    context_ceiling: int | None = 32_000,
    max_steps: int = 12,
    counter: TokenCounter | None = None,
    per_run_usd: float = 0.60,
    broken_port: str | None = None,
    run_id: str | None = None,
    system_prompt: str | None = None,
) -> SingleAgentRun:
    """Compose toolbox, context and loop, and run one review to termination.

    Never raises for anything the agent did. A provider failure is a different
    class and is allowed to propagate: it is not a result.
    """
    counter = counter or TokenCounter()
    toolbox = Toolbox(domain, draft_id, descriptions=descriptions, counter=counter)
    manager = ContextManager(
        system_prompt or SINGLE_AGENT_SYSTEM,
        tool_schemas=toolbox.catalogue(),
        ceiling_tokens=context_ceiling,
        counter=counter,
    )
    manager.observe({"role": "user", "content": SINGLE_AGENT_TASK})
    trace = run_loop(
        model=model,
        toolbox=toolbox,
        context=manager.for_loop(),
        config=LoopConfig(max_steps=max_steps),
        spend_guard=SpendGuard(max_usd=per_run_usd, max_calls=max_steps + 2),
        domain_name=domain.name,
        run_id=run_id or f"{draft_id}-{uuid.uuid4().hex[:8]}",
    )
    return SingleAgentRun(
        draft_id=draft_id,
        trace=trace,
        findings=parse_findings(trace),
        quote_pairs=tuple(parse_findings_with_quotes(trace)),
        catalogue_tokens=catalogue_token_report(toolbox)["_total"],
        compactions=manager.compaction_count,
        context_ceiling=context_ceiling,
        descriptions=descriptions,
        broken_port=broken_port,
    )


# ---------------------------------------------------------------------------
# Quality proxy
# ---------------------------------------------------------------------------


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS}


def label_overlap_proxy(
    findings: Sequence[str],
    units: Sequence[Any],
    *,
    min_shared: int = 3,
    min_jaccard: float = 0.12,
) -> Metric:
    """Fraction of label units lexically matched by some finding. **A proxy.**

    ``n`` is the number of label units -- the construction ceiling, which is
    what the house rule requires a recall-shaped number to be reported against.

    This is not recall. It is wrong in both directions and the directions are
    known: a finding that makes the reviewer's point in different words scores
    as a miss, and two texts that merely share the paper's jargon score as a
    hit. Semantic recall against these labels is published as **unknown**
    because measuring it needs an LLM judge this budget did not have room for.
    Reported anyway because a ceiling arm that matches twice as many units as
    another is worth seeing even under a crude rule.
    """
    total = len(units)
    if not total:
        return Metric("label_overlap_proxy", None, 0)
    finding_words = [_content_words(f) for f in findings]
    hits = 0
    for unit in units:
        unit_words = _content_words(getattr(unit, "text", str(unit)))
        if not unit_words:
            continue
        for words in finding_words:
            shared = unit_words & words
            if len(shared) < min_shared:
                continue
            union = len(unit_words | words) or 1
            if len(shared) / union >= min_jaccard:
                hits += 1
                break
    return Metric("label_overlap_proxy", hits / total, total)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

_BIND_METRICS: tuple[tuple[str, tuple[BindKind, ...]], ...] = (
    ("bind_rate:step_budget", (BindKind.STEP_BUDGET,)),
    ("bind_rate:loop_repeated_call", (BindKind.LOOP_REPEATED_CALL,)),
    ("bind_rate:loop_no_result", (BindKind.LOOP_NO_RESULT,)),
    ("bind_rate:loop_oscillation", (BindKind.LOOP_OSCILLATION,)),
    ("bind_rate:error_recovery", (BindKind.ERROR_RECOVERY,)),
    ("bind_rate:non_retryable_tool", (BindKind.NON_RETRYABLE_TOOL,)),
    ("bind_rate:context_compaction", (BindKind.CONTEXT_COMPACTION,)),
    ("bind_rate:spend_guard", (BindKind.SPEND_GUARD,)),
)


def arm_metrics(runs: Sequence[SingleAgentRun], snapshot: Any) -> list[Metric]:
    """Every published number for one arm, each carrying its own ``n``.

    ``n`` differs per metric on purpose and is never the arm's run count by
    default: a bind rate's ``n`` is runs, a wasted-call rate's ``n`` is
    successful calls, and a per-finding figure's ``n`` is findings. Flattening
    them to one number would make a ratio over four findings look as solid as
    one over four hundred.
    """
    traces = [
        traj.from_run_trace(r.trace, draft_id=r.draft_id, findings=r.findings) for r in runs
    ]
    n = len(runs)
    out: list[Metric] = list(traj.all_metrics(traces))

    for name, kinds in _BIND_METRICS:
        fired = sum(1 for r in runs if any(r.trace.bound(k) for k in kinds))
        out.append(Metric(name, fired / n if n else None, n))

    out.append(
        Metric("completion_rate", sum(1 for r in runs if r.completed) / n if n else None, n)
    )
    counts = [len(r.findings) for r in runs]
    out.append(Metric("findings_per_run_mean", statistics.fmean(counts) if counts else None, n))
    out.append(
        Metric(
            "findings_per_run_stdev",
            statistics.stdev(counts) if len(counts) > 1 else None,
            n,
        )
    )
    out.append(Metric("findings_total", float(sum(counts)), n))
    out.append(
        Metric(
            "compactions_per_run_mean",
            statistics.fmean([r.compactions for r in runs]) if runs else None,
            n,
        )
    )
    out.append(
        Metric(
            "catalogue_tokens",
            float(runs[0].catalogue_tokens) if runs else None,
            n,
            "tokens",
        )
    )

    steps = [max([s.index for s in r.trace.steps], default=-1) + 1 for r in runs]
    out.append(
        Metric("steps_stdev", statistics.stdev(steps) if len(steps) > 1 else None, n, "steps")
    )

    usages = [s.usage for r in runs for s in r.trace.steps]
    cost = cost_from_usages(usages)
    out.append(
        Metric("cost_per_run_mean", cost.total_usd / n if n else None, n, "usd", cost.is_lower_bound)
    )
    out.append(
        Metric(
            "tokens_per_run_mean",
            (cost.input_tokens + cost.output_tokens) / n if n else None,
            n,
            "tokens",
        )
    )

    if snapshot is not None:
        by_draft: dict[str, list[str]] = {}
        for run in runs:
            by_draft.setdefault(run.draft_id, []).extend(run.findings)
        values: list[float] = []
        units_seen = 0
        for draft_id, found in by_draft.items():
            units = snapshot.for_draft(draft_id)
            metric = label_overlap_proxy(found, units)
            if metric.value is not None:
                values.append(metric.value)
                units_seen += metric.n
        out.append(
            Metric(
                "label_overlap_proxy",
                statistics.fmean(values) if values else None,
                units_seen,
            )
        )
        out.append(Metric("recall_at_k_semantic", None, snapshot.n))
    return out


def cost_of(runs: Sequence[SingleAgentRun]) -> Any:
    return cost_from_usages([s.usage for r in runs for s in r.trace.steps])


# ---------------------------------------------------------------------------
# The session
# ---------------------------------------------------------------------------


@dataclass
class Session:
    """One invocation: the model, the ceiling, the sinks, and what got skipped."""

    model: Any
    guard: SpendGuard
    counter: TokenCounter
    snapshot: Any
    domain: Domain
    results_dir: Path
    label_snapshot_id: str
    bundle_id: str
    dry_run: bool
    replicates: int
    max_steps: int
    drafts: tuple[str, ...]
    not_measured: list[str] = field(default_factory=list)
    traces_written: int = 0

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.guard.max_usd - self.guard.spent_usd)

    def afford(self, need_usd: float, what: str) -> bool:
        if self.dry_run or self.remaining_usd >= need_usd:
            return True
        self.not_measured.append(
            f"{what} -- skipped with ${self.remaining_usd:.4f} of the ceiling left; "
            f"the arm was estimated to need ${need_usd:.2f}"
        )
        return False

    # -- sinks --------------------------------------------------------------

    def sink(self, name: str) -> ResultSink:
        return ResultSink(self.results_dir / f"{name}.jsonl")

    def write_traces(self, name: str, runs: Iterable[SingleAgentRun], config_hash: str) -> None:
        # ``*.trace.jsonl`` is gitignored by policy: "the append-only result
        # sinks are tracked; raw traces are not." The sinks carry every
        # published number with its ``n``; the traces are the 6 MB of per-step
        # evidence behind them, regenerable and local.
        path = self.results_dir / f"{name}.trace.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        for run in runs:
            payload = run.trace.to_dict()
            payload["config_hash"] = config_hash
            payload["draft_id"] = run.draft_id
            payload["findings"] = list(run.findings)
            payload["compactions"] = run.compactions
            payload["broken_port"] = run.broken_port
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, sort_keys=True) + "\n")
            self.traces_written += 1

    def config(self, **extra: Any) -> RunConfig:
        ceiling = extra.pop("context_ceiling", 0) or 0
        return RunConfig(
            model_name=self.model.name,
            adapter_name=self.domain.name,
            thresholds={"max_steps": float(self.max_steps)},
            context_ceiling=int(ceiling),
            prompt_version=PROMPT_VERSION,
            label_snapshot_id=self.label_snapshot_id,
            extra={
                "tokenizer": self.counter.backend,
                "dry_run": self.dry_run,
                # In the hash, not a note: a bundle whose profile or section
                # titles changed is a different corpus, and differencing across
                # it is the exact mistake this repo has already paid for once.
                "bundle_id": self.bundle_id,
                **extra,
            },
        )

    def record(
        self,
        sink_name: str,
        run_id: str,
        config: RunConfig,
        metrics: Sequence[Metric],
        cost: Any,
        notes: str = "",
    ) -> RunRecord:
        record = RunRecord(
            run_id=run_id, config=config, metrics=tuple(metrics), cost=cost, notes=notes
        )
        self.sink(sink_name).append(record)
        return record


def _arm(
    session: Session,
    *,
    arm: str,
    descriptions: str,
    context_ceiling: int | None,
    broken_port: str | None = None,
    replicates: int | None = None,
) -> list[SingleAgentRun] | None:
    """Run one arm across every manuscript, record it, return the runs."""
    reps = session.replicates if replicates is None else replicates
    label = f"{arm} (descriptions={descriptions}, ceiling={context_ceiling}, broken={broken_port})"
    # Calibrated on a 9-run pilot: mean $0.0188/run, max $0.0276. $0.06 is a
    # ~3x headroom so an arm is skipped before it can be truncated mid-way --
    # a partial arm silently changes the ``n`` under every number it produces.
    need = 0.06 * len(session.drafts) * reps
    if not session.afford(need, label):
        return None

    domain = (
        build_faulty_domain(session.domain, broken_port) if broken_port else session.domain
    )
    runs: list[SingleAgentRun] = []
    for draft_id in session.drafts:
        for rep in range(reps):
            try:
                runs.append(
                    single_agent_run(
                        model=session.model,
                        domain=domain,
                        draft_id=draft_id,
                        descriptions=descriptions,
                        context_ceiling=context_ceiling,
                        max_steps=session.max_steps,
                        counter=session.counter,
                        run_id=f"{arm}-{draft_id}-r{rep}-{uuid.uuid4().hex[:6]}",
                    )
                )
            except BudgetExceeded as exc:
                session.not_measured.append(f"{label} -- ceiling reached mid-arm: {exc}")
                break
            print(
                f"  [{arm}] {draft_id} r{rep}: {runs[-1].trace.termination.value}, "
                f"{len(runs[-1].findings)} finding(s), "
                f"${session.guard.spent_usd:.4f} spent",
                flush=True,
            )
        else:
            continue
        break

    if not runs:
        return None
    config = session.config(
        context_ceiling=context_ceiling or 0,
        arm=arm,
        descriptions=descriptions,
        broken_port=broken_port or "",
    )
    session.record(
        "phase_a",
        f"{arm}-n{len(runs)}",
        config,
        arm_metrics(runs, session.snapshot),
        cost_of(runs),
        notes=label,
    )
    session.write_traces("phase_a", runs, config.config_hash)
    return runs


# ---------------------------------------------------------------------------
# Phase A
# ---------------------------------------------------------------------------

CEILINGS: tuple[int | None, ...] = (16_000, 32_000, 64_000, None)
#: Outside the specified sweep, and labelled as such wherever it is published.
#: The four ceilings above were chosen before anything was measured; if none of
#: them makes compaction fire, "compaction was not observed" is true but
#: uninformative -- it does not distinguish a mechanism that cannot fire from a
#: sweep whose floor was above the trigger. This arm settles that question for
#: the price of three runs. It is never mixed into the sweep.
PROBE_CEILING = 8_000
#: The A/B arm and the 32k ceiling arm are the same configuration, so the 32k
#: runs are the v2 side of the A/B. Re-running them under a second name would
#: spend twice for one measurement and produce two hashes for one config.
AB_CEILING = 32_000


def phase_a(session: Session) -> dict[str, list[SingleAgentRun]]:
    arms: dict[str, list[SingleAgentRun]] = {}
    print("\n== Phase A: context ceiling sweep ==", flush=True)
    for ceiling in CEILINGS:
        name = f"ceiling_{ceiling if ceiling else 'uncapped'}"
        runs = _arm(session, arm=name, descriptions="v2", context_ceiling=ceiling)
        if runs:
            arms[name] = runs

    print("\n== Phase A: compaction probe (outside the specified sweep) ==", flush=True)
    runs = _arm(
        session,
        arm="probe_ceiling_8000",
        descriptions="v2",
        context_ceiling=PROBE_CEILING,
        replicates=max(1, session.replicates // 3),
    )
    if runs:
        arms["probe_ceiling_8000"] = runs

    print("\n== Phase A: tool-description A/B ==", flush=True)
    runs = _arm(session, arm="descriptions_v1", descriptions="v1", context_ceiling=AB_CEILING)
    if runs:
        arms["descriptions_v1"] = runs
    if f"ceiling_{AB_CEILING}" in arms:
        arms["descriptions_v2"] = arms[f"ceiling_{AB_CEILING}"]
    else:
        session.not_measured.append(
            "tool-description A/B, v2 side -- the 32k ceiling arm it shares a config with "
            "did not run"
        )

    print("\n== Phase A: error recovery, one broken tool at a time ==", flush=True)
    for port in BREAKABLE:
        runs = _arm(
            session,
            arm=f"broken_{port}",
            descriptions="v2",
            context_ceiling=AB_CEILING,
            broken_port=port,
            replicates=max(1, session.replicates // 3),
        )
        if runs:
            arms[f"broken_{port}"] = runs
    return arms


# ---------------------------------------------------------------------------
# Phase B
# ---------------------------------------------------------------------------


def orchestrator_identity(config: Any) -> dict[str, Any]:
    """Everything about the orchestrator that can move a Phase B number.

    This exists because the omission it fixes was found the hard way. The Phase B
    config hash carried the model, the adapter, the bundle, the labels and (after
    ``4d9793f``) the worker prompt -- and **nothing at all about the
    orchestrator**. So a ``total_worker_steps=24`` run and a
    ``total_worker_steps=40`` run produced byte-identical config hashes while
    measuring agents that differ by 8x in cost per finding. Two runs of different
    configurations sharing a hash is the single failure ``eval/report.py`` is
    built to prevent, and the Phase B row walked straight past it.

    The whole dataclass is hashed rather than the two integers that happened to
    change, for the same reason the worker prompt is hashed from the live module
    rather than declared as a version string: the next knob to move will not be
    one anybody remembered to enumerate here. ``max_scope_fraction``,
    ``min_worker_steps`` and the triage caps all move yield too.

    The two headline integers are *also* recorded as their own keys, so a human
    reading a row can see the pool without reversing a digest. They are inside
    the hash either way.
    """
    fields = {
        name: getattr(config, name)
        for name in (
            "min_workers",
            "max_workers",
            "tokens_per_worker",
            "max_scope_fraction",
            "total_worker_steps",
            "total_worker_tokens",
            "min_worker_steps",
            "min_worker_tokens",
            "max_worker_retries",
            "worker_max_usd",
        )
        if hasattr(config, name)
    }
    triage = getattr(config, "triage", None)
    if triage is not None:
        fields["triage_max_model_calls"] = getattr(triage, "max_model_calls", None)
        fields["triage_max_concerns"] = getattr(triage, "max_concerns", None)
    digest = hashlib.sha256(
        json.dumps(fields, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "orchestrator_config_id": digest,
        "total_worker_steps": fields.get("total_worker_steps"),
        "total_worker_tokens": fields.get("total_worker_tokens"),
    }


def _single_agent_baseline(
    session: Session, baseline: Sequence[SingleAgentRun]
) -> tuple[float, float, int, bool] | None:
    """``(tokens, usd, findings, cost_is_lower_bound)`` for the comparison arm.

    Prefers runs from this invocation. Falls back to replaying the ``phase_a``
    sink for the arm that shares the Phase B configuration -- which is the whole
    point of an append-only, config-hash-keyed sink: a Phase B invocation that
    follows a separate Phase A run must be able to recover the baseline without
    paying for it twice, and must recover it *by hash* so it cannot accidentally
    compare against a different configuration.

    Returns ``None`` rather than a zero when no baseline exists. "We did not
    measure this" and "it was zero" are different statements.
    """
    if baseline:
        cost = cost_of(baseline)
        return (
            float(cost.input_tokens + cost.output_tokens),
            cost.total_usd,
            sum(len(r.findings) for r in baseline),
            cost.is_lower_bound,
        )

    wanted = session.config(context_ceiling=AB_CEILING, arm=f"ceiling_{AB_CEILING}",
                            descriptions="v2", broken_port="").config_hash
    for record in session.sink("phase_a").read().records:
        if record.config_hash != wanted:
            continue
        findings = record.metric("findings_total")
        if findings is None or findings.value is None:
            continue
        return (
            float(record.cost.input_tokens + record.cost.output_tokens),
            record.cost.total_usd,
            int(findings.value),
            record.cost.is_lower_bound,
        )
    session.not_measured.append(
        "single-agent vs orchestrated cost comparison -- no Phase A run under the "
        f"config hash Phase B shares ({wanted}) was found in the sink"
    )
    return None


def phase_b(session: Session, baseline: Sequence[SingleAgentRun]) -> dict[str, Any]:
    """Worker counts, per-worker context share, and cost per finding, orchestrated.

    Imported lazily so that a Phase-A-only invocation does not pull in the
    orchestrator at all -- and so that a repo where the orchestrator is mid-edit
    still runs Phase A.
    """
    from harness.orchestrator import (
        ConcatSynthesis,
        EventKind,
        Orchestrator,
        OrchestratorConfig,
        ScopedWorkerAdapter,
    )
    from harness.worker import Worker, manuscript_tokens

    # Constructed once and passed explicitly rather than left to the default, so
    # that the object hashed into the config row is provably the object that ran.
    orch_config = OrchestratorConfig()
    print("\n== Phase B: orchestrated runs ==", flush=True)
    print(
        f"  orchestrator pool: {orch_config.total_worker_steps} steps / "
        f"{orch_config.total_worker_tokens} tokens",
        flush=True,
    )
    out: dict[str, Any] = {"orchestrations": []}
    if not session.afford(2.50, "Phase B (orchestrated runs)"):
        return out

    rows: list[dict[str, Any]] = []
    # Replicated per manuscript because triage is a model call with no seed and
    # no temperature control: the worker-count "distribution" is a distribution
    # over (manuscript, replay), and reporting it over manuscripts alone would
    # attribute run-to-run variance to the corpus.
    reps = max(1, session.replicates // 3)
    plan_pairs: list[tuple[str, int]] = [
        (draft_id, rep) for draft_id in session.drafts for rep in range(reps)
    ]
    for draft_id, _rep in plan_pairs:
        worker = Worker(session.domain, draft_id, session.model, counter=session.counter)
        orchestrator = Orchestrator(
            domain=session.domain,
            worker=ScopedWorkerAdapter(worker),
            synthesis=ConcatSynthesis(),
            config=orch_config,
            model=session.model,
        )
        try:
            orchestration = orchestrator.run(draft_id)
        except BudgetExceeded as exc:
            session.not_measured.append(f"Phase B on {draft_id} -- ceiling reached: {exc}")
            break
        full = manuscript_tokens(session.domain, draft_id, session.counter)
        # Which supply bound the worker count is not a field on ``Plan``; the
        # orchestrator records it as the *subject* of its CAPACITY_BOUND event,
        # which is the log this repo's house rules say to read it from.
        bound = orchestration.plan.events
        bound_by = next(
            (e.subject for e in bound if e.kind is EventKind.CAPACITY_BOUND), "unrecorded"
        )
        rows.append(
            {
                "draft_id": draft_id,
                "worker_count": orchestration.plan.worker_count,
                "bound_by": bound_by,
                "mean_context_share": orchestration.plan.mean_context_share,
                "findings": len(orchestration.critique.findings),
                "isolation_ratios": [
                    r.isolation_ratio for r in orchestration.results if r.isolation_ratio
                ],
                "usage": orchestration.usage,
                "attempts": orchestration.attempt_count,
                "manuscript_tokens": full,
                "statuses": [r.status for r in orchestration.results],
                # The diagnostic for a zero-finding orchestration. Without it,
                # "0 findings" cannot be told apart from "workers failed",
                # "workers were cut off", and "workers looked and found
                # nothing" -- three outcomes with three different fixes.
                "worker_steps": [r.steps for r in orchestration.results],
                "budget_steps": [a.budget.max_steps for a in orchestration.plan.assignments],
                "worker_findings": [len(r.findings) for r in orchestration.results],
            }
        )
        print(
            f"  [phase_b] {draft_id}: {rows[-1]['worker_count']} worker(s) "
            f"(bound by {rows[-1]['bound_by']}), {rows[-1]['findings']} finding(s), "
            f"${session.guard.spent_usd:.4f} spent",
            flush=True,
        )

    if not rows:
        return out

    counts = [r["worker_count"] for r in rows]
    ratios = [x for r in rows for x in r["isolation_ratios"]]
    findings_total = sum(r["findings"] for r in rows)
    cost = cost_from_usages([r["usage"] for r in rows])
    tokens = cost.input_tokens + cost.output_tokens

    metrics = [
        Metric("worker_count_mean", statistics.fmean(counts), len(counts), "workers"),
        Metric(
            "worker_count_stdev",
            statistics.stdev(counts) if len(counts) > 1 else None,
            len(counts),
            "workers",
        ),
        Metric("worker_count_min", float(min(counts)), len(counts), "workers"),
        Metric("worker_count_max", float(max(counts)), len(counts), "workers"),
        Metric(
            "isolation_ratio_mean",
            statistics.fmean(ratios) if ratios else None,
            len(ratios),
        ),
        Metric("isolation_ratio_min", min(ratios) if ratios else None, len(ratios)),
        Metric("isolation_ratio_max", max(ratios) if ratios else None, len(ratios)),
        # The plan's section-count share is a *prediction* made before any text
        # was read; ``isolation_ratio`` is the measured token share. Both are
        # published because a prediction that stops tracking its measurement is
        # a bug worth seeing, and collapsing them hides it.
        Metric(
            "planned_context_share_mean",
            statistics.fmean([r["mean_context_share"] for r in rows]),
            len(rows),
        ),
        Metric("findings_total", float(findings_total), len(rows)),
        Metric(
            "tokens_per_finding",
            tokens / findings_total if findings_total else None,
            findings_total,
            "tokens",
        ),
        Metric(
            "cost_per_finding",
            cost.total_usd / findings_total if findings_total else None,
            findings_total,
            "usd",
            cost.is_lower_bound,
        ),
    ]

    # Worker-status distribution. ``n`` is workers, not orchestrations: a status
    # is a property of a worker and reporting it over orchestrations would
    # divide by the wrong denominator.
    statuses = [s for r in rows for s in r["statuses"]]
    counts: dict[str, int] = {}
    for status in statuses:
        counts[status] = counts.get(status, 0) + 1
    for status in sorted(counts):
        metrics.append(
            Metric(f"worker_status:{status}", counts[status] / len(statuses), len(statuses))
        )
    worker_steps = [s for r in rows for s in r["worker_steps"]]
    budget_steps = [s for r in rows for s in r["budget_steps"]]
    metrics.extend(
        [
            Metric(
                "worker_steps_mean",
                statistics.fmean(worker_steps) if worker_steps else None,
                len(worker_steps),
                "steps",
            ),
            Metric(
                "worker_step_budget_mean",
                statistics.fmean(budget_steps) if budget_steps else None,
                len(budget_steps),
                "steps",
            ),
            Metric(
                "workers_producing_a_finding",
                sum(1 for r in rows for f in r["worker_findings"] if f) / len(worker_steps)
                if worker_steps
                else None,
                len(worker_steps),
            ),
        ]
    )

    base = _single_agent_baseline(session, baseline)
    if base is not None:
        base_tokens, base_usd, base_findings, base_lower = base
        metrics.extend(
            [
                Metric(
                    "single_agent_tokens_per_finding",
                    base_tokens / base_findings if base_findings else None,
                    base_findings,
                    "tokens",
                ),
                Metric(
                    "single_agent_cost_per_finding",
                    base_usd / base_findings if base_findings else None,
                    base_findings,
                    "usd",
                    base_lower,
                ),
            ]
        )

    # The worker's system prompt belongs in the Phase B hash for the same reason
    # PROMPT_VERSION belongs in the Phase A hash: it changes what is measured.
    # It is hashed from the live module rather than declared as a version string
    # because nobody remembers to bump a version string -- and this exact miss
    # already happened once. Commit 746eb62 rewrote the worker prompt to ask for
    # a groundable QUOTE line, which changes findings-per-worker; the Phase B row
    # committed alongside this file was measured under the previous prompt
    # (`6b4c1fa08fec8816`) and predates this field.
    from harness import worker as _worker_module

    worker_prompt_id = hashlib.sha256(
        getattr(_worker_module, "_SYSTEM", "").encode("utf-8")
    ).hexdigest()[:16]
    config = session.config(
        context_ceiling=0,
        arm="orchestrated",
        phase="B",
        worker_prompt_id=worker_prompt_id,
        **orchestrator_identity(orch_config),
    )
    session.record("phase_b", f"orchestrated-n{len(rows)}", config, metrics, cost)
    out["orchestrations"] = rows
    out["metrics"] = metrics
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# The matched comparison
# ---------------------------------------------------------------------------


def phase_matched(session: Session) -> dict[str, Any]:
    """Single agent vs orchestrated, made comparable on purpose.

    The Phase B row and the Phase A single-agent row cannot be divided into each
    other, and the reason is not fixable by arithmetic:

    - **different denominators.** ``single_agent_v1`` never asks for a quote, so
      its findings are 0% quote-carrying and have no measurable fabrication rate.
      The orchestrated findings are ~99% quote-carrying with a measured one. One
      is checkable and one is not, and $/finding treats them as the same unit.
    - **different prompts**, ``single_agent_v1`` against the worker prompt.
    - **different sessions**, so different prefix-cache warmth -- which section
      3.8 of the write-up shows can invert a dollar ordering on its own.
    - **different config hashes on several axes at once**, which is the case
      ``eval/report.py`` deliberately makes hard to difference.

    So this arm runs both sides **in one process, on the same manuscripts, with
    the same quote-asking format and the same parser**, and reports the primary
    comparison in *tokens* per finding because tokens are cache-invariant and
    dollars are not. Both sides also get the same ``anchor.verify`` fabrication
    check, so a yield advantage bought by inventing quotes cannot hide.

    It does not remove every confound. The single agent is unscoped and the
    workers are scoped; the two prompts still differ in the sentences that are
    about scope. Those are properties of the thing being compared, not of the
    measurement.
    """
    from harness.orchestrator import (
        ConcatSynthesis,
        Orchestrator,
        OrchestratorConfig,
        ScopedWorkerAdapter,
    )
    from harness.worker import Worker

    print("\n== Matched: single agent vs orchestrated, same session ==", flush=True)
    out: dict[str, Any] = {}
    reps = max(1, session.replicates // 2)
    if not session.afford(0.06 * len(session.drafts) * reps + 1.20, "matched comparison"):
        return out

    orch_config = OrchestratorConfig()

    # -- single agent, quote-asking -----------------------------------------
    runs: list[SingleAgentRun] = []
    for draft_id in session.drafts:
        for rep in range(reps):
            try:
                runs.append(
                    single_agent_run(
                        model=session.model,
                        domain=session.domain,
                        draft_id=draft_id,
                        descriptions="v2",
                        context_ceiling=AB_CEILING,
                        max_steps=session.max_steps,
                        counter=session.counter,
                        system_prompt=SINGLE_AGENT_SYSTEM_QUOTE,
                        run_id=f"matched-single-{draft_id}-r{rep}-{uuid.uuid4().hex[:6]}",
                    )
                )
            except BudgetExceeded as exc:
                session.not_measured.append(f"matched single-agent arm -- ceiling: {exc}")
                break
            r = runs[-1]
            print(
                f"  [matched/single] {draft_id} r{rep}: {len(r.quote_pairs)} finding(s), "
                f"{sum(1 for _, q in r.quote_pairs if q)} quoted, "
                f"${session.guard.spent_usd:.4f}",
                flush=True,
            )

    single_pairs = [(r.draft_id, p) for r in runs for p in r.quote_pairs]
    single_offered = 0
    single_failed = 0
    for draft_id in {d for d, _ in single_pairs}:
        o, f = verify_quotes(
            session.domain, draft_id, [p for d, p in single_pairs if d == draft_id]
        )
        single_offered += o
        single_failed += f
    single_cost = cost_of(runs)
    single_tokens = single_cost.input_tokens + single_cost.output_tokens
    single_findings = len(single_pairs)

    single_metrics = [
        Metric("findings_total", float(single_findings), len(runs)),
        Metric(
            "findings_per_run_mean",
            single_findings / len(runs) if runs else None,
            len(runs),
        ),
        Metric(
            "tokens_per_finding",
            single_tokens / single_findings if single_findings else None,
            single_findings,
            "tokens",
        ),
        Metric(
            "cost_per_finding",
            single_cost.total_usd / single_findings if single_findings else None,
            single_findings,
            "usd",
            single_cost.is_lower_bound,
        ),
        Metric(
            "quote_carrying_rate",
            single_offered / single_findings if single_findings else None,
            single_findings,
        ),
        Metric(
            "unverified_quote_rate",
            single_failed / single_offered if single_offered else None,
            single_offered,
        ),
        Metric(
            "cache_hit_rate",
            single_cost.cached_input_tokens / single_cost.input_tokens
            if single_cost.input_tokens
            else None,
            single_cost.calls,
        ),
    ]
    single_config = session.config(
        context_ceiling=AB_CEILING,
        arm="matched_single_agent",
        descriptions="v2",
        broken_port="",
        prompt_variant=PROMPT_VERSION_QUOTE,
    )
    session.record(
        "matched", f"matched-single-n{len(runs)}", single_config, single_metrics, single_cost
    )
    session.write_traces("matched", runs, single_config.config_hash)

    # -- orchestrated --------------------------------------------------------
    rows: list[dict[str, Any]] = []
    for draft_id in session.drafts:
        for rep in range(reps):
            worker = Worker(session.domain, draft_id, session.model, counter=session.counter)
            orchestrator = Orchestrator(
                domain=session.domain,
                worker=ScopedWorkerAdapter(worker),
                synthesis=ConcatSynthesis(),
                config=orch_config,
                model=session.model,
            )
            try:
                orch = orchestrator.run(draft_id)
            except BudgetExceeded as exc:
                session.not_measured.append(f"matched orchestrated arm -- ceiling: {exc}")
                break
            quotes = [(f.text, getattr(f, "quote", None)) for f in orch.critique.findings]
            offered, failed = verify_quotes(session.domain, draft_id, quotes)
            rows.append(
                {
                    "draft_id": draft_id,
                    "findings": len(quotes),
                    "offered": offered,
                    "failed": failed,
                    "usage": orch.usage,
                    "workers": orch.plan.worker_count,
                }
            )
            print(
                f"  [matched/orch] {draft_id} r{rep}: {rows[-1]['workers']} worker(s), "
                f"{len(quotes)} finding(s), {offered} quoted, "
                f"${session.guard.spent_usd:.4f}",
                flush=True,
            )

    if not rows:
        return out
    orch_cost = cost_from_usages([r["usage"] for r in rows])
    orch_tokens = orch_cost.input_tokens + orch_cost.output_tokens
    orch_findings = sum(r["findings"] for r in rows)
    orch_offered = sum(r["offered"] for r in rows)
    orch_failed = sum(r["failed"] for r in rows)

    orch_metrics = [
        Metric("findings_total", float(orch_findings), len(rows)),
        Metric(
            "findings_per_run_mean", orch_findings / len(rows) if rows else None, len(rows)
        ),
        Metric(
            "tokens_per_finding",
            orch_tokens / orch_findings if orch_findings else None,
            orch_findings,
            "tokens",
        ),
        Metric(
            "cost_per_finding",
            orch_cost.total_usd / orch_findings if orch_findings else None,
            orch_findings,
            "usd",
            orch_cost.is_lower_bound,
        ),
        Metric(
            "quote_carrying_rate",
            orch_offered / orch_findings if orch_findings else None,
            orch_findings,
        ),
        Metric(
            "unverified_quote_rate",
            orch_failed / orch_offered if orch_offered else None,
            orch_offered,
        ),
        Metric(
            "cache_hit_rate",
            orch_cost.cached_input_tokens / orch_cost.input_tokens
            if orch_cost.input_tokens
            else None,
            orch_cost.calls,
        ),
        Metric(
            "worker_count_mean",
            statistics.fmean([r["workers"] for r in rows]),
            len(rows),
            "workers",
        ),
    ]
    orch_config_row = session.config(
        context_ceiling=0,
        arm="matched_orchestrated",
        phase="B",
        worker_prompt_id=hashlib.sha256(
            __import__("harness.worker", fromlist=["x"])._SYSTEM.encode("utf-8")
        ).hexdigest()[:16],
        **orchestrator_identity(orch_config),
    )
    session.record(
        "matched", f"matched-orch-n{len(rows)}", orch_config_row, orch_metrics, orch_cost
    )

    out["single"] = {
        "runs": len(runs),
        "findings": single_findings,
        "tokens": single_tokens,
        "usd": single_cost.total_usd,
        "offered": single_offered,
        "failed": single_failed,
    }
    out["orchestrated"] = {
        "runs": len(rows),
        "findings": orch_findings,
        "tokens": orch_tokens,
        "usd": orch_cost.total_usd,
        "offered": orch_offered,
        "failed": orch_failed,
    }
    print(
        f"\n  matched result: single {single_tokens / max(1, single_findings):,.0f} tok/finding "
        f"vs orchestrated {orch_tokens / max(1, orch_findings):,.0f} tok/finding",
        flush=True,
    )
    return out


def _read_api_key(explicit: str | None) -> str:
    """Environment first, then the companion project's ``.env``.

    The key is never echoed, never written to a sink, and never placed in a
    config hash. It is read into a local and handed straight to the client.
    """
    if explicit:
        return explicit
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    env_file = os.environ.get("NOESIS_ENV")
    if not env_file and os.environ.get("NOESIS_PATH"):
        env_file = str(Path(os.environ["NOESIS_PATH"]) / "services" / "backend" / ".env")
    env_path = Path(env_file) if env_file else None
    if env_path is not None and env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("OPENAI_API_KEY="):
                return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit(
        "no OPENAI_API_KEY in the environment and none found in the .env; "
        "pass --dry-run to exercise the pipeline for $0.00"
    )


def build_session(args: argparse.Namespace) -> Session:
    counter = TokenCounter()
    domain = build_domain()
    drafts_for_labels = tuple(args.drafts or FIXTURE_DRAFT_IDS)
    snapshot = load_fixture_labels(drafts_for_labels)
    if snapshot.n == 0:
        raise SystemExit(
            "the label snapshot is empty; refusing to run. Every recall-shaped "
            "number would be computed against a zero denominator and the config "
            "hash would carry the snapshot id of the empty set."
        )
    guard = SpendGuard(max_usd=args.max_usd, max_calls=args.max_calls)
    if args.dry_run:
        model: Any = RehearsalModel()
    else:
        model = OpenAIModel(
            model=args.model,
            api_key=_read_api_key(args.api_key),
            guard=guard,
            max_completion_tokens=args.max_completion_tokens,
        )
    drafts = tuple(args.drafts or FIXTURE_DRAFT_IDS)
    return Session(
        model=model,
        guard=guard,
        counter=counter,
        snapshot=snapshot,
        domain=domain,
        results_dir=Path(args.results_dir),
        label_snapshot_id=snapshot.snapshot_id,
        bundle_id=bundle_fingerprint(domain, drafts),
        dry_run=args.dry_run,
        replicates=args.replicates,
        max_steps=args.max_steps,
        drafts=drafts,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="scripted model, $0.00")
    parser.add_argument("--model", default="gpt-5.2")
    parser.add_argument("--max-usd", type=float, default=14.00)
    parser.add_argument("--max-calls", type=int, default=4000)
    parser.add_argument("--max-completion-tokens", type=int, default=2000)
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--drafts", nargs="*", default=None)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--phases", default="ab", choices=["a", "b", "ab", "m", "abm"])
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args(argv)

    session = build_session(args)
    print(
        f"model={session.model.name} adapter={session.domain.name} "
        f"tokenizer={session.counter.backend} drafts={len(session.drafts)} "
        f"bundle={session.bundle_id} labels={session.label_snapshot_id} "
        f"ceiling=${session.guard.max_usd:.2f}",
        flush=True,
    )

    arms: dict[str, list[SingleAgentRun]] = {}
    if "a" in args.phases:
        arms = phase_a(session)
    if "b" in args.phases:
        phase_b(session, arms.get(f"ceiling_{AB_CEILING}", []))
    if "m" in args.phases:
        phase_matched(session)
    else:
        session.not_measured.append("Phase B -- not requested on this invocation")

    print(f"\nspend: ${session.guard.spent_usd:.4f} over {session.guard.calls} call(s)")
    print(f"traces written: {session.traces_written}")
    for line in session.not_measured:
        print(f"NOT MEASURED: {line}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
