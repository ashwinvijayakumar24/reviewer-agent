"""The boundary between this harness and any domain it critiques.

Everything the agent can do to the outside world passes through one of the
Protocols below. Nothing else in ``harness/`` imports a domain module, and no
Protocol here mentions Noesis, pgvector, OpenAI or LangGraph by name. That is
the whole decoupling story:

    ``adapters/fixture``  ships in this repo, needs nothing, and is what the
                          test suite and the demo run against. A fresh clone on
                          a machine with no Noesis checkout is fully green.

    ``adapters/noesis``   implements the same Protocols against a real Noesis
                          checkout found via ``NOESIS_PATH``. It is the only
                          place a Noesis import is allowed to appear, and it is
                          optional at import time.

The payoff is not tidiness. It is that the head-to-head benchmark against the
Noesis DAG and the standalone story are the *same* code path with a different
adapter bound, so the comparison is not confounded by the harness behaving
differently in the two settings.

Design rules these Protocols encode, each of which is measured later:

- **Token-efficient responses.** Every return type is a small dataclass, never
  a raw blob. ``SearchHit.text`` is trimmed by the adapter, not the caller.
- **Pagination is mandatory, not optional.** ``DraftPort.get_section`` takes a
  page. The model must choose what to read; that choice is the thing being
  studied, and it is also what forces context compaction to actually fire.
- **Natural-language identifiers over opaque UUIDs.** Sections are addressed by
  title. A model can guess ``"Experiments"``; it cannot guess a UUID.
- **Errors are prompts, not stack traces.** Adapters raise ``ToolError`` with
  text written to be read by a model deciding what to do next.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence, runtime_checkable


class ToolError(Exception):
    """A failure the model is expected to read and adapt to.

    The message is part of the interface. It is shown to the model verbatim, so
    it says what went wrong *and* what a reasonable next action would be. A
    stack trace teaches the model nothing and burns context; a sentence like
    "no section titled 'Methodology'; available titles are ... " lets it
    recover in one step.

    ``retryable`` distinguishes "this call was malformed, try a different one"
    from "this capability is down, stop trying". The loop uses it; the model
    sees only the message.
    """

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


# ---------------------------------------------------------------------------
# Return types -- deliberately small
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchHit:
    """One retrieved chunk, already trimmed.

    ``doc_id`` is a human-meaningful stem (``"petar_2017_graph_attention_networks"``),
    not a UUID, so the model can reason about what it has already seen without
    a lookup table.
    """

    doc_id: str
    text: str
    score: float
    section: str | None = None


@dataclass(frozen=True)
class SectionPage:
    """One page of one manuscript section.

    ``has_more`` exists so the model can decide whether reading on is worth a
    step. Returning the whole section would remove that decision, which is
    precisely the decision under study.
    """

    title: str
    page: int
    total_pages: int
    text: str

    @property
    def has_more(self) -> bool:
        return self.page < self.total_pages


@dataclass(frozen=True)
class AnchorResult:
    """Whether a quote appears verbatim in the manuscript.

    ``matched_text`` is populated on a near-miss so the model can correct a
    slightly-wrong quote rather than abandoning the claim. A bare ``False``
    would make the cheapest, highest-frequency tool the least informative one.
    """

    quote: str
    verified: bool
    section: str | None = None
    matched_text: str | None = None


@dataclass(frozen=True)
class CitationVerdict:
    """Whether a reference supports a claim.

    The expensive tool. ``cost_usd`` is returned rather than inferred so that
    "tokens and dollars per finding" is measured at the call site instead of
    reconstructed afterwards, which is how the Noesis matcher's spend went
    unaccounted for.
    """

    claim: str
    reference_id: str
    supports: bool
    confidence: float
    rationale: str
    cost_usd: float = 0.0


@dataclass(frozen=True)
class ArtifactRef:
    """A written review artifact. Phase B.5 only."""

    artifact_id: str
    draft_id: str
    kind: str


@dataclass(frozen=True)
class ManuscriptProfile:
    """The cheap read the orchestrator triages from, before spending anything.

    Phase B decides worker count from this. It must be obtainable without an
    LLM call, or the "runtime-decided worker count" claim starts by burning the
    budget it is supposed to allocate.
    """

    draft_id: str
    title: str
    section_titles: Sequence[str]
    total_tokens: int
    has_figures: bool = False
    has_tables: bool = False
    reference_count: int = 0
    section_pages: Mapping[str, int] = field(default_factory=dict)
    """How many ``DraftPort.get_section`` pages each section costs to read.

    Keyed by the same title ``get_section`` takes, valued in the adapter's own
    page size -- ``ceil(len(text) / PAGE_CHARS)``, the identical arithmetic
    ``get_section`` uses to compute ``total_pages``. Not a byte count and not a
    token count: the unit is the one the reader spends steps in, so a planner
    can say "this scope is 14 reads" without converting through anything.

    **A size is not text.** The orchestrator is forbidden -- by design and by
    ``StubDraft.get_section`` in ``tests/test_orchestrator.py`` -- from reading
    the manuscript, and this field does not relax that: a page count is
    structure, on exactly the same footing as ``section_titles`` and
    ``total_tokens``, which have always been here. It exists because step
    allocation that is blind to how much text a scope contains funds a worker
    that cannot finish reading, which measured out as 29 of 30 workers producing
    nothing (``docs/WORKER_YIELD.md``).

    Empty is a legal value and means "this adapter does not know", not "every
    section is zero pages". Consumers must treat an absent key as unknown and
    fall back, never as free.
    """

    extra: dict[str, object] = field(default_factory=dict)

    @property
    def total_pages(self) -> int:
        """Pages across the whole manuscript, or 0 when sizes are unknown."""
        return sum(self.section_pages.values())

    def pages_for(self, titles: Sequence[str]) -> int:
        """Pages in a scope. Unknown titles contribute 0, so a caller that
        cares about the difference must check ``section_pages`` itself."""
        return sum(int(self.section_pages.get(t, 0)) for t in titles)


# ---------------------------------------------------------------------------
# Ports
# ---------------------------------------------------------------------------


@runtime_checkable
class SearchPort(Protocol):
    """Literature retrieval over an indexed corpus."""

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Return at most ``k`` trimmed chunks, best first.

        An empty list is a valid answer and must not raise -- "nothing found"
        is information the model needs, and turning it into an exception would
        make the no-result path indistinguishable from a broken tool.
        """
        ...


@runtime_checkable
class DraftPort(Protocol):
    """Paginated access to the manuscript under review."""

    def profile(self, draft_id: str) -> ManuscriptProfile:
        """Cheap structural summary. No LLM call."""
        ...

    def list_sections(self, draft_id: str) -> list[str]:
        """Section titles, in document order."""
        ...

    def get_section(self, draft_id: str, title: str, page: int = 1) -> SectionPage:
        """One page of one section.

        Raises ``ToolError`` naming the available titles when ``title`` does not
        match, and when ``page`` is out of range.
        """
        ...


@runtime_checkable
class AnchorPort(Protocol):
    """Verbatim grounding check. Cheap, high-frequency, no model call."""

    def verify(self, draft_id: str, quote: str) -> AnchorResult:
        ...


@runtime_checkable
class CitationPort(Protocol):
    """Claim-versus-reference judgment. Expensive; the model must ration it."""

    def check(self, claim: str, reference_id: str) -> CitationVerdict:
        ...


@runtime_checkable
class ArtifactPort(Protocol):
    """The only side-effecting capability. Phase B.5.

    Writes review *artifacts*. It cannot write the manuscript, by construction
    and not by policy -- there is no method here that would let it.
    """

    def write(self, draft_id: str, kind: str, body: str, *, actor: str) -> ArtifactRef:
        """Persist an artifact.

        ``actor`` is required so authorization is per-resource rather than a
        boolean allowlist: the implementation must establish that ``actor`` owns
        ``draft_id``. Raises ``ToolError(retryable=False)`` when it does not.
        """
        ...


@dataclass(frozen=True)
class Domain:
    """The full set of capabilities a run is bound to.

    Constructed once and passed down. ``artifacts`` is ``None`` for Phase A and
    Phase B, which is what makes "the agent could not act" a structural fact
    about those phases rather than a claim about its behaviour.
    """

    search: SearchPort
    draft: DraftPort
    anchor: AnchorPort
    citation: CitationPort
    artifacts: ArtifactPort | None = None

    name: str = "unnamed"
    """Recorded in every result row, so a benchmark can never silently mix
    fixture-backed and Noesis-backed runs."""
