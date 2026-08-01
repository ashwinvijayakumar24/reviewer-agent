"""``lit.search`` -- retrieval over the reference corpus.

Two design decisions here are load-bearing and neither is about retrieval.

**Empty is a result, not an error.** ``SearchPort.search`` returns ``[]`` when
nothing matches, and this handler passes that ``[]`` straight through instead of
rendering a friendly "no results found" sentence. That looks backwards until you
read ``loop._is_empty``: the loop has a *separate* channel for no-result calls
(``ToolCallRecord.empty``), counts consecutive empties, and terminates a run
that keeps getting nothing. A rendered sentence is a non-empty string, so it
would land in the loop as a normal successful observation and quietly disable
the no-result detector. The model still sees a clear message -- the loop writes
one -- and the harness still gets its measurement.

**``format`` defaults to the cheap arm.** ``brief`` returns an identifier, a
score and a 200-character snippet per hit; ``full`` returns the whole trimmed
chunk. The default is ``brief`` because the common use of a search result is to
decide what to look at next, and that decision needs the identifier far more
than it needs the prose. Making ``full`` the default would spend roughly six
times the tokens on every search to serve the minority of calls that need it.
"""

from __future__ import annotations

from harness.ports import Domain, ToolError
from harness.tools import Param, ToolDescription, ToolSpec

#: Snippet length under ``format="brief"``. Long enough to tell two hits apart,
#: short enough that five of them cost less than one manuscript page.
BRIEF_SNIPPET_CHARS = 200

NAME = "lit.search"

PARAMS = (
    Param("query", "string", required=True),
    Param("k", "integer", required=False, default=5, minimum=1, maximum=20),
    Param("format", "string", required=False, default="brief", enum=("brief", "full")),
)


def search(domain: Domain, draft_id: str, *, query: str, k: int = 5, format: str = "brief"):
    """Run the query and render the hits. Returns ``[]`` on no match, by design."""
    if not query.strip():
        raise ToolError(
            "lit.search argument 'query' is empty. Pass the phrase you want to find, "
            'e.g. lit.search({"query": "sample efficiency in offline RL"}).'
        )

    hits = domain.search.search(query, k)
    if not hits:
        # See the module docstring: the loop owns the no-result message.
        return []

    lines = [f'lit.search "{query}" -> {len(hits)} hit(s) [{format}]']
    for index, hit in enumerate(hits, start=1):
        head = f"{index}. doc_id={hit.doc_id} score={hit.score}"
        if hit.section:
            head += f" section={hit.section!r}"
        lines.append(head)
        text = hit.text if format == "full" else _snippet(hit.text)
        lines.append(f"   {text}")
    lines.append(
        "Pass a doc_id above to cite.check to test whether it supports a specific claim."
    )
    return "\n".join(lines)


def _snippet(text: str) -> str:
    trimmed = " ".join(text.split())
    if len(trimmed) <= BRIEF_SNIPPET_CHARS:
        return trimmed
    return trimmed[:BRIEF_SNIPPET_CHARS].rstrip() + " [...]"


DESCRIPTIONS = {
    "v1": ToolDescription(
        summary=(
            "Search the reference corpus and return the passages that best match "
            "the query, best first."
        ),
        params={
            "query": "What to search for.",
            "k": "How many results to return.",
            "format": "How much of each passage to return: 'brief' or 'full'.",
        },
    ),
    "v2": ToolDescription(
        summary=(
            "Retrieve passages from the REFERENCE CORPUS -- prior work, not the "
            "manuscript under review.\n"
            "COST: cheap. Lexical retrieval, no model call. About 60 tokens per hit "
            "at format='brief', about 350 at format='full'.\n"
            "USE WHEN: you need to know whether prior work exists for a claim the "
            "manuscript makes, or you need a doc_id to hand to cite.check.\n"
            "DO NOT USE: to read the manuscript itself -- that is draft.get_section. "
            "Do not re-issue a query you have already run; the corpus is static and "
            "the same words return the same hits. Rephrase, or move on.\n"
            "EXAMPLE: lit.search({\"query\": \"offline RL sample efficiency\", \"k\": 5})\n"
            "FAILS BY: returning no results when the query is only common words -- "
            "that is an answer, not a fault. k outside 1..20 is rejected."
        ),
        params={
            "query": (
                "Content words describing what you are looking for. A phrase beats a "
                "sentence; stopword-only queries match nothing."
            ),
            "k": (
                "Number of hits, 1..20, default 5. Each additional hit costs tokens; "
                "raise it only after k=5 came back thin."
            ),
            "format": (
                "'brief' (default) gives doc_id, score and a 200-character snippet -- "
                "enough to decide what to look at next. 'full' gives the whole chunk "
                "and costs roughly 6x; ask for it only when you intend to quote."
            ),
        },
    ),
}

SPEC = ToolSpec(
    name=NAME,
    params=PARAMS,
    handler=search,
    descriptions=DESCRIPTIONS,
    more_hint=(
        "re-run lit.search with a smaller k, or with format='brief' if you asked "
        "for 'full'"
    ),
)
