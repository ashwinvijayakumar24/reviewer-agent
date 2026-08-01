"""``draft.list_sections`` and ``draft.get_section`` -- the manuscript reader.

Pagination is the point, and it is worth being explicit about why a tool layer
would ever *withhold* data it already has in memory.

``DraftPort.get_section`` pages because the read/don't-read decision is the
behaviour Phase A measures. An agent handed the whole manuscript in one call has
made no decisions, so its trajectory says nothing about whether tool choice is
worth anything; and its context never grows, so compaction never fires and the
context manager is untested code. Paging turns one manuscript into dozens of
calls, each of which is a decision the trace can score.

That only works if the model can *see* the choice, so both the page position and
the has-more signal are rendered into the response text rather than left to be
inferred from a JSON field the model may not read. The last page says so
explicitly: "no more pages" is what stops a model from paging into an error to
find the end.

Neither tool takes a ``draft_id``. The ``Toolbox`` is bound to exactly one
manuscript at construction, so the id cannot be hallucinated, cannot be varied
mid-run, and does not cost a token in every call. Reviewing a second manuscript
means a second ``Toolbox`` -- which is also what makes a per-manuscript result
row impossible to mix up.
"""

from __future__ import annotations

from harness.ports import Domain
from harness.tools import Param, ToolDescription, ToolSpec

GET_SECTION = "draft.get_section"
LIST_SECTIONS = "draft.list_sections"

GET_SECTION_PARAMS = (
    Param("title", "string", required=True),
    Param("page", "integer", required=False, default=1, minimum=1),
)

LIST_SECTIONS_PARAMS: tuple[Param, ...] = ()


def get_section(domain: Domain, draft_id: str, *, title: str, page: int = 1) -> str:
    """One page of one section, with its position and has-more signal rendered.

    Unknown titles and out-of-range pages are the adapter's ``ToolError`` -- it
    already names the available titles and the valid page range, and rewording
    that here would put the same message in two places and let them drift.
    """
    section = domain.draft.get_section(draft_id, title, page)
    header = (
        f"draft.get_section {section.title!r} -- page {section.page} of "
        f"{section.total_pages}"
    )
    if section.has_more:
        footer = (
            f"MORE: {section.total_pages - section.page} page(s) of this section remain. "
            f'Next: draft.get_section({{"title": {section.title!r}, '
            f'"page": {section.page + 1}}}). Read on only if this page left a '
            f"question open."
        )
    else:
        footer = (
            f"END: page {section.page} of {section.total_pages}; this section is "
            f"complete. Do not request page {section.page + 1}."
        )
    return f"{header}\n{section.text}\n{footer}"


def list_sections(domain: Domain, draft_id: str) -> str:
    """Every section title, in document order. The cheapest orientation call."""
    titles = domain.draft.list_sections(draft_id)
    if not titles:
        # Empty here would be a broken manuscript rather than a legitimate
        # no-result, so it is rendered rather than passed to the loop's empty
        # channel -- the model cannot fix it by trying different arguments.
        return "draft.list_sections -> this draft has no extractable sections."
    lines = [f"draft.list_sections -> {len(titles)} section(s), document order:"]
    lines.extend(f"{index}. {title}" for index, title in enumerate(titles, start=1))
    lines.append(
        'Read one with draft.get_section({"title": "<title above>", "page": 1}). '
        "Titles must match one of the above (case-insensitive); nothing looser resolves."
    )
    return "\n".join(lines)


GET_SECTION_DESCRIPTIONS = {
    "v1": ToolDescription(
        summary=(
            "Return one page of one section of the manuscript under review. "
            "Sections are addressed by title and are paginated."
        ),
        params={
            "title": "The section title, as returned by draft.list_sections.",
            "page": "Which page of the section to return; starts at 1.",
        },
    ),
    "v2": ToolDescription(
        summary=(
            "Read ONE PAGE of one section of the manuscript under review.\n"
            "COST: moderate. No model call, but a page is roughly 375 tokens of "
            "context that you keep paying for on every subsequent turn.\n"
            "USE WHEN: you need the manuscript's own words -- to judge a claim, or "
            "to get a quote exact enough for anchor.verify.\n"
            "DO NOT USE: to read the whole paper front to back. The response tells "
            "you how many pages remain; read on only when this page left a specific "
            "question open. Prior work lives in lit.search, not here.\n"
            "EXAMPLE: draft.get_section({\"title\": \"4 EXPERIMENTS\", \"page\": 1})\n"
            "FAILS BY: rejecting a title that is not in the section list (the error "
            "enumerates the real titles) and rejecting a page past the end (the error "
            "gives the valid range). Both are recoverable in one call."
        ),
        params={
            "title": (
                "Exact section title from draft.list_sections. Case-insensitive, but "
                "not fuzzy: 'Methods' will not resolve to '3 METHOD'."
            ),
            "page": (
                "1-based page within the section, default 1. The response reports "
                "total_pages and whether more remain; do not guess past the end."
            ),
        },
    ),
}

LIST_SECTIONS_DESCRIPTIONS = {
    "v1": ToolDescription(
        summary="List the manuscript's section titles in document order.",
        params={},
    ),
    "v2": ToolDescription(
        summary=(
            "List the section titles of the manuscript under review, in document order.\n"
            "COST: negligible -- a few dozen tokens, no model call.\n"
            "USE WHEN: first, before any draft.get_section call. The titles it returns "
            "are the only strings draft.get_section accepts.\n"
            "DO NOT USE: more than once. The manuscript does not change during a run.\n"
            "EXAMPLE: draft.list_sections({})\n"
            "FAILS BY: not failing. It takes no arguments and always answers."
        ),
        params={},
    ),
}

GET_SECTION_SPEC = ToolSpec(
    name=GET_SECTION,
    params=GET_SECTION_PARAMS,
    handler=get_section,
    descriptions=GET_SECTION_DESCRIPTIONS,
    more_hint=(
        "this page was itself too large for the response cap; the remainder of the "
        "page is unreachable, so work from what is shown or move to the next section"
    ),
)

LIST_SECTIONS_SPEC = ToolSpec(
    name=LIST_SECTIONS,
    params=LIST_SECTIONS_PARAMS,
    handler=list_sections,
    descriptions=LIST_SECTIONS_DESCRIPTIONS,
    more_hint="the section list is longer than the response cap; no narrower call exists",
)
