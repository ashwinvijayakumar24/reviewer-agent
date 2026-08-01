"""Paginated manuscript access over the bundled sections.

Pagination is the reason this port exists in the shape it does. Handing the
model a whole section would remove the read/don't-read decision that Phase A is
supposed to measure, and would stop context compaction from ever firing. So
``get_section`` pages, ``SectionPage.has_more`` is honest, and a section that
fits in one page reports ``total_pages == 1`` rather than pretending otherwise.
"""

from __future__ import annotations

import difflib
import math

from harness.ports import ManuscriptProfile, SectionPage, ToolError

from .bundle import Manuscript, load_manuscript

# One page. Roughly 375 tokens at the 4-chars-per-token rule of thumb, which
# keeps a page well inside the 2k-token ceiling the token-efficiency rule sets
# even after the tool-result envelope is added.
PAGE_CHARS = 1500

# Rough conversion for ``ManuscriptProfile.total_tokens``. Deliberately not
# tiktoken: the profile is the *cheap* read the orchestrator triages from, and
# it must not pull a 2 MB vocabulary download onto the standalone path.
CHARS_PER_TOKEN = 4


class FixtureDraft:
    """``DraftPort`` over the committed manuscript bundle."""

    def __init__(self, draft_ids: list[str]) -> None:
        self._manuscripts: dict[str, Manuscript] = {
            draft_id: load_manuscript(draft_id) for draft_id in draft_ids
        }

    # -- DraftPort ---------------------------------------------------------

    def profile(self, draft_id: str) -> ManuscriptProfile:
        """Structural triage, derived from the manuscript and nothing else.

        **No field here may depend on the labels.** ``Manuscript`` carries the
        atomized human review units on the same object, and two label-derived
        fields leaked into this profile in the first version:

        - ``extra["review_unit_count"]`` -- literally the ground-truth finding
          count, so a fixture-backed agent could read how many concerns to look
          for before it had found any;
        - ``extra["decision"]`` -- the ICLR accept/reject outcome, which is the
          reviewers' verdict on the manuscript this agent is being asked to
          judge independently.

        Phase B decides its worker count from this profile and the agent reads
        it before spending anything, so both biased exactly the arm the
        benchmark measures most. Every recall- and findings-shaped number
        measured on fixtures before this was removed is affected.

        The rule that replaces the ad-hoc field list: something belongs here
        only if it is computable from ``sections`` alone. That is enforced
        structurally in ``tests/test_fixture_adapter.py`` by rebuilding the
        profile from a label-stripped manuscript and requiring it to be
        identical -- a standing guard, because this class of leak recurs.

        ``venue`` stays. It is the submission target, not a judgment: it is on
        the manuscript's own front matter and every reviewer knows it.
        """
        manuscript = self._manuscript(draft_id)
        sections = manuscript.addressable_sections
        characters = sum(len(section.text) for section in sections)
        return ManuscriptProfile(
            draft_id=manuscript.draft_id,
            title=manuscript.title,
            section_titles=[section.title for section in sections],
            total_tokens=characters // CHARS_PER_TOKEN,
            # Figure and table *text* survives PDF extraction; the images do
            # not. So these say "the manuscript refers to figures", which is
            # what a triage step actually needs, and not "the figures are
            # available to read". Nothing downstream may treat them as the latter.
            has_figures="figure" in manuscript.full_text.lower(),
            has_tables="table" in manuscript.full_text.lower(),
            reference_count=manuscript.reference_count,
            # Per-section read cost, in this adapter's own pages. Computed with
            # the identical expression ``get_section`` uses for ``total_pages``,
            # so a planner sizing a scope and a worker paging through it are
            # never working from two different numbers. Structure, not text --
            # it says how long a section is, never what it says.
            section_pages={
                section.title: max(1, math.ceil(len(section.text) / PAGE_CHARS))
                for section in sections
            },
            extra={
                "venue": manuscript.venue,
                "section_count": len(sections),
            },
        )

    def list_sections(self, draft_id: str) -> list[str]:
        return [
            section.title for section in self._manuscript(draft_id).addressable_sections
        ]

    def get_section(self, draft_id: str, title: str, page: int = 1) -> SectionPage:
        manuscript = self._manuscript(draft_id)
        section = self._resolve_section(manuscript, title)
        total_pages = max(1, math.ceil(len(section.text) / PAGE_CHARS))

        if not isinstance(page, int) or page < 1 or page > total_pages:
            raise ToolError(
                f"section {section.title!r} has {total_pages} page(s); "
                f"page {page} does not exist. Ask for a page between 1 and {total_pages}."
            )

        start = (page - 1) * PAGE_CHARS
        return SectionPage(
            title=section.title,
            page=page,
            total_pages=total_pages,
            text=section.text[start : start + PAGE_CHARS],
        )

    # -- internals ---------------------------------------------------------

    def _manuscript(self, draft_id: str) -> Manuscript:
        try:
            return self._manuscripts[draft_id]
        except KeyError:
            raise ToolError(
                f"no draft {draft_id!r}. Available drafts: "
                f"{', '.join(sorted(self._manuscripts))}.",
                retryable=False,
            ) from None

    def _resolve_section(self, manuscript: Manuscript, title: str):
        """Exact title, else a case-insensitive match, else a useful error.

        Case-insensitivity is a concession to the data, not to the model: the
        bundled titles are the PDF's own capitalisation ("5 EXPERIMENT"), and
        making a model reproduce shouting is a tax with no information in it.
        Anything looser -- prefix or fuzzy matching -- is refused on purpose,
        because silently resolving "Methods" to "2 METHOD" would hide exactly
        the addressing failures the error-recovery measurement is counting.
        """
        exact = manuscript.section_by_title.get(title)
        if exact is not None:
            return exact
        folded = {t.casefold(): s for t, s in manuscript.section_by_title.items()}
        insensitive = folded.get(title.casefold())
        if insensitive is not None:
            return insensitive

        available = list(manuscript.section_by_title)
        close = difflib.get_close_matches(title, available, n=1, cutoff=0.6)
        suggestion = f" Did you mean {close[0]!r}?" if close else ""
        raise ToolError(
            f"no section titled {title!r} in draft {manuscript.draft_id}."
            f"{suggestion} Available titles, in document order: "
            f"{'; '.join(available)}."
        )
