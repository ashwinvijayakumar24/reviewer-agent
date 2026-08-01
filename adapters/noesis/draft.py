"""Paginated access to a really-parsed manuscript.

The pagination here is not *equivalent* to the fixture adapter's, it is
**literally the same code**: ``NoesisDraft`` subclasses ``FixtureDraft`` and
replaces only where the ``Manuscript`` objects come from. Every method the port
exposes -- ``profile``, ``list_sections``, ``get_section`` -- is inherited
unchanged.

That is worth the small oddity of a subclass, because the alternative is worse.
A benchmark that differences an agent against a DAG attributes whatever it
finds to the thing under test; if the two Domains paginated at 1,500 and 1,600
characters, the agent would take a different number of steps to read the same
section and the difference would land in the result. Copying ``PAGE_CHARS`` into
this module would make that a claim that holds until somebody edits one of the
two constants. Inheriting makes it a fact that cannot drift, and
``tests/test_noesis_adapter.py`` asserts the identity anyway.

What genuinely differs from the fixture adapter, all of it in the *data* rather
than the paging:

- **Sections come from GROBID, not from a font-size heuristic.** GROBID finds
  subsections; the fixture bundle is top-level only. ``10eQ4Cfh8p`` has 8
  sections in the bundle and 14 here (13 body divisions plus the abstract).
  More sections means more, smaller pages and a longer ``list_sections``.
- **No ``REFERENCES`` section.** GROBID returns references as structured
  records, so the bibliography is not a pageable section here and is one in the
  bundle. A model that reads ``REFERENCES`` under the fixture adapter gets a
  ``ToolError`` under this one.
- **``reference_count`` is exact** (a count of parsed reference records) rather
  than a regex over 4-digit years.
- **GROBID mis-detects the occasional heading.** ``.E do`` appeared as a
  203-character division on ``10eQ4Cfh8p``. Real headings are wrong here in a
  different way than they are wrong in the bundle, not in fewer ways.
- **``extra["review_unit_count"]`` is 0**, because this adapter does not carry
  the labels. See ``parse._from_payload``.

Direction of effect for each of these is in ``COMPARABILITY.md``.
"""

from __future__ import annotations

from adapters.fixture.bundle import Manuscript
from adapters.fixture.draft import CHARS_PER_TOKEN, PAGE_CHARS, FixtureDraft

from . import parse

__all__ = ["CHARS_PER_TOKEN", "PAGE_CHARS", "NoesisDraft"]


class NoesisDraft(FixtureDraft):
    """``DraftPort`` over manuscripts parsed by Noesis's production parser.

    ``manuscripts`` may be passed pre-parsed. That is not an optimisation knob:
    one GROBID pass took 53 s on this host, and ``AnchorPort`` needs the same
    text, so ``build_domain`` parses once and hands the result to both ports.
    Parsing twice would put two minutes of wall clock into constructing a
    ``Domain`` whose latency this repo intends to measure.
    """

    def __init__(
        self,
        draft_ids: list[str],
        *,
        manuscripts: dict[str, Manuscript] | None = None,
    ) -> None:
        # FixtureDraft.__init__ is deliberately not called: it loads from the
        # committed bundle, which is the one thing this class replaces. The
        # attribute contract it establishes -- ``self._manuscripts`` keyed by
        # draft id -- is what the inherited methods read, and is honoured here.
        self._manuscripts: dict[str, Manuscript] = dict(manuscripts or {})
        for draft_id in draft_ids:
            if draft_id not in self._manuscripts:
                self._manuscripts[draft_id] = parse.load(draft_id)

    @property
    def manuscripts(self) -> dict[str, Manuscript]:
        """The parsed manuscripts, so ``AnchorPort`` can share the parse."""
        return self._manuscripts
