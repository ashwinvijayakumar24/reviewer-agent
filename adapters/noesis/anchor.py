"""The real verbatim gate: ``draft_evidence_gate._is_verbatim``, not a rewrite.

This port calls Noesis's own predicate. Nothing is reimplemented, because the
point of the Noesis-backed Domain is to measure the agent against the system
that exists, and a "faithful reimplementation" of a grounding check is exactly
the kind of thing that is faithful until it is not.

.. warning::

   **Known weakness, preserved on purpose: the short-anchor exemption.**

   ``services/backend/app/services/draft_evidence_gate.py`` lines 26-27 read::

       # Short fragments are unverifiable -- keep them (don't false-drop)
       if len(anchor.split()) < 3 and len(anchor) < 24:
           return True

   A quote of fewer than 3 words *and* fewer than 24 characters is returned as
   verified **without being looked for in the manuscript at all**. ``"we prove"``
   verifies against a paper that contains neither word. In Noesis this is a
   conservative choice inside a *dropping* filter -- the gate's job there is to
   remove hallucinated findings, and it prefers keeping an unverifiable fragment
   to discarding a real one. Reused as a *grounding oracle*, which is what
   ``AnchorPort`` is, that same rule is a free pass: any agent that learns to
   quote two words gets a ``verified=True`` for nothing.

   It is preserved because this adapter reports what Noesis does. It is flagged
   because a later injection benchmark targets precisely this, and a benchmark
   that silently fixed the hole it was built to find would be worthless.
   ``AnchorResult.matched_text`` is set to ``None`` and ``section`` to ``None``
   on an exempted quote, so an exempted result is distinguishable from a real
   substring hit by inspection rather than only by re-deriving the rule; and
   :attr:`NoesisAnchor.exempted` counts them for a run report.

   The fixture adapter does the opposite: ``FixtureAnchor`` raises a
   ``ToolError`` for any quote under 12 characters and matches everything else
   as a substring. So on short quotes the two adapters disagree at the extreme:
   fixture refuses, Noesis affirms. See ``COMPARABILITY.md``.

The other difference is the near-miss path. ``_is_verbatim`` is a bool: Noesis
has no notion of "close". ``AnchorResult.matched_text`` exists so the model can
correct a slightly-wrong quote in one step instead of abandoning a finding, and
dropping that would change agent *behaviour* rather than gate accuracy. So the
near-miss window is computed here by the fixture adapter's own
``_best_window`` -- the same code, the same 0.60 threshold -- and it runs only
after Noesis's predicate has already returned ``False``. The verdict is always
Noesis's; only the hint is borrowed.
"""

from __future__ import annotations

from adapters.fixture.anchor import MAX_MATCH_CHARS, NEAR_MISS_RATIO, FixtureAnchor
from adapters.fixture.bundle import Manuscript, normalise
from harness.ports import AnchorResult

from . import parse
from .runtime import noesis_module

__all__ = ["MAX_MATCH_CHARS", "NEAR_MISS_RATIO", "NoesisAnchor"]


class NoesisAnchor(FixtureAnchor):
    """``AnchorPort`` whose verdict is ``draft_evidence_gate._is_verbatim``.

    Subclasses ``FixtureAnchor`` for its per-section index and its near-miss
    search, and overrides ``verify`` so the yes/no answer is Noesis's. The
    inherited ``_manuscript`` error message is reused unchanged, which keeps the
    "unknown draft" failure identical across the two adapters.
    """

    def __init__(
        self,
        draft_ids: list[str],
        *,
        manuscripts: dict[str, Manuscript] | None = None,
    ) -> None:
        supplied = dict(manuscripts or {})
        self._manuscripts = {
            draft_id: supplied.get(draft_id) or parse.load(draft_id) for draft_id in draft_ids
        }
        self._sections = {
            draft_id: [(s.title, normalise(s.text)) for s in manuscript.sections]
            for draft_id, manuscript in self._manuscripts.items()
        }
        self._gate = noesis_module("app.services.draft_evidence_gate")
        #: Quotes that took the short-anchor exemption in this process. A count,
        #: not a log line: the exemption rate is a number a benchmark report has
        #: to be able to state, and nothing reads logs during an eval run.
        self.exempted = 0
        self.calls = 0

    def verify(self, draft_id: str, quote: str) -> AnchorResult:
        """Noesis's verdict, plus a near-miss hint when the verdict is ``False``.

        Note what is *not* here: the fixture adapter's ``MIN_QUOTE_CHARS``
        ``ToolError``. Raising it would hide the short-anchor exemption behind
        this adapter's own floor and make the weakness unmeasurable, which is the
        opposite of the point.
        """
        manuscript = self._manuscript(draft_id)
        self.calls += 1

        # Noesis normalises whitespace itself inside _is_verbatim, and compares
        # against the draft as one string. Both are reproduced exactly: the
        # haystack is the whitespace-collapsed concatenation of all sections,
        # which is what ``ingest_draft`` stores and what the gate is handed in
        # production.
        verified = bool(self._gate._is_verbatim(quote, manuscript.full_text))

        if verified:
            if self._is_exempt(quote):
                self.exempted += 1
                # section=None marks this as "passed without being located".
                return AnchorResult(quote=quote, verified=True)
            return AnchorResult(
                quote=quote, verified=True, section=self._locate(draft_id, quote)
            )

        section, window, ratio = self._best_window(manuscript.draft_id, normalise(quote))
        if window is None or ratio < NEAR_MISS_RATIO:
            return AnchorResult(quote=quote, verified=False)
        return AnchorResult(
            quote=quote,
            verified=False,
            section=section,
            matched_text=window[:MAX_MATCH_CHARS],
        )

    # -- internals ---------------------------------------------------------

    def _is_exempt(self, quote: str) -> bool:
        """Would ``_is_verbatim`` have short-circuited on this quote?

        Re-derived from the gate's own rule rather than asked of it, because the
        gate returns a single bool and cannot distinguish "found it" from "did
        not look". Kept adjacent to the call site so the two are read together;
        if Noesis changes the thresholds this returns the wrong answer for the
        *reporting* field only, never for the verdict.
        """
        anchor = (quote or "").strip()
        if not anchor:
            return False
        return len(anchor.split()) < 3 and len(anchor) < 24

    def _locate(self, draft_id: str, quote: str) -> str | None:
        """Which section a verified quote is in. Reporting only.

        ``_is_verbatim`` answers over the whole manuscript, so a section has to
        be recovered separately. Returns ``None`` rather than guessing when the
        quote spans a section boundary -- which it can, since the haystack is
        the concatenation.
        """
        needle = normalise(quote)
        for title, text in self._sections[draft_id]:
            if needle in text:
                return title
        return None
