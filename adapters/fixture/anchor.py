"""Verbatim grounding: does this quote actually appear in the manuscript?

The cheapest tool in the set and the one called most often, so it does no model
call and no network I/O -- it is a substring test over pre-normalised text.

The near-miss path is the part that earns its keep. A model that paraphrases
while believing it is quoting gets back the text it *should* have quoted, and
can correct in one step. Returning a bare ``False`` would make the highest-
frequency tool the least informative one, and would convert a fixable citation
into an abandoned finding.
"""

from __future__ import annotations

import difflib
import re

from harness.ports import AnchorResult, ToolError

from .bundle import Manuscript, load_manuscript, normalise

# Below this similarity the "near miss" is not near anything and reporting a
# window would be inventing evidence. Chosen so that a reworded clause still
# matches and an unrelated sentence does not; it is a threshold, not a truth.
NEAR_MISS_RATIO = 0.60

# A quote shorter than this is not evidence of anything -- "we show" appears in
# every paper -- and matching it would let a model claim grounding for free.
MIN_QUOTE_CHARS = 12

# Cap on the window handed back, so the cheap tool cannot return an expensive
# payload when the model quotes half a section.
MAX_MATCH_CHARS = 600

_WORD_SPAN = re.compile(r"\S+")


class FixtureAnchor:
    """``AnchorPort`` over the bundled manuscript text."""

    def __init__(self, draft_ids: list[str]) -> None:
        self._manuscripts: dict[str, Manuscript] = {
            draft_id: load_manuscript(draft_id) for draft_id in draft_ids
        }
        # Per-section normalised text, so a hit can name where it was found.
        # ``addressable_sections`` rather than ``sections``: the title reported
        # in an ``AnchorResult`` is one the model will hand straight back to
        # ``get_section``, so it has to be the resolvable one.
        self._sections: dict[str, list[tuple[str, str]]] = {
            draft_id: [
                (s.title, normalise(s.text)) for s in manuscript.addressable_sections
            ]
            for draft_id, manuscript in self._manuscripts.items()
        }

    def verify(self, draft_id: str, quote: str) -> AnchorResult:
        manuscript = self._manuscript(draft_id)
        needle = normalise(quote)
        if len(needle) < MIN_QUOTE_CHARS:
            raise ToolError(
                f"quote is {len(needle)} characters; anchoring needs at least "
                f"{MIN_QUOTE_CHARS}. Quote a full clause, not a fragment."
            )

        for title, text in self._sections[manuscript.draft_id]:
            if needle in text:
                return AnchorResult(quote=quote, verified=True, section=title)

        section, window, ratio = self._best_window(manuscript.draft_id, needle)
        if window is None or ratio < NEAR_MISS_RATIO:
            return AnchorResult(quote=quote, verified=False)
        return AnchorResult(
            quote=quote,
            verified=False,
            section=section,
            matched_text=window[:MAX_MATCH_CHARS],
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

    def _best_window(
        self, draft_id: str, needle: str
    ) -> tuple[str | None, str | None, float]:
        """Cheapest thing that finds the right neighbourhood.

        A bare ``difflib`` pass over a 50k-character manuscript is quadratic and
        would put seconds on the hot path. So: slide a word-window the length of
        the quote, rank windows by bag-of-words overlap (linear), then spend the
        one expensive similarity computation on the single best candidate. The
        cost is that a quote whose wording is almost entirely different from the
        source will not be located -- which is the correct outcome anyway.
        """
        needle_words = needle.lower().split()
        if not needle_words:
            return None, None, 0.0
        wanted = set(needle_words)
        width = len(needle_words)
        stride = max(1, width // 4)

        best: tuple[float, str | None, str | None] = (0.0, None, None)
        for title, text in self._sections[draft_id]:
            spans = [match.span() for match in _WORD_SPAN.finditer(text)]
            if not spans:
                continue
            lowered = text.lower()
            for start in range(0, max(1, len(spans) - width + 1), stride):
                end = min(start + width, len(spans))
                window_start, window_end = spans[start][0], spans[end - 1][1]
                overlap = len(wanted & set(lowered[window_start:window_end].split()))
                if overlap > best[0]:
                    best = (float(overlap), title, text[window_start:window_end])

        _, title, window = best
        if window is None:
            return None, None, 0.0
        ratio = difflib.SequenceMatcher(None, needle.lower(), window.lower()).ratio()
        return title, window, ratio
