"""A deterministic stand-in for claim-versus-reference judgment.

**This is a stub for control-flow testing, not a quality oracle.** It decides
"does reference X support claim Y" by lexical overlap between the claim and the
reference's chunks. That is a topicality test, not an entailment test: it cannot
tell support from contradiction, and a claim that a paper explicitly refutes
will score high here precisely because the words match. Any accuracy number
produced against this class is a number about the harness, not about citation
checking, and must not appear in a results table without that sentence attached.

Its job is to be the *expensive* tool in the fixture ``Domain`` -- the one the
model must ration -- while being free, offline and deterministic. Real judgment
comes from the Noesis-backed adapter, which spends money and reports it in
``CitationVerdict.cost_usd``. This one reports ``0.0``, honestly, because it
spends nothing.
"""

from __future__ import annotations

import difflib

from harness.ports import CitationVerdict, ToolError

from .bundle import tokenise
from .search import FixtureSearch

# Fraction of the claim's content words that must appear in a single chunk of
# the reference before this stub will say "supports". Tuned to be roughly
# balanced on the bundle rather than to any labelled set -- there is no labelled
# claim/reference set here, and pretending otherwise would be the exact kind of
# unearned number the README bans.
SUPPORT_THRESHOLD = 0.35

# One line. A rationale is the thing a model reads and forwards into a finding,
# so an unbounded one silently becomes an unbounded prompt.
MAX_RATIONALE_CHARS = 200


class FixtureCitation:
    """``CitationPort`` by lexical overlap. See the module docstring first."""

    def __init__(self, search: FixtureSearch) -> None:
        self._search = search
        self._doc_ids = set(search.doc_ids)

    def check(self, claim: str, reference_id: str) -> CitationVerdict:
        if reference_id not in self._doc_ids:
            close = difflib.get_close_matches(reference_id, sorted(self._doc_ids), n=3)
            hint = (
                f" Closest known ids: {', '.join(close)}."
                if close
                else " Use search() first and cite a doc_id it returned."
            )
            raise ToolError(
                f"unknown reference {reference_id!r}; the corpus holds "
                f"{len(self._doc_ids)} documents.{hint}"
            )

        claim_terms = set(tokenise(claim))
        if not claim_terms:
            raise ToolError(
                "claim has no content words to check. State the claim as a "
                "sentence, not a citation marker."
            )

        best_overlap = 0.0
        best_terms: set[str] = set()
        for chunk in self._search.chunks_for(reference_id):
            shared = claim_terms & set(tokenise(chunk.text))
            overlap = len(shared) / len(claim_terms)
            if overlap > best_overlap:
                best_overlap, best_terms = overlap, shared

        supports = best_overlap >= SUPPORT_THRESHOLD
        # Confidence tracks the margin from the threshold, not the raw overlap,
        # so a verdict that only just tipped is reported as uncertain rather
        # than as a strong "supports" with a 0.36 overlap behind it.
        confidence = round(min(0.95, 0.5 + abs(best_overlap - SUPPORT_THRESHOLD)), 3)
        evidence = ", ".join(sorted(best_terms)[:4]) or "none"
        rationale = (
            f"lexical stub, topicality only: {best_overlap:.0%} of claim terms "
            f"share a chunk with this reference (e.g. {evidence})."
        )
        return CitationVerdict(
            claim=claim,
            reference_id=reference_id,
            supports=supports,
            confidence=confidence,
            rationale=rationale[:MAX_RATIONALE_CHARS],
            cost_usd=0.0,
        )
