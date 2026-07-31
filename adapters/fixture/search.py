"""BM25 retrieval over the bundled reference corpora. No network, no API key.

Why BM25 and not embeddings: the fixture adapter has to run on a fresh clone
with no key and no model download, and it has to be *deterministic*, because
the head-to-head benchmark differences the agent against a DAG and any variance
in the retrieval layer lands in that difference. BM25 gives both. It is a
weaker retriever than the pgvector index the Noesis adapter uses; that is
stated here rather than discovered later, and it means fixture-backed retrieval
numbers are a floor, not an estimate of the real system.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from harness.ports import SearchHit

from .bundle import Chunk, load_chunks, tokenise

# Okapi BM25 defaults. Unchanged from the literature; there is no tuning set
# here and inventing one would be fitting the fixture to itself.
_K1 = 1.5
_B = 0.75

# A term in more than this fraction of chunks is background vocabulary
# ("model", "we", "results" in an ML corpus) and cannot discriminate. Dropping
# it is what lets a nonsense query score zero instead of matching everywhere.
_MAX_DF_RATIO = 0.20

# A chunk must contain this fraction of the surviving query terms to be a hit.
# Lucene calls it minimum-should-match. Without it, one incidental term match
# is enough to return a "result" for a query about nothing.
_MIN_SHOULD_MATCH = 0.5

# Hard ceiling on returned text, per the token-efficiency rule in ports.py.
# Chunks are built at 1200 chars, so this normally does nothing -- it exists so
# a hand-edited or larger bundle cannot silently blow up a prompt.
MAX_HIT_CHARS = 1200


class FixtureSearch:
    """``SearchPort`` over one or more bundled reference corpora.

    Constructed with the draft ids whose corpora to index. Passing more than
    one is the interesting case: the three bundled manuscripts are from
    unrelated fields, so an index over all three forces retrieval to actually
    discriminate rather than returning the only 500 chunks it has.
    """

    def __init__(self, draft_ids: list[str]) -> None:
        self._chunks: list[Chunk] = []
        for draft_id in draft_ids:
            self._chunks.extend(load_chunks(draft_id))

        self._tokens: list[Counter[str]] = [Counter(tokenise(c.text)) for c in self._chunks]
        self._lengths = [sum(counter.values()) for counter in self._tokens]
        self._avg_length = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0

        self._postings: dict[str, list[int]] = defaultdict(list)
        for index, counter in enumerate(self._tokens):
            for term in counter:
                self._postings[term].append(index)

    # -- introspection, used by tests and by the provenance report ----------

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def doc_ids(self) -> list[str]:
        return sorted({chunk.doc_id for chunk in self._chunks})

    def chunks_for(self, doc_id: str) -> list[Chunk]:
        return [chunk for chunk in self._chunks if chunk.doc_id == doc_id]

    # -- SearchPort --------------------------------------------------------

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Return at most ``k`` chunks, best first. Never raises on a miss."""
        if k <= 0:
            return []
        terms = self._discriminative_terms(query)
        if not terms:
            return []

        required = max(1, math.ceil(len(terms) * _MIN_SHOULD_MATCH))
        matched: Counter[int] = Counter()
        for term in terms:
            for index in self._postings.get(term, ()):
                matched[index] += 1

        scored: list[tuple[float, int]] = []
        for index, hits in matched.items():
            if hits < required:
                continue
            scored.append((self._bm25(terms, index), index))
        if not scored:
            return []

        # Sort by score, then by chunk index, so ties are broken deterministically
        # rather than by dict iteration order.
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            SearchHit(
                doc_id=self._chunks[index].doc_id,
                text=self._chunks[index].text[:MAX_HIT_CHARS],
                score=round(score, 4),
            )
            for score, index in scored[:k]
        ]

    # -- internals ---------------------------------------------------------

    def _discriminative_terms(self, query: str) -> list[str]:
        ceiling = _MAX_DF_RATIO * len(self._chunks)
        seen: list[str] = []
        for term in tokenise(query):
            if term in seen:
                continue
            if len(self._postings.get(term, ())) > ceiling:
                continue
            seen.append(term)
        return seen

    def _bm25(self, terms: list[str], index: int) -> float:
        counter = self._tokens[index]
        length = self._lengths[index]
        total = len(self._chunks)
        score = 0.0
        for term in terms:
            frequency = counter.get(term, 0)
            if not frequency:
                continue
            df = len(self._postings.get(term, ()))
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            denominator = frequency + _K1 * (1 - _B + _B * length / (self._avg_length or 1.0))
            score += idf * frequency * (_K1 + 1) / denominator
        return score
