"""Dense retrieval through Noesis's own ``rag_retrieval``. Real pgvector, real embeddings.

One call, ``rag_retrieval.retrieve_relevant_chunks``, which embeds the query
with OpenAI, calls the ``match_document_chunks`` RPC on Supabase, and returns
rows carrying a cosine ``similarity``. Nothing is reimplemented here; the module
is mostly the mapping into ``SearchHit`` and the documentation of what that
mapping costs.

The embedding-model split, which is the thing most likely to be got wrong
---------------------------------------------------------------------------
Noesis embeds with two different models on two different paths:

- ``rag_retrieval.embed_query`` and ``rag_ingest.embed_chunks`` default to
  **text-embedding-3-large**, reduced to 1,536 dimensions. That is the
  literature-retrieval path, it is what the ``idx_document_chunks_embedding``
  HNSW index is built over, and it is what this port uses.
- Parts of the draft-analysis workflow embed with **text-embedding-3-small**
  (``revision_tasks.py``, ``draft_task_evidence.py``), also at 1,536
  dimensions.

Because both produce 1,536-float vectors, mixing them raises no error anywhere.
It silently produces a plausible-looking ranking over meaningless distances. And
because the two models place text differently, **their similarity scores are not
on the same scale and their thresholds are not interchangeable**: a 0.45 cutoff
tuned on ``-small`` cosine means something else on ``-large`` cosine. Any
threshold quoted from a ``-small`` code path must not be reused against
``SearchHit.score`` from this port.

Score scale, versus the fixture adapter
---------------------------------------
``SearchHit.score`` here is cosine similarity in roughly [0, 1], higher is
better, and comparable *between queries*. ``FixtureSearch`` returns a BM25
score: unbounded above, corpus- and query-length dependent, and meaningless
across queries. Any code that thresholds on ``score`` is therefore adapter-
specific, and any table that puts the two side by side is wrong. Ranks are
comparable; scores are not.

Cost, and what is honestly not measured here
--------------------------------------------
Each uncached search makes one embeddings call: ~5-20 tokens for a query, about
**$2e-6** at $0.13/1M. It is real spend and it is *not* returned, because
``SearchHit`` has no cost field and because ``embed_query`` returns a bare list
of floats -- the ``usage`` block on the OpenAI response is discarded inside the
production function. Reconstructing it from a token count here would be exactly
the after-the-fact attribution this project refuses to do, so instead:
:attr:`NoesisSearch.searches` counts calls, :attr:`embedding_cost_measured` is
``False``, and a run report that needs search spend must say "unmeasured, bounded
by n_searches x $2e-6" rather than quoting a number.

Queries are also cached in Redis by ``embedding_cache``, so a repeated query
costs nothing at all -- which means even a token-count reconstruction would
overstate spend.
"""

from __future__ import annotations

#: ``MAX_HIT_CHARS`` is imported rather than re-chosen, so a hit is trimmed
#: identically under both adapters. Chunks are 1,200 characters, so it normally
#: does nothing -- but "normally" is not "never" for a hand-edited bundle, and a
#: second constant would be a second thing to keep in step.
from adapters.fixture.search import MAX_HIT_CHARS
from harness.ports import SearchHit

from . import corpus
from .runtime import NoesisUnavailable, noesis_module

__all__ = ["MAX_HIT_CHARS", "NoesisSearch"]


class NoesisSearch:
    """``SearchPort`` over ``document_chunks`` in local Supabase.

    ``project_id`` scopes the index. It defaults to the synthetic project
    ``adapters.noesis.corpus`` files the bundled corpora under, which is what
    makes this port's index the *same text* as the fixture adapter's; pass a
    different one to search a real local project instead.
    """

    def __init__(
        self,
        project_id: str | None = None,
        *,
        similarity_threshold: float | None = None,
    ) -> None:
        self._retrieval = noesis_module("app.services.rag_retrieval")
        self.project_id = project_id or corpus.PROJECT_ID
        self.similarity_threshold = similarity_threshold
        #: Number of ``search`` calls that reached the retrieval layer. The only
        #: honest denominator for the spend bound in the module docstring.
        self.searches = 0

    #: See the module docstring. ``False`` is a statement, not a TODO: the
    #: production embedding function discards the usage block, and this adapter
    #: reports unknown rather than reconstructing.
    embedding_cost_measured = False

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Top ``k`` chunks by cosine similarity. Never raises.

        .. warning::

           **This port does not return an empty list.** Noesis's default
           ``similarity_threshold`` is ``0.0``, so a dense retriever asked for
           ``k`` always finds ``k`` nearest neighbours, however far away they
           are. Measured against the 24-document index: the stopword query
           ``"the of and is"`` returned 5 hits at 0.25-0.27, and the wholly
           off-domain ``"quantum entanglement in superconducting qubits"``
           returned 5 hits at 0.32-0.37. ``FixtureSearch`` returns ``[]`` for
           both, by design (df-ceiling plus minimum-should-match).

           That is not a cosmetic difference. ``harness/loop.py`` counts
           consecutive no-result calls and terminates a run that keeps getting
           nothing; under this port, **that termination channel can never
           fire**. A run-length comparison between the two adapters is
           confounded until this is dealt with.

           It is left at production behaviour by default because that *is* the
           behaviour, and because a threshold invented here would be a retrieval
           policy Noesis does not have -- chosen, worse, on the ``-large``
           cosine scale using intuitions formed on ``-small``. Pass
           ``similarity_threshold`` to opt into a cutoff explicitly, and record
           the value beside any number produced under it. There is no calibrated
           value to recommend: the five queries above are an ``n`` of 5, and
           picking 0.45 off them would be fitting a threshold to an anecdote.
        """
        if k <= 0:
            return []
        if not query.strip():
            return []

        self.searches += 1
        rows = self._retrieval.retrieve_relevant_chunks(
            project_id=self.project_id,
            query=query,
            limit=k,
            similarity_threshold=self.similarity_threshold,
        )
        return [
            SearchHit(
                doc_id=row.get("document_title") or "unknown",
                text=(row.get("content") or "")[:MAX_HIT_CHARS],
                score=round(float(row.get("similarity") or 0.0), 4),
            )
            for row in rows or []
        ]

    # -- introspection, for tests and provenance reporting -----------------

    @property
    def doc_ids(self) -> list[str]:
        """Document stems in the indexed project. Mirrors ``FixtureSearch.doc_ids``.

        Read over PostgREST through the same client the retrieval path uses, so
        an empty list here and an empty result there have the same cause.
        """
        client = noesis_module("app.core.supabase_client").supabase
        if client is None:
            raise NoesisUnavailable(
                "Supabase client is None: SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY "
                "were not set before app.core.supabase_client was imported."
            )
        response = (
            client.table("documents").select("title").eq("project_id", self.project_id).execute()
        )
        return sorted({row["title"] for row in (response.data or []) if row.get("title")})

    @property
    def chunk_count(self) -> int:
        client = noesis_module("app.core.supabase_client").supabase
        response = (
            client.table("document_chunks")
            .select("id", count="exact")
            .eq("project_id", self.project_id)
            .limit(1)
            .execute()
        )
        return int(response.count or 0)

    def chunks_for(self, doc_id: str) -> list[str]:
        """Chunk texts of one document, in order. Used by ``NoesisCitation``."""
        client = noesis_module("app.core.supabase_client").supabase
        response = (
            client.table("document_chunks")
            .select("content, chunk_index")
            .eq("document_id", corpus.document_id(doc_id))
            .eq("project_id", self.project_id)
            .order("chunk_index")
            .execute()
        )
        return [row["content"] for row in (response.data or [])]
