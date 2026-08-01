"""Putting the reference corpus into local Supabase, so retrieval has something to retrieve.

``NoesisSearch`` is a thin call into ``rag_retrieval.retrieve_relevant_chunks``.
That function is only as real as the index underneath it, and a fresh local
Supabase has **zero** rows in ``document_chunks`` -- measured, not assumed. So
something has to load a corpus, and *what* it loads decides whether the
head-to-head benchmark means anything.

The decision, and the alternative it rejects
--------------------------------------------
This module ingests the **exact chunk text the fixture bundle already holds**:
``fixtures/corpora/<draft_id>.json``, read through
``adapters.fixture.bundle.load_chunks``. Same documents, same 1,200-character
windows, same 200-character overlap, same ``doc_id`` stems, same order.

The alternative was to re-chunk the source PDFs with Noesis's production
chunker, ``rag_ingest.chunk_text`` (500 tokens, 100 overlap, cl100k_base). That
is more faithful to production and it is the wrong choice here, because it makes
the two adapters differ in *two* places at once -- the chunker and the retriever
-- and a difference in benchmark outcome could then be attributed to either. As
it stands the only thing that differs between ``FixtureSearch`` and
``NoesisSearch`` is the ranking function: BM25 over the same strings versus
pgvector cosine over embeddings of the same strings. That is the comparison
worth running.

The cost of that choice, stated once and recorded in ``COMPARABILITY.md``: the
chunk boundaries in this index are **not** production Noesis boundaries, so
absolute retrieval numbers measured here are numbers about this index and not
about Noesis in production. They are still a valid A/B against the fixture
adapter, which is what they are for.

Everything else is production code: embeddings come from
``rag_ingest.embed_chunks`` at ``text-embedding-3-large`` reduced to 1,536
dimensions, which is what ``rag_retrieval.embed_query`` queries with and what
the ``idx_document_chunks_embedding`` HNSW index is built over.

Cost
----
Embedding the three bundled corpora is 1,881 chunks of ~1,200 characters, about
565k tokens, about **$0.07** at $0.13/1M. :func:`ingest` refuses to spend
anything without ``confirm=True`` and reports its estimate first. It is
idempotent per document: a document whose chunk count already matches is
skipped, so a re-run of a completed ingest costs nothing.

Writes go through psycopg2 to loopback Postgres rather than through PostgREST.
1,881 rows each carrying a 1,536-float vector is a bulk copy, not an API
workload, and Noesis's own ``scripts/eval/ingest.py`` does the same thing for
the same reason.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from adapters.fixture.bundle import load_chunks

from .runtime import NoesisUnavailable, configure, local_db_url, noesis_module

#: Embedding model and dimensionality. Must match ``rag_retrieval.embed_query``'s
#: default exactly -- a query embedded with ``-small`` against an index built
#: with ``-large`` returns nonsense that looks like ordinary mediocre retrieval.
#: See ``search.NoesisSearch`` for why this is called out twice.
EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_DIMENSIONS = 1536

#: $/1M tokens for the model above, for the pre-flight estimate only. The
#: authoritative table is ``app.core.llm_budget.MODEL_PRICING_USD_PER_1M``; this
#: constant exists so the estimate can be printed before Noesis is imported.
_USD_PER_1M_TOKENS = 0.13

#: Rough tokens-per-character, used only to size the pre-flight estimate. Not
#: used for any reported cost.
_CHARS_PER_TOKEN = 4

#: Batch size for the embeddings endpoint. 96 keeps a request comfortably under
#: the per-request token ceiling for 1,200-character chunks while still being
#: large enough that the TPM limit, not the round trip, is the constraint.
_BATCH = 96

#: A fixed namespace so ids are stable across runs and machines: re-running the
#: ingest updates the same rows instead of accumulating a second copy of the
#: corpus that retrieval would then score against twice.
_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://github.com/reviewer-agent/noesis-adapter")

#: The synthetic local project every corpus document is filed under.
#: ``match_document_chunks`` scopes by ``proj_id``, so this is what makes the
#: adapter's index disjoint from anything else in the local database.
PROJECT_ID = str(uuid.uuid5(_NAMESPACE, "corpus-project"))
USER_ID = str(uuid.uuid5(_NAMESPACE, "corpus-user"))


def document_id(doc_id: str) -> str:
    """Stable UUID for a corpus document, derived from its human stem."""
    return str(uuid.uuid5(_NAMESPACE, f"document:{doc_id}"))


@dataclass(frozen=True)
class IngestReport:
    """What an ingest did, in the terms a spend report needs.

    ``estimated_usd`` is named "estimated" and not "cost" on purpose: the
    OpenAI embeddings response does carry usage, but ``rag_ingest.embed_chunks``
    returns ``response.data`` and drops it, so per-request usage is unavailable
    at this call site without abandoning the production function. This number is
    a token-count estimate and must never be reported as measured spend.
    """

    documents_ingested: int
    documents_skipped: int
    chunks_written: int
    estimated_usd: float
    estimated_tokens: int
    project_id: str

    @property
    def cost_is_measured(self) -> bool:
        return False


def _connect():
    try:
        import psycopg2
    except ImportError as exc:  # pragma: no cover - psycopg2 ships with Noesis
        raise NoesisUnavailable(
            "psycopg2 is needed to write the local corpus index and is not "
            "installed. It is in services/backend/requirements.txt."
        ) from exc
    return psycopg2.connect(local_db_url())


def _format_vector(values) -> str:
    """pgvector's text input format. Same shape as ``eval/db.format_vector``."""
    return "[" + ",".join(f"{float(v):.8f}" for v in values) + "]"


def plan(draft_ids: list[str]) -> dict[str, list[str]]:
    """``doc_id -> chunk texts``, in bundle order, deduplicated across corpora.

    Deduplication matters: two of the bundled manuscripts could cite the same
    paper, and a document indexed twice would let one reference occupy two of
    the top ``k`` slots on identical text.

    The one transformation applied is :func:`_strip_nul`, and it is the single
    place the text in this index differs from the text the fixture adapter
    scores. See that function.
    """
    grouped: dict[str, list[str]] = {}
    for draft_id in draft_ids:
        for chunk in load_chunks(draft_id):
            grouped.setdefault(chunk.doc_id, []).append(_strip_nul(chunk.text))
    return grouped


def _strip_nul(text: str) -> str:
    """Drop NUL bytes. PostgreSQL ``text`` cannot store one, at all.

    Not a style choice: the insert raises ``ValueError: A string literal cannot
    contain NUL (0x00) characters``. They come out of PyMuPDF on PDFs with
    broken embedded font encodings, and Noesis's own ``scripts/eval/ingest.py``
    strips them for the same reason.

    Measured on the committed bundle: **244 NUL characters across 89 of 1,881
    chunks, in 9 of 24 documents**. Each one is deleted, not replaced, so the
    affected chunk is up to a handful of characters shorter here than in the
    string ``FixtureSearch`` tokenises. Both tokenisers discard the byte anyway
    -- BM25's ``[a-z0-9]+`` never matches it, and it is not a token for the
    embedding model either -- so this is the smallest of the differences in
    ``COMPARABILITY.md`` and the only one expected to move nothing.
    """
    return text.replace("\x00", "") if "\x00" in text else text


def estimate(draft_ids: list[str]) -> tuple[int, int, float]:
    """``(documents, chunks, usd)`` for a full ingest. Spends nothing."""
    grouped = plan(draft_ids)
    chunks = sum(len(v) for v in grouped.values())
    characters = sum(len(t) for v in grouped.values() for t in v)
    tokens = characters // _CHARS_PER_TOKEN
    return len(grouped), chunks, tokens * _USD_PER_1M_TOKENS / 1_000_000


def is_ingested(draft_ids: list[str]) -> bool:
    """True when every planned document already has its full chunk count."""
    grouped = plan(draft_ids)
    with _connect() as conn, conn.cursor() as cur:
        for doc_id, texts in grouped.items():
            cur.execute(
                "SELECT count(*) FROM document_chunks WHERE document_id = %s AND project_id = %s",
                (document_id(doc_id), PROJECT_ID),
            )
            if cur.fetchone()[0] != len(texts):
                return False
    return True


def ingest(
    draft_ids: list[str],
    *,
    confirm: bool = False,
    max_usd: float = 0.50,
) -> IngestReport:
    """Embed and store the corpora. Real money; refuses to spend by default.

    ``max_usd`` is a pre-flight ceiling on the *estimate*, not a live guard: the
    embeddings endpoint is billed per request and there is no partial-spend
    checkpoint inside one batch. It exists to stop a hand-edited bundle ten
    times the size of the committed one from being ingested by reflex.
    """
    configure()
    documents, chunks, usd = estimate(draft_ids)
    if not confirm:
        raise NoesisUnavailable(
            f"ingest would embed {chunks} chunks across {documents} documents "
            f"for an estimated ${usd:.4f} using {EMBEDDING_MODEL}. "
            f"Pass confirm=True to spend it."
        )
    if usd > max_usd:
        raise NoesisUnavailable(
            f"estimated ${usd:.4f} exceeds max_usd=${max_usd:.2f}. Raise the "
            f"ceiling deliberately or ingest fewer drafts."
        )

    rag_ingest = noesis_module("app.services.rag_ingest")
    grouped = plan(draft_ids)

    ingested = skipped = written = 0
    tokens_estimated = 0
    with _connect() as conn:
        _ensure_owner_rows(conn)
        for doc_id, texts in sorted(grouped.items()):
            uid = document_id(doc_id)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM document_chunks "
                    "WHERE document_id = %s AND project_id = %s",
                    (uid, PROJECT_ID),
                )
                if cur.fetchone()[0] == len(texts):
                    skipped += 1
                    continue
                cur.execute(
                    "DELETE FROM document_chunks WHERE document_id = %s AND project_id = %s",
                    (uid, PROJECT_ID),
                )

            vectors = []
            for start in range(0, len(texts), _BATCH):
                batch = texts[start : start + _BATCH]
                vectors.extend(rag_ingest.embed_chunks(batch, model=EMBEDDING_MODEL))
            tokens_estimated += sum(len(t) for t in texts) // _CHARS_PER_TOKEN

            _write_document(conn, uid, doc_id, texts, vectors)
            ingested += 1
            written += len(texts)
        conn.commit()

    return IngestReport(
        documents_ingested=ingested,
        documents_skipped=skipped,
        chunks_written=written,
        estimated_usd=tokens_estimated * _USD_PER_1M_TOKENS / 1_000_000,
        estimated_tokens=tokens_estimated,
        project_id=PROJECT_ID,
    )


def _ensure_owner_rows(conn) -> None:
    """The project row ``match_document_chunks`` scopes by, and its owner.

    ``documents.user_id`` and ``projects.user_id`` are declared ``uuid`` with no
    enforced foreign key to ``auth.users`` in the local schema, so no auth user
    is created -- this adapter has no business minting accounts, even locally.
    """
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO projects (id, user_id, title, description) "
            "VALUES (%s, %s, %s, %s) ON CONFLICT (id) DO NOTHING",
            (
                PROJECT_ID,
                USER_ID,
                "reviewer-agent corpus",
                "Reference corpus for adapters/noesis. Local only; text is the "
                "committed fixture bundle. Safe to delete.",
            ),
        )


def _write_document(conn, uid: str, doc_id: str, texts: list[str], vectors: list) -> None:
    if len(vectors) != len(texts):
        raise NoesisUnavailable(
            f"embedding count {len(vectors)} != chunk count {len(texts)} for "
            f"{doc_id!r}; refusing to write a partial index."
        )
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO documents (id, user_id, project_id, title, file_type, status, source_type) "
            "VALUES (%s, %s, %s, %s, 'pdf', 'processed', 'manual_upload') "
            "ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title",
            (uid, USER_ID, PROJECT_ID, doc_id),
        )
        for index, (text, vector) in enumerate(zip(texts, vectors)):
            cur.execute(
                "INSERT INTO document_chunks "
                "(document_id, project_id, chunk_index, content, embedding, content_tsvector) "
                "VALUES (%s, %s, %s, %s, %s, to_tsvector('english', %s))",
                (uid, PROJECT_ID, index, text, _format_vector(vector.embedding), text),
            )
