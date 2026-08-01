"""The Noesis-backed ``Domain``: the same four ports, against the real system.

``adapters.fixture`` and this package implement the identical Protocols from
``harness/ports.py``. That is what lets the head-to-head benchmark run the same
agent code against a committed offline bundle and against a live Noesis
deployment and attribute the difference to the domain rather than to the
harness.

**Importing this package does nothing.** No Noesis module is imported, no
environment variable is read, no socket is opened. ``import adapters.noesis``
succeeds on a machine with no ``NOESIS_PATH``, no checkout, no database and no
API key -- ``tests/test_ports_conformance.py`` reloads it with the variable
removed and asserts exactly that, because the standalone claim in ``README.md``
is only true if it holds. :func:`build_domain` is the first line that can fail,
and it fails naming what is missing rather than raising ``ModuleNotFoundError``
from four frames deep.

What each port binds to
-----------------------

===============  ==========================================================
``search``       ``app.services.rag_retrieval.retrieve_relevant_chunks`` --
                 OpenAI ``text-embedding-3-large`` at 1,536 dims into the
                 ``match_document_chunks`` pgvector RPC. Local Supabase only.
``draft``        ``app.services.draft_processing.extract_text_from_pdf`` --
                 GROBID (or Docling under ``PDF_PARSER=docling``) over the
                 submission PDFs in ``scripts/eval/openreview/``.
``anchor``       ``app.services.draft_evidence_gate._is_verbatim`` -- the
                 production gate, short-anchor exemption and all.
``citation``     ``app.services.draft_citation_verification._verify_batch``
                 -- GPT-5.2, structured output, real money.
``artifacts``    ``None``. Phase A and Phase B bind no write capability, so
                 "the agent could not act" is a fact about the object graph.
===============  ==========================================================

Safety
------
``services/backend/.env`` in a developer checkout points at the **production**
Supabase project, and ``app.core.supabase_client`` binds its client at import
time. ``runtime.configure`` overwrites the Supabase variables with the loopback
stack before any ``app.*`` import and asserts the result is loopback, with no
override flag. Read ``runtime.py`` before changing anything about import order.

Comparability
-------------
``COMPARABILITY.md``, next to this file, tables every known behavioural
difference between the two adapters and the direction each one pushes a
benchmark. It is not documentation of the code; it is the thing that stops the
eventual agent-versus-DAG number from being quietly wrong.
"""

from __future__ import annotations

from harness.ports import Domain

#: The three manuscripts the fixture bundle carries, by OpenReview id. Hard-coded
#: to the same three, and in the same order, as ``scripts/build_fixtures.py``:
#: a head-to-head run has to address the *same papers* under both adapters, and
#: reading the list out of ``fixtures/index.json`` would make this package fail
#: when the bundle is absent -- which is precisely the situation it is meant to
#: cover.
DEFAULT_DRAFT_IDS: tuple[str, ...] = ("10eQ4Cfh8p", "kKRbAY4CXv", "cXs5md5wAq")

__all__ = [
    "DEFAULT_DRAFT_IDS",
    "NoesisAnchor",
    "NoesisCitation",
    "NoesisDraft",
    "NoesisSearch",
    "NoesisUnavailable",
    "build_domain",
]


def __getattr__(name: str):
    """Expose the port classes without importing them at package import.

    Each port module imports ``runtime``, which is harmless, but ``anchor`` and
    ``citation`` reach for Noesis in their constructors and ``search`` does so
    too. Keeping the names resolvable-but-unresolved via PEP 562 means
    ``from adapters.noesis import NoesisSearch`` works for a caller who has a
    checkout, while a bare ``import adapters.noesis`` on a machine without one
    still costs nothing and raises nothing.
    """
    if name == "NoesisUnavailable":
        from .runtime import NoesisUnavailable

        return NoesisUnavailable
    if name == "NoesisSearch":
        from .search import NoesisSearch

        return NoesisSearch
    if name == "NoesisDraft":
        from .draft import NoesisDraft

        return NoesisDraft
    if name == "NoesisAnchor":
        from .anchor import NoesisAnchor

        return NoesisAnchor
    if name == "NoesisCitation":
        from .citation import NoesisCitation

        return NoesisCitation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_domain(
    draft_ids: list[str] | None = None,
    *,
    project_id: str | None = None,
    parser: str | None = None,
    spend_guard=None,
    evidence: str = "head",
) -> Domain:
    """Bind the four Noesis-backed ports into a ``Domain`` named ``"noesis"``.

    The first thing this does is :func:`runtime.configure`, so a missing
    checkout, a missing local Supabase or a non-loopback target fails here,
    loudly, before any port exists.

    ``draft_ids`` defaults to the three manuscripts the fixture bundle carries,
    so the two adapters are addressable by the same identifiers. Each one costs
    one PDF parse on first use -- 53 s for GROBID on this host, measured on
    ``10eQ4Cfh8p``, n=1 -- and is then cached to disk by
    ``parse.cache_dir()``. The parse is shared between ``draft`` and ``anchor``
    rather than done twice.

    ``spend_guard`` is the caller's budget, passed through to the citation port.
    Passing ``None`` means no ceiling, which is a decision the caller is making
    and not a default this function should quietly supply: an invented ceiling
    here would be a second budget that no run report could name.

    ``artifacts`` is ``None``, matching the fixture adapter. Phases A and B have
    no write capability *structurally*, not by configuration.
    """
    from .anchor import NoesisAnchor
    from .citation import NoesisCitation
    from .draft import NoesisDraft
    from .runtime import configure
    from .search import NoesisSearch

    configure(parser=parser)

    selected = list(draft_ids) if draft_ids is not None else list(DEFAULT_DRAFT_IDS)
    draft = NoesisDraft(selected)
    search = NoesisSearch(project_id=project_id)
    return Domain(
        search=search,
        draft=draft,
        # Manuscripts are handed over rather than re-parsed: see NoesisDraft.
        anchor=NoesisAnchor(selected, manuscripts=draft.manuscripts),
        citation=NoesisCitation(search, spend_guard=spend_guard, evidence=evidence),
        artifacts=None,
        name="noesis",
    )
