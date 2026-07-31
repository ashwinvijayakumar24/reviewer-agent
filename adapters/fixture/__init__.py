"""The zero-dependency ``Domain``: three real ICLR 2024 manuscripts, offline.

This is what a fresh clone runs against. No ``NOESIS_PATH``, no API key, no
network, no vector database -- the data is committed under ``fixtures/`` as
derived text and the four ports are implemented over it in pure stdlib. That is
enforced by ``tests/test_ports_conformance.py``, which reloads this package
with ``NOESIS_PATH`` removed from the environment.

What it is *not*: the retrieval is BM25 rather than embeddings, the section
structure comes from a font-size heuristic rather than GROBID, and the citation
port is a lexical stub with no entailment reasoning. Each of those is a floor
on the corresponding Noesis-backed adapter, and each is documented at its own
module. ``fixtures/PROVENANCE.md`` has the full accounting.

``artifacts`` is ``None`` here, and that is structural rather than
configurational: Phase A and Phase B bind no write capability at all, so "the
agent could not modify the manuscript" is a fact about the object graph and not
a claim about the model's behaviour.
"""

from __future__ import annotations

from harness.ports import Domain

from .anchor import FixtureAnchor
from .bundle import (
    Chunk,
    FixtureDataError,
    Manuscript,
    ReviewUnit,
    Section,
    draft_ids,
    load_chunks,
    load_manuscript,
)
from .citation import FixtureCitation
from .draft import FixtureDraft
from .search import FixtureSearch

#: The manuscripts in the committed bundle, in index order. Read from
#: ``fixtures/index.json`` rather than hard-coded, so a regenerated bundle with
#: different papers does not leave a stale constant behind.
FIXTURE_DRAFT_IDS: list[str] = draft_ids()


def build_domain(draft_ids_: list[str] | None = None) -> Domain:
    """Bind the four fixture ports into a ``Domain``.

    ``draft_ids_`` defaults to every bundled manuscript, which also means the
    search index spans all three reference corpora at once. That is the harder
    and more honest setting: the three papers are from unrelated fields (RL
    scheduling, evolutionary PDEs, microbial ecology), so retrieval has to
    discriminate instead of returning the only corpus it has. A benchmark that
    wants per-paper scoping passes a single id.
    """
    selected = list(draft_ids_) if draft_ids_ is not None else list(FIXTURE_DRAFT_IDS)
    search = FixtureSearch(selected)
    return Domain(
        search=search,
        draft=FixtureDraft(selected),
        anchor=FixtureAnchor(selected),
        citation=FixtureCitation(search),
        artifacts=None,
        name="fixture",
    )


__all__ = [
    "FIXTURE_DRAFT_IDS",
    "Chunk",
    "FixtureAnchor",
    "FixtureCitation",
    "FixtureDataError",
    "FixtureDraft",
    "FixtureSearch",
    "Manuscript",
    "ReviewUnit",
    "Section",
    "build_domain",
    "load_chunks",
    "load_manuscript",
]
