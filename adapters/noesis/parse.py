"""Real manuscript structure, from Noesis's own PDF parser.

``DraftPort`` and ``AnchorPort`` both need the manuscript's sections, and the
parse is expensive -- a GROBID full-text pass over one 12-page ICLR submission
measured **53.2 s** on this host (n=1, ``10eQ4Cfh8p``, cold). So the parse lives
here, is shared by both ports, and is cached to disk between processes.

Where the text comes from, and why not from the database
--------------------------------------------------------
The obvious source is Noesis's own storage: ``draft_parse_artifacts`` holds a
``section_map`` and an ``anchor_map`` for every analysed draft. It is not usable
as a source of manuscript text, and this is worth stating because it is the
same wall ``scripts/build_fixtures.py`` hit from the other side:

- ``section_map`` carries ``title``, ``type`` and ``word_count``. No text.
- ``anchor_map`` carries a ``text_snippet`` per paragraph, but truncated. On the
  one artifact present in the local database, the six snippets sum to **528
  words against a recorded 6,589** -- 8 % of the manuscript. It is an anchor
  index, not a copy.

So the manuscript text is not in Noesis's database at all; the pipeline reparses
the PDF from storage on every run. This module does the same thing the pipeline
does, through the same entry point, so what the agent reads is what the DAG
reads: ``app.services.draft_processing.extract_text_from_pdf``, which is GROBID
by default and Docling under ``PDF_PARSER=docling``, with a PyMuPDF fallback.

What that entry point returns, and how it is reshaped
-----------------------------------------------------
GROBID hands back ``abstract`` separately from ``sections``, and hands back
``references`` as *structured records* rather than as a bibliography section.
Both are folded into the same ``bundle.Manuscript`` shape the fixture adapter
uses, so that the two adapters are addressed identically:

- The abstract becomes a leading section titled ``ABSTRACT``. Otherwise a model
  that asks for the abstract -- the single most likely first call -- gets a
  ``ToolError`` under one adapter and text under the other.
- ``reference_count`` is ``len(references)``: an exact count, where the fixture
  bundle's is a regex over years (33 vs 32 on ``10eQ4Cfh8p``).
- There is **no ``REFERENCES`` section**, because GROBID does not emit one. The
  fixture bundle has one and it is pageable there. This is a real difference in
  the section list and it is recorded in ``COMPARABILITY.md``.

The parse is cached as JSON under a temp directory keyed by ``(draft_id,
parser)``. Nothing is written into the Noesis checkout, which is read-only to
this repository, and nothing is written into ``fixtures/``.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path

# Reused rather than re-declared: these are the *fixture* adapter's normalisation
# and container types, and they are pure stdlib -- ``bundle`` reads no file at
# import time. Sharing them is what makes "same shape, different backend" a fact
# about the object graph instead of a claim in a docstring. See COMPARABILITY.md.
from adapters.fixture.bundle import Manuscript, Section

from .runtime import NoesisUnavailable, configure, noesis_module, paths

#: Cache format version. Bumped when the reshaping above changes, so a stale
#: cache is regenerated rather than silently serving the old section list.
CACHE_VERSION = 1

#: Where parses are cached. Deliberately outside both repositories: the Noesis
#: checkout is read-only here, and ``fixtures/`` is owned by the fixture bundle.
_CACHE_ENV = "NOESIS_ADAPTER_CACHE"


def cache_dir() -> Path:
    raw = os.environ.get(_CACHE_ENV)
    path = Path(raw) if raw else Path(tempfile.gettempdir()) / "reviewer-agent-noesis-parse"
    path.mkdir(parents=True, exist_ok=True)
    return path


def parser_name() -> str:
    """Which parser ``extract_text_from_pdf`` will use for the next call.

    Read from the environment per call rather than captured, because it is part
    of the cache key and a run that flips it must not read the other parser's
    cache. Defaults to Noesis's own default (``Settings.PDF_PARSER = "grobid"``).
    """
    return (os.environ.get("PDF_PARSER") or "grobid").strip().lower()


def load(draft_id: str, *, refresh: bool = False) -> Manuscript:
    """Parsed manuscript for ``draft_id``, from cache when possible.

    ``draft_id`` is the OpenReview submission id -- the same identifier the
    fixture bundle uses -- so a benchmark addresses the same paper by the same
    name under either adapter.
    """
    configure()
    cached = cache_dir() / f"{draft_id}.{parser_name()}.v{CACHE_VERSION}.json"
    if cached.is_file() and not refresh:
        return _from_payload(json.loads(cached.read_text()))

    payload = _extract(draft_id)
    cached.write_text(json.dumps(payload))
    return _from_payload(payload)


def _extract(draft_id: str) -> dict:
    """One real parse, through the production entry point."""
    root = paths()
    pdf = root.manuscript_pdf(draft_id)
    if not pdf.is_file():
        raise NoesisUnavailable(
            f"no manuscript PDF for draft {draft_id!r} at {pdf}. Available ids: "
            f"{', '.join(sorted(p.stem for p in root.openreview_dir.glob('*.pdf'))) or 'none'}."
        )

    processing = noesis_module("app.services.draft_processing")
    extracted = asyncio.run(processing.extract_text_from_pdf(pdf.read_bytes()))

    sections = []
    abstract = (extracted.get("abstract") or "").strip()
    if abstract:
        sections.append({"title": "ABSTRACT", "type": "abstract", "text": abstract})
    for section in extracted.get("sections") or []:
        text = (section.get("content") or "").strip()
        if not text:
            # GROBID emits the occasional title-only division (a mis-detected
            # run-in heading such as ".E do" on 10eQ4Cfh8p). An empty section
            # is a page the model can be told about but cannot read, which is a
            # guaranteed wasted step, so it is dropped rather than surfaced.
            continue
        sections.append(
            {
                "title": (section.get("title") or "").strip() or "UNTITLED",
                "type": section.get("type") or "other",
                "text": text,
            }
        )

    if not sections:
        raise NoesisUnavailable(
            f"{parser_name()} returned no readable sections for {draft_id!r}. "
            f"Check that the parser service is up (GROBID_URL / DOCLING_URL)."
        )

    record = _openreview_record(draft_id)
    return {
        "draft_id": draft_id,
        "title": (record.get("title") or extracted.get("title") or "").strip(),
        "venue": record.get("venue") or "ICLR.cc/2024/Conference",
        "decision": record.get("decision") or "",
        "reference_count": len(extracted.get("references") or []),
        "sections": sections,
        "parser": parser_name(),
    }


def _openreview_record(draft_id: str) -> dict:
    """Title/venue/decision from the OpenReview JSON, if it is on disk.

    Optional on purpose: the PDF alone is enough to serve every ``DraftPort``
    method, and a missing record should not turn a working adapter into a
    failing one. It only improves the ``ManuscriptProfile``.
    """
    path = paths().openreview_dir / f"{draft_id}.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        "title": raw.get("title") or (raw.get("content") or {}).get("title"),
        "venue": raw.get("venue"),
        "decision": raw.get("decision"),
    }


def _from_payload(payload: dict) -> Manuscript:
    return Manuscript(
        draft_id=payload["draft_id"],
        title=payload.get("title", ""),
        venue=payload.get("venue", ""),
        decision=payload.get("decision", ""),
        reference_count=int(payload.get("reference_count", 0)),
        sections=tuple(
            Section(s["title"], s.get("type", "other"), s["text"]) for s in payload["sections"]
        ),
        # Empty by construction, and that is deliberate. ``review_units`` are the
        # human reviewer concerns this project is *scored against*. The fixture
        # bundle carries them on the same object, and ``FixtureDraft.profile``
        # reports their count in ``extra`` -- so a fixture-backed agent can read
        # how many concerns exist before it finds any. That is label leakage,
        # small but real; it is not this adapter's to fix, and this adapter does
        # not reproduce it. See COMPARABILITY.md.
        review_units=(),
    )
