"""Regenerate the committed fixture bundle from a Noesis checkout.

Run by a human, never by a test. The whole point of the bundle is that the test
suite does *not* need a Noesis checkout, so this script's output is committed and
this script itself is dead weight in CI. It lives here so the provenance claim in
``fixtures/PROVENANCE.md`` is reproducible rather than asserted.

    NOESIS_PATH=/path/to/noesis python scripts/build_fixtures.py

What it reads, and why each piece is needed:

``scripts/eval/openreview/ICLR.cc_2024_Conference/<id>.pdf``
    The manuscript under review. Section text is extracted here, with PyMuPDF,
    because the one place Noesis already stores parsed structure
    (``scripts/eval/cache/exports/*.json``) carries section *titles and word
    counts* but no section *text* -- it is stripped upstream by privacy code.
    So the choice is not "reuse GROBID output vs. re-extract"; re-extraction is
    the only option, and the caveats it carries are documented rather than hidden.

``scripts/eval/openreview/ICLR.cc_2024_Conference/<id>.json``
    The OpenReview record: title, venue, decision, and the raw reviewer text.
    Needed here only to recompute the atomization cache keys (below).

``scripts/eval/cache/atomize/<sha256>.json``
    The labels: human reviewer prose already split into atomic weakness/question
    units. The filenames are opaque content hashes, so the paper -> units mapping
    is *recomputed* from the OpenReview records using the same key function as
    ``scripts/eval/atomize_reviews.py``. That function is mirrored in
    ``_atomize_cache_key`` below; if Noesis bumps ``PROMPT_VERSION`` this script
    stops matching and says so loudly rather than emitting an empty bundle.

``scripts/eval/corpora/<paper_id>/*.pdf``
    The resolved reference papers -- the literature the agent searches. Chunked
    to text here. No PDF is copied into this repo: the bundle carries derived
    text only, which is both a size and a licensing decision.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

# The three manuscripts in the bundle. Chosen, not sampled: each one has a
# complete set of atomized review units *and* a populated reference corpus that
# is small enough to ship as text (8-9 reference PDFs rather than the 43 that
# the largest paper in the eval set carries). The selection is deliberately
# domain-diverse -- RL scheduling, PDE solvers, microbial ecology -- so that a
# search query relevant to one manuscript is a genuine miss against another.
DEFAULT_DRAFT_IDS = ("10eQ4Cfh8p", "kKRbAY4CXv", "cXs5md5wAq")

# Mirrors scripts/eval/atomize_reviews.py. Changing it here changes nothing;
# it has to match what Noesis used when it wrote the cache.
ATOMIZE_PROMPT_VERSION = "atomize_reviews_v1"

CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "fixtures"

# Heading keywords, checked against a normalised (lowercased, de-numbered)
# title. Order matters: the first match wins, so "related work" is tested
# before the bare "work"-free fallbacks and "conclusion" before "discussion"
# would ever be reached for "discussion and conclusion".
_SECTION_TYPE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("abstract", ("abstract",)),
    ("references", ("references", "bibliography")),
    ("appendix", ("appendix", "supplementary", "supplemental")),
    ("acknowledgements", ("acknowledg",)),
    ("related_work", ("related work", "prior work", "background", "literature")),
    ("introduction", ("introduction",)),
    ("method", ("method", "approach", "model", "algorithm", "framework", "architecture")),
    ("results", ("result", "evaluation", "experiment", "empirical", "ablation")),
    ("discussion", ("discussion", "limitation", "future work")),
    ("conclusion", ("conclusion", "concluding")),
)

# A line that is nothing but a section number: the ICLR LaTeX template emits
# "3" and "GENERALIZATION-IMPROVING MODEL" as two separate text lines of the
# same block, and without this the bundle would be full of sections titled "4".
_BARE_NUMBER = re.compile(r"^(\d+(\.\d+)*|[A-Z])\.?$")
_LEADING_NUMBER = re.compile(r"^\d+(\.\d+)*\.?\s+")

# Headings are prose. Anything with a partial derivative, a subscript glyph or
# a slash in it is a displayed equation or a figure label that happens to be
# typeset large, and every one of those seen in this corpus is a false positive.
_HEADING_CHARSET = re.compile(r"^[A-Za-z0-9 \-–—'’&:,.()]+$")


class BuildError(RuntimeError):
    """A precondition of the build failed. Always names the missing path."""


# ---------------------------------------------------------------------------
# Noesis source layout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoesisPaths:
    root: Path

    @property
    def eval_dir(self) -> Path:
        return self.root / "scripts" / "eval"

    @property
    def openreview_dir(self) -> Path:
        return self.eval_dir / "openreview" / "ICLR.cc_2024_Conference"

    @property
    def atomize_dir(self) -> Path:
        return self.eval_dir / "cache" / "atomize"

    @property
    def corpora_dir(self) -> Path:
        return self.eval_dir / "corpora"

    def check(self) -> None:
        for label, path in (
            ("OpenReview records", self.openreview_dir),
            ("atomized review cache", self.atomize_dir),
            ("reference corpora", self.corpora_dir),
        ):
            if not path.is_dir():
                raise BuildError(f"missing {label}: {path}")


def _resolve_noesis() -> NoesisPaths:
    raw = os.environ.get("NOESIS_PATH")
    if not raw:
        raise BuildError(
            "NOESIS_PATH is unset. This script -- and only this script -- needs a "
            "Noesis checkout; the committed bundle it writes does not."
        )
    paths = NoesisPaths(Path(raw).expanduser().resolve())
    paths.check()
    return paths


def _atomize_cache_key(paper_id: str, reviewer: str, weaknesses: str, questions: str) -> str:
    """Recompute Noesis's atomization cache filename.

    Byte-for-byte the same construction as ``atomize_reviews.py::_cache_key``:
    a NUL-delimited sha256 over the prompt version and the reviewer's raw text.
    Duplicated rather than imported because importing it would drag the whole
    Noesis backend (and its OpenAI client) onto ``sys.path`` for a hash.
    """
    digest = hashlib.sha256()
    for part in (ATOMIZE_PROMPT_VERSION, paper_id, reviewer, weaknesses, questions):
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# PDF -> sections
# ---------------------------------------------------------------------------


@dataclass
class _Line:
    page: int
    size: float
    first_in_block: bool
    text: str
    label: str = ""
    """Leading section numbering ("3", "A", "IV"), split off from ``text``.

    Recorded at the point the two halves are glued back together rather than
    recovered later with a regex, because at that point it is *known* rather
    than guessed: the label arrived as its own line. A regex over the finished
    title cannot tell the appendix marker in "A REVIEW OF PINNS" from the
    article in "A Review of PINNs".
    """


def _read_lines(pdf: Path) -> list[_Line]:
    """Flatten a PDF to lines, keeping font size and block position.

    ``first_in_block`` is the single most useful signal in here. A real heading
    is its own layout block; bold run-in emphasis ("Dataset:", "Remark.") and
    stray equation fragments typeset in a large math font sit *inside* a
    paragraph block, and filtering on this removes essentially all of them.
    """
    import fitz  # PyMuPDF; imported here so the committed bundle needs no deps

    lines: list[_Line] = []
    with fitz.open(pdf) as doc:
        for page_no in range(doc.page_count):
            for block in doc[page_no].get_text("dict")["blocks"]:
                if block.get("type") != 0:
                    continue
                seen_in_block = 0
                for line in block["lines"]:
                    spans = line["spans"]
                    text = "".join(span["text"] for span in spans).strip()
                    if not text:
                        continue
                    size = round(max(span["size"] for span in spans), 1)
                    lines.append(_Line(page_no, size, seen_in_block == 0, text))
                    seen_in_block += 1
    return _merge_numbered_headings(lines)


def _merge_numbered_headings(lines: list[_Line]) -> list[_Line]:
    """Rejoin "3" + "GENERALIZATION-IMPROVING MODEL" into one heading line.

    The two halves are separate lines of one block at the same font size, and
    the label is the block's first line, so the merged heading inherits the
    label's ``first_in_block`` and stays eligible.

    The label is kept in ``_Line.label`` and deliberately *not* concatenated
    into the text. That is what makes the bundled titles bare
    ("INTRODUCTION") -- which is what GROBID emits, and therefore what
    ``get_section`` has to resolve identically under both adapters.
    """
    out: list[_Line] = []
    skip = False
    for index, line in enumerate(lines):
        if skip:
            skip = False
            continue
        following = lines[index + 1] if index + 1 < len(lines) else None
        if (
            _BARE_NUMBER.match(line.text)
            and following is not None
            and not following.first_in_block
            and following.size == line.size
        ):
            out.append(
                _Line(
                    line.page,
                    line.size,
                    line.first_in_block,
                    following.text,
                    line.text.rstrip("."),
                )
            )
            skip = True
            continue
        out.append(line)
    return out


def _body_size(lines: Iterable[_Line]) -> float:
    """The font size that carries the most characters. That is the body text."""
    weight: collections.Counter[float] = collections.Counter()
    for line in lines:
        weight[line.size] += len(line.text)
    if not weight:
        raise BuildError("no extractable text")
    return weight.most_common(1)[0][0]


def _is_heading(line: _Line, body: float) -> bool:
    """A font-size heuristic, and honestly nothing more than that.

    One signal: set at least half a point larger than the body font, at the top
    of its own layout block, and shaped like prose. It was tuned by reading the
    candidate lists for the three bundled papers, so it should be assumed to
    generalise poorly.

    An earlier version also accepted bold-at-body-size lines, which recovers
    subsection headings ("Unique features of the NEKM") at the cost of also
    accepting algorithm keywords, table column labels and run-in emphasis. That
    branch was dropped: the bundle now carries **top-level sections only**, and
    PROVENANCE.md says so rather than implying GROBID-grade structure.
    """
    if not line.first_in_block:
        return False
    if not 2 <= len(line.text) <= 90:
        return False
    if line.size < body + 0.5:
        return False
    if not _HEADING_CHARSET.match(line.text):
        return False
    # Uppercase or a section number. Not ``isalnum``: a lowercase first letter
    # means the line is a mid-paragraph continuation that happened to break at
    # a block boundary.
    if not (line.text[0].isupper() or line.text[0].isdigit()):
        return False
    return not line.text.endswith((",", ";", ":", "-", "–"))


def _classify(title: str) -> str:
    normalised = _LEADING_NUMBER.sub("", title).strip().lower()
    for section_type, keywords in _SECTION_TYPE_RULES:
        if any(keyword in normalised for keyword in keywords):
            return section_type
    return "other"


def _extract_sections(pdf: Path) -> tuple[str, list[dict[str, str]]]:
    """Return ``(paper_title, sections)`` for one manuscript PDF.

    Everything before the first detected heading is front matter -- title block,
    author list, affiliations -- and is dropped rather than filed under a
    fabricated section name. The document title is taken from the largest-font
    lines on page 1, which is the same signal the heading detector uses.
    """
    lines = _read_lines(pdf)
    body = _body_size(lines)

    first_page = [line for line in lines if line.page == 0]
    title_size = max((line.size for line in first_page), default=body)
    title = " ".join(
        line.text for line in first_page if line.size == title_size and len(line.text) > 3
    ).strip()

    sections: list[dict[str, str]] = []
    current: dict[str, Any] | None = None

    for line in lines:
        if _is_heading(line, body):
            if line.page == 0 and line.size == title_size:
                continue  # the paper title itself, not a section heading
            if current is not None:
                sections.append(_finish(current))
            current = {"title": line.text, "label": line.label, "parts": []}
            continue
        if current is not None:
            current["parts"].append(line.text)

    if current is not None:
        sections.append(_finish(current))

    # A heading with almost nothing under it is a false positive. Keeping it
    # would put a title in ``list_sections`` that pages to an empty string,
    # which costs the model a step to discover.
    sections = [s for s in sections if len(s["text"]) >= 200]
    if not sections:
        raise BuildError(f"{pdf.name}: heading heuristic found no sections")
    return title, _mark_appendices(sections)


def _mark_appendices(sections: list[dict[str, str]]) -> list[dict[str, str]]:
    """Everything after the bibliography is appendix, whatever it is called.

    Keyword matching alone types "A BINET METHOD AND BI-GREENNET METHOD" as
    ``method``, which would tell a triage step that the paper has two method
    sections. Position is the stronger signal here and it costs one pass.
    """
    seen_references = False
    out: list[dict[str, str]] = []
    for section in sections:
        if seen_references and section["type"] != "references":
            section = {**section, "type": "appendix"}
        if section["type"] == "references":
            seen_references = True
        out.append(section)
    return out


def _finish(section: dict[str, Any]) -> dict[str, str]:
    """Emit both the addressable title and the one printed in the PDF.

    ``title`` is bare, matching what GROBID emits for the same paper, so a
    cross-adapter comparison of tool-error and error-recovery rates is measuring
    the agent rather than two heading conventions. ``raw_title`` keeps the
    printed form ("3 GENERALIZATION-IMPROVING MODEL") so nothing is lost and a
    section can still be found in the source PDF.
    """
    text = re.sub(r"[ \t]+", " ", " ".join(section["parts"])).strip()
    label = section.get("label") or ""
    title = section["title"]
    return {
        "title": title,
        "raw_title": f"{label} {title}".strip() if label else title,
        "type": _classify(title),
        "text": text,
    }


def _duplicate_titles(sections: list[dict[str, str]]) -> list[str]:
    """Titles that appear more than once, for the build log.

    Disambiguation itself lives in ``Manuscript.addressable_sections``, not
    here, so that the Noesis-backed adapter -- whose GROBID output really does
    contain repeated headings -- inherits the same handling instead of silently
    losing a section to a dict collision. This function only reports, so a
    regenerated bundle cannot introduce duplicates unnoticed.
    """
    counts: collections.Counter[str] = collections.Counter(
        section["title"].casefold() for section in sections
    )
    return sorted(title for title, count in counts.items() if count > 1)


# ---------------------------------------------------------------------------
# PDF -> chunks
# ---------------------------------------------------------------------------


def _plain_text(pdf: Path) -> str:
    import fitz

    with fitz.open(pdf) as doc:
        raw = "\n".join(page.get_text() for page in doc)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{2,}", "\n", raw)).strip()


def _chunk(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Fixed-width sliding window, no sentence awareness.

    Deliberately dumb: the fixture corpus exists to exercise control flow, not
    to be a retrieval-quality baseline. A smarter chunker here would make the
    fixture adapter's scores look better than the Noesis adapter's for reasons
    that have nothing to do with the agent.
    """
    chunks: list[str] = []
    step = max(1, size - overlap)
    for start in range(0, max(1, len(text)), step):
        piece = text[start : start + size].strip()
        if len(piece) >= 200:
            chunks.append(piece)
        if start + size >= len(text):
            break
    return chunks


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def _count_references(sections: list[dict[str, str]]) -> int:
    """Count year markers in the references section.

    An approximation, computed once here so the adapter never has to guess, and
    reported as such. It counts a 4-digit year introduced by a comma or an open
    paren, which covers both bibliography styles present in the bundle (numeric
    ``[1] ... (2019): 904-916`` and author-year ``..., 1979.``). Spot-checked
    against a bracket-entry count on the one numeric-style paper: 32 vs 33.
    ``ManuscriptProfile`` uses it for triage only; nothing scores on it.
    """
    text = " ".join(s["text"] for s in sections if s["type"] == "references")
    return len(re.findall(r"[,(]\s*(?:19|20)\d{2}[a-z]?[).,;]", text))


def _load_review_units(paths: NoesisPaths, record: dict[str, Any]) -> list[dict[str, str]]:
    paper_id = record["paper_id"]
    units: list[dict[str, str]] = []
    misses = 0
    for review in record.get("reviews", []):
        key = _atomize_cache_key(
            paper_id,
            review.get("reviewer", ""),
            review.get("weaknesses", ""),
            review.get("questions", ""),
        )
        cached = paths.atomize_dir / f"{key}.json"
        if not cached.exists():
            misses += 1
            continue
        payload = json.loads(cached.read_text())
        for unit in payload.get("units", []):
            units.append(
                {
                    "reviewer": review.get("reviewer", ""),
                    "kind": unit.get("kind", "weakness"),
                    "text": unit.get("text", ""),
                }
            )
    if misses:
        raise BuildError(
            f"{paper_id}: {misses} of {len(record.get('reviews', []))} reviews have no "
            f"atomization cache entry. ATOMIZE_PROMPT_VERSION is probably stale "
            f"(currently {ATOMIZE_PROMPT_VERSION!r})."
        )
    return units


def build(draft_ids: tuple[str, ...]) -> dict[str, Any]:
    paths = _resolve_noesis()
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    (FIXTURES_DIR / "manuscripts").mkdir(exist_ok=True)
    (FIXTURES_DIR / "corpora").mkdir(exist_ok=True)

    index: list[dict[str, Any]] = []

    for draft_id in draft_ids:
        pdf = paths.openreview_dir / f"{draft_id}.pdf"
        record_path = paths.openreview_dir / f"{draft_id}.json"
        corpus_dir = paths.corpora_dir / draft_id
        for label, path in (("manuscript PDF", pdf), ("OpenReview record", record_path)):
            if not path.exists():
                raise BuildError(f"{draft_id}: missing {label}: {path}")
        reference_pdfs = sorted(corpus_dir.glob("*.pdf"))
        if not reference_pdfs:
            raise BuildError(f"{draft_id}: reference corpus {corpus_dir} is empty")

        record = json.loads(record_path.read_text())
        _, sections = _extract_sections(pdf)
        units = _load_review_units(paths, record)

        manuscript = {
            "draft_id": draft_id,
            "title": record.get("title", "").strip(),
            "venue": record.get("venue", ""),
            "decision": record.get("decision", ""),
            "source_pdf": f"openreview/ICLR.cc_2024_Conference/{draft_id}.pdf",
            "sections": sections,
            "review_units": units,
            "reference_count": _count_references(sections),
        }
        duplicates = _duplicate_titles(sections)
        if duplicates:
            print(
                f"  note: {draft_id} repeats section title(s) "
                f"{', '.join(duplicates)}; they are suffixed at load time by "
                f"Manuscript.addressable_sections, not dropped."
            )
        (FIXTURES_DIR / "manuscripts" / f"{draft_id}.json").write_text(
            json.dumps(manuscript, indent=1, ensure_ascii=False) + "\n"
        )

        chunks: list[dict[str, str]] = []
        unreadable: list[str] = []
        for ref in reference_pdfs:
            try:
                text = _plain_text(ref)
            except Exception as exc:  # noqa: BLE001 -- a bad PDF is data, not a bug
                # Noesis's corpus contains at least one truncated download. It
                # is named in the manifest rather than silently skipped, so the
                # reference-doc count in PROVENANCE.md reconciles.
                unreadable.append(f"{ref.stem}: {type(exc).__name__}")
                continue
            for piece in _chunk(text):
                chunks.append({"doc_id": ref.stem, "text": piece})
        readable = len(reference_pdfs) - len(unreadable)
        (FIXTURES_DIR / "corpora" / f"{draft_id}.json").write_text(
            json.dumps(
                {"draft_id": draft_id, "unreadable_sources": unreadable, "chunks": chunks},
                indent=1,
                ensure_ascii=False,
            )
            + "\n"
        )

        index.append(
            {
                "draft_id": draft_id,
                "title": manuscript["title"],
                "sections": len(sections),
                "review_units": len(units),
                "renamed_titles": sum(
                    1 for section in sections if section["raw_title"] != section["title"]
                ),
                "duplicate_titles": duplicates,
                "reference_docs": readable,
                "unreadable_sources": unreadable,
                "chunks": len(chunks),
            }
        )
        print(
            f"{draft_id}: {len(sections)} sections, {len(units)} review units, "
            f"{readable} reference docs ({len(unreadable)} unreadable), "
            f"{len(chunks)} chunks"
        )

    bundle = {
        "schema": 1,
        "source": "noesis scripts/eval (ICLR 2024 OpenReview eval set)",
        "chunk_chars": CHUNK_CHARS,
        "chunk_overlap": CHUNK_OVERLAP,
        "drafts": index,
    }
    (FIXTURES_DIR / "index.json").write_text(json.dumps(bundle, indent=1) + "\n")
    return bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draft-ids",
        nargs="+",
        default=list(DEFAULT_DRAFT_IDS),
        help="OpenReview paper ids to bundle (default: the three committed ones)",
    )
    args = parser.parse_args(argv)
    try:
        bundle = build(tuple(args.draft_ids))
    except BuildError as exc:
        print(f"build_fixtures: {exc}", file=sys.stderr)
        return 1
    totals = bundle["drafts"]
    print(
        f"\n{len(totals)} manuscripts, "
        f"{sum(d['sections'] for d in totals)} sections, "
        f"{sum(d['review_units'] for d in totals)} review units, "
        f"{sum(d['reference_docs'] for d in totals)} reference docs, "
        f"{sum(d['chunks'] for d in totals)} chunks"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
