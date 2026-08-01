"""Loading and normalising the committed fixture bundle.

The bundle is plain JSON written by ``scripts/build_fixtures.py``. Nothing in
here imports Noesis, PyMuPDF, numpy or an HTTP client -- that is the whole
point, and it is what ``tests/test_ports_conformance.py`` enforces.

Everything is loaded once and memoised at module scope. The bundle is 2.7 MB of
text, so re-reading it per tool call would put JSON parsing on the hot path of
an agent loop whose latency this repo intends to measure.
"""

from __future__ import annotations

import functools
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

# Repo root, then ``fixtures/``. Overridable so a benchmark can point at a
# larger locally-generated bundle without editing code; ``fixtures/large/`` is
# gitignored for exactly that.
_ENV_VAR = "REVIEWER_AGENT_FIXTURES"
_DEFAULT_DIR = Path(__file__).resolve().parents[2] / "fixtures"

_WORD = re.compile(r"[a-z0-9]+")
_WHITESPACE = re.compile(r"\s+")

# Closed-class words carry no retrieval signal but do match everywhere, which is
# how a nonsense query ends up "finding" something. Kept deliberately short:
# domain stopword lists are a tuning knob, and a long one here would quietly
# become part of the retrieval quality being compared.
STOPWORDS = frozenset(
    """
    a an and are as at be been but by can did do does for from had has have how
    if in into is it its no not of on or such that the their then there these
    this to was were what when where which who why will with would you your
    """.split()
)


class FixtureDataError(RuntimeError):
    """The bundle is missing or malformed. Never raised at import time."""


@dataclass(frozen=True)
class Section:
    """One manuscript section.

    ``title`` is the *addressable* title, with any leading section numbering
    stripped: "INTRODUCTION", not "1 INTRODUCTION". That is not cosmetic.
    GROBID emits bare titles, the fixture PDFs carry numbered ones, and
    ``get_section`` resolves by exact-or-casefold match -- so leaving the
    numbering in meant a title that resolved under one adapter raised
    ``ToolError`` under the other. That difference would land directly in the
    published Phase A tool-error rate, error-recovery rate and
    steps-to-completion, none of which are about the agent.

    ``raw_title`` keeps the numbering so nothing is lost and a section can be
    traced back to the PDF. It defaults to ``title``, and it is appended rather
    than inserted because ``adapters/noesis`` constructs ``Section``
    positionally with three arguments and that must stay valid.
    """

    title: str
    type: str
    text: str
    raw_title: str = ""

    def __post_init__(self) -> None:
        if not self.raw_title:
            object.__setattr__(self, "raw_title", self.title)


@dataclass(frozen=True)
class ReviewUnit:
    """One atomic human reviewer concern. The label, not an input."""

    reviewer: str
    kind: str
    text: str


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    text: str


@dataclass(frozen=True)
class Manuscript:
    draft_id: str
    title: str
    venue: str
    decision: str
    reference_count: int
    sections: tuple[Section, ...]
    review_units: tuple[ReviewUnit, ...]

    @functools.cached_property
    def addressable_sections(self) -> tuple[Section, ...]:
        """``sections``, with every title made unique. Use this, not ``sections``.

        Titles are the addressing scheme, so two sections called "CAN WE
        GENERALIZE" make one of them permanently unreachable -- ``get_section``
        would resolve both to whichever won the dict, and no error would ever be
        raised to say so. GROBID produces exactly this on ``cXs5md5wAq``.

        The decision, taken here rather than in either adapter so both inherit
        it: a repeated title gets a " (2)", " (3)" suffix in document order.
        Nothing is dropped and nothing is merged, ``list_sections`` shows the
        model the disambiguated names it must actually use, and the original is
        still on ``raw_title``. The alternatives were both worse -- dropping
        loses content silently, and merging invents a section the paper does not
        have.
        """
        seen: dict[str, int] = {}
        out: list[Section] = []
        for section in self.sections:
            key = section.title.casefold()
            seen[key] = seen.get(key, 0) + 1
            if seen[key] == 1:
                out.append(section)
                continue
            out.append(
                Section(
                    title=f"{section.title} ({seen[key]})",
                    type=section.type,
                    text=section.text,
                    raw_title=section.raw_title,
                )
            )
        return tuple(out)

    @functools.cached_property
    def full_text(self) -> str:
        """Whitespace-normalised concatenation, for the anchor check.

        Normalised at load rather than per call: ``AnchorPort.verify`` is the
        cheapest and highest-frequency tool in the set, so anything it does per
        call shows up directly in the loop's wall clock.
        """
        return normalise(" ".join(section.text for section in self.sections))

    @functools.cached_property
    def section_by_title(self) -> dict[str, Section]:
        return {section.title: section for section in self.addressable_sections}


def fixtures_dir() -> Path:
    return Path(os.environ.get(_ENV_VAR) or _DEFAULT_DIR)


def normalise(text: str) -> str:
    """Collapse runs of whitespace. Nothing else.

    Case and punctuation are preserved because the anchor check is a *verbatim*
    check: lowercasing here would make "we prove convergence" match a quote the
    manuscript never contains, which is precisely the failure the anchor tool
    exists to catch. PDF extraction reflows lines, so whitespace is the one
    difference that is an artefact rather than a discrepancy.
    """
    return _WHITESPACE.sub(" ", text).strip()


def tokenise(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords removed."""
    return [token for token in _WORD.findall(text.lower()) if token not in STOPWORDS]


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise FixtureDataError(
            f"fixture bundle file missing: {path}. Regenerate with "
            f"NOESIS_PATH=... python scripts/build_fixtures.py"
        )
    return json.loads(path.read_text())


@functools.lru_cache(maxsize=1)
def load_index() -> dict:
    return _read_json(fixtures_dir() / "index.json")


@functools.lru_cache(maxsize=None)
def load_manuscript(draft_id: str) -> Manuscript:
    raw = _read_json(fixtures_dir() / "manuscripts" / f"{draft_id}.json")
    return Manuscript(
        draft_id=raw["draft_id"],
        title=raw.get("title", ""),
        venue=raw.get("venue", ""),
        decision=raw.get("decision", ""),
        reference_count=int(raw.get("reference_count", 0)),
        sections=tuple(
            Section(
                s["title"],
                s.get("type", "other"),
                s["text"],
                s.get("raw_title", ""),
            )
            for s in raw["sections"]
        ),
        review_units=tuple(
            ReviewUnit(u.get("reviewer", ""), u.get("kind", "weakness"), u["text"])
            for u in raw.get("review_units", [])
        ),
    )


@functools.lru_cache(maxsize=None)
def load_chunks(draft_id: str) -> tuple[Chunk, ...]:
    raw = _read_json(fixtures_dir() / "corpora" / f"{draft_id}.json")
    return tuple(Chunk(c["doc_id"], c["text"]) for c in raw["chunks"])


def draft_ids() -> list[str]:
    return [entry["draft_id"] for entry in load_index()["drafts"]]
