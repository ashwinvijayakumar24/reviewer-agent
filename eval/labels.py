"""The human labels, and the content address that keeps two label sets apart.

What a label is
---------------
One *review unit*: an atomized fragment of a human ICLR review, either a
``weakness`` or a ``question``. The companion project's atomizer splits a
reviewer's free text into these units with an LLM and then weights them
deterministically; this module consumes the result. The agent's findings are
scored against these units, and the 18-node DAG is scored against the same
ones -- that identity is the whole basis of the head-to-head claim.

Why the snapshot id is content-addressed
----------------------------------------
The companion project accumulated three mutually incompatible retrieval label
snapshots. Numbers computed against one were, for a while, compared against
numbers computed against another, and nothing in the data said they should not
be. The fix was a fingerprint over the label content itself, carried into the
run's config hash. Same mechanism here: :attr:`LabelSnapshot.snapshot_id` is a
SHA-256 over every unit's draft, kind, text and severity weight. Change one
character of one unit and the id changes, the config hash changes, and the two
runs land in different groups on the board where they cannot be differenced.

Severity weighting
------------------
Reused verbatim from the companion project's
``scripts/eval/atomize_reviews.py`` (``compute_severity_weight``, lines
165-171) rather than reinvented -- a second, differently-shaped weighting would
make the head-to-head incomparable on exactly the axis it is meant to compare::

    weight = (1.0 - rating / 10.0) * (confidence / 5.0)
    if in_meta:
        weight *= 1.5
    return round(max(0.1, min(1.0, weight)), 4)

The reading: a *low* rating from a *confident* reviewer is a severe weakness,
and a weakness the area chair repeated in the meta-review is more severe still.
Missing rating and confidence fall back to 5.0 and 3.0, the scale midpoints,
which is also what the source does.

Fixture layout (produced by ``scripts/build_fixtures.py``)::

    fixtures/<draft_id>/review_units.json   {"units": [{"kind", "text", ...}]}
    fixtures/<draft_id>/sections/...        manuscript sections
    fixtures/<draft_id>/references/...      reference-chunk corpus

The loader tolerates every part of that being absent. A fresh clone whose
fixtures have not landed yet gets an empty snapshot with a stable id, not an
exception -- the tests here build their own fixture in a temp directory.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

#: Bumped when the unit shape changes incompatibly. Part of the snapshot id, so
#: an old snapshot can never masquerade as a new one.
LABELS_SCHEMA_VERSION = 1

#: The only two kinds the companion atomizer emits. Anything else is coerced,
#: with the same question-mark heuristic the source uses.
UNIT_KINDS = ("weakness", "question")

REVIEW_UNITS_FILENAME = "review_units.json"

_LEADING_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?")


def _numeric(value: Any, default: float) -> float:
    """Coerce a possibly-messy OpenReview field to a float.

    Ratings arrive as ``"5: marginally below the acceptance threshold"`` about
    as often as they arrive as ``5``. Taking the leading number is what the
    source atomizer does; anything else would silently reweight the labels.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if value in ("", None):
        return default
    match = _LEADING_NUMBER.match(str(value).strip())
    return float(match.group(0)) if match else default


def compute_severity_weight(rating: Any, confidence: Any, in_meta: bool) -> float:
    """Deterministic severity weight in ``[0.1, 1.0]``.

    Reproduced from the companion project's ``compute_severity_weight`` so the
    two systems weight the same unit identically. Do not "improve" this: any
    change here silently invalidates every previously recorded comparison, and
    the snapshot id will not catch it because the id covers the labels, not the
    function that produced them.
    """
    rating_value = max(0.0, min(10.0, _numeric(rating, 5.0)))
    confidence_value = max(1.0, min(5.0, _numeric(confidence, 3.0)))
    weight = (1.0 - rating_value / 10.0) * (confidence_value / 5.0)
    if in_meta:
        weight *= 1.5
    return round(max(0.1, min(1.0, weight)), 4)


@dataclass(frozen=True)
class ReviewUnit:
    """One atomized human review point.

    ``unit_id`` is stable and human-readable (``<draft>::<reviewer>::07``) so a
    disagreement between the agent and the DAG can be looked at by hand. The
    companion project builds it the same way.
    """

    unit_id: str
    draft_id: str
    kind: str
    text: str
    severity_weight: float = 0.3
    reviewer: str = "anon"

    def fingerprint_parts(self) -> tuple[str, str, str, str]:
        """The fields that enter the snapshot id.

        ``reviewer`` is excluded on purpose: OpenReview reviewer handles are
        assigned per-venue and re-pseudonymising them must not invalidate a
        snapshot whose actual content is unchanged.
        """
        return (self.draft_id, self.unit_id, self.kind, self.text)


@dataclass(frozen=True)
class LabelSnapshot:
    """An immutable set of review units, addressed by its own content.

    ``skipped`` records units that were present in the fixture but unusable
    (empty text, unparsable file). They are counted, never dropped silently --
    a snapshot whose ``n`` is quietly three short is worse than one that says
    it lost three.
    """

    units: tuple[ReviewUnit, ...] = ()
    #: ``(source path, reason)`` for anything that did not become a unit.
    skipped: tuple[tuple[str, str], ...] = ()
    root: str = ""

    @property
    def snapshot_id(self) -> str:
        """SHA-256 over the label content. Stable across processes.

        Units are sorted before hashing so filesystem iteration order cannot
        change the id of an unchanged label set.
        """
        payload = json.dumps(
            {
                "schema": LABELS_SCHEMA_VERSION,
                "units": sorted(
                    [
                        [*unit.fingerprint_parts(), f"{unit.severity_weight:.4f}"]
                        for unit in self.units
                    ]
                ),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @property
    def n(self) -> int:
        return len(self.units)

    def draft_ids(self) -> list[str]:
        return sorted({unit.draft_id for unit in self.units})

    def for_draft(self, draft_id: str) -> list[ReviewUnit]:
        """Units for one manuscript, in stable ``unit_id`` order."""
        return sorted(
            (u for u in self.units if u.draft_id == draft_id),
            key=lambda u: u.unit_id,
        )

    def total_severity(self) -> float:
        return round(sum(u.severity_weight for u in self.units), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": LABELS_SCHEMA_VERSION,
            "snapshot_id": self.snapshot_id,
            "n_units": self.n,
            "n_drafts": len(self.draft_ids()),
            "n_skipped": len(self.skipped),
            "skipped": [{"source": s, "reason": r} for s, r in self.skipped],
            "root": self.root,
        }


@dataclass
class _Accumulator:
    """Mutable scratch space so the loader stays a flat function."""

    units: list[ReviewUnit] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)


def _units_from_payload(
    payload: Mapping[str, Any],
    draft_id: str,
    source: str,
    acc: _Accumulator,
) -> None:
    raw_units = payload.get("units")
    if not isinstance(raw_units, list):
        acc.skipped.append((source, "no 'units' list"))
        return
    # Review-level defaults; the fixture may carry them per file or per unit.
    file_rating = payload.get("rating")
    file_confidence = payload.get("confidence")
    file_reviewer = str(payload.get("reviewer") or "anon")
    for index, raw in enumerate(raw_units, start=1):
        if not isinstance(raw, Mapping):
            acc.skipped.append((source, f"unit {index}: not an object"))
            continue
        text = str(raw.get("text") or "").strip()
        if not text:
            acc.skipped.append((source, f"unit {index}: empty text"))
            continue
        kind = str(raw.get("kind") or "weakness").strip().lower()
        if kind not in UNIT_KINDS:
            # Same fallback as the source atomizer: a trailing question mark is
            # the only signal available once the declared kind is unusable.
            kind = "question" if "?" in text else "weakness"
        reviewer = str(raw.get("reviewer") or file_reviewer)
        weight = raw.get("severity_weight")
        if isinstance(weight, (int, float)) and not isinstance(weight, bool):
            severity = round(max(0.1, min(1.0, float(weight))), 4)
        else:
            severity = compute_severity_weight(
                raw.get("rating", file_rating),
                raw.get("confidence", file_confidence),
                bool(raw.get("in_meta", False)),
            )
        unit_id = str(raw.get("unit_id") or f"{draft_id}::{reviewer}::{index:02d}")
        acc.units.append(
            ReviewUnit(
                unit_id=unit_id,
                draft_id=draft_id,
                kind=kind,
                text=text,
                severity_weight=severity,
                reviewer=reviewer,
            )
        )


def load_snapshot(fixtures_root: str | Path = "fixtures") -> LabelSnapshot:
    """Load every ``review_units.json`` under ``fixtures_root``.

    Deterministic: draft directories are visited in sorted order and units keep
    their file order within a draft, so two loads of the same tree produce
    identical unit sequences and therefore an identical snapshot id.

    A missing root is not an error. Agent F1 produces the fixture bundle in
    parallel with this module, and CI on a branch where it has not landed yet
    should report an empty snapshot -- ``n=0`` is a publishable measurement --
    rather than fail at import time.
    """
    root = Path(fixtures_root)
    acc = _Accumulator()
    if not root.exists():
        return LabelSnapshot(units=(), skipped=(), root=str(root))
    for draft_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        source_path = draft_dir / REVIEW_UNITS_FILENAME
        if not source_path.exists():
            continue
        source = str(source_path)
        try:
            payload = json.loads(source_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            acc.skipped.append((source, f"unreadable: {exc}"))
            continue
        if not isinstance(payload, Mapping):
            acc.skipped.append((source, "top level is not an object"))
            continue
        _units_from_payload(payload, draft_dir.name, source, acc)
    return LabelSnapshot(
        units=tuple(acc.units),
        skipped=tuple(acc.skipped),
        root=str(root),
    )


def snapshot_from_units(units: Sequence[ReviewUnit]) -> LabelSnapshot:
    """Build a snapshot from units already in memory. For tests and slicing."""
    return LabelSnapshot(units=tuple(units))
