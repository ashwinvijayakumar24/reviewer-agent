"""Labels: content-addressed, deterministic, and weighted the same as Noesis.

The fixture bundle under ``fixtures/`` is produced by a different agent, so
every test here builds its own tree in ``tmp_path``. That is also the honest
test of the loader's tolerance: a fresh clone whose fixtures have not landed
must still import and report ``n=0``.
"""

from __future__ import annotations

import json

from eval.labels import (
    LabelSnapshot,
    ReviewUnit,
    compute_severity_weight,
    load_snapshot,
    snapshot_from_units,
)


def write_fixture(root, draft_id: str, payload: dict) -> None:
    draft = root / draft_id
    draft.mkdir(parents=True, exist_ok=True)
    (draft / "review_units.json").write_text(json.dumps(payload), encoding="utf-8")


BASE = {
    "reviewer": "Reviewer_ab12",
    "rating": "3: reject, not good enough",
    "confidence": 4,
    "units": [
        {"kind": "weakness", "text": "No ablation isolates the attention head count."},
        {"kind": "question", "text": "How does this behave on heterophilous graphs?"},
    ],
}


# --- severity weighting, reused from the companion atomizer ----------------


def test_severity_weight_matches_the_noesis_formula():
    # (1 - 3/10) * (4/5) = 0.56
    assert compute_severity_weight(3, 4, False) == 0.56
    # meta-review multiplier
    assert compute_severity_weight(3, 4, True) == 0.84
    # clamped to 1.0
    assert compute_severity_weight(0, 5, True) == 1.0
    # floored at 0.1
    assert compute_severity_weight(10, 5, False) == 0.1


def test_severity_weight_parses_openreview_prose_and_falls_back():
    assert compute_severity_weight("3: reject", 4, False) == 0.56
    # midpoint defaults: (1 - 5/10) * (3/5) = 0.3
    assert compute_severity_weight(None, None, False) == 0.3
    assert compute_severity_weight("", "", False) == 0.3


# --- snapshot id is content-addressed --------------------------------------


def test_snapshot_id_is_stable_for_identical_content(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_fixture(a, "draft_1", BASE)
    write_fixture(b, "draft_1", BASE)
    assert load_snapshot(a).snapshot_id == load_snapshot(b).snapshot_id


def test_snapshot_id_changes_when_a_unit_changes(tmp_path):
    a = tmp_path / "a"
    write_fixture(a, "draft_1", BASE)
    before = load_snapshot(a).snapshot_id

    mutated = json.loads(json.dumps(BASE))
    mutated["units"][0]["text"] += " (also: no seed is reported)"
    write_fixture(a, "draft_1", mutated)
    assert load_snapshot(a).snapshot_id != before


def test_snapshot_id_changes_when_severity_changes(tmp_path):
    a = tmp_path / "a"
    write_fixture(a, "draft_1", BASE)
    before = load_snapshot(a).snapshot_id

    reweighted = json.loads(json.dumps(BASE))
    reweighted["rating"] = 8
    write_fixture(a, "draft_1", reweighted)
    assert load_snapshot(a).snapshot_id != before


def test_snapshot_id_changes_when_a_unit_is_added(tmp_path):
    a = tmp_path / "a"
    write_fixture(a, "draft_1", BASE)
    before = load_snapshot(a).snapshot_id

    grown = json.loads(json.dumps(BASE))
    grown["units"].append({"kind": "weakness", "text": "Figure 3 has no error bars."})
    write_fixture(a, "draft_1", grown)
    assert load_snapshot(a).snapshot_id != before


def test_snapshot_id_ignores_reviewer_renaming(tmp_path):
    """Re-pseudonymising a handle must not invalidate an unchanged label set."""
    a = tmp_path / "a"
    write_fixture(a, "draft_1", BASE)
    before = load_snapshot(a).snapshot_id

    renamed = json.loads(json.dumps(BASE))
    renamed["reviewer"] = "Reviewer_zz99"
    for index, unit in enumerate(renamed["units"], start=1):
        unit["unit_id"] = f"draft_1::Reviewer_ab12::{index:02d}"
    write_fixture(a, "draft_1", renamed)
    assert load_snapshot(a).snapshot_id == before


# --- loader ----------------------------------------------------------------


def test_loader_is_deterministic_and_ordered(tmp_path):
    write_fixture(tmp_path, "draft_b", BASE)
    write_fixture(tmp_path, "draft_a", BASE)
    first = load_snapshot(tmp_path)
    second = load_snapshot(tmp_path)
    assert [u.unit_id for u in first.units] == [u.unit_id for u in second.units]
    assert first.draft_ids() == ["draft_a", "draft_b"]
    assert first.n == 4


def test_loader_tolerates_a_missing_fixture_bundle(tmp_path):
    snapshot = load_snapshot(tmp_path / "not_built_yet")
    assert snapshot.n == 0
    assert snapshot.snapshot_id  # stable id for the empty set, not an exception


def test_unusable_units_are_counted_not_dropped(tmp_path):
    write_fixture(
        tmp_path,
        "draft_1",
        {"units": [{"kind": "weakness", "text": "   "}, {"kind": "weakness", "text": "ok"}]},
    )
    write_fixture(tmp_path, "draft_2", {"reviews": []})
    snapshot = load_snapshot(tmp_path)
    assert snapshot.n == 1
    assert len(snapshot.skipped) == 2


def test_unknown_kind_falls_back_on_the_question_mark_heuristic(tmp_path):
    write_fixture(
        tmp_path,
        "draft_1",
        {"units": [{"kind": "nitpick", "text": "Why is Table 2 missing?"},
                   {"kind": "nitpick", "text": "Table 2 is missing."}]},
    )
    kinds = [u.kind for u in load_snapshot(tmp_path).for_draft("draft_1")]
    assert kinds == ["question", "weakness"]


def test_explicit_severity_weight_is_respected(tmp_path):
    write_fixture(
        tmp_path,
        "draft_1",
        {"units": [{"kind": "weakness", "text": "x", "severity_weight": 0.9}]},
    )
    assert load_snapshot(tmp_path).units[0].severity_weight == 0.9


def test_in_memory_snapshot_matches_a_loaded_one(tmp_path):
    write_fixture(tmp_path, "draft_1", BASE)
    loaded = load_snapshot(tmp_path)
    rebuilt = snapshot_from_units(loaded.units)
    assert rebuilt.snapshot_id == loaded.snapshot_id


def test_empty_snapshots_agree():
    assert LabelSnapshot().snapshot_id == snapshot_from_units([]).snapshot_id


def test_total_severity_is_reported(tmp_path):
    write_fixture(tmp_path, "draft_1", BASE)
    snapshot = load_snapshot(tmp_path)
    # (1 - 3/10) * (4/5) = 0.56 for both units
    assert snapshot.total_severity() == 1.12
    assert all(isinstance(u, ReviewUnit) for u in snapshot.units)
