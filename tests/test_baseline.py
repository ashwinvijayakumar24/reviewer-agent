"""Tests for the DAG baseline and the head-to-head runner.

Two rules shape this file.

**Nothing here spends money and nothing here runs the DAG.** ``run_dag`` makes
eight or more live ``gpt-5.2`` calls; a test suite that invoked it would cost a
few dollars per ``pytest`` and would fail on any machine without a Noesis
checkout, a local Supabase and GROBID. What is tested is everything around it:
the pure scoring, the recall arithmetic, the safety assertions, and the two
identities the comparison rests on.

**Everything that needs Noesis skips cleanly without it.** ``env -u NOESIS_PATH
python3 -m pytest -q`` must be green -- the repo's standing claim is that a
fresh clone with no checkout, no key and no database passes -- so every test
below either uses no Noesis at all or carries the skip marker.
"""

from __future__ import annotations

import json

import pytest

from eval import baseline
from eval import labels as labels_mod
from eval import run_headtohead as h2h

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

needs_noesis = pytest.mark.skipif(
    not baseline.available(),
    reason="needs a Noesis checkout with eval state fixtures (NOESIS_PATH)",
)

DRAFT_IDS = ("10eQ4Cfh8p", "kKRbAY4CXv", "cXs5md5wAq")


# ---------------------------------------------------------------------------
# Import safety -- the standalone claim
# ---------------------------------------------------------------------------


def test_importing_baseline_touches_no_noesis(monkeypatch):
    """``import eval.baseline`` with no checkout must not raise.

    The same property ``tests/test_ports_conformance.py`` enforces for the
    adapters. If this module reached for ``app.*`` at import scope, a fresh
    clone's test run would fail at collection.
    """
    monkeypatch.delenv("NOESIS_PATH", raising=False)
    import importlib

    module = importlib.reload(baseline)
    assert module.available() is False


def test_available_is_false_without_the_variable(monkeypatch):
    monkeypatch.delenv("NOESIS_PATH", raising=False)
    assert baseline.available() is False


# ---------------------------------------------------------------------------
# Pure scoring
# ---------------------------------------------------------------------------


def _unit(uid: str, weight: float, draft: str = "d1") -> labels_mod.ReviewUnit:
    return labels_mod.ReviewUnit(
        unit_id=uid, draft_id=draft, kind="weakness", text=f"text {uid}", severity_weight=weight
    )


def test_severity_recall_is_weighted_not_counted():
    """Two units matched of four is not 0.5 when the weights differ.

    The whole reason ``eval/labels.py`` copies Noesis's weighting verbatim is
    that an unweighted recall answers a different question. This is the test
    that would fail if someone "simplified" it to a count.
    """
    units = [_unit("a", 1.0), _unit("b", 0.1), _unit("c", 0.1), _unit("d", 0.1)]
    assert h2h.severity_recall({"a"}, units) == pytest.approx(1.0 / 1.3)
    assert h2h.severity_recall({"b", "c"}, units) == pytest.approx(0.2 / 1.3)


def test_severity_recall_on_no_units_is_none_not_zero():
    assert h2h.severity_recall({"a"}, []) is None


def test_score_runs_reports_per_run_and_pooled():
    """Pooling raises recall; per-run does not. The two must not be confused."""
    units = [_unit("a", 0.5), _unit("b", 0.5)]
    snapshot = labels_mod.snapshot_from_units(units)
    matches = {"f1": {"a"}, "f2": {"b"}}
    per_run, pooled = h2h.score_runs(
        [("d1", ["f1"]), ("d1", ["f2"])], snapshot, matches
    )
    assert per_run == [0.5, 0.5]
    assert pooled == pytest.approx(1.0)


def test_pooled_subset_takes_the_first_runs_not_the_best():
    """Selecting the best replicate would select on the outcome."""
    runs = [("d1", ["x"]), ("d1", ["y"]), ("d1", ["z"]), ("d2", ["q"])]
    subset = h2h._first_n_per_draft(runs, ("d1", "d2"), 2)
    assert subset == [("d1", ["x"]), ("d1", ["y"]), ("d2", ["q"])]


def test_arm_with_no_quotes_reports_unmeasurable_not_zero():
    """A rate over zero quotes is ``None``. This is the DAG-may-have-no-quotes case."""
    arm = h2h.ArmResult(name="x", runs=1)
    arm.findings_by_run.append(("d1", ["f"]))
    arm.quotes.append(("d1", "f", None))
    arm.verified.append(False)
    assert arm.offered == 0
    assert arm.unverified_quote_rate is None


def test_unverified_rate_counts_only_offered_quotes():
    arm = h2h.ArmResult(name="x", runs=1)
    arm.quotes.extend([("d1", "a", "q1"), ("d1", "b", None), ("d1", "c", "q2")])
    arm.verified.extend([True, False, False])
    assert arm.offered == 2
    assert arm.unverified_quote_rate == pytest.approx(0.5)
    assert arm.verified_findings == 1


@needs_noesis
def test_dag_items_ignores_untexted_tasks():
    """Needs Noesis because the critique-text rule is *its* function.

    ``judge_openreview._critique_text`` is what Noesis's own scoreboard uses to
    turn a task into one comparable string. Reimplementing those twelve lines
    here would be a second definition of what a DAG finding says, free to drift
    from the one the DAG is actually scored under.
    """
    items = baseline.dag_items(
        {
            "revision_tasks": [
                {"id": "t1", "problem": "P", "why_it_matters": "W", "anchor_text": "A"},
                {"id": "t2"},
            ],
            "coverage_gaps": [{"id": "g1", "description": "D"}],
        }
    )
    assert [i.item_id for i in items] == ["t1", "g1"]
    assert items[0].quoted is True
    assert items[1].quoted is False


def test_short_anchor_exemption_predicate_matches_the_gate_rule():
    """``COMPARABILITY.md`` row A1, as a predicate rather than as prose."""
    assert baseline.short_anchor_exempt("we prove") is True
    assert baseline.short_anchor_exempt("we prove that the bound is tight") is False
    assert baseline.short_anchor_exempt("a" * 30) is False


# ---------------------------------------------------------------------------
# The identities the comparison rests on
# ---------------------------------------------------------------------------


@needs_noesis
def test_pricing_tables_agree_across_the_two_projects():
    """``_usages_from_budget`` is only honest while both sides price alike.

    It renames Noesis ledger fields onto ``harness.model.Usage`` and keeps the
    dollar figure Noesis computed. If either price table moves, the head-to-head
    would be comparing dollars computed two ways and would not say so.
    """
    from eval.run_benchmarks import GPT52_PRICE

    baseline.noesis_module_path()
    from app.core.llm_budget import MODEL_PRICING_USD_PER_1M

    price = MODEL_PRICING_USD_PER_1M["gpt-5.2"]
    assert (price.input_per_1m, price.output_per_1m, price.cached_input_per_1m) == GPT52_PRICE


@needs_noesis
def test_labels_are_the_same_units_benchmarks_used():
    """Same 212 texts as the committed bundle; only the weights differ.

    ``BENCHMARKS.md`` reports ``n=212`` under snapshot ``29237d999a88fa15``,
    whose weights all default because the bundle carries no rating or
    confidence. This run weights them properly, so the snapshot id *must*
    differ -- otherwise two different labellings would share a config hash.
    """
    from eval.run_benchmarks import load_fixture_labels

    snapshot = h2h.load_labels(DRAFT_IDS)
    bundle = load_fixture_labels(DRAFT_IDS)

    assert snapshot.n == bundle.n == 212
    mine = {(u.draft_id, u.unit_id): u.text for u in snapshot.units}
    theirs = {(u.draft_id, u.unit_id): u.text for u in bundle.units}
    assert mine == theirs
    assert snapshot.snapshot_id != bundle.snapshot_id
    assert snapshot.total_severity() > bundle.total_severity()


@needs_noesis
def test_severity_weights_are_noesis_own_function():
    """``eval/labels.py`` claims to reproduce the atomizer's weighting. Check it."""
    baseline.noesis_module_path()
    from scripts.eval.atomize_reviews import compute_severity_weight as theirs

    from eval.labels import compute_severity_weight as ours

    for rating, confidence, in_meta in (
        (3, 4, False),
        (6, 2, True),
        ("5: marginally below", 3, False),
        (None, None, True),
        (10, 5, False),
    ):
        assert ours(rating, confidence, in_meta) == theirs(rating, confidence, in_meta)


@needs_noesis
def test_input_state_fixture_exists_for_every_manuscript():
    """One fixture per manuscript, each carrying a real manuscript's worth of text.

    ``state["draft_id"]`` is the Supabase draft UUID from the ingest that wrote
    the fixture, not the OpenReview id -- the two name the same paper at
    different layers, and ``run_dag`` passes the UUID through unchanged so the
    graph sees exactly what it saw then.
    """
    for draft_id in DRAFT_IDS:
        state = baseline.load_input_state(draft_id)
        assert state["draft_id"] and state["draft_id"] != draft_id
        assert len(state["draft_content"]) > 10_000


@needs_noesis
def test_missing_fixture_names_the_file_rather_than_keyerroring():
    with pytest.raises(baseline.NoesisUnavailable) as excinfo:
        baseline.load_input_state("not-a-paper")
    assert "not-a-paper" in str(excinfo.value)


@needs_noesis
def test_verbatim_check_is_noesis_gate_including_its_exemption():
    """A two-word quote verifies against text that does not contain it.

    This is not a bug in this repo and it is not being fixed here: it is
    ``draft_evidence_gate.py:26-27``, the weakness ``COMPARABILITY.md`` A1
    records, and any grounding rate measured with it inherits it.
    """
    haystack = "the manuscript is about job-shop scheduling"
    assert baseline.verbatim_in("we prove", haystack) is True
    assert baseline.short_anchor_exempt("we prove") is True
    assert baseline.verbatim_in("we prove a tight regret bound", haystack) is False


@needs_noesis
def test_pipeline_identity_names_both_halves_of_the_system():
    identity = baseline.pipeline_identity()
    assert len(identity["noesis_pipeline_version"]) == 64
    assert identity["noesis_env:EVAL_SKIP_EXTERNAL_SOURCE_DISCOVERY"] == "1"
    assert identity["noesis_env:EVAL_DISABLE_PRE_REVIEWER_HALT"] == "1"


@needs_noesis
def test_the_dag_arm_never_points_at_production():
    """``assert_local_only`` has no override, and this is the test that says so.

    ``run_dag`` executes Noesis nodes. Every other module in this repo only
    reads; this one runs the pipeline, so the loopback assertion is checked here
    against the exact shape of a production Supabase URL.
    """
    from adapters.noesis.runtime import NoesisUnavailable, assert_local_only

    assert_local_only("http://127.0.0.1:54321")
    with pytest.raises(NoesisUnavailable):
        assert_local_only("https://abcdefghijklmnop.supabase.co")


@needs_noesis
def test_recorded_results_carry_both_systems_identity():
    """A row that names only one of the two systems cannot be read later.

    Every head-to-head record already written must carry the harness's
    configuration *and* the Noesis pipeline version, or the comparison it
    encodes is uninterpretable.
    """
    from pathlib import Path

    from eval.report import ResultSink

    path = Path(h2h.RESULTS_DIR) / f"{h2h.SINK_NAME}.jsonl"
    if not path.exists():
        pytest.skip("no head-to-head results recorded yet")
    read = ResultSink(path).read()
    assert read.records, "the sink exists but holds no records"
    for record in read.records:
        assert record.config.label_snapshot_id
        assert record.config.extra.get("noesis_pipeline_version")
        assert record.config.extra.get("bundle_id")
        assert record.config.adapter_name in {"noesis", "noesis_dag"}
        assert record.metric("severity_weighted_recall_per_run_mean") is not None


@needs_noesis
def test_match_findings_deduplicates_before_paying_for_verdicts():
    """A finding restated across runs is one claim and costs one verdict.

    Uses an injected matcher rather than the live one: the point under test is
    the deduplication, not the judge.
    """
    units = [_unit("a", 1.0)]
    seen: list[int] = []

    def fake_match(items, unit_rows, cache_dir=None, stats=None, **_kw):
        seen.append(len(items))
        return [
            {"noesis_id": item["id"], "unit_id": "a", "cosine": 0.9, "confirmed": True}
            for item in items
        ]

    baseline.noesis_module_path()
    from scripts.eval import match as match_mod

    original = match_mod.match
    match_mod.match = fake_match
    try:
        out = h2h.match_findings(["same", "same", "other"], units)
    finally:
        match_mod.match = original

    assert seen == [2]
    assert out["same"] == {"a"}
    assert out["other"] == {"a"}


@needs_noesis
def test_dag_items_survive_a_round_trip_through_json():
    """The sink and the write-up both serialise these; a dataclass that cannot
    round-trip would lose findings silently."""
    item = baseline.DagItem("t1", "revision_task", "problem text", "anchor", "major")
    assert json.loads(json.dumps(item.to_dict()))["anchor_text"] == "anchor"
