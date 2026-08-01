"""Tests for the orchestrated head-to-head runner.

Same two rules as ``tests/test_baseline.py``.

**Nothing here spends money and nothing here runs the DAG.** The DAG arm this
comparison is against is *read back out of the sink*, so the one thing worth
testing about it is that the read is by config hash and refuses to invent a
baseline when the hash is absent.

**Everything that needs Noesis skips cleanly without it.** The scoping
measurement and the orchestrated arm are exercised against the **fixture**
adapter, which needs no checkout, no key and no database -- the code path is the
same one the Noesis run takes, and the only reason it can be run for free is
that :func:`manuscripts_of` reads the parsed manuscripts off either draft port.
"""

from __future__ import annotations

import json

import pytest

from adapters.fixture import build_domain as build_fixture_domain
from eval import baseline
from eval import labels as labels_mod
from eval import run_headtohead_orchestrated as h2ho
from eval.report import CostSummary, Metric, ResultSink, RunConfig, RunRecord

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

needs_noesis = pytest.mark.skipif(
    not baseline.available(),
    reason="needs a Noesis checkout with eval state fixtures (NOESIS_PATH)",
)


@pytest.fixture(scope="module")
def domain():
    return build_fixture_domain()


# ---------------------------------------------------------------------------
# The DAG arm is read, not re-run
# ---------------------------------------------------------------------------


def test_the_recorded_dag_arm_is_the_one_headtohead_published():
    """The comparison's other half comes from the committed sink, by hash."""
    row = h2ho.dag_row()
    assert row["config_hash"] == h2ho.DAG_CONFIG_HASH
    assert row["label_snapshot_id"] == h2ho.EXPECTED_LABEL_SNAPSHOT
    recall = row["metrics"]["severity_weighted_recall_per_run_mean"]
    assert round(recall[0], 4) == 0.0496 and recall[1] == 6
    pooled = row["metrics"]["severity_weighted_recall_pooled_r2"]
    assert round(pooled[0], 4) == 0.0815 and pooled[1] == 212


def test_a_missing_dag_hash_is_refused_rather_than_defaulted(tmp_path):
    """A comparison with the baseline missing must not proceed with zeros."""
    sink = ResultSink(tmp_path / "empty.jsonl")
    sink.append(
        RunRecord(
            run_id="something-else",
            config=RunConfig(model_name="gpt-5.2", adapter_name="noesis_dag"),
            metrics=(Metric("findings_total", 1.0, 1),),
            cost=CostSummary(),
        )
    )
    with pytest.raises(SystemExit):
        h2ho.dag_row(tmp_path / "empty.jsonl", h2ho.DAG_CONFIG_HASH)


def test_labels_that_moved_stop_the_comparison():
    """A different labelling means different denominators on the two arms."""
    units = [
        labels_mod.ReviewUnit(
            unit_id="u1",
            draft_id="d",
            kind="weakness",
            text="the baseline is missing",
            severity_weight=0.5,
            reviewer="r1",
        )
    ]
    snapshot = labels_mod.snapshot_from_units(units)
    assert snapshot.snapshot_id != h2ho.EXPECTED_LABEL_SNAPSHOT
    with pytest.raises(SystemExit):
        h2ho.assert_comparable_labels(snapshot)


# ---------------------------------------------------------------------------
# T1 under scoping
# ---------------------------------------------------------------------------


def _scope(domain, draft_id, titles, rep=0, worker_id="w1"):
    return h2ho.ScopeRecord(
        draft_id=draft_id,
        rep=rep,
        worker_id=worker_id,
        concern="c",
        sections=tuple(titles),
        slice_chars=len(h2ho._section_text(domain, draft_id, titles)),
        manuscript_chars=len(h2ho.manuscripts_of(domain)[draft_id].full_text),
        steps=1,
        status="complete",
        findings=0,
    )


@needs_noesis
def test_scope_coverage_separates_what_the_arm_saw_from_what_a_worker_saw(domain):
    """The arm-level rate is an upper bound on the per-worker rate, always.

    Two workers, disjoint scopes, one anchor from each scope: both anchors are
    reachable by *some* worker (arm rate 1.0) and each is reachable by half the
    workers (worker rate 0.5). Collapsing the two into one "coverage" number
    would report either 1.0 or 0.5 and call it the answer to both questions.
    """
    draft_id = next(iter(h2ho.manuscripts_of(domain)))
    sections = h2ho.manuscripts_of(domain)[draft_id].addressable_sections
    first, second = sections[0], sections[1]
    scopes = [
        _scope(domain, draft_id, [first.title], worker_id="w1"),
        _scope(domain, draft_id, [second.title], worker_id="w2"),
    ]
    anchors = [(None, first.text[:60]), (None, second.text[:60])]

    out = h2ho.scope_coverage(domain, scopes, anchors, [draft_id])
    assert out["n_anchors"] == 2
    assert out["full_rate"] == 1.0
    assert out["arm_rate"] == 1.0
    assert out["worker_rate"] == 0.5
    assert out["arm_rate"] >= out["worker_rate"]


@needs_noesis
def test_an_anchor_in_no_manuscript_is_a_miss_for_every_worker(domain):
    """H2H's 38% of DAG anchors outside the agent's haystack land here."""
    draft_id = next(iter(h2ho.manuscripts_of(domain)))
    title = h2ho.manuscripts_of(domain)[draft_id].addressable_sections[0].title
    scopes = [_scope(domain, draft_id, [title])]
    out = h2ho.scope_coverage(
        domain, scopes, [(None, "a sentence that is in no manuscript at all")], [draft_id]
    )
    assert out["unattributed"] == 1
    assert out["full_rate"] == 0.0
    assert out["arm_rate"] == 0.0
    assert out["worker_rate"] == 0.0


def test_slice_share_is_a_fraction_of_the_manuscript(domain):
    draft_id = next(iter(h2ho.manuscripts_of(domain)))
    titles = [s.title for s in h2ho.manuscripts_of(domain)[draft_id].addressable_sections]
    whole = _scope(domain, draft_id, titles)
    part = _scope(domain, draft_id, titles[:1])
    assert 0.0 < part.share < whole.share
    assert whole.share <= 1.05  # whitespace normalisation moves it by a hair


# ---------------------------------------------------------------------------
# The arm itself, driven by the free model against the real orchestrator
# ---------------------------------------------------------------------------


def test_orchestrated_arm_records_every_finding_quote_and_scope(domain):
    """The arm's containers are populated by the real orchestrator, for $0.00.

    ``RehearsalModel`` drives the actual ``Orchestrator``, ``Worker`` and
    ``ScopedToolbox``, so this covers the wiring the paid run executes: one
    ``ScopeRecord`` per worker, one quote row per finding, and a verification
    verdict for every one of them.
    """
    from eval.run_benchmarks import RehearsalModel
    from harness.context import TokenCounter
    from harness.model import SpendGuard
    from harness.orchestrator import OrchestratorConfig

    draft_id = next(iter(h2ho.manuscripts_of(domain)))
    arm, scopes = h2ho.orchestrated_arm(
        model=RehearsalModel(),
        domain=domain,
        draft_ids=[draft_id],
        replicates=1,
        counter=TokenCounter(),
        guard=SpendGuard(max_usd=0.0, max_calls=0),
        config=OrchestratorConfig(),
    )
    assert arm.name == "orchestrated" and arm.runs == 1
    assert arm.findings == len(arm.quotes) == len(arm.verified) == len(arm.exempt)
    assert arm.findings > 0
    assert len(arm.wall_clock) == 1
    assert scopes and all(s.draft_id == draft_id for s in scopes)
    assert all(s.sections for s in scopes)
    # Usage is collected per call, not as the run's aggregate: the cache-hit
    # rate HEADTOHEAD.md reports has calls in its denominator.
    assert len(arm.usages) >= len(scopes)


def test_the_config_hash_identifies_both_systems():
    """Orchestrator config, worker prompt and the DAG row are all in the hash."""
    from harness.orchestrator import OrchestratorConfig

    kwargs = dict(
        model_name="gpt-5.2",
        snapshot_id=h2ho.EXPECTED_LABEL_SNAPSHOT,
        bundle_id="b",
        replicates=4,
        dry_run=False,
        tokenizer="tiktoken:cl100k_base",
        dag_hash=h2ho.DAG_CONFIG_HASH,
        cos_threshold=0.44,
        identity={"noesis_git_sha": "abc"},
    )
    base = h2ho.build_run_config(orch_config=OrchestratorConfig(), **kwargs)
    assert base.extra["compared_against"] == h2ho.DAG_CONFIG_HASH
    assert base.extra["orchestrator_config_id"]
    assert base.extra["worker_prompt_id"]

    bigger = h2ho.build_run_config(
        orch_config=OrchestratorConfig(total_worker_steps=24), **kwargs
    )
    assert bigger.config_hash != base.config_hash, (
        "a different worker pool must not share a config hash -- this is the "
        "failure 4d9793f fixed"
    )
    other_dag = h2ho.build_run_config(
        orch_config=OrchestratorConfig(), **{**kwargs, "dag_hash": "0000000000000000"}
    )
    assert other_dag.config_hash != base.config_hash


def test_the_matcher_threshold_is_in_the_config_hash():
    """The defect the recorded row has: ``thresholds={}``.

    ``f4c9c868e2651611`` carries no cosine threshold, so its 0.55 headline and
    its 0.45 sensitivity (HEADTOHEAD_ORCHESTRATED.md Sec.5) are indistinguishable
    by hash -- 19 units and 50 units under one identifier. A property, not a
    pinned integer: any two thresholds must separate, and the value must be
    legible in the row rather than only in the notes prose.
    """
    from harness.orchestrator import OrchestratorConfig

    kwargs = dict(
        model_name="gpt-5.2",
        snapshot_id=h2ho.EXPECTED_LABEL_SNAPSHOT,
        bundle_id="b",
        replicates=4,
        dry_run=False,
        tokenizer="tiktoken:cl100k_base",
        dag_hash=h2ho.DAG_CONFIG_HASH,
        identity={"noesis_git_sha": "abc"},
        orch_config=OrchestratorConfig(),
    )
    calibrated = h2ho.build_run_config(cos_threshold=0.44, **kwargs)
    legacy = h2ho.build_run_config(cos_threshold=0.55, **kwargs)

    assert calibrated.thresholds["match_cos"] == 0.44
    assert legacy.thresholds["match_cos"] == 0.55
    assert calibrated.config_hash != legacy.config_hash, (
        "a recall number scored at 0.44 must not share a config hash with one "
        "scored at 0.55 -- differencing them is the error this guards"
    )


# ---------------------------------------------------------------------------
# The published row
# ---------------------------------------------------------------------------


def test_the_published_row_carries_both_cost_denominators():
    """Every metric HEADTOHEAD.md reports, with its ``n``, or nothing.

    Skips rather than fails when the arm has not been run on this machine: the
    sink is a measurement, not a fixture, and a fresh clone has one row in it.
    """
    read = ResultSink(h2ho.RESULTS_DIR / f"{h2ho.SINK_NAME}.jsonl").read()
    rows = [r for r in read.records if not r.config.extra.get("dry_run")]
    if not rows:
        pytest.skip("no orchestrated arm recorded in this checkout")
    row = rows[-1]
    names = {m.name: m for m in row.metrics}
    for required in (
        "severity_weighted_recall_per_run_mean",
        "severity_weighted_recall_pooled_r2",
        "cost_per_finding",
        "cost_per_verified_finding",
        "tokens_per_finding",
        "tokens_per_verified_finding",
        "unverified_quote_rate",
        "wall_clock_per_manuscript_mean",
        "distinct_units_matched",
    ):
        assert required in names, required
        assert names[required].n > 0
    assert names["cost_per_verified_finding"].n <= names["cost_per_finding"].n
    assert row.config.extra["compared_against"] == h2ho.DAG_CONFIG_HASH
    assert row.config.label_snapshot_id == h2ho.EXPECTED_LABEL_SNAPSHOT


# ---------------------------------------------------------------------------
# Needs a checkout
# ---------------------------------------------------------------------------


@needs_noesis
def test_severity_weights_are_still_noesis_own_function():
    """The identity the recall figures rest on, asserted at run time too."""
    h2ho.assert_weight_identity()


@needs_noesis
def test_the_label_snapshot_is_the_one_the_dag_arm_was_scored_under():
    snapshot = h2ho.load_labels(("10eQ4Cfh8p", "kKRbAY4CXv", "cXs5md5wAq"))
    assert snapshot.n == 212
    h2ho.assert_comparable_labels(snapshot)


def test_runner_exits_two_without_a_checkout(monkeypatch, capsys):
    """No checkout, no measurement, and it says so instead of reporting zeros."""
    monkeypatch.setattr(baseline, "available", lambda: False)
    assert h2ho.main([]) == 2
    assert "NOESIS_PATH" in capsys.readouterr().err


def test_module_imports_without_a_checkout():
    """The standing claim: a fresh clone imports everything."""
    assert json.dumps(sorted(h2ho.__all__))


# ---------------------------------------------------------------------------
# The decision record
# ---------------------------------------------------------------------------


def test_this_arm_writes_a_separate_decision_record(tmp_path):
    """Shared writer, separate file. Appending this arm's decisions into the
    head-to-head's record would put two label snapshots in one audit trail, and
    the file has no key to separate them by."""
    path = tmp_path / f"{h2ho.SINK_NAME}_decisions.jsonl"
    written = h2ho.append_decisions(
        path,
        run_id="h2ho-abc123-orchestrated",
        decisions=[
            {
                "stage": "confirmed",
                "noesis_text": "The ablation does not isolate the gating module.",
                "unit_text": "How much of the gain is the gating module?",
                "unit_id": "u17",
                "cosine": 0.71,
                "cos_threshold": 0.55,
                "confirmed": True,
                "reason": "same concern",
                "verdict_source": "cache",
            }
        ],
        match_stats={"confirm_cache_hits": 1, "confirm_live_verdicts": 0},
        label_snapshot_id="abc123",
        draft_of={"The ablation does not isolate the gating module.": "d1"},
        arms_of={"The ablation does not isolate the gating module.": ["orchestrated"]},
    )
    assert written == 2
    assert path.name != "headtohead_decisions.jsonl"
    header, decision = (json.loads(x) for x in path.read_text().splitlines())
    assert header["reproducible"] is True
    assert header["verdict_source_counts"] == {"cache": 1, "live": 0}
    assert decision["arms"] == ["orchestrated"]
    assert decision["draft_id"] == "d1"
    assert decision["unit_text"]  # the label side of the match is legible
