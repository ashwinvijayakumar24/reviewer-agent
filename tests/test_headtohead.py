"""Tests for the head-to-head runner's decision record.

The head-to-head sink persists metrics and no text. For one wave of the
benchmark that meant 0 of the agent's 56 findings and 2 of the DAG's 99 could be
recovered from ``eval/results/headtohead.jsonl``, and no matcher decision behind
any published recall figure could be checked by anyone. ``append_decisions`` is
the audit trail that closes that, and these tests pin the three properties that
make it one:

* both texts survive, so "why was this finding credited and that one not" is
  answerable from the file alone;
* a finding that never reached the confirmer still gets a row, otherwise it is
  absent from the record and absence is indistinguishable from never scored;
* the file is append-only and carries no clock, so two runs over a warm cache
  append byte-identical blocks -- which is what makes the determinism claim
  checkable against the artifact rather than against a process nobody watched.

Nothing here spends money, runs the DAG, or needs a Noesis checkout: the matcher
rows are the plain dicts ``scripts/eval/match.py`` emits.
"""

from __future__ import annotations

import json

import pytest

from eval import run_headtohead as h2h

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


CREDITED = {
    "stage": "confirmed",
    "noesis_id": "0",
    "noesis_text": "No ablation isolates the contribution of the gating module.",
    "unit_id": "u17",
    "unit_text": "It is unclear how much of the gain comes from the gating module.",
    "cosine": 0.7412,
    "cos_threshold": 0.55,
    "confirmed": True,
    "reason": "both ask for the gating module's contribution to be isolated",
    "verdict_source": "cache",
    "embed_model": "text-embedding-3-small",
    "confirm_model": "gpt-5.2",
    "prompt_version": "match_v1",
}

REJECTED = {
    "stage": "below_cosine_threshold",
    "noesis_id": "1",
    "noesis_text": "The related work section is pleasant to read.",
    "unit_id": "u17",
    "unit_text": "It is unclear how much of the gain comes from the gating module.",
    "cosine": 0.2013,
    "cos_threshold": 0.55,
    "confirmed": False,
    "reason": "nearest unit below cos_threshold; never sent to the confirmer",
    "verdict_source": None,
    "embed_model": "text-embedding-3-small",
    "confirm_model": "gpt-5.2",
    "prompt_version": "match_v1",
}

STATS = {"confirm_cache_hits": 2, "confirm_live_verdicts": 0, "candidate_pairs": 1}


def write(tmp_path, decisions=(CREDITED, REJECTED), stats=None, run_id="h2h-x"):
    path = tmp_path / "headtohead_decisions.jsonl"
    h2h.append_decisions(
        path,
        run_id=run_id,
        decisions=list(decisions),
        match_stats=dict(STATS if stats is None else stats),
        label_snapshot_id="abc123",
        draft_of={CREDITED["noesis_text"]: "d1", REJECTED["noesis_text"]: "d1"},
        arms_of={CREDITED["noesis_text"]: ["dag"], REJECTED["noesis_text"]: ["agent"]},
    )
    return path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---------------------------------------------------------------------------
# A human can audit one credited match and one rejected one
# ---------------------------------------------------------------------------


def test_a_credited_match_carries_both_texts_and_the_reason(tmp_path):
    row = next(r for r in rows(write(tmp_path)) if r.get("stage") == "confirmed")
    assert row["noesis_text"] == CREDITED["noesis_text"]
    assert row["unit_text"] == CREDITED["unit_text"]
    assert row["unit_id"] == "u17"
    assert row["cosine"] >= row["cos_threshold"]
    assert row["reason"]
    assert row["verdict_source"] == "cache"
    assert row["arms"] == ["dag"]
    assert row["draft_id"] == "d1"


def test_a_finding_that_never_reached_the_confirmer_still_has_a_row(tmp_path):
    row = next(
        r for r in rows(write(tmp_path)) if r.get("stage") == "below_cosine_threshold"
    )
    assert row["cosine"] < row["cos_threshold"]
    assert row["confirmed"] is False
    # No judge saw it, so there is no verdict and no source. A "" here would
    # read as "the judge declined", which is a different and false claim.
    assert row["verdict_source"] is None
    assert row["unit_text"] == REJECTED["unit_text"]  # the nearest unit, named


def test_every_row_carries_the_threshold_and_models_it_was_decided_under(tmp_path):
    """The file is append-only, so a later run at a different threshold lands in
    the same file; a row without its own threshold could not be read at all."""
    for row in rows(write(tmp_path)):
        if row["record_kind"] != "decision":
            continue
        assert row["cos_threshold"] == 0.55
        assert row["confirm_model"] == "gpt-5.2"
        assert row["prompt_version"] == "match_v1"
        assert row["embed_model"] == "text-embedding-3-small"


# ---------------------------------------------------------------------------
# The header
# ---------------------------------------------------------------------------


def test_the_header_says_the_file_holds_verbatim_manuscript_and_reviewer_text(tmp_path):
    header = rows(write(tmp_path))[0]
    assert header["record_kind"] == "header"
    assert "VERBATIM TEXT" in header["contains"]
    assert "ICLR 2024" in header["contains"]
    assert header["decisions"] == 2
    assert header["label_snapshot_id"] == "abc123"


def test_the_header_reports_cache_versus_live_and_calls_the_run_reproducible(tmp_path):
    header = rows(write(tmp_path))[0]
    assert header["verdict_source_counts"] == {"cache": 2, "live": 0}
    assert header["reproducible"] is True
    assert "temperature=0 is not a guarantee" in header["reproducibility_note"]


def test_a_live_verdict_makes_the_block_declare_itself_not_reproducible(tmp_path):
    stats = {"confirm_cache_hits": 1, "confirm_live_verdicts": 1}
    header = rows(write(tmp_path, stats=stats))[0]
    assert header["verdict_source_counts"] == {"cache": 1, "live": 1}
    assert header["reproducible"] is False


# ---------------------------------------------------------------------------
# Append-only, and byte-stable
# ---------------------------------------------------------------------------


def test_a_second_run_appends_and_does_not_rewrite(tmp_path):
    path = write(tmp_path)
    first = path.read_text()
    write(tmp_path)
    after = path.read_text()
    assert after.startswith(first)
    assert len(rows(path)) == 6


def test_two_identical_runs_append_byte_identical_blocks(tmp_path):
    """The determinism proof, expressed against the artifact: no timestamp, no
    ordering wobble, nothing that differs between two runs of the same scoring."""
    path = write(tmp_path)
    first = path.read_text()
    write(tmp_path)
    second = path.read_text()[len(first) :]
    assert second == first


def test_rows_are_one_json_object_per_line(tmp_path):
    text = write(tmp_path).read_text()
    assert text.endswith("\n")
    for line in text.splitlines():
        assert isinstance(json.loads(line), dict)


def test_the_writer_returns_the_row_count_it_wrote(tmp_path):
    written = h2h.append_decisions(
        tmp_path / "d.jsonl",
        run_id="r",
        decisions=[CREDITED],
        match_stats=STATS,
        label_snapshot_id="abc123",
    )
    assert written == 2  # one header + one decision


def test_a_re_scoring_can_say_it_is_one(tmp_path):
    """Decisions from the run that wrote the sink row and decisions from a later
    re-scoring of the same findings are different claims about the same numbers.
    A block that cannot distinguish them is not an audit trail."""
    path = tmp_path / "d.jsonl"
    h2h.append_decisions(
        path,
        run_id="r",
        decisions=[],
        match_stats={"confirm_cache_hits": 0, "confirm_live_verdicts": 0},
        label_snapshot_id="abc123",
        note="re-scoring, not the original run",
    )
    assert json.loads(path.read_text())["note"] == "re-scoring, not the original run"


def test_the_note_is_absent_rather_than_empty_when_not_given(tmp_path):
    assert "note" not in rows(write(tmp_path))[0]


def test_a_run_with_no_decisions_still_writes_its_header(tmp_path):
    """A scoring run that matched nothing is a result, not an absence of one."""
    path = tmp_path / "d.jsonl"
    assert (
        h2h.append_decisions(
            path,
            run_id="r",
            decisions=[],
            match_stats={"confirm_cache_hits": 0, "confirm_live_verdicts": 0},
            label_snapshot_id="abc123",
        )
        == 1
    )
    assert rows(path)[0]["decisions"] == 0
