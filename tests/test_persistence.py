"""Tests for the durable run store, and for where exactly durability begins.

The interesting tests here are the two that kill a real process on either side
of one line. Everything else in this file is bookkeeping; those two are the
claim. An in-process exception is not a substitute and is not used: the point is
that the pause survives something Python cannot catch.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from harness.persistence import (
    AlreadyResolved,
    EffectUncertain,
    NotDecided,
    PendingCall,
    RunStatus,
    RunStore,
    TraceFragment,
    UnknownRun,
)
from harness.trace import BindEvent, BindKind, StepRecord

REPO = Path(__file__).resolve().parents[1]

MESSAGES = [
    {"role": "user", "content": "Review the manuscript."},
    {
        "role": "assistant",
        "content": "Writing it up.",
        "tool_calls": [
            {"name": "write_review_artifact", "arguments": {"draft_id": "p1"}, "call_id": "c1"}
        ],
    },
]


def pending(**overrides) -> PendingCall:
    base = dict(
        name="write_review_artifact",
        arguments={"draft_id": "p1", "body": "x"},
        call_id="c1",
        signature='write_review_artifact({"body": "x", "draft_id": "p1"})',
        step_index=1,
        actor="agent",
        proposed_at=time.time(),
    )
    base.update(overrides)
    return PendingCall(**base)


# ---------------------------------------------------------------------------
# The fold
# ---------------------------------------------------------------------------


def test_unknown_run_is_named_as_such(tmp_path):
    with pytest.raises(UnknownRun):
        RunStore(tmp_path).load("nope")


def test_suspend_parks_the_run_with_everything_a_resume_needs(tmp_path):
    store = RunStore(tmp_path)
    store.open_run("r1", domain="fixture", model="scripted")
    fragment = TraceFragment(
        steps=[StepRecord(index=0, text="thinking", finish_reason="tool_calls")],
        bind_events=[BindEvent(kind=BindKind.CONTEXT_COMPACTION, step=0)],
        wall_time_s=1.5,
    )
    store.suspend(
        "r1",
        pending=pending(),
        messages=MESSAGES,
        notes=[{"text": "the ablation is missing"}],
        fragment=fragment,
    )

    state = store.load("r1")
    assert state.status is RunStatus.AWAITING_APPROVAL
    assert state.pending is not None and state.pending.name == "write_review_artifact"
    assert state.messages == MESSAGES
    assert state.notes == [{"text": "the ablation is missing"}]
    assert [s.index for s in state.prior.steps] == [0]
    assert state.prior.bind_events[0].kind is BindKind.CONTEXT_COMPACTION
    assert state.domain == "fixture" and state.model == "scripted"


def test_decision_records_its_latency(tmp_path):
    store = RunStore(tmp_path)
    store.open_run("r1")
    store.suspend("r1", pending=pending(proposed_at=time.time()), messages=MESSAGES)
    time.sleep(0.05)
    decision = store.decide("r1", approve=True, decided_by="operator")

    assert decision.latency_s >= 0.05
    assert store.load("r1").status is RunStatus.APPROVED
    # and it is on disk, not only in the returned object
    kinds = [json.loads(line)["kind"] for line in (tmp_path / "r1.jsonl").read_text().splitlines()]
    assert kinds == ["opened", "suspended", "decision"]


def test_deny_is_remembered_as_a_binding_signature(tmp_path):
    store = RunStore(tmp_path)
    store.open_run("r1")
    call = pending()
    store.suspend("r1", pending=call, messages=MESSAGES)
    store.decide("r1", approve=False, decided_by="operator", reason="not the model's call")

    state = store.load("r1")
    assert state.status is RunStatus.DENIED
    assert state.denied_signatures == [call.signature]


def test_deciding_twice_is_refused(tmp_path):
    store = RunStore(tmp_path)
    store.open_run("r1")
    store.suspend("r1", pending=pending(), messages=MESSAGES)
    store.decide("r1", approve=True, decided_by="a")
    with pytest.raises(AlreadyResolved):
        store.decide("r1", approve=True, decided_by="b")


def test_deciding_a_run_that_never_paused_is_refused(tmp_path):
    """An approval is for one proposed call, never a standing grant."""
    store = RunStore(tmp_path)
    store.open_run("r1")
    with pytest.raises(AlreadyResolved):
        store.decide("r1", approve=True, decided_by="a")


def test_resume_before_a_decision_is_refused(tmp_path):
    store = RunStore(tmp_path)
    store.open_run("r1")
    store.suspend("r1", pending=pending(), messages=MESSAGES)
    with pytest.raises(NotDecided):
        store.require_resumable("r1")


def test_a_settled_pause_cannot_be_resumed_again(tmp_path):
    """The exactly-once guard, at the storage layer."""
    store = RunStore(tmp_path)
    store.open_run("r1")
    store.suspend("r1", pending=pending(), messages=MESSAGES)
    store.decide("r1", approve=True, decided_by="operator")
    store.require_resumable("r1")
    store.mark_attempt("r1")
    store.settle("r1", executed=True)

    with pytest.raises(AlreadyResolved):
        store.require_resumable("r1")
    assert store.load("r1").effects == 1


def test_attempt_without_settle_reads_as_uncertain(tmp_path):
    """The one window where a double write could hide is refused, not guessed."""
    store = RunStore(tmp_path)
    store.open_run("r1")
    store.suspend("r1", pending=pending(), messages=MESSAGES)
    store.decide("r1", approve=True, decided_by="operator")
    store.mark_attempt("r1")

    assert store.load("r1").status is RunStatus.EFFECT_UNCERTAIN
    with pytest.raises(EffectUncertain):
        store.require_resumable("r1")


def test_a_torn_final_line_reads_as_no_pause(tmp_path):
    """A half-written record never became durable, so it must not count."""
    store = RunStore(tmp_path)
    store.open_run("r1")
    store.suspend("r1", pending=pending(), messages=MESSAGES)
    store.settle("r1", executed=False)
    with (tmp_path / "r1.jsonl").open("a") as fh:
        fh.write('{"kind": "suspended", "pending": {"na')

    state = store.load("r1")
    assert state.status is RunStatus.RUNNING
    assert state.pending is None


def test_awaiting_is_the_approvers_queue(tmp_path):
    store = RunStore(tmp_path)
    for run_id, offset in (("later", 100.0), ("earlier", 0.0)):
        store.open_run(run_id)
        store.suspend(run_id, pending=pending(proposed_at=offset), messages=MESSAGES)
    store.open_run("decided")
    store.suspend("decided", pending=pending(), messages=MESSAGES)
    store.decide("decided", approve=True, decided_by="operator")

    assert [s.run_id for s in store.awaiting()] == ["earlier", "later"]


def test_closing_records_the_termination_and_the_whole_trace(tmp_path):
    store = RunStore(tmp_path)
    store.open_run("r1")
    fragment = TraceFragment(
        steps=[StepRecord(index=i, text="", finish_reason="stop") for i in range(3)]
    )
    store.close("r1", termination="model_done", fragment=fragment)

    state = store.load("r1")
    assert state.status is RunStatus.CLOSED
    assert state.termination == "model_done"
    assert len(state.prior.steps) == 3


# ---------------------------------------------------------------------------
# The durability point, crossed under a real crash
# ---------------------------------------------------------------------------

CHILD = '''
import os, signal, sys, time
sys.path.insert(0, {repo!r})
from harness.persistence import PendingCall, RunStore

store_dir, phase = sys.argv[1], sys.argv[2]

def fault(tag):
    if tag == phase:
        os.kill(os.getpid(), signal.SIGKILL)

store = RunStore(store_dir, fault=fault)
store.open_run("r1", domain="fixture", model="scripted")
store.suspend(
    "r1",
    pending=PendingCall(
        name="write_review_artifact",
        arguments={{"draft_id": "p1"}},
        call_id="c1",
        signature="sig",
        proposed_at=time.time(),
    ),
    messages=[{{"role": "user", "content": "Review it."}}],
)
print("suspend returned")
'''


@pytest.fixture()
def child_script(tmp_path) -> Path:
    path = tmp_path / "crash_child.py"
    path.write_text(CHILD.format(repo=str(REPO)))
    return path


def _run_child(script: Path, store_dir: Path, phase: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), str(store_dir), phase],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(REPO),
    )


def test_crash_before_the_durability_point_leaves_no_pause(child_script, tmp_path):
    """Killed before the commit: the correct outcome is *no* pending approval.

    A phantom pause would be worse than none. It would sit in an operator's
    queue forever, attached to a run whose process is gone and whose state was
    never written, and any approval given to it would approve nothing.
    """
    store_dir = tmp_path / "store"
    proc = _run_child(child_script, store_dir, "suspended:before_commit")

    assert proc.returncode == -9, proc.stderr
    state = RunStore(store_dir).load("r1")
    assert state.status is RunStatus.RUNNING
    assert state.pending is None


def test_crash_after_the_durability_point_leaves_a_resumable_pause(child_script, tmp_path):
    """Killed after the commit, before ``suspend`` even returned: the pause stands.

    This is the line the whole module is built around. The process died with the
    return value still in flight and nothing announced to anyone, and a
    different interpreter still finds a complete, decidable pause.
    """
    store_dir = tmp_path / "store"
    proc = _run_child(child_script, store_dir, "suspended:after_commit")

    assert proc.returncode == -9, proc.stderr
    assert "suspend returned" not in proc.stdout

    state = RunStore(store_dir).load("r1")
    assert state.status is RunStatus.AWAITING_APPROVAL
    assert state.pending is not None
    assert state.pending.name == "write_review_artifact"
    assert state.messages == [{"role": "user", "content": "Review it."}]

    store = RunStore(store_dir)
    store.decide("r1", approve=True, decided_by="operator")
    assert store.require_resumable("r1").pending is not None
