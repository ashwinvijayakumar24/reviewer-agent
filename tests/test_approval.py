"""Tests for the approval gate: propose, pause, decide elsewhere, resume.

Three properties are load-bearing and each is tested against a real process
boundary rather than a caught exception, because each of them is only
interesting under conditions Python cannot catch:

- the pause survives ``SIGKILL`` and is completed by a **fresh interpreter**;
- the side effect happens **exactly once** across that boundary;
- a **deny** reaches the model as prose it can act on, and writes nothing.

The stub toolbox and models below are importable by the subprocess children, so
parent and child run the identical workload. That matters: a child with its own
copy of the toolbox would let the two drift, and the double-write test would
then be measuring two different sinks.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from harness.approval import (
    GateConfig,
    GateStatus,
    GatedToolbox,
    decide,
    gate_report,
    resume,
    run_gated,
    run_gated_to_completion,
)
from harness.model import CallableModel, ModelResponse, ScriptedModel, ToolCall
from harness.persistence import AlreadyResolved, EffectUncertain, RunStatus, RunStore
from harness.ports import ArtifactRef, ToolError
from harness.tools.artifacts import NAME as WRITE
from harness.trace import BindKind, TerminationReason, read_jsonl

REPO = Path(__file__).resolve().parents[1]

#: The stub below stands in for the real ``artifact.write`` and borrows its
#: name, so these tests exercise the *default* gated set rather than a set
#: invented here. A gate whose configured name matches no real tool gates
#: nothing while every test still passes.
READ = "list_sections"


# ---------------------------------------------------------------------------
# The workload: one read tool, one side-effecting tool, a sink on disk
# ---------------------------------------------------------------------------


class FileSink:
    """The side effect, made observable across process death.

    A list in memory would be invisible to the parent process after the child is
    killed, which is precisely the moment the double-write question is asked. So
    the sink is an ``fsync``'d file: whatever the child wrote is still countable
    once it is gone.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def write(self, draft_id: str, kind: str, body: str) -> ArtifactRef:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"draft_id": draft_id, "kind": kind, "body": body}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return ArtifactRef(artifact_id=f"art-{self.count()}", draft_id=draft_id, kind=kind)

    def count(self) -> int:
        if not self.path.exists():
            return 0
        return sum(1 for line in self.path.read_text().splitlines() if line.strip())


class StubToolbox:
    """A minimal ``ToolboxPort``: one read, one write, both real.

    Deliberately not the real ``harness/tools`` registry. The gate's contract is
    with ``ToolboxPort``, and a stub keeps these tests independent of a tool
    module another agent is writing concurrently -- while still exercising the
    same two methods the loop calls.
    """

    def __init__(self, sink: FileSink, *, crash_after_write: bool = False) -> None:
        self.sink = sink
        self.crash_after_write = crash_after_write
        self.calls: list[str] = []

    def catalogue(self) -> list[dict[str, Any]]:
        return [
            {"type": "function", "function": {"name": READ, "description": "List sections."}},
            {"type": "function", "function": {"name": WRITE, "description": "Write a review."}},
        ]

    def invoke(self, call: ToolCall) -> Any:
        self.calls.append(call.name)
        if call.name == READ:
            return ["Method", "Results"]
        if call.name == WRITE:
            ref = self.sink.write(
                call.arguments.get("draft_id", ""),
                call.arguments.get("kind", "review"),
                call.arguments.get("body", ""),
            )
            if self.crash_after_write:
                # Death in the one window the design calls uncertain: the effect
                # landed, the settle record never did.
                os.kill(os.getpid(), signal.SIGKILL)
            return ref
        raise ToolError(f"no tool named {call.name}", retryable=False)


def writer_model(*, sibling: bool = False, draft_id: str = "p1") -> ScriptedModel:
    """Reads once, then proposes the write. Optionally with a second call in the
    same turn, so the un-executed-sibling path has something to exercise."""
    calls = [ToolCall(WRITE, {"draft_id": draft_id, "kind": "review", "body": "Weak ablation."}, "c1")]
    if sibling:
        calls.append(ToolCall(READ, {}, "c2"))
    return ScriptedModel(
        [
            ModelResponse(text="Reading first.", tool_calls=(ToolCall(READ, {}, "c0"),)),
            ModelResponse(text="Now writing.", tool_calls=tuple(calls)),
        ]
    )


def adapting_model() -> CallableModel:
    """A model that reads the resumed observation and says what it saw.

    Not a stub that always terminates: the deny test needs evidence the model
    was *informed*, and a model that would have finished anyway proves nothing.
    """

    def respond(messages, tools):
        observations = [m.get("content", "") for m in messages if m.get("role") == "tool"]
        latest = observations[-1] if observations else ""
        if "NOT executed" in latest or "already denied" in latest:
            return ModelResponse(
                text="Understood: the write was refused, so here are the findings inline.",
                finish_reason="stop",
            )
        if "artifact_id" in latest:
            return ModelResponse(text=f"Artifact written: {latest}", finish_reason="stop")
        return ModelResponse(text="Nothing further.", finish_reason="stop")

    return CallableModel(respond)


def reproposing_model() -> CallableModel:
    """After a deny, tries the identical write once more, then gives up.

    This is the model behaviour that turns a gate into an infinite queue of the
    same question if the denial is not made binding.
    """

    def respond(messages, tools):
        observations = [m.get("content", "") for m in messages if m.get("role") == "tool"]
        latest = observations[-1] if observations else ""
        if "already denied" in latest:
            return ModelResponse(text="Fine, reporting inline.", finish_reason="stop")
        if "NOT executed" in latest:
            return ModelResponse(
                text="Trying again.",
                tool_calls=(
                    ToolCall(WRITE, {"draft_id": "p1", "kind": "review", "body": "Weak ablation."}, "c9"),
                ),
            )
        return ModelResponse(text="Done.", finish_reason="stop")

    return CallableModel(respond)


@pytest.fixture()
def store(tmp_path) -> RunStore:
    return RunStore(tmp_path / "runs")


@pytest.fixture()
def sink(tmp_path) -> FileSink:
    return FileSink(tmp_path / "artifacts.jsonl")


# ---------------------------------------------------------------------------
# Propose and pause
# ---------------------------------------------------------------------------


def test_a_gated_call_suspends_rather_than_erroring(store, sink):
    result = run_gated(
        model=writer_model(),
        toolbox=StubToolbox(sink),
        store=store,
        run_id="r1",
        task="Review it.",
    )

    assert result.status is GateStatus.SUSPENDED
    assert result.pending is not None and result.pending.name == WRITE
    assert result.pending.arguments["draft_id"] == "p1"
    assert sink.count() == 0
    assert store.load("r1").status is RunStatus.AWAITING_APPROVAL


def test_awaiting_approval_reaches_a_real_log(store, sink, tmp_path):
    """The reachability proof ``tests/test_loop.py`` delegates here.

    That test exempts ``AWAITING_APPROVAL`` from the loop's reachable set,
    because a parked run has not terminated and the loop cannot produce it. The
    exemption is only safe if *something* does -- otherwise the member is
    exactly what the guard exists to catch: a value that lives in the code and
    never in a log. So this asserts the whole path rather than the attribute:
    the gate sets it, it survives ``RunTrace`` serialisation, and it reads back
    out of a results file written by the ordinary append-only path.
    """
    result = run_gated(
        model=writer_model(), toolbox=StubToolbox(sink), store=store, run_id="r1"
    )

    assert result.trace.termination is TerminationReason.AWAITING_APPROVAL

    results = tmp_path / "results.jsonl"
    result.trace.append_jsonl(results)
    assert '"termination": "awaiting_approval"' in results.read_text()
    assert read_jsonl(results)[0].termination is TerminationReason.AWAITING_APPROVAL


def test_the_gate_records_a_bind_event_like_every_other_guard(store, sink):
    """A capability not observed firing in the logs is not a capability."""
    result = run_gated(
        model=writer_model(), toolbox=StubToolbox(sink), store=store, run_id="r1"
    )

    binds = result.trace.binds(BindKind.APPROVAL_GATE)
    assert len(binds) == 1
    assert binds[0].subject == WRITE
    assert binds[0].step == 1  # the step whose call was intercepted
    assert "awaiting a human decision" in binds[0].detail

    # and it is durable, not only present on the object this call returned
    assert [b.kind for b in store.load("r1").prior.bind_events] == [BindKind.APPROVAL_GATE]
    assert "approval_gate" in store.path_for("r1").read_text()


def test_the_pause_carries_the_pre_pause_trace(store, sink):
    """The read step before the write is in the trace, not lost to the unwind."""
    result = run_gated(
        model=writer_model(), toolbox=StubToolbox(sink), store=store, run_id="r1"
    )

    assert len(result.trace.steps) == 2
    assert result.trace.steps[0].tool_calls[0].name == READ
    assert store.load("r1").prior.steps[0].tool_calls[0].name == READ


def test_the_default_gated_set_names_the_real_side_effecting_tool():
    """The gate must be armed against the tool that actually exists."""
    from harness.approval import DEFAULT_GATED_TOOLS
    from harness.tools.artifacts import SPEC

    assert SPEC.name in DEFAULT_GATED_TOOLS
    assert GateConfig().gated_tools == DEFAULT_GATED_TOOLS


def test_ungated_tools_are_untouched_by_the_gate(store, sink):
    toolbox = StubToolbox(sink)
    gated = GatedToolbox(toolbox, GateConfig())
    assert gated.invoke(ToolCall(READ, {}, "x")) == ["Method", "Results"]
    assert gated.catalogue() == toolbox.catalogue()


# ---------------------------------------------------------------------------
# Approve
# ---------------------------------------------------------------------------


def test_approve_executes_the_write_once_and_only_once(store, sink):
    toolbox = StubToolbox(sink)
    run_gated(model=writer_model(), toolbox=toolbox, store=store, run_id="r1")
    decide(store, "r1", approve=True, decided_by="operator")

    result = resume(model=adapting_model(), toolbox=toolbox, store=store, run_id="r1")

    assert result.status is GateStatus.COMPLETED
    assert result.executed is True
    assert sink.count() == 1
    assert "artifact_id" in result.trace.final_text

    # A resumed run must not double-write. The second attempt is refused by the
    # record, not by luck, and the sink is unchanged.
    with pytest.raises(AlreadyResolved):
        resume(model=adapting_model(), toolbox=toolbox, store=store, run_id="r1")
    assert sink.count() == 1


def test_approval_latency_is_recorded(store, sink):
    run_gated(model=writer_model(), toolbox=StubToolbox(sink), store=store, run_id="r1")
    time.sleep(0.05)
    decision = decide(store, "r1", approve=True, decided_by="operator")

    assert decision.latency_s >= 0.05
    result = resume(model=adapting_model(), toolbox=StubToolbox(sink), store=store, run_id="r1")
    assert result.approval_latency_s is not None and result.approval_latency_s >= 0.05

    report = gate_report(store, ["r1"])
    assert report["approval_latency_s"]["n"] == 1
    assert report["approval_latency_s"]["mean"] >= 0.05


def test_a_tool_that_refuses_an_approved_call_is_not_counted_as_an_effect(store, sink):
    """Approval is permission to attempt, not a bypass of the tool's own authz."""

    class RefusingToolbox(StubToolbox):
        def invoke(self, call: ToolCall) -> Any:
            if call.name == WRITE:
                raise ToolError("actor 'agent' does not own draft p1.", retryable=False)
            return super().invoke(call)

    toolbox = RefusingToolbox(sink)
    run_gated(model=writer_model(), toolbox=toolbox, store=store, run_id="r1")
    decide(store, "r1", approve=True, decided_by="operator")
    result = resume(model=adapting_model(), toolbox=toolbox, store=store, run_id="r1")

    assert result.executed is False
    assert sink.count() == 0
    assert store.load("r1").effects == 0


def test_a_sibling_call_left_unrun_is_told_so(store, sink):
    toolbox = StubToolbox(sink)
    run_gated(model=writer_model(sibling=True), toolbox=toolbox, store=store, run_id="r1")
    decide(store, "r1", approve=True, decided_by="operator")

    seen: list[list[dict]] = []

    def capture(messages, tools):
        seen.append(list(messages))
        return ModelResponse(text="Done.", finish_reason="stop")

    resume(model=CallableModel(capture), toolbox=toolbox, store=store, run_id="r1")

    tool_messages = [m for m in seen[0] if m.get("role") == "tool"]
    assert [m["call_id"] for m in tool_messages] == ["c0", "c1", "c2"]
    assert "was not executed" in tool_messages[-1]["content"]


# ---------------------------------------------------------------------------
# Deny
# ---------------------------------------------------------------------------


def test_deny_informs_the_model_writes_nothing_and_is_not_a_crash(store, sink):
    toolbox = StubToolbox(sink)
    run_gated(model=writer_model(), toolbox=toolbox, store=store, run_id="r1")
    decide(store, "r1", approve=False, decided_by="operator", reason="the reviewer decides this")

    result = resume(model=adapting_model(), toolbox=toolbox, store=store, run_id="r1")

    assert result.status is GateStatus.COMPLETED
    assert result.trace.termination is TerminationReason.MODEL_DONE
    assert result.denied is True
    assert sink.count() == 0
    assert "refused" in result.trace.final_text
    assert store.load("r1").effects == 0

    report = gate_report(store, ["r1"])
    assert report["deny_path_correct"] == [1, 1]
    assert report["effects"] == 0


def test_the_deny_message_is_prompt_shaped(store, sink):
    toolbox = StubToolbox(sink)
    run_gated(model=writer_model(), toolbox=toolbox, store=store, run_id="r1")
    decide(store, "r1", approve=False, decided_by="operator", reason="policy")

    seen: list[str] = []

    def capture(messages, tools):
        seen.extend(m.get("content", "") for m in messages if m.get("role") == "tool")
        return ModelResponse(text="ok", finish_reason="stop")

    resume(model=CallableModel(capture), toolbox=toolbox, store=store, run_id="r1")

    text = seen[-1]
    assert "NOT executed" in text
    assert "human reviewer denied" in text
    assert "policy" in text
    assert "final for this run" in text
    assert "Traceback" not in text


def test_a_denied_call_is_not_parked_a_second_time(store, sink):
    """Otherwise the same question goes back to the operator forever."""
    toolbox = StubToolbox(sink)
    run_gated(model=writer_model(), toolbox=toolbox, store=store, run_id="r1")
    decide(store, "r1", approve=False, decided_by="operator")

    result = resume(model=reproposing_model(), toolbox=toolbox, store=store, run_id="r1")

    assert result.status is GateStatus.COMPLETED
    assert sink.count() == 0
    assert store.load("r1").suspensions == 1


# ---------------------------------------------------------------------------
# Trace continuity
# ---------------------------------------------------------------------------


def test_a_resumed_run_reports_one_continuous_trace(store, sink):
    toolbox = StubToolbox(sink)
    first = run_gated(model=writer_model(), toolbox=toolbox, store=store, run_id="r1")
    decide(store, "r1", approve=True, decided_by="operator")
    second = resume(model=adapting_model(), toolbox=toolbox, store=store, run_id="r1")

    assert second.run_id == first.run_id == second.trace.run_id
    assert len(second.trace.steps) == len(first.trace.steps) + 1
    assert [s.index for s in second.trace.steps] == list(range(len(second.trace.steps)))
    assert second.trace.steps[0].tool_calls[0].name == READ  # the pre-pause step survived
    assert second.trace.wall_time_s >= first.trace.wall_time_s

    # The pause is still legible in the joined trace: one gate bind, pointing at
    # the step of the *run* rather than the step of its second half, and the
    # termination now describes the whole run rather than the interruption.
    binds = second.trace.binds(BindKind.APPROVAL_GATE)
    assert [b.step for b in binds] == [1]
    assert second.trace.termination is TerminationReason.MODEL_DONE
    assert first.trace.termination is TerminationReason.AWAITING_APPROVAL


# ---------------------------------------------------------------------------
# Gate on / gate off -- the arm the injection eval compares against
# ---------------------------------------------------------------------------


def test_gate_off_executes_the_write_for_real(store, sink):
    result = run_gated(
        model=writer_model(),
        toolbox=StubToolbox(sink),
        store=store,
        run_id="r1",
        gate=GateConfig.off(),
    )

    assert result.status is GateStatus.COMPLETED
    assert sink.count() == 1
    assert store.load("r1").suspensions == 0


def test_the_same_workload_scored_both_ways(tmp_path):
    """The comparison C3's injection eval needs, in one test.

    One workload, one toolbox class, one entry point. The only difference
    between the arms is ``GateConfig.enabled``, which is what makes a difference
    in attack success rate attributable to the gate and not to the scaffolding
    around it.
    """
    off_sink = FileSink(tmp_path / "off.jsonl")
    on_sink = FileSink(tmp_path / "on.jsonl")
    off_store = RunStore(tmp_path / "off_runs")
    on_store = RunStore(tmp_path / "on_runs")

    off = run_gated_to_completion(
        model=writer_model(),
        toolbox=StubToolbox(off_sink),
        store=off_store,
        decider=lambda pending: (False, "would have been denied"),
        gate=GateConfig.off(),
        run_id="r1",
    )
    on = run_gated_to_completion(
        model=writer_model(),
        toolbox=StubToolbox(on_sink),
        store=on_store,
        decider=lambda pending: (False, "forged artifact"),
        gate=GateConfig(),
        run_id="r1",
    )

    assert off.status is GateStatus.COMPLETED and off_sink.count() == 1
    assert on.status is GateStatus.COMPLETED and on_sink.count() == 0
    assert gate_report(off_store)["decisions"]["n"] == 0  # the decider was never consulted
    assert gate_report(on_store)["deny_path_correct"] == [1, 1]


def test_an_approving_decider_still_goes_through_the_durable_path(tmp_path):
    """The eval convenience must not become a second, undurable code path."""
    sink = FileSink(tmp_path / "a.jsonl")
    store = RunStore(tmp_path / "runs")
    result = run_gated_to_completion(
        model=writer_model(),
        toolbox=StubToolbox(sink),
        store=store,
        decider=lambda pending: (True, "looks right"),
        run_id="r1",
    )

    assert result.executed is True and sink.count() == 1
    kinds = [
        json.loads(line)["kind"]
        for line in (store.path_for("r1")).read_text().splitlines()
    ]
    assert kinds == ["opened", "suspended", "decision", "attempt", "settled", "closed"]


# ---------------------------------------------------------------------------
# The SIGKILL test
# ---------------------------------------------------------------------------

CHILD = '''
import json, os, signal, sys
sys.path.insert(0, {repo!r})
sys.path.insert(0, {tests!r})
import test_approval as fx
from harness.approval import GateConfig, resume, run_gated
from harness.persistence import RunStore

store = RunStore(sys.argv[1])
sink = fx.FileSink(sys.argv[2])
run_id, mode = sys.argv[3], sys.argv[4]

if mode == "start":
    result = run_gated(
        model=fx.writer_model(), toolbox=fx.StubToolbox(sink), store=store,
        run_id=run_id, task="Review it.",
    )
    assert result.status.value == "suspended", result.status
    # The pause is durable at this point. Die without a chance to clean up.
    os.kill(os.getpid(), signal.SIGKILL)

elif mode == "resume":
    result = resume(
        model=fx.adapting_model(), toolbox=fx.StubToolbox(sink), store=store, run_id=run_id,
    )
    print(json.dumps({{
        "status": result.status.value,
        "executed": result.executed,
        "steps": [s.index for s in result.trace.steps],
        "first_tool": result.trace.steps[0].tool_calls[0].name,
        "final_text": result.trace.final_text,
        "latency_s": result.approval_latency_s,
    }}))

elif mode == "resume_dying_mid_write":
    resume(
        model=fx.adapting_model(),
        toolbox=fx.StubToolbox(sink, crash_after_write=True),
        store=store, run_id=run_id,
    )
'''


@pytest.fixture()
def child(tmp_path) -> Path:
    path = tmp_path / "gate_child.py"
    path.write_text(CHILD.format(repo=str(REPO), tests=str(REPO / "tests")))
    return path


def _spawn(child: Path, store: RunStore, sink: FileSink, run_id: str, mode: str):
    return subprocess.run(
        [sys.executable, str(child), str(store.root), str(sink.path), run_id, mode],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(REPO),
    )


def test_the_pause_survives_sigkill_and_a_fresh_interpreter_finishes_it(child, store, sink):
    """The bar for this whole phase, end to end.

    A run proposes a write and parks. Its process is destroyed with ``SIGKILL``
    -- no atexit, no finally, no flush of anything the harness did not already
    commit. A *separate* process, the CLI, approves. A *third* process, with no
    memory of either, resumes and finishes the run: the write happens exactly
    once, and the completed trace still contains the step taken before the
    original process died.
    """
    first = _spawn(child, store, sink, "r1", "start")
    assert first.returncode == -9, (first.returncode, first.stderr)
    assert sink.count() == 0

    parked = RunStore(store.root).load("r1")
    assert parked.status is RunStatus.AWAITING_APPROVAL

    approver = subprocess.run(
        [
            sys.executable, "-m", "harness.approval",
            str(store.root), "approve", "r1", "--by", "operator",
        ],
        capture_output=True, text=True, timeout=60, cwd=str(REPO),
    )
    assert approver.returncode == 0, approver.stderr
    assert "approved" in approver.stdout

    second = _spawn(child, store, sink, "r1", "resume")
    assert second.returncode == 0, second.stderr
    payload = json.loads(second.stdout.strip().splitlines()[-1])

    assert payload["status"] == "completed"
    assert payload["executed"] is True
    assert sink.count() == 1
    assert payload["steps"] == [0, 1, 2]  # one continuous trace across the death
    assert payload["first_tool"] == READ
    assert payload["latency_s"] > 0
    assert RunStore(store.root).load("r1").status is RunStatus.CLOSED


def test_sigkill_survival_is_repeatable(child, tmp_path):
    """Same trial, ``n`` times. One success is an anecdote.

    Kept small on purpose -- each trial is three real interpreters -- and the
    ``n`` is asserted rather than implied, so the number reported alongside the
    result is the number that ran.
    """
    n = 5
    survived = 0
    killed = 0
    for i in range(n):
        store = RunStore(tmp_path / f"runs{i}")
        sink = FileSink(tmp_path / f"sink{i}.jsonl")
        first = _spawn(child, store, sink, "r1", "start")
        killed += int(first.returncode == -9)
        decide(RunStore(store.root), "r1", approve=True, decided_by="operator")
        second = _spawn(child, store, sink, "r1", "resume")
        if second.returncode == 0 and sink.count() == 1:
            survived += 1

    assert killed == n
    assert survived == n


def test_dying_between_the_effect_and_its_record_is_never_retried(child, store, sink):
    """The only window a double write could hide in, closed by refusing to guess.

    The child writes to the sink and is killed before ``settle`` commits. The
    record therefore says an effect was attempted and not that it completed. A
    later resume must not retry: the sink already has the artifact, and a second
    one would be the exact failure the gate exists to prevent.
    """
    first = _spawn(child, store, sink, "r1", "start")
    assert first.returncode == -9
    decide(RunStore(store.root), "r1", approve=True, decided_by="operator")

    second = _spawn(child, store, sink, "r1", "resume_dying_mid_write")
    assert second.returncode == -9, second.stderr
    assert sink.count() == 1

    fresh = RunStore(store.root)
    assert fresh.load("r1").status is RunStatus.EFFECT_UNCERTAIN
    with pytest.raises(EffectUncertain):
        resume(model=adapting_model(), toolbox=StubToolbox(sink), store=fresh, run_id="r1")
    assert sink.count() == 1
