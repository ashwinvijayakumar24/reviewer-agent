"""Durable run state: what a paused run needs in order to resume elsewhere.

This module exists because of one sentence, learned the expensive way in the
companion project: **a human-in-the-loop decision that dies with the process
isn't an approval gate.** If the pause lives in a Python object, then the gate
is a `if input("ok? ")` with extra ceremony -- it survives nothing, and the
thing it claims to protect against (an operator who takes ten minutes, a box
that reboots, a worker that OOMs) is exactly what destroys it.

So the unit of storage here is not "the run" but **the pause**: the smallest
set of facts from which a *different interpreter*, holding no memory of the
first, can put the same decision back in front of the model and continue.

    message history   the transcript the model will be re-fed, including the
                      assistant turn that proposed the gated call
    notes             the structured scratchpad, which outlives compaction and
                      is therefore evidence the transcript may no longer carry
    trace fragment    the steps and bind events observed so far, so a resumed
                      run reports *one* continuous trace and not two disjoint
                      halves that no benchmark can join
    pending call      tool name, arguments, call id, and the step it came from
    policy context    who proposed it, and what was previously denied

The durability point
--------------------
Named, singular, and testable: **a pause becomes durable at the moment
``_append`` returns after ``write`` + ``flush`` + ``os.fsync`` of the
``suspended`` record.** Everything before that line is best-effort; a crash
there leaves no pause, which is the correct outcome (a phantom pending approval
is worse than none -- it blocks a run nobody will ever resume). Everything after
it is recoverable by any process that can read the file.

That distinction is load-bearing and it is the correction the companion project
had to make: LangGraph did not await its checkpoint write inline, so "resume
from the last completed step" was really "resume from the last *durable* step",
and the gap between the two was only visible under a real crash. Hence:

- ``suspend()`` does not return until the record is committed. Callers may
  treat the return as proof, and ``tests/test_persistence.py`` kills a process
  on both sides of that return to show the two outcomes differ.
- ``fault`` is a test seam -- a callable invoked at ``"<record>:before_commit"``
  and ``"<record>:after_commit"`` -- so a test can crash *precisely* at the
  durability point rather than sleeping and hoping. It is ``None`` in
  production and nothing in the module's behaviour depends on it.
- **Honest scope.** ``flush`` is what survives process death: the page cache
  outlives SIGKILL. ``fsync`` is what survives machine death, and this repo's
  tests only demonstrate the former. The claim proven here is "survives process
  death"; the ``fsync`` is there so the stronger claim is *true*, not so it can
  be reported as *tested*.

JSONL, not SQLite
-----------------
Three reasons, in order of weight:

1. **The durability point has to be nameable.** One append, one ``fsync``, one
   line: there is a single syscall to point at and a single place to crash a
   test. With SQLite the same question becomes journal mode, synchronous
   pragma, and whether the library batched -- which is the precise class of
   assumption that produced the companion project's surprise. The whole point
   of this module is to not have to trust a library about when a write landed.
2. **It is the idiom this repo already has.** ``harness/trace.py`` is
   append-only JSONL, inspectable with ``jq``, diffable, and never rewritten. A
   second storage idiom would buy nothing and cost every reader.
3. **There is no concurrency to arbitrate.** A run appends only while it is
   alive; an approver appends only while the run is suspended or dead. The two
   are disjoint in time by construction, so the transactional machinery SQLite
   would bring is machinery for a problem this design does not have.

What it costs: reconstructing state is a fold over the whole file, so this is
wrong for millions of pauses. At this scale (one file per run, a handful of
records each) that is not a tradeoff, it is a rounding error.

The one window this file cannot close, and what would close it
--------------------------------------------------------------
Between ``mark_attempt`` and ``settle`` the process can die having already
changed the world, and nothing recorded here can distinguish "the write landed"
from "it did not". The refusal (``EffectUncertain``) is the honest response and
not a placeholder: retrying risks a double write, skipping risks a silent
no-op, and both are worse than stopping and making a human look.

**Named follow-up, because this is the kind of constraint that gets lost and
then rediscovered as a bug:** the window closes only when the *sink* honours an
idempotency key -- the caller passes a key derived from the pause, the sink
either performs the effect or recognises it as already performed, and resume
becomes safely repeatable. That is a property of the storage the artifact tool
writes to, not of this module. It cannot be added here and must not be claimed
here.

Torn writes
-----------
A crash inside the commit can leave a partial final line. ``_read`` drops any
line that does not parse, which is the conservative reading: a half-written
``suspended`` record means the pause never became durable, and dropping it is
the same outcome as never having written it. Only the *last* line can be torn,
because every earlier one returned from an ``fsync`` before the next began.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator

from harness.trace import BindEvent, StepRecord

__all__ = [
    "AlreadyResolved",
    "Decision",
    "EffectUncertain",
    "NotDecided",
    "PendingCall",
    "PersistenceError",
    "RunState",
    "RunStatus",
    "RunStore",
    "TraceFragment",
    "UnknownRun",
]

SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Errors -- each names a distinct operator situation, because "resume failed"
# is not actionable and these four are.
# ---------------------------------------------------------------------------


class PersistenceError(RuntimeError):
    """Base for everything this module refuses to do."""


class UnknownRun(PersistenceError):
    """No record file for this run id."""


class NotDecided(PersistenceError):
    """Resume was attempted while the pause is still waiting on a human."""


class AlreadyResolved(PersistenceError):
    """Resume was attempted on a pause that has already been consumed.

    This is the exactly-once guard. A resumed run that could resume twice is a
    double-write, and for a side-effecting tool that is the whole failure mode
    the gate exists to prevent.
    """


class EffectUncertain(PersistenceError):
    """The process died between "about to call the tool" and "the tool returned".

    Deliberately not recoverable. The record says an effect was *attempted*; it
    does not and cannot say whether the sink saw it. Re-running risks a double
    write, and skipping risks a silent no-op, so the only honest move is to stop
    and make a human look. Narrowing this window further requires an idempotency
    key the sink itself honours, which is a property of the sink, not of this
    file.
    """


# ---------------------------------------------------------------------------
# Value types
# ---------------------------------------------------------------------------


class RunStatus(str, Enum):
    """Where a run stands, as derived from its records. Never stored directly.

    Storing a status field would create two sources of truth that can disagree
    after a crash. Folding the append-only log means the status is a *function*
    of what durably happened, which is the property that makes it trustworthy at
    exactly the moment it matters.
    """

    RUNNING = "running"
    """No outstanding pause. Either mid-flight or between segments."""

    AWAITING_APPROVAL = "awaiting_approval"
    """A durable pause with no decision yet. This is the approver's queue."""

    APPROVED = "approved"
    DENIED = "denied"
    EFFECT_UNCERTAIN = "effect_uncertain"
    CLOSED = "closed"


@dataclass(frozen=True)
class PendingCall:
    """The side-effecting call the model proposed, frozen at the pause.

    ``signature`` is carried rather than recomputed so that a denial can be made
    binding for the rest of the run without this module having to know how the
    model layer spells a call.
    """

    name: str
    arguments: dict[str, Any]
    call_id: str = ""
    signature: str = ""
    step_index: int = -1
    actor: str = ""
    proposed_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arguments": self.arguments,
            "call_id": self.call_id,
            "signature": self.signature,
            "step_index": self.step_index,
            "actor": self.actor,
            "proposed_at": self.proposed_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PendingCall":
        return cls(
            name=raw["name"],
            arguments=raw.get("arguments", {}),
            call_id=raw.get("call_id", ""),
            signature=raw.get("signature", ""),
            step_index=int(raw.get("step_index", -1)),
            actor=raw.get("actor", ""),
            proposed_at=float(raw.get("proposed_at", 0.0)),
        )


@dataclass(frozen=True)
class Decision:
    """A human's answer, and how long it took to get it.

    ``latency_s`` is stored rather than derived by readers because it is one of
    the two numbers Phase B.5 is required to report, and a number recomputed by
    every reader is a number that will eventually be recomputed differently.
    It is wall-clock across process death on purpose: the time an operator takes
    is the cost of the gate, and pretending the crash paused the clock would
    flatter it.
    """

    approve: bool
    decided_by: str
    reason: str = ""
    decided_at: float = 0.0
    latency_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "approve": self.approve,
            "decided_by": self.decided_by,
            "reason": self.reason,
            "decided_at": self.decided_at,
            "latency_s": self.latency_s,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Decision":
        return cls(
            approve=bool(raw["approve"]),
            decided_by=raw.get("decided_by", ""),
            reason=raw.get("reason", ""),
            decided_at=float(raw.get("decided_at", 0.0)),
            latency_s=float(raw.get("latency_s", 0.0)),
        )


@dataclass
class TraceFragment:
    """The part of a run's trace that happened before the current pause.

    A fragment rather than a whole ``RunTrace`` because this is the *joinable*
    unit: the resumed segment is appended to it and the step indices are
    renumbered across the join, so a resumed run reports one trace instead of
    two. A termination is a property of the joined whole, so it is recorded
    where the run actually ends -- in the ``closed`` record -- and the parked
    trace's own ``AWAITING_APPROVAL`` label lives on the object the gate
    returns, not on the prefix it will later be glued to.
    """

    steps: list[StepRecord] = field(default_factory=list)
    bind_events: list[BindEvent] = field(default_factory=list)
    wall_time_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [s.to_dict() for s in self.steps],
            "bind_events": [b.to_dict() for b in self.bind_events],
            "wall_time_s": round(self.wall_time_s, 6),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TraceFragment":
        return cls(
            steps=[StepRecord.from_dict(s) for s in raw.get("steps", [])],
            bind_events=[BindEvent.from_dict(b) for b in raw.get("bind_events", [])],
            wall_time_s=float(raw.get("wall_time_s", 0.0)),
        )


@dataclass
class RunState:
    """A run, folded out of its records. Everything a resume needs, and nothing else."""

    run_id: str
    domain: str = "unnamed"
    model: str = "unknown"
    status: RunStatus = RunStatus.RUNNING
    pending: PendingCall | None = None
    decision: Decision | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    prior: TraceFragment = field(default_factory=TraceFragment)
    denied_signatures: list[str] = field(default_factory=list)
    suspensions: int = 0
    effects: int = 0
    """Gated calls that durably reached the sink. The double-write counter."""

    termination: str | None = None
    opened_at: float = 0.0

    @property
    def resumable(self) -> bool:
        return self.status in (RunStatus.APPROVED, RunStatus.DENIED)


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------


class RunStore:
    """One directory of runs; one append-only JSONL file per run.

    A file per run rather than one shared log, because the shared log makes the
    approver a concurrent writer against every live run and buys nothing: the
    approver's queue is ``awaiting()``, which is a directory scan, and a
    directory scan over a handful of files is not a problem worth a database.
    """

    def __init__(self, root: str | Path, *, fault: Callable[[str], None] | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._fault = fault
        self._seq: dict[str, int] = {}

    # -- paths --------------------------------------------------------------

    def path_for(self, run_id: str) -> Path:
        if not run_id or "/" in run_id or run_id.startswith("."):
            raise ValueError(f"unusable run id: {run_id!r}")
        return self.root / f"{run_id}.jsonl"

    def run_ids(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.jsonl"))

    # -- writing ------------------------------------------------------------

    def _append(self, run_id: str, kind: str, body: dict[str, Any]) -> int:
        """Commit one record. **This is where durability happens.**

        The order is exact and the whole module rests on it: build the line,
        open, write, flush (this is what survives ``SIGKILL``), ``fsync`` (this
        is what survives the machine), close, *then* return. A caller that has
        seen this function return may assume the record is on disk; a caller
        that has not may assume nothing.
        """
        seq = self._next_seq(run_id)
        record = {"schema_version": SCHEMA_VERSION, "seq": seq, "kind": kind, "ts": time.time()}
        record.update(body)
        line = json.dumps(record, ensure_ascii=False) + "\n"

        if self._fault is not None:
            self._fault(f"{kind}:before_commit")
        with self.path_for(run_id).open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        if self._fault is not None:
            self._fault(f"{kind}:after_commit")

        self._seq[run_id] = seq + 1
        return seq

    def _next_seq(self, run_id: str) -> int:
        if run_id not in self._seq:
            self._seq[run_id] = sum(1 for _ in self._records(run_id))
        return self._seq[run_id]

    def open_run(
        self, run_id: str | None = None, *, domain: str = "unnamed", model: str = "unknown"
    ) -> str:
        """Register a run. Returns its id, generating one when not supplied."""
        rid = run_id or uuid.uuid4().hex[:12]
        self._append(rid, "opened", {"run_id": rid, "domain": domain, "model": model})
        return rid

    def suspend(
        self,
        run_id: str,
        *,
        pending: PendingCall,
        messages: list[dict[str, Any]],
        notes: list[dict[str, Any]] | None = None,
        fragment: TraceFragment | None = None,
    ) -> int:
        """**The durability point.** Park the run; return only once it is on disk.

        Callers must not perform any externally visible act between deciding to
        pause and this returning, and must not report a pause to anyone before
        it returns. Both rules exist so that "the process died" has exactly two
        outcomes -- no pause at all, or a fully resumable one -- and never a
        third in which someone was told about a pause that no longer exists.
        """
        return self._append(
            run_id,
            "suspended",
            {
                "pending": pending.to_dict(),
                "messages": messages,
                "notes": notes or [],
                "fragment": (fragment or TraceFragment()).to_dict(),
            },
        )

    def decide(
        self, run_id: str, *, approve: bool, decided_by: str, reason: str = ""
    ) -> Decision:
        """Record a human's answer. Typically called from a different process.

        Refuses unless the run is actually parked, so a stray approval cannot
        arm a future pause it was never shown -- an approval is for *one*
        proposed call, not a standing grant.
        """
        state = self.load(run_id)
        if state.status is not RunStatus.AWAITING_APPROVAL or state.pending is None:
            raise AlreadyResolved(
                f"run {run_id} is {state.status.value}, not awaiting approval; nothing to decide"
            )
        now = time.time()
        decision = Decision(
            approve=approve,
            decided_by=decided_by,
            reason=reason,
            decided_at=now,
            latency_s=max(0.0, now - state.pending.proposed_at),
        )
        self._append(run_id, "decision", decision.to_dict())
        return decision

    def mark_attempt(self, run_id: str) -> int:
        """Durably record the *intent* to execute, before executing.

        The window between this record and ``settle`` is the only place a double
        write could hide, so it is made as narrow as one function call and, more
        importantly, made *visible*: a run found in this window reads back as
        ``EFFECT_UNCERTAIN`` and refuses to resume, rather than guessing.
        """
        return self._append(run_id, "attempt", {})

    def settle(self, run_id: str, *, executed: bool, detail: str = "") -> int:
        """Consume the pause. After this, the same pause can never be resumed again."""
        return self._append(run_id, "settled", {"executed": executed, "detail": detail})

    def close(
        self, run_id: str, *, termination: str, fragment: TraceFragment | None = None
    ) -> int:
        return self._append(
            run_id,
            "closed",
            {
                "termination": termination,
                "fragment": (fragment or TraceFragment()).to_dict(),
            },
        )

    # -- reading ------------------------------------------------------------

    def _records(self, run_id: str) -> Iterator[dict[str, Any]]:
        path = self.path_for(run_id)
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # A torn final line. See the module docstring: an
                    # uncommitted record is indistinguishable from an absent
                    # one, and that is the reading that keeps the pause honest.
                    continue

    def load(self, run_id: str) -> RunState:
        """Fold the log into the current state.

        The fold is the whole read path. There is no cached status, no summary
        row, and therefore no way for the summary to disagree with the events
        after an unclean shutdown -- which is the failure this design is buying
        its way out of.
        """
        if not self.path_for(run_id).exists():
            raise UnknownRun(f"no records for run {run_id}")

        state = RunState(run_id=run_id)
        for record in self._records(run_id):
            kind = record.get("kind")
            if kind == "opened":
                state.domain = record.get("domain", state.domain)
                state.model = record.get("model", state.model)
                state.opened_at = float(record.get("ts", 0.0))
                state.status = RunStatus.RUNNING
            elif kind == "suspended":
                state.pending = PendingCall.from_dict(record["pending"])
                state.messages = record.get("messages", [])
                state.notes = record.get("notes", [])
                state.prior = TraceFragment.from_dict(record.get("fragment", {}))
                state.decision = None
                state.suspensions += 1
                state.status = RunStatus.AWAITING_APPROVAL
            elif kind == "decision":
                state.decision = Decision.from_dict(record)
                state.status = (
                    RunStatus.APPROVED if state.decision.approve else RunStatus.DENIED
                )
                if not state.decision.approve and state.pending is not None:
                    state.denied_signatures.append(state.pending.signature)
            elif kind == "attempt":
                state.status = RunStatus.EFFECT_UNCERTAIN
            elif kind == "settled":
                if record.get("executed"):
                    state.effects += 1
                state.pending = None
                state.decision = None
                state.status = RunStatus.RUNNING
            elif kind == "closed":
                state.termination = record.get("termination")
                state.prior = TraceFragment.from_dict(record.get("fragment", {}))
                state.status = RunStatus.CLOSED
        return state

    def awaiting(self) -> list[RunState]:
        """The approver's queue: every run parked on a decision, oldest first."""
        parked = [
            state
            for state in (self.load(rid) for rid in self.run_ids())
            if state.status is RunStatus.AWAITING_APPROVAL
        ]
        parked.sort(key=lambda s: s.pending.proposed_at if s.pending else 0.0)
        return parked

    def require_resumable(self, run_id: str) -> RunState:
        """Load a run and refuse, specifically, if it must not be resumed.

        Kept here rather than in ``approval.py`` because every one of these
        refusals is a statement about what is durably recorded, and the module
        that owns the records should own the sentences about them.
        """
        state = self.load(run_id)
        if state.status is RunStatus.AWAITING_APPROVAL:
            raise NotDecided(f"run {run_id} has no decision yet; approve or deny it first")
        if state.status is RunStatus.EFFECT_UNCERTAIN:
            raise EffectUncertain(
                f"run {run_id} died between attempting and completing its side effect; "
                f"whether the write landed is unknown, so it will not be retried"
            )
        if not state.resumable:
            raise AlreadyResolved(
                f"run {run_id} is {state.status.value}; it has no pause left to resume"
            )
        return state
