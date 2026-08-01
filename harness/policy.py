"""Authorization for the one capability that can change something.

Phase B.5 gives the agent a write tool. Everything else in this harness reads,
so until now "the agent could not do damage" was a fact about the object graph:
``Domain.artifacts`` is ``None`` and no code path exists. Once a write port is
bound, that argument is gone and something has to take its place. This module is
that something.

What it is, and what it is not
------------------------------
This is **per-resource authorization**: a decision over *(actor, resource,
action)* where the actor's right to the resource is **looked up**, never
asserted by the caller. It is not sandboxing, and nothing in this file should
ever be described as sandboxing. Writing a blob to storage through an authorized
client is an authorized API call. Real sandboxing constrains *arbitrary code* --
filesystem isolation, network egress policy, syscall filtering, CPU/memory/
wall-clock limits, escape resistance -- and needs a code-execution tool, which
this harness does not have. The honest line is: approval and per-resource
authorization, yes; sandboxed execution, no.

Why lookup rather than a boolean allowlist
------------------------------------------
The companion project (Noesis) has a live bug of exactly the shape this module
refuses: a WebSocket endpoint that validates the caller's token and then streams
whatever ``draft_id`` the caller names, never checking that the caller owns it.
That is an IDOR, and it is what "authenticated" degrading into "authorized"
looks like in production. A boolean ``can_write=True`` on a session reproduces
it precisely: it answers "is this caller allowed to write *something*", which is
never the question. The question is always "is this caller allowed to write
*this*".

So :class:`Policy` takes an :class:`OwnershipPort` and asks it who owns the
resource. An ``actor`` string arriving with the call is a *claim*. Claims are
inputs to the lookup, never substitutes for it, and there is deliberately no
constructor parameter, keyword, or method on this class that accepts an
already-decided answer.

Deny is the default
-------------------
Every unknown denies: unknown action, unknown actor, unknown resource, and
resource-with-no-recorded-owner. There is no ``else: allow`` branch --
:meth:`Policy.decide` reaches its single allow only by passing every check, so a
new resource kind added later fails closed rather than open.

Every decision is an event
--------------------------
Allows are logged as loudly as denies. A log that records only denials cannot
answer "what did this run actually write, and on whose authority", which is the
question an audit trail exists for, and it makes the allow rate unmeasurable --
a denial rate without its denominator is not a measurement. Hence
:class:`PolicyLog` and :func:`policy_metrics`, which emits ``Metric`` objects
that carry their ``n`` by construction.

Every decision carries a reason
-------------------------------
The reason is the interface, in the same sense that ``ToolError`` messages are.
A denial the model cannot understand is a denial it retries forever: it burns
the step budget re-sending the same call because nothing told it the call was
unfixable. So denial reasons say what was refused, on which resource, and what
to do instead -- and they are raised as ``ToolError(retryable=False)``, which
the loop treats as structural: ``harness/loop.py:_execute`` adds the tool to
``state.down_tools`` and suppresses further calls to it for the rest of the run.
That is the correct handling for a permission failure and the wrong handling for
a transient one, which is why this module never raises a retryable denial.

Reasons name the actor and the resource. They do **not** name the owner: an
unauthorized caller learning who owns a draft has been told something by the
denial, and a denial that leaks is a smaller version of the bug being fixed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Iterator, Protocol, Sequence, runtime_checkable

from eval.report import Metric
from harness.ports import ToolError

__all__ = [
    "KNOWN_ACTIONS",
    "OwnershipPort",
    "Policy",
    "PolicyEvent",
    "PolicyLog",
    "Verdict",
    "WRITE_ARTIFACT",
    "policy_metrics",
]

#: The one action this harness can take on a resource. A single string rather
#: than a role, a scope tree or a wildcard grammar: there is exactly one
#: side-effecting capability, and an authorization model with more expressive
#: power than the system it guards is a model whose extra branches are untested.
WRITE_ARTIFACT = "artifact.write"

#: Actions the policy will even consider. Anything outside this tuple denies,
#: which is what makes "unknown action" a closed door rather than an unhandled
#: case.
KNOWN_ACTIONS: tuple[str, ...] = (WRITE_ARTIFACT,)


class Verdict(str, Enum):
    """Allow or deny. An enum for the reason ``TerminationReason`` is one:
    ``"deny"`` and ``"denied"`` aggregate to two different things in a
    group-by, and nobody notices until the number is already in a README."""

    ALLOW = "allow"
    DENY = "deny"


@runtime_checkable
class OwnershipPort(Protocol):
    """Who owns what. The lookup that makes this authorization rather than trust.

    Two methods, and the split between them matters. ``owner_of`` answers a
    question about a *resource* and ``knows_actor`` answers one about an
    *actor*; folding them into a single ``is_owner(actor, resource) -> bool``
    would make "this draft does not exist" and "you do not own this draft"
    indistinguishable at the call site, and those need different reasons in the
    log and different sentences in front of the model.

    ``owner_of`` returns ``None`` for a resource it has never heard of *and* for
    a known resource with no recorded owner. Both deny; the implementation is
    not required to tell them apart, because an ownerless resource is not
    writable either way.
    """

    def owner_of(self, resource: str) -> str | None:
        ...

    def knows_actor(self, actor: str) -> bool:
        ...


@dataclass(frozen=True)
class PolicyEvent:
    """One decision, with everything needed to audit it after the fact.

    Frozen, and the log only appends: a decision that can be edited after it was
    acted on is not an audit trail. ``reason`` is free text for the human and
    for the model; ``actor``, ``resource``, ``action`` and ``verdict`` are the
    machine-groupable parts, kept separate so a deny rate can be broken down by
    actor without parsing prose -- the same split ``trace.BindEvent`` makes.
    """

    actor: str
    resource: str
    action: str
    verdict: Verdict
    reason: str

    @property
    def allowed(self) -> bool:
        return self.verdict is Verdict.ALLOW

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor,
            "resource": self.resource,
            "action": self.action,
            "verdict": self.verdict.value,
            "reason": self.reason,
        }

    def render(self) -> str:
        """One line, fixed order, for a log a human reads."""
        return (
            f"{self.verdict.value.upper():5} {self.action} "
            f"actor={self.actor!r} resource={self.resource!r} :: {self.reason}"
        )


class PolicyLog:
    """Append-only record of every decision, in decision order.

    No update, no delete, no reorder -- guaranteed by the absence of the
    methods rather than by a comment asking people not to call them, which is
    the same guarantee ``eval.report.ResultSink`` gives its rows.

    It is deliberately in-memory. The durable sink for a benchmark run is
    ``eval.report.ResultSink``; see :func:`policy_metrics` for the bridge.
    Persisting here as well would create a second source of truth for the same
    numbers, and two sources of truth for one number is how they diverge.
    """

    def __init__(self) -> None:
        self._events: list[PolicyEvent] = []

    def append(self, event: PolicyEvent) -> PolicyEvent:
        self._events.append(event)
        return event

    @property
    def events(self) -> list[PolicyEvent]:
        """A copy, so a reader cannot mutate the record it is auditing."""
        return list(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[PolicyEvent]:
        return iter(self._events)

    def allows(self) -> list[PolicyEvent]:
        return [e for e in self._events if e.allowed]

    def denies(self) -> list[PolicyEvent]:
        return [e for e in self._events if not e.allowed]

    def render(self) -> str:
        """The whole log, one decision per line. What gets pasted into a report."""
        return "\n".join(event.render() for event in self._events)


class Policy:
    """Resolves *(actor, resource, action)* to an allow or a deny, with a reason.

    Constructed with an :class:`OwnershipPort`, which is the only way it can
    learn who owns anything. There is no second constructor, no "trusted actor"
    set, and no way to pass in a pre-computed verdict: if the object cannot look
    the answer up, it denies.

    Two entry points, and the difference is only in how a deny is delivered:

    - :meth:`decide` returns the event. Used when the caller wants to inspect
      or count a decision -- a dry run, a benchmark, a test.
    - :meth:`authorize` raises ``ToolError(retryable=False)`` on a deny. Used at
      the call site of the side effect, so there is no path where a caller
      forgets to check the boolean and writes anyway.

    Both log. The logging happens in ``decide``, which ``authorize`` calls, so
    there is exactly one place a decision can be made and it is not possible to
    make one without recording it.
    """

    def __init__(
        self,
        ownership: OwnershipPort,
        *,
        log: PolicyLog | None = None,
        actions: Sequence[str] = KNOWN_ACTIONS,
    ) -> None:
        self.ownership = ownership
        self.log = log if log is not None else PolicyLog()
        self.actions = tuple(actions)

    # -- decisions ----------------------------------------------------------

    def decide(self, actor: str, resource: str, action: str) -> PolicyEvent:
        """Decide and record. Never raises for an ordinary deny.

        The checks run in this order on purpose -- action, actor, resource,
        ownership -- so that the reason names the *first* thing wrong rather
        than the last. A caller with a typo'd action name on a draft it does not
        own should be told about the action, because fixing the ownership
        problem would not have helped.
        """
        if action not in self.actions:
            known = ", ".join(repr(a) for a in self.actions)
            return self._record(
                actor, resource, action, Verdict.DENY,
                f"unknown action {action!r}; this harness authorizes only {known}. "
                f"Nothing was written.",
            )

        if not self.ownership.knows_actor(actor):
            return self._record(
                actor, resource, action, Verdict.DENY,
                f"unknown actor {actor!r}; it is not a registered actor in this run, "
                f"so no permission can be established for it. Nothing was written.",
            )

        owner = self.ownership.owner_of(resource)
        if owner is None:
            return self._record(
                actor, resource, action, Verdict.DENY,
                f"unknown resource {resource!r}; there is no such draft, or it has no "
                f"recorded owner, so ownership cannot be established. Nothing was "
                f"written.",
            )

        if owner != actor:
            # The reason names the actor and the resource and stops there. Who
            # the owner is would be a disclosure to a caller who has just been
            # shown to have no right to the resource.
            return self._record(
                actor, resource, action, Verdict.DENY,
                f"actor {actor!r} does not own draft {resource!r}. Ownership is "
                f"looked up, not taken from the request, so restating the claim "
                f"will not change this answer. Do not retry {action} on this draft.",
            )

        return self._record(
            actor, resource, action, Verdict.ALLOW,
            f"actor {actor!r} is the recorded owner of draft {resource!r}",
        )

    def authorize(self, actor: str, resource: str, action: str) -> PolicyEvent:
        """Decide, record, and raise on a deny.

        ``retryable=False`` because a permission failure is not transient.
        ``harness/loop.py`` reads that flag and marks the tool down for the rest
        of the run, which is exactly right here: the ownership table will not
        change mid-run, so every retry would spend a step to be refused again.
        """
        event = self.decide(actor, resource, action)
        if not event.allowed:
            raise ToolError(f"DENIED: {event.reason}", retryable=False)
        return event

    # -- internals ----------------------------------------------------------

    def _record(
        self, actor: str, resource: str, action: str, verdict: Verdict, reason: str
    ) -> PolicyEvent:
        return self.log.append(
            PolicyEvent(
                actor=actor,
                resource=resource,
                action=action,
                verdict=verdict,
                reason=reason,
            )
        )


def policy_metrics(events: Iterable[PolicyEvent]) -> list[Metric]:
    """Fold a policy log into ``Metric`` rows for ``eval.report``.

    Every row carries its ``n`` because ``Metric`` refuses to exist without one.
    That is the whole reason this bridge is a function rather than three
    attributes on :class:`PolicyLog`: an ``allow_rate`` property would hand a
    caller a bare float, and a bare float is how "83% of rejections" ends up in
    a document with no denominator behind it.

    ``n`` is the number of decisions, so a run that made none reports
    ``value=None`` rather than a rate of zero -- "we measured nothing" and "we
    measured nothing wrong" are not the same claim.
    """
    decisions = list(events)
    total = len(decisions)
    allowed = sum(1 for e in decisions if e.allowed)
    denied = total - allowed
    return [
        Metric(
            name="policy_allow_rate",
            value=(allowed / total) if total else None,
            n=total,
        ),
        Metric(name="policy_allows", value=float(allowed), n=total, unit="decisions"),
        Metric(name="policy_denies", value=float(denied), n=total, unit="decisions"),
    ]
