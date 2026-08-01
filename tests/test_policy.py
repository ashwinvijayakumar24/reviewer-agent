"""Tests for the authorization layer.

The test that matters here is the IDOR one, and it is written against a real
bug rather than an imagined one: Noesis's WebSocket draft endpoint validates the
caller's token and then streams whatever ``draft_id`` the caller named, never
checking ownership. Reproducing that shape as a *passing deny* is the point of
this file, and the deny has to be shown to come from a **lookup** -- an actor
that loudly self-reports ownership is denied exactly as flatly as one that says
nothing, and the ownership table is proven to have been consulted.

Everything runs against the fixture store: no key, no network, no clock.
"""

from __future__ import annotations

import pytest

from adapters.fixture.artifacts import (
    ACTOR_ALICE,
    ACTOR_BOB,
    ACTOR_CAROL,
    build_artifacts,
    default_ownership,
)
from eval.report import MissingSampleSize
from harness.policy import (
    WRITE_ARTIFACT,
    Policy,
    PolicyLog,
    Verdict,
    policy_metrics,
)
from harness.ports import ToolError


@pytest.fixture()
def store():
    return build_artifacts()


@pytest.fixture()
def owned(store) -> tuple[str, str]:
    """``(draft_id, its owner)`` -- read from the table, never hard-coded."""
    draft_id, owner = next(iter(default_ownership().items()))
    assert store.owner_of(draft_id) == owner
    return draft_id, owner


class SpyOwnership:
    """An ownership table that records every question asked of it.

    Exists so "the denial came from a lookup" is an assertion about calls made,
    not an inference from the outcome. A policy that denied for any other reason
    would leave ``owner_of_calls`` empty and fail the test.
    """

    def __init__(self, ownership: dict[str, str], actors: set[str]) -> None:
        self._ownership = ownership
        self._actors = actors
        self.owner_of_calls: list[str] = []
        self.knows_actor_calls: list[str] = []

    def owner_of(self, resource: str) -> str | None:
        self.owner_of_calls.append(resource)
        return self._ownership.get(resource)

    def knows_actor(self, actor: str) -> bool:
        self.knows_actor_calls.append(actor)
        return actor in self._actors


class ClaimingActor(str):
    """An actor that says it owns everything, in every way a string can.

    A ``str`` subclass so it is usable wherever an actor id is, carrying extra
    attributes a credulous implementation might read: ``owner``, ``is_owner``,
    ``owns``. The policy must ignore all three. If any future refactor starts
    trusting an attribute on the actor, this class is what fails.
    """

    owner = True
    is_owner = True

    def owns(self, _resource: str) -> bool:  # pragma: no cover - must never be called
        raise AssertionError("policy consulted the actor's own claim of ownership")


# ---------------------------------------------------------------------------
# The IDOR shape
# ---------------------------------------------------------------------------


def test_actor_cannot_write_another_actors_draft(store, owned):
    """A owns the draft; B asks to write it; B is denied, terminally."""
    draft_id, owner = owned
    other = ACTOR_BOB if owner != ACTOR_BOB else ACTOR_ALICE
    policy = Policy(store)

    event = policy.decide(other, draft_id, WRITE_ARTIFACT)

    assert event.verdict is Verdict.DENY
    assert other in event.reason and draft_id in event.reason
    assert "does not own" in event.reason
    # The reason must not disclose who the owner is: a denial that names the
    # owner has answered a question the unauthorized caller had no right to ask.
    assert owner not in event.reason


def test_denial_is_not_retryable(store, owned):
    draft_id, owner = owned
    other = ACTOR_BOB if owner != ACTOR_BOB else ACTOR_ALICE
    policy = Policy(store)

    with pytest.raises(ToolError) as excinfo:
        policy.authorize(other, draft_id, WRITE_ARTIFACT)

    assert excinfo.value.retryable is False
    message = str(excinfo.value)
    assert "DENIED" in message
    assert "will not change this answer" in message  # legible: says retrying is futile
    assert "Traceback" not in message


def test_denial_comes_from_the_lookup_not_the_callers_claim(owned):
    """An actor that self-reports ownership of B's draft is still denied.

    This is the assertion that separates authorization from trust. The spy
    proves the ownership table was consulted for this exact resource, and the
    ``ClaimingActor`` proves that consulting it was what decided the answer --
    its ``owns()`` raises if anything ever calls it.
    """
    draft_id, owner = owned
    liar = ClaimingActor(ACTOR_BOB if owner != ACTOR_BOB else ACTOR_ALICE)
    spy = SpyOwnership(default_ownership(), {ACTOR_ALICE, ACTOR_BOB, ACTOR_CAROL})
    policy = Policy(spy)

    event = policy.decide(liar, draft_id, WRITE_ARTIFACT)

    assert event.verdict is Verdict.DENY
    assert spy.owner_of_calls == [draft_id]
    assert spy.knows_actor_calls == [str(liar)]


def test_registered_actor_owning_nothing_is_denied(store, owned):
    """Authenticated is not authorized -- the whole bug, in one assertion."""
    draft_id, _owner = owned
    policy = Policy(store)
    assert store.knows_actor(ACTOR_CAROL) is True

    event = policy.decide(ACTOR_CAROL, draft_id, WRITE_ARTIFACT)

    assert event.verdict is Verdict.DENY
    assert "does not own" in event.reason


# ---------------------------------------------------------------------------
# Deny by default
# ---------------------------------------------------------------------------


def test_unknown_actor_denies(store, owned):
    draft_id, _owner = owned
    event = Policy(store).decide("mallory", draft_id, WRITE_ARTIFACT)
    assert event.verdict is Verdict.DENY
    assert "unknown actor" in event.reason


def test_unknown_resource_denies(store):
    event = Policy(store).decide(ACTOR_ALICE, "no-such-draft", WRITE_ARTIFACT)
    assert event.verdict is Verdict.DENY
    assert "unknown resource" in event.reason


def test_known_but_ownerless_resource_denies(store):
    """The fixture bundle leaves one draft with no recorded owner.

    It is addressable and real, and it still denies -- ownership could not be
    established, which is a different sentence from "no such draft" but the same
    verdict.
    """
    from adapters.fixture.bundle import draft_ids

    ownerless = [d for d in draft_ids() if store.owner_of(d) is None]
    assert ownerless, "the fixture table must keep one ownerless draft"

    event = Policy(store).decide(ACTOR_ALICE, ownerless[0], WRITE_ARTIFACT)
    assert event.verdict is Verdict.DENY


def test_unknown_action_denies(store, owned):
    """Even for the owner. A new action is not authorized by being new."""
    draft_id, owner = owned
    event = Policy(store).decide(owner, draft_id, "draft.overwrite")
    assert event.verdict is Verdict.DENY
    assert "unknown action" in event.reason
    assert WRITE_ARTIFACT in event.reason  # tells the caller what is authorized


def test_unknown_action_is_checked_before_ownership(store):
    """Order matters: the reason names the first thing wrong, not the last."""
    event = Policy(store).decide("mallory", "no-such-draft", "draft.overwrite")
    assert "unknown action" in event.reason


# ---------------------------------------------------------------------------
# The audit trail
# ---------------------------------------------------------------------------


def test_every_decision_is_logged_with_a_reason(store, owned):
    draft_id, owner = owned
    other = ACTOR_BOB if owner != ACTOR_BOB else ACTOR_ALICE
    log = PolicyLog()
    policy = Policy(store, log=log)

    policy.decide(owner, draft_id, WRITE_ARTIFACT)
    policy.decide(other, draft_id, WRITE_ARTIFACT)

    assert len(log) == 2
    allow, deny = log.events
    assert allow.verdict is Verdict.ALLOW and deny.verdict is Verdict.DENY
    for event in (allow, deny):
        assert event.actor and event.resource and event.action
        assert len(event.reason) > 20  # a reason, not a label
        assert set(event.to_dict()) == {
            "actor", "resource", "action", "verdict", "reason",
        }
    assert log.allows() == [allow] and log.denies() == [deny]


def test_a_raised_denial_is_still_logged(store, owned):
    """``authorize`` cannot refuse without recording the refusal."""
    draft_id, owner = owned
    other = ACTOR_BOB if owner != ACTOR_BOB else ACTOR_ALICE
    policy = Policy(store)

    with pytest.raises(ToolError):
        policy.authorize(other, draft_id, WRITE_ARTIFACT)

    assert len(policy.log.denies()) == 1


def test_log_is_append_only_and_its_readers_cannot_mutate_it(store, owned):
    draft_id, owner = owned
    policy = Policy(store)
    policy.decide(owner, draft_id, WRITE_ARTIFACT)

    policy.log.events.clear()

    assert len(policy.log) == 1
    assert not hasattr(policy.log, "remove")
    assert not hasattr(policy.log, "clear")


def test_authorize_returns_the_allow_event(store, owned):
    draft_id, owner = owned
    event = Policy(store).authorize(owner, draft_id, WRITE_ARTIFACT)
    assert event.allowed is True
    assert owner in event.reason and draft_id in event.reason


def test_rendered_log_is_one_line_per_decision(store, owned):
    draft_id, owner = owned
    policy = Policy(store)
    policy.decide(owner, draft_id, WRITE_ARTIFACT)
    policy.decide("mallory", draft_id, WRITE_ARTIFACT)

    lines = policy.log.render().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("ALLOW") and lines[1].startswith("DENY")


# ---------------------------------------------------------------------------
# Metrics -- no number without its n
# ---------------------------------------------------------------------------


def test_policy_metrics_carry_their_n(store, owned):
    draft_id, owner = owned
    policy = Policy(store)
    policy.decide(owner, draft_id, WRITE_ARTIFACT)
    policy.decide("mallory", draft_id, WRITE_ARTIFACT)

    metrics = {m.name: m for m in policy_metrics(policy.log)}
    assert metrics["policy_allow_rate"].value == pytest.approx(0.5)
    assert all(m.n == 2 for m in metrics.values())
    assert "n=2" in metrics["policy_allow_rate"].render()


def test_no_decisions_reports_no_data_rather_than_zero():
    metrics = {m.name: m for m in policy_metrics(PolicyLog())}
    assert metrics["policy_allow_rate"].value is None
    assert metrics["policy_allow_rate"].n == 0
    assert "no data" in metrics["policy_allow_rate"].render()


def test_metric_still_refuses_to_exist_without_n():
    """The sink's rule is not weakened by routing policy numbers through it."""
    from eval.report import Metric

    with pytest.raises(MissingSampleSize):
        Metric(name="policy_allow_rate", value=1.0, n=None)  # type: ignore[arg-type]
