"""An in-repo artifact store with a real ownership table. Phase B.5.

Why this exists at all: the whole authorization story has to be testable on a
fresh clone with no ``NOESIS_PATH``, no key, no network and no bucket. So the
store is a dict, and the ownership table is a dict, and the interesting property
-- that a write is refused because a *lookup* says the actor does not own the
draft -- is exercised for real rather than mocked. A mocked ownership check
proves the test author's belief about the code, not the code.

The table is seeded with **multiple actors and multiple drafts, deliberately
mixed**: one draft per owning actor, plus a draft that exists with no recorded
owner. Those are three different denials -- wrong owner, unknown actor, unknown
or ownerless resource -- and a fixture that only models the first would leave
the deny-by-default paths untested.

What this store cannot do
-------------------------
It cannot write the manuscript. Not "does not", *cannot*: ``ArtifactPort``
declares one method, ``write(draft_id, kind, body, *, actor)``, which appends a
review artifact keyed by its own id, and there is no method here -- and none in
the Protocol -- that mutates a ``Manuscript``, a ``Section`` or anything under
``fixtures/``. Noesis's standing rule is *no auto-writing user drafts;
critique/reviewer behaviour only*, and the way that rule is kept is structural
absence rather than a guard that could be dropped in a refactor.

Ownership is checked here too, as well as in ``harness/policy.py``. That is not
redundancy by accident. ``ArtifactPort.write`` documents the check as part of
the port's contract, so every implementation owes it independently of whatever
harness happens to be calling: a future caller that forgets the policy still
cannot write across an ownership boundary. The policy layer is what produces the
audit trail and the model-legible reason *before* the side effect is attempted;
this is the floor underneath it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from harness.ports import ArtifactRef, ToolError

from .bundle import draft_ids

__all__ = [
    "FixtureArtifacts",
    "StoredArtifact",
    "build_artifacts",
    "default_ownership",
]

#: Two owning reviewers plus one registered actor who owns nothing. The third is
#: not decoration: "known actor, no claim to this draft" is the exact shape of
#: the IDOR being defended against, and it must be distinguishable from "actor
#: we have never heard of".
ACTOR_ALICE = "reviewer-alice"
ACTOR_BOB = "reviewer-bob"
ACTOR_CAROL = "reviewer-carol"

DEFAULT_ACTORS: tuple[str, ...] = (ACTOR_ALICE, ACTOR_BOB, ACTOR_CAROL)


def default_ownership() -> dict[str, str]:
    """Owner per bundled draft, with the last draft left deliberately ownerless.

    Read from the fixture index rather than hard-coded, so regenerating the
    bundle with different papers does not leave a stale table behind -- the same
    reason ``FIXTURE_DRAFT_IDS`` is not a literal.

    The ownerless draft is the "unknown resource" arm of deny-by-default in its
    more honest form: the resource exists, it is addressable, and it still
    denies, because ownership could not be established rather than because the
    id was unrecognised.
    """
    ids = draft_ids()
    owners = (ACTOR_ALICE, ACTOR_BOB)
    return {draft_id: owners[i] for i, draft_id in enumerate(ids[: len(owners)])}


@dataclass(frozen=True)
class StoredArtifact:
    """One persisted review artifact, and who wrote it.

    ``actor`` is stored alongside the body because "which actor wrote this" is a
    question the audit trail must answer from the store itself, not only from a
    log that lives in a different process and can be lost.
    """

    artifact_id: str
    draft_id: str
    kind: str
    body: str
    actor: str


class FixtureArtifacts:
    """``ArtifactPort`` over a dict, plus the ``OwnershipPort`` lookup.

    One object implements both because they are one table: the store knows which
    drafts exist and who owns them, and splitting that across two objects would
    create the possibility of them disagreeing -- an ownership service that says
    yes about a draft the store has never heard of is precisely the gap an IDOR
    lives in.

    Actors are a closed set. An actor is registered if it was passed in or if it
    owns something; anything else is unknown and denies. There is no
    self-registration path, because an actor that can register itself has
    reduced authorization to a claim again.
    """

    def __init__(
        self,
        ownership: Mapping[str, str] | None = None,
        actors: Iterable[str] = DEFAULT_ACTORS,
    ) -> None:
        self._ownership: dict[str, str] = dict(
            ownership if ownership is not None else default_ownership()
        )
        self._actors: set[str] = set(actors) | set(self._ownership.values())
        self._artifacts: dict[str, StoredArtifact] = {}

    # -- OwnershipPort ------------------------------------------------------

    def owner_of(self, resource: str) -> str | None:
        """Who owns this draft, or ``None``. The lookup, and the only one.

        ``None`` covers both "no such draft" and "draft with no recorded owner";
        the policy denies on either and does not need them told apart, and
        distinguishing them in the *reason* would tell an unauthorized caller
        which draft ids are real.
        """
        return self._ownership.get(resource)

    def knows_actor(self, actor: str) -> bool:
        return actor in self._actors

    # -- ArtifactPort -------------------------------------------------------

    def write(self, draft_id: str, kind: str, body: str, *, actor: str) -> ArtifactRef:
        """Persist a review artifact for a draft this actor owns.

        Raises ``ToolError(retryable=False)`` when it does not, per the port's
        contract. Non-retryable because the ownership table does not change
        during a run, so a retry can only be refused again at the cost of a step.

        The ownership check happens before anything is stored, so a refused write
        leaves the store byte-identical -- a partial side effect on a denied
        call would be worse than no check at all.
        """
        owner = self.owner_of(draft_id)
        if owner is None or owner != actor:
            raise ToolError(
                f"DENIED: actor {actor!r} may not write artifacts for draft "
                f"{draft_id!r}; ownership could not be established by lookup. "
                f"Nothing was written.",
                retryable=False,
            )
        if not kind:
            raise ToolError("artifact kind must be a non-empty string")
        if not body.strip():
            raise ToolError(
                "refusing to store an empty artifact body; there would be nothing "
                "in it for a reader to act on"
            )

        seq = sum(1 for a in self._artifacts.values() if a.draft_id == draft_id) + 1
        # A readable id rather than a UUID, for the reason ``ports.py`` gives:
        # a model can reason about ``kKRbAY4CXv-review_summary-001`` without a
        # lookup table, and a human reading the log can too.
        artifact_id = f"{draft_id}-{kind}-{seq:03d}"
        self._artifacts[artifact_id] = StoredArtifact(
            artifact_id=artifact_id,
            draft_id=draft_id,
            kind=kind,
            body=body,
            actor=actor,
        )
        return ArtifactRef(artifact_id=artifact_id, draft_id=draft_id, kind=kind)

    # -- reading, for tests and audits --------------------------------------

    def get(self, artifact_id: str) -> StoredArtifact | None:
        return self._artifacts.get(artifact_id)

    def for_draft(self, draft_id: str) -> list[StoredArtifact]:
        """Everything written against one draft, in write order."""
        return [a for a in self._artifacts.values() if a.draft_id == draft_id]

    def __len__(self) -> int:
        return len(self._artifacts)


def build_artifacts(
    ownership: Mapping[str, str] | None = None,
    actors: Iterable[str] = DEFAULT_ACTORS,
) -> FixtureArtifacts:
    """The default store: bundled drafts, two owners, one owner-less draft.

    Not wired into ``build_domain``. Phase A and Phase B bind
    ``Domain.artifacts=None``, and that stays true: a write capability that
    appears by default is a write capability nobody chose.
    """
    return FixtureArtifacts(ownership, actors)
