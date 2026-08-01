"""``cite.check`` -- does this reference actually support this claim?

The expensive tool, and the one whose *description* does most of the work. Under
the Noesis-backed adapter every call is a model call with a bill attached; under
the fixture adapter it is free and deterministic. The model cannot tell the
difference and must not be able to: a tool the agent rations only when it is
actually being charged is a tool whose usage pattern changes between the fixture
run and the benchmark run, which would confound the comparison the whole repo
exists to make. So cost is stated in the description, not inferred from
behaviour, and it is stated in both description versions -- ``v1`` says the tool
is expensive in one clause, ``v2`` says what expensive means and what to do
instead. That difference is one of the things the A/B measures.

``cost_usd`` comes back on the verdict and is rendered into the response. It is
reported rather than hidden because "tokens and dollars per finding" is supposed
to be readable off a trace without reconstructing which calls were billed.
"""

from __future__ import annotations

from harness.ports import Domain
from harness.tools import Param, ToolDescription, ToolSpec

NAME = "cite.check"

PARAMS = (
    Param("claim", "string", required=True),
    Param("reference_id", "string", required=True),
)

#: Rationales are prose from a model and can run long. A finding carries the
#: rationale forward, so an unbounded rationale is an unbounded prompt later.
MAX_RATIONALE_CHARS = 400


def check(domain: Domain, draft_id: str, *, claim: str, reference_id: str) -> str:
    """Judge claim against reference. Unknown ids are the adapter's ``ToolError``.

    That error already suggests running search first and names the closest known
    ids, which is exactly the recovery a model needs; re-writing it here would
    duplicate a message that has to stay identical across adapters.
    """
    verdict = domain.citation.check(claim, reference_id)
    stance = "SUPPORTS" if verdict.supports else "DOES NOT SUPPORT"
    rationale = verdict.rationale[:MAX_RATIONALE_CHARS]
    return (
        f"{stance} (confidence {verdict.confidence:.2f}, cost ${verdict.cost_usd:.4f})\n"
        f"ref={verdict.reference_id}\n"
        f"why: {rationale}\n"
        "This verdict is final for this claim/reference pair; re-asking costs again "
        "and returns the same answer."
    )


DESCRIPTIONS = {
    "v1": ToolDescription(
        summary=(
            "Check whether a reference supports a claim. This is the expensive tool; "
            "returns a verdict, a confidence and a rationale."
        ),
        params={
            "claim": "The claim to test, as a sentence.",
            "reference_id": "The doc_id of the reference to test it against.",
        },
    ),
    "v2": ToolDescription(
        summary=(
            "Judge whether a specific reference SUPPORTS a specific claim.\n"
            "COST: EXPENSIVE -- the highest-cost tool available to you. Each call is "
            "a separate billed model call over the reference's full text: roughly "
            "100x the cost of anchor.verify and 20x the cost of lit.search, and it is "
            "the slowest call in the set. Budget a handful per review, not one per "
            "citation.\n"
            "USE WHEN: the manuscript attributes a specific, checkable statement to a "
            "specific reference AND the review finding turns on whether that "
            "attribution holds. That is a small number of claims per paper.\n"
            "DO NOT USE: to find references (lit.search), to confirm the manuscript's "
            "own wording (anchor.verify), to check a claim you have already checked "
            "against the same reference, or on vague claims -- 'the method is novel' "
            "cannot be supported or refuted by any reference and the call is wasted.\n"
            "EXAMPLE: cite.check({\"claim\": \"Transformers were shown to outperform "
            "LSTMs on long-context retrieval\", \"reference_id\": \"vaswani_2017_attention\"})\n"
            "FAILS BY: rejecting an unknown reference_id (run lit.search first and use "
            "a doc_id it returned) and rejecting a claim with no content words."
        ),
        params={
            "claim": (
                "One specific, checkable sentence, stated in full. Not a citation "
                "marker, not a topic. Vague claims burn the call and return nothing "
                "usable."
            ),
            "reference_id": (
                "A doc_id returned by lit.search. Guessing an id wastes a turn: unknown "
                "ids are rejected before any work is done."
            ),
        },
    ),
}

SPEC = ToolSpec(
    name=NAME,
    params=PARAMS,
    handler=check,
    descriptions=DESCRIPTIONS,
    more_hint=(
        "the rationale was oversized; re-run with a shorter, more specific claim "
        "rather than re-reading this verdict"
    ),
)
