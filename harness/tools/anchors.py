"""``anchor.verify`` -- does this quote actually appear in the manuscript?

The cheapest tool in the set and the one intended to be called most often, which
makes its response format the one most worth being stingy about: at thirty calls
a run, ten wasted tokens per call is a manuscript page of context spent on
punctuation.

So the verified case renders in one short line. The near-miss case is allowed to
be longer, because that is the only case where the extra tokens buy a recovery:
the model gets back the text it *should* have quoted and can correct in a single
step instead of abandoning the finding. The flat-miss case is short again and
says the thing the model needs to hear -- that there is no similar passage, so
the quote should not be used at all.
"""

from __future__ import annotations

from harness.ports import Domain
from harness.tools import Param, ToolDescription, ToolSpec

NAME = "anchor.verify"

PARAMS = (Param("quote", "string", required=True),)


def verify(domain: Domain, draft_id: str, *, quote: str) -> str:
    """Verbatim grounding check, rendered in the fewest tokens that still act."""
    result = domain.anchor.verify(draft_id, quote)
    if result.verified:
        where = f" in {result.section!r}" if result.section else ""
        return f"VERIFIED{where}: the manuscript contains this text verbatim."
    if result.matched_text:
        where = f" in {result.section!r}" if result.section else ""
        return (
            f"NOT VERIFIED -- near miss{where}. The manuscript actually says:\n"
            f"{result.matched_text}\n"
            "Quote that text instead, or drop the quotation marks."
        )
    return (
        "NOT VERIFIED: no similar passage exists in the manuscript. Do not present "
        "this as a quotation; state the point in your own words or find the real text "
        "with draft.get_section."
    )


DESCRIPTIONS = {
    "v1": ToolDescription(
        summary=(
            "Check whether a quote appears verbatim in the manuscript under review. "
            "Reports the nearest passage when it does not."
        ),
        params={"quote": "The text you believe the manuscript contains."},
    ),
    "v2": ToolDescription(
        summary=(
            "Check whether a quote appears VERBATIM in the manuscript under review.\n"
            "COST: negligible. A string search, no model call, ~20 tokens back on a "
            "hit. This is the cheapest tool here -- use it freely.\n"
            "USE WHEN: before attributing any quoted text to the manuscript. A "
            "reviewer comment built on a misquote is worse than no comment.\n"
            "DO NOT USE: to search for a topic -- it matches text, not meaning, and a "
            "paraphrase will not verify. It cannot tell you whether a claim is true, "
            "only whether those exact words are on the page.\n"
            "EXAMPLE: anchor.verify({\"quote\": \"we outperform all baselines by a wide "
            "margin\"})\n"
            "FAILS BY: rejecting quotes under 12 characters (too short to be evidence). "
            "On a near miss it returns the manuscript's real wording, which you should "
            "adopt rather than re-verifying variations of your own."
        ),
        params={
            "quote": (
                "A full clause or sentence you believe is in the manuscript, copied "
                "exactly. At least 12 characters. Whitespace differences are forgiven; "
                "wording differences are not."
            )
        },
    ),
}

SPEC = ToolSpec(
    name=NAME,
    params=PARAMS,
    handler=verify,
    descriptions=DESCRIPTIONS,
    more_hint="verify a shorter quote -- the near-miss window it returned was oversized",
)
