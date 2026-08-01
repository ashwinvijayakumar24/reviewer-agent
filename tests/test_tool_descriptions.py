"""The tool-description A/B: coverage, honesty, and the token bill for each arm.

Two description sets ship, selected by ``Toolbox(descriptions=...)``:

``v1``   what a first draft looks like -- one accurate sentence per tool and one
         short clause per parameter. Not a strawman: every tool and every
         parameter is described, correctly, in the way most tool schemas in the
         wild are written.

``v2``   the disciplined version -- states the cost of the call, states when to
         use it and when *not* to, gives a concrete example call, and names the
         failure modes and how to recover from them.

Everything else is held fixed: same tool names, same parameters, same
validation, same rendering, same response cap. That is enforced by
``test_only_the_prose_differs`` below, and it is what makes any later
steps-to-completion difference attributable to the prose rather than to a
second, quietly different toolbox.

**No result is claimed here.** This file measures the *input* to the experiment
-- what each description set costs in tokens -- and asserts the sets are
complete. The steps-to-completion comparison is a separate run with its own
``n``, and until it exists there is no number to report.
"""

from __future__ import annotations

import json

import pytest

from adapters.fixture import FIXTURE_DRAFT_IDS, build_domain
from harness.tools import DESCRIPTION_VERSIONS, Toolbox, catalogue_token_report

DRAFT_ID = FIXTURE_DRAFT_IDS[0]


@pytest.fixture(scope="module")
def domain():
    return build_domain()


@pytest.fixture(scope="module")
def boxes(domain) -> dict[str, Toolbox]:
    return {v: Toolbox(domain, DRAFT_ID, descriptions=v) for v in DESCRIPTION_VERSIONS}


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", DESCRIPTION_VERSIONS)
def test_every_tool_and_every_parameter_is_described(boxes, version):
    """A missing description is an untested arm, not a small omission."""
    for entry in boxes[version].catalogue():
        function = entry["function"]
        assert function["description"].strip(), function["name"]
        for name, spec in function["parameters"]["properties"].items():
            assert spec["description"].strip(), f"{function['name']}.{name}"


def test_both_versions_cover_the_same_tools(boxes):
    catalogues = {
        version: [e["function"]["name"] for e in box.catalogue()]
        for version, box in boxes.items()
    }
    assert catalogues["v1"] == catalogues["v2"]


def test_only_the_prose_differs(boxes):
    """The A/B holds everything except the descriptions fixed. Proven, not asserted.

    Strip every ``description`` field from both catalogues; what remains -- names,
    types, enums, defaults, bounds, required lists -- must be identical.
    """

    def skeleton(box: Toolbox):
        out = []
        for entry in box.catalogue():
            function = dict(entry["function"])
            function.pop("description")
            parameters = json.loads(json.dumps(function["parameters"]))
            for spec in parameters["properties"].values():
                spec.pop("description")
            function["parameters"] = parameters
            out.append(function)
        return out

    assert skeleton(boxes["v1"]) == skeleton(boxes["v2"])


def test_an_unknown_description_version_is_refused(domain):
    with pytest.raises(ValueError):
        Toolbox(domain, DRAFT_ID, descriptions="v3")


# ---------------------------------------------------------------------------
# What v2 is supposed to add
# ---------------------------------------------------------------------------


def test_v2_makes_the_cost_of_cite_check_salient(boxes):
    """The expensive tool must read as expensive, or rationing cannot happen."""
    text = _description(boxes["v2"], "cite.check")
    assert "COST:" in text
    assert "EXPENSIVE" in text
    # And it says what to do instead, which is the part that changes behaviour.
    assert "DO NOT USE:" in text
    assert "lit.search" in text and "anchor.verify" in text


@pytest.mark.parametrize(
    "tool", ["lit.search", "draft.get_section", "draft.list_sections", "anchor.verify", "cite.check"]
)
def test_v2_states_cost_usage_an_example_and_the_failure_mode(boxes, tool):
    text = _description(boxes["v2"], tool)
    for section in ("COST:", "USE WHEN:", "DO NOT USE:", "EXAMPLE:", "FAILS BY:"):
        assert section in text, f"{tool} v2 is missing {section}"
    assert tool in text.split("EXAMPLE:")[1], f"{tool} example does not call {tool}"


@pytest.mark.parametrize(
    "tool", ["lit.search", "draft.get_section", "draft.list_sections", "anchor.verify", "cite.check"]
)
def test_v1_is_a_real_attempt_not_a_strawman(boxes, tool):
    """v1 must be honest and accurate -- just terse. A rigged arm proves nothing."""
    text = _description(boxes["v1"], tool)
    assert 40 <= len(text) <= 200, f"v1 {tool} is {len(text)} chars: {text!r}"
    assert text.strip().endswith(".")


def test_v1_is_terser_than_v2_everywhere(boxes):
    for tool in [e["function"]["name"] for e in boxes["v1"].catalogue()]:
        assert len(_description(boxes["v1"], tool)) < len(_description(boxes["v2"], tool))


def _description(box: Toolbox, tool: str) -> str:
    entry = next(e for e in box.catalogue() if e["function"]["name"] == tool)
    return entry["function"]["description"]


# ---------------------------------------------------------------------------
# The measurement this file exists to produce
# ---------------------------------------------------------------------------


def test_report_description_token_cost(boxes, capsys):
    """Print the per-tool catalogue token cost for both arms. n=5 tools per arm.

    Run with ``pytest -s tests/test_tool_descriptions.py -k report`` to read it.
    This is the input to the A/B -- the price of the v2 prose, paid on every
    single model call of a run, against which any reduction in steps has to be
    weighed. A v2 that saves one step but costs 1,000 tokens per step has not
    obviously won.
    """
    reports = {version: catalogue_token_report(box) for version, box in boxes.items()}
    backend = boxes["v1"].counter.backend

    with capsys.disabled():
        print(f"\ntool-description token cost (tokenizer: {backend}, n=5 tools)")
        print(f"{'tool':<24}{'v1':>8}{'v2':>8}{'delta':>8}")
        for name in reports["v1"]:
            if name.startswith("_"):
                continue
            v1, v2 = reports["v1"][name], reports["v2"][name]
            print(f"{name:<24}{v1:>8}{v2:>8}{v2 - v1:>+8}")
        total1, total2 = reports["v1"]["_total"], reports["v2"]["_total"]
        print(f"{'TOTAL':<24}{total1:>8}{total2:>8}{total2 - total1:>+8}")

    assert set(reports["v1"]) == set(reports["v2"])
    assert all(value > 0 for value in reports["v1"].values())
    # The disciplined version is not free, and the whole point of measuring is
    # that the experiment has to pay for it before it can claim to have won.
    assert reports["v2"]["_total"] > reports["v1"]["_total"]
