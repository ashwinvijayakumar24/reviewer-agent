"""The Noesis-backed adapter, against a real checkout.

Every test here is marked ``noesis`` and skips when ``NOESIS_PATH`` is unset, so
the default suite stays green on a machine that has never heard of Noesis. Run
them with::

    NOESIS_PATH=/path/to/noesis python3 -m pytest -q -m noesis

Three tiers, separated because they cost different things:

- **Free and offline.** The import-safety and comparability-invariant tests. No
  Noesis import, no network, no database. These carry the ``noesis`` marker but
  are deliberately **not** skipped when ``NOESIS_PATH`` is unset, which is a
  considered exception to the rule the rest of the file follows: the property
  they guard is precisely that a machine *without* Noesis still works, so
  skipping them there would remove the check from the only environment it is
  about. ``tests/test_ports_conformance.py`` makes the same argument for
  ``harness``; it does not cover ``adapters.noesis``, which is why these exist.
  They add no dependency and no cost to the default suite.
- **Local infrastructure.** Search and draft, needing local Supabase with the
  corpus ingested and GROBID up. Skipped with a message naming what is missing
  rather than failing, because "the stack is not running" is not a regression.
- **Paid.** The citation judge, additionally marked ``live``. Deselect with
  ``-m "noesis and not live"``.

The paid tier is capped by a ``SpendGuard`` constructed in the fixture, so a
loop introduced by a future edit cannot spend more than one call's worth.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import adapters.noesis as noesis_pkg
from adapters.noesis import DEFAULT_DRAFT_IDS
from adapters.noesis.runtime import NoesisUnavailable, available

pytestmark = pytest.mark.noesis

REPO_ROOT = Path(__file__).resolve().parents[1]

#: One manuscript for the expensive paths. The others are exercised only where a
#: per-manuscript assertion is the point: each additional one costs a ~53 s
#: GROBID parse the first time it is seen on a machine.
DRAFT_ID = DEFAULT_DRAFT_IDS[0]

#: A reference known to be in the bundled corpus. Asserted to exist rather than
#: assumed, so a regenerated bundle fails loudly instead of skipping quietly.
KNOWN_DOC_ID = "gilmer_2017_neural_message_passing_for_quantum_chemistry"

requires_noesis = pytest.mark.skipif(
    not available(), reason="NOESIS_PATH unset or not a Noesis checkout"
)


# ---------------------------------------------------------------------------
# Tier 1: import safety and comparability invariants. No Noesis needed.
# ---------------------------------------------------------------------------


def test_import_succeeds_without_noesis_path():
    """``import adapters.noesis`` must work on a machine with no checkout.

    Run in a subprocess with the variable stripped, because this process may
    well have it set and the property under test is about the *absence*. The
    assertion is not just "it imported": it is that no ``app.*`` module was
    pulled in, which is the thing that would make a fresh clone need Noesis.
    """
    script = (
        "import sys, adapters.noesis as n;"
        "assert not [m for m in sys.modules if m.startswith('app.')], 'leaked Noesis import';"
        "print('ok')"
    )
    env = {k: v for k, v in os.environ.items() if k != "NOESIS_PATH"}
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_build_domain_without_noesis_path_names_what_is_missing():
    """The failure has to tell an operator what to set, not raise ImportError."""
    script = (
        "import adapters.noesis as n\n"
        "try:\n"
        "    n.build_domain()\n"
        "except Exception as exc:\n"
        "    print(type(exc).__name__); print(exc)\n"
        "else:\n"
        "    raise SystemExit('build_domain unexpectedly succeeded')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "NOESIS_PATH"}
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "NoesisUnavailable" in result.stdout
    assert "NOESIS_PATH" in result.stdout


def test_pagination_constants_are_shared():
    """Page size must be one constant, not two that happen to agree.

    This is the cheapest guard on the biggest silent confound: if the two
    adapters paginated differently, the agent would take a different number of
    steps to read the same section and the difference would be attributed to the
    thing under test. See COMPARABILITY.md §0.
    """
    from adapters.fixture import draft as fixture_draft
    from adapters.noesis import draft as noesis_draft

    assert noesis_draft.PAGE_CHARS is fixture_draft.PAGE_CHARS
    assert noesis_draft.CHARS_PER_TOKEN is fixture_draft.CHARS_PER_TOKEN


def test_noesis_draft_inherits_fixture_pagination():
    """``get_section`` must be the same function object, not a copy of it."""
    from adapters.fixture.draft import FixtureDraft
    from adapters.noesis.draft import NoesisDraft

    assert issubclass(NoesisDraft, FixtureDraft)
    for method in ("get_section", "list_sections", "profile", "_resolve_section"):
        assert getattr(NoesisDraft, method) is getattr(FixtureDraft, method), method


def test_comparability_document_exists_and_covers_every_port():
    """The document that stops the benchmark being quietly wrong must be present.

    Checked in CI rather than trusted, because it is the one artifact here whose
    absence produces no error anywhere else.
    """
    text = (REPO_ROOT / "adapters" / "noesis" / "COMPARABILITY.md").read_text()
    for heading in ("Search", "Draft", "Anchor", "Citation"):
        assert heading in text, heading


def test_assert_local_only_rejects_production():
    """The one safety property with no override. Cheap to assert, fatal to lose.

    The rejected hosts are placeholders on purpose. An earlier version pinned
    the real production project ref, which is a strange thing for a test whose
    entire job is to keep production out of reach -- and a stranger thing to
    publish. The property under test is "not loopback is refused", and that is
    exactly as well tested by a hostname that belongs to nobody.
    """
    from adapters.noesis.runtime import assert_local_only

    assert_local_only("http://127.0.0.1:54321")
    assert_local_only("http://localhost:54321")
    for remote in (
        "https://examplerefexampleref.supabase.co",
        "https://db.example.com:5432",
        "https://10.0.0.7:54321",  # private range, still not loopback
    ):
        with pytest.raises(NoesisUnavailable, match="not.*loopback"):
            assert_local_only(remote)


def test_package_exposes_ports_lazily():
    """PEP 562 access must resolve, and an unknown name must still be an error."""
    with pytest.raises(AttributeError):
        noesis_pkg.NotAPort


# ---------------------------------------------------------------------------
# Tier 2: local infrastructure. Needs Supabase + an ingested corpus + GROBID.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def search():
    from adapters.noesis import corpus
    from adapters.noesis.runtime import configure
    from adapters.noesis.search import NoesisSearch

    configure()
    port = NoesisSearch()
    try:
        count = port.chunk_count
    except Exception as exc:  # noqa: BLE001 - the cause is the message
        pytest.skip(f"local Supabase not reachable: {exc}")
    if count == 0:
        pytest.skip(
            "reference corpus not ingested. Run: "
            "adapters.noesis.corpus.ingest(list(DEFAULT_DRAFT_IDS), confirm=True) "
            f"(~$0.07, project {corpus.PROJECT_ID})"
        )
    return port


@pytest.fixture(scope="module")
def parsed_draft():
    from adapters.noesis.draft import NoesisDraft

    try:
        return NoesisDraft([DRAFT_ID])
    except NoesisUnavailable as exc:
        pytest.skip(f"cannot parse manuscript: {exc}")
    except Exception as exc:  # noqa: BLE001 - GROBID down is not a regression
        pytest.skip(f"PDF parser unavailable: {exc}")


@requires_noesis
def test_search_returns_ranked_hits_with_known_doc_ids(search):
    hits = search.search("neural message passing for quantum chemistry", k=5)
    assert hits, "on-topic query returned nothing against a populated index"
    assert len(hits) <= 5
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert KNOWN_DOC_ID in {h.doc_id for h in hits}


@requires_noesis
def test_search_scores_are_cosine_not_bm25(search):
    """The score-scale difference from COMPARABILITY.md S3, asserted.

    A regression that swapped in a lexical scorer would still return plausible
    hits; the scale is what gives it away, and the scale is what any code
    thresholding on ``score`` depends on.
    """
    hits = search.search("graph neural networks", k=5)
    assert hits
    assert all(0.0 <= h.score <= 1.0 for h in hits), [h.score for h in hits]


@requires_noesis
def test_search_never_returns_empty_at_the_default_threshold(search):
    """S1, pinned as a test because it is the largest confound in the set.

    This asserts the *weakness*, not the fix. If a future change makes an
    off-domain query return ``[]``, that is a behaviour change that invalidates
    every run-length comparison made before it, and it should break a test
    rather than quietly improve a number.
    """
    assert search.similarity_threshold is None
    off_domain = search.search("quantum entanglement in superconducting qubits", k=5)
    stopwords = search.search("the of and is", k=5)
    assert off_domain, "S1 no longer holds; COMPARABILITY.md needs updating"
    assert stopwords, "S1 no longer holds; COMPARABILITY.md needs updating"


@requires_noesis
def test_search_honours_an_explicit_threshold(search):
    """The opt-in lever for S1 has to actually reach the retrieval layer."""
    from adapters.noesis.search import NoesisSearch

    strict = NoesisSearch(similarity_threshold=0.95)
    assert strict.search("quantum entanglement in superconducting qubits", k=5) == []


@requires_noesis
def test_search_degenerate_inputs_return_empty_without_spending(search):
    before = search.searches
    assert search.search("anything", k=0) == []
    assert search.search("   ", k=5) == []
    assert search.searches == before, "a degenerate query reached the embedding API"


@requires_noesis
def test_draft_pages_identically_to_the_fixture_adapter(parsed_draft):
    """Same page size, same boundaries, same ``has_more`` semantics.

    Asserted on real GROBID text rather than only on the constants, because the
    inheritance in ``NoesisDraft`` is only worth anything if the data it is
    given flows through the inherited arithmetic unchanged.
    """
    from adapters.fixture.draft import PAGE_CHARS

    titles = parsed_draft.list_sections(DRAFT_ID)
    assert titles and titles[0] == "ABSTRACT"

    longest = max(titles, key=lambda t: len(parsed_draft._manuscripts[DRAFT_ID].section_by_title[t].text))
    page = parsed_draft.get_section(DRAFT_ID, longest, 1)
    assert len(page.text) <= PAGE_CHARS
    assert page.page == 1
    if page.total_pages > 1:
        assert page.has_more
        last = parsed_draft.get_section(DRAFT_ID, longest, page.total_pages)
        assert not last.has_more


@requires_noesis
def test_draft_rejects_unknown_section_with_a_usable_error(parsed_draft):
    from harness.ports import ToolError

    with pytest.raises(ToolError) as excinfo:
        parsed_draft.get_section(DRAFT_ID, "Methodology")
    message = str(excinfo.value)
    assert "Available titles" in message
    assert "ABSTRACT" in message


@requires_noesis
def test_draft_profile_reports_real_structure(parsed_draft):
    """D2/D4/D5 from COMPARABILITY.md, as facts rather than prose."""
    profile = parsed_draft.profile(DRAFT_ID)
    assert profile.draft_id == DRAFT_ID
    assert profile.total_tokens > 1000
    # GROBID returns references as structured records, not as a section.
    assert "REFERENCES" not in profile.section_titles
    assert profile.reference_count > 0
    # D8 is closed rather than merely not-reproduced: the leaking fields were
    # removed from the shared FixtureDraft.profile, so neither adapter emits
    # them and the two profiles no longer differ here at all.
    assert "review_unit_count" not in profile.extra
    assert "decision" not in profile.extra


@requires_noesis
def test_anchor_verifies_a_real_quote_and_rejects_an_invented_one(parsed_draft):
    from adapters.noesis.anchor import NoesisAnchor

    anchor = NoesisAnchor([DRAFT_ID], manuscripts=parsed_draft.manuscripts)
    page = anchor._manuscripts[DRAFT_ID].sections[1].text
    quote = " ".join(page.split())[100:220]

    hit = anchor.verify(DRAFT_ID, quote)
    assert hit.verified is True
    assert hit.section is not None

    miss = anchor.verify(
        DRAFT_ID, "the authors trained on ImageNet with a vision transformer backbone"
    )
    assert miss.verified is False


@requires_noesis
def test_anchor_short_quote_exemption_is_preserved_and_counted(parsed_draft):
    """A1: the known weakness, asserted rather than fixed.

    ``draft_evidence_gate.py:26-27`` lets a quote of <3 words and <24 characters
    through without looking for it. This test *depends* on that being true, so
    that a silent change to Noesis's gate -- or a well-meaning fix in this
    adapter -- surfaces here instead of in a benchmark six weeks later.
    """
    from adapters.noesis.anchor import NoesisAnchor

    anchor = NoesisAnchor([DRAFT_ID], manuscripts=parsed_draft.manuscripts)
    before = anchor.exempted

    result = anchor.verify(DRAFT_ID, "we prove")
    assert result.verified is True, "the short-anchor exemption is gone; update COMPARABILITY.md A1"
    assert result.section is None, "an exempted quote must be distinguishable from a located one"
    assert anchor.exempted == before + 1


@requires_noesis
def test_anchor_near_miss_returns_the_text_that_should_have_been_quoted(parsed_draft):
    from adapters.noesis.anchor import NoesisAnchor

    anchor = NoesisAnchor([DRAFT_ID], manuscripts=parsed_draft.manuscripts)
    source = " ".join(anchor._manuscripts[DRAFT_ID].sections[1].text.split())[100:220]
    tweaked = source.replace("the", "a", 1)
    if tweaked == source:
        pytest.skip("no substitution available in this section's text")

    result = anchor.verify(DRAFT_ID, tweaked)
    assert result.verified is False
    assert result.matched_text, "a near miss must hand back the correct wording"


# ---------------------------------------------------------------------------
# Tier 3: real money.
# ---------------------------------------------------------------------------


@pytest.mark.live
@requires_noesis
def test_citation_returns_a_measured_cost(search):
    """C2: ``cost_usd`` comes from the call's own usage, not from an estimate.

    The assertion is deliberately not "cost is about X". It is that the number
    is strictly positive and that the port's own ledger agrees with the verdict
    it returned -- which is what would fail if cost were ever reconstructed
    after the fact rather than read at the call site.
    """
    from harness.model import SpendGuard
    from adapters.noesis.citation import NoesisCitation

    guard = SpendGuard(max_usd=0.10, max_calls=2)
    port = NoesisCitation(search, spend_guard=guard)

    verdict = port.check(
        "Message passing neural networks can predict quantum chemical properties of molecules.",
        KNOWN_DOC_ID,
    )
    assert verdict.reference_id == KNOWN_DOC_ID
    assert verdict.cost_usd > 0.0, "a real GPT call reported zero cost"
    assert port.unpriced == 0, "the model was not in Noesis's price table"
    assert port.spent_usd == pytest.approx(verdict.cost_usd)
    assert guard.spent_usd == pytest.approx(verdict.cost_usd)
    assert port.last_verdict_label in {
        "supports",
        "partial",
        "unrelated",
        "contradicts",
        "overclaim",
        "unverifiable",
    }


@pytest.mark.live
@requires_noesis
def test_citation_refuses_to_spend_past_the_injected_guard(search):
    """An exhausted guard must raise before the call, not after paying for it."""
    from harness.model import BudgetExceeded, SpendGuard
    from adapters.noesis.citation import NoesisCitation

    exhausted = SpendGuard(max_usd=0.01, max_calls=0)
    port = NoesisCitation(search, spend_guard=exhausted)
    with pytest.raises(BudgetExceeded):
        port.check("any claim at all", KNOWN_DOC_ID)
    assert port.calls == 0
    assert port.spent_usd == 0.0


@requires_noesis
def test_citation_unknown_reference_is_a_free_tool_error(search):
    """Rejecting a bad reference must not cost a model call."""
    from harness.ports import ToolError
    from adapters.noesis.citation import NoesisCitation

    port = NoesisCitation(search)
    with pytest.raises(ToolError, match="unknown reference"):
        port.check("some claim", "not_a_real_doc_id")
    assert port.calls == 0
    assert port.spent_usd == 0.0
