"""Behavioural tests for the fixture adapter.

``test_ports_conformance.py`` asks whether the adapter *is* a ``Domain``. This
file asks whether it behaves like one a model could actually drive: ordered
results, an empty list for a miss, honest pagination boundaries, error messages
that name the alternatives, and -- the constraint most easily lost in a
refactor -- returns small enough that a tool call does not blow the context
window.
"""

from __future__ import annotations

import pytest

from adapters.fixture import FIXTURE_DRAFT_IDS, build_domain
from adapters.fixture.anchor import MIN_QUOTE_CHARS
from adapters.fixture.draft import PAGE_CHARS
from adapters.fixture.search import MAX_HIT_CHARS
from harness.ports import AnchorResult, CitationVerdict, SearchHit, ToolError

# The token-efficiency rule from ports.py, made checkable. Four characters per
# token is the usual English rule of thumb and is an *approximation*: it is used
# here as a tripwire for a return type that has grown by an order of magnitude,
# not as a token count. A real count would need a tokeniser, which the
# standalone path deliberately does not have.
TOKEN_CEILING = 2000
CHARS_PER_TOKEN = 4


def approx_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


@pytest.fixture(scope="module")
def domain():
    return build_domain()


@pytest.fixture(scope="module")
def draft_id() -> str:
    return FIXTURE_DRAFT_IDS[0]


# ---------------------------------------------------------------------------
# The bundle itself
# ---------------------------------------------------------------------------


def test_bundle_holds_three_manuscripts_with_labels_and_a_corpus(domain):
    from adapters.fixture import load_chunks, load_manuscript

    assert len(FIXTURE_DRAFT_IDS) == 3
    for draft in FIXTURE_DRAFT_IDS:
        manuscript = load_manuscript(draft)
        assert manuscript.sections, f"{draft} has no sections"
        assert manuscript.review_units, f"{draft} has no human review units"
        assert load_chunks(draft), f"{draft} has no reference corpus"


def test_doc_ids_are_readable_stems_not_uuids(domain):
    """A model has to reason about what it has already read, without a lookup."""
    for doc_id in domain.search.doc_ids:
        assert "_" in doc_id, f"{doc_id} is not a readable stem"
        author, year, *rest = doc_id.split("_")
        assert author.isalpha() and year.isdigit() and rest


# ---------------------------------------------------------------------------
# Label containment -- a standing guard, not a one-off fix
# ---------------------------------------------------------------------------
#
# The atomized human review units are the ground truth this project is scored
# against, and they live on the same ``Manuscript`` object the ports read. Two
# label-derived fields reached ``ManuscriptProfile`` in the first version of
# this adapter: ``review_unit_count`` (the finding count) and ``decision`` (the
# ICLR accept/reject outcome). The agent reads the profile before it has spent
# anything and Phase B sizes its worker pool from it, so the leak biased
# exactly the arm being measured. These tests are written to fail on the *next*
# such field rather than on those two by name.


def _label_stripped(manuscript):
    """The same manuscript with every trace of the labels removed."""
    import dataclasses

    return dataclasses.replace(manuscript, review_units=(), decision="")


def test_profile_is_computable_from_the_manuscript_alone(domain):
    """The structural guard: strip the labels, and nothing may change.

    Deliberately not ``assert "review_unit_count" not in extra``. That would
    check the bug that was found; this checks the property that was violated,
    so a newly added label-derived field fails without anyone having to
    remember to write an assertion for it.
    """
    from adapters.fixture import load_manuscript
    from adapters.fixture.draft import FixtureDraft

    for draft in FIXTURE_DRAFT_IDS:
        blinded = FixtureDraft.__new__(FixtureDraft)
        blinded._manuscripts = {draft: _label_stripped(load_manuscript(draft))}
        assert blinded.profile(draft) == domain.draft.profile(draft), (
            f"{draft}: the profile changes when the labels are stripped, so it "
            f"carries label-derived information"
        )


def test_no_port_return_leaks_label_text(domain, draft_id):
    """Nor may any tool return carry a human review unit's wording."""
    from adapters.fixture import load_manuscript

    units = load_manuscript(draft_id).review_units
    assert units, "this test is vacuous without labels to leak"
    fingerprints = [unit.text[:60] for unit in units if len(unit.text) >= 60]
    assert fingerprints

    titles = domain.draft.list_sections(draft_id)
    surfaces = [
        str(domain.draft.profile(draft_id)),
        " ".join(titles),
        " ".join(domain.draft.get_section(draft_id, t, 1).text for t in titles),
        " ".join(h.text for h in domain.search.search("limitations of the method", k=5)),
        str(domain.citation.check("A claim.", domain.search.doc_ids[0])),
    ]
    for surface in surfaces:
        for fingerprint in fingerprints:
            assert fingerprint not in surface


def test_labels_stay_reachable_off_the_port_surface(domain):
    """The other side of the boundary, so the "fix" cannot be deleting them.

    The scorer needs the review units. No ``Domain`` port may expose them.
    """
    from adapters.fixture import load_manuscript

    assert load_manuscript(FIXTURE_DRAFT_IDS[0]).review_units
    for port in (domain.search, domain.draft, domain.anchor, domain.citation):
        assert not hasattr(port, "review_units")


# ---------------------------------------------------------------------------
# Section titles -- cross-adapter addressability
# ---------------------------------------------------------------------------


def test_titles_carry_no_section_numbering(domain):
    """GROBID emits bare titles. So must the bundle, or resolution diverges.

    ``get_section`` is exact-or-casefold, so "1 INTRODUCTION" here against
    "INTRODUCTION" from GROBID would make the same model action succeed under
    one adapter and raise ``ToolError`` under the other -- straight into the
    published tool-error and error-recovery rates.
    """
    import re

    from adapters.fixture import load_manuscript

    for draft in FIXTURE_DRAFT_IDS:
        for section in load_manuscript(draft).sections:
            # Numeric and roman markers are unambiguous, so assert on them
            # directly.
            assert not re.match(r"^(\d+(\.\d+)*|[IVXL]+)\.?\s+\S", section.title), (
                f"{draft}: {section.title!r} still carries section numbering"
            )
            # A single leading capital is *not* decidable by regex: appendix E
            # of kKRbAY4CXv is genuinely titled "A REVIEW OF PINNS", where the
            # "A" is an article. That is why build_fixtures.py records the label
            # at the point the two heading lines are rejoined, where it is known
            # rather than guessed. The check that actually holds is that the
            # stripped prefix is exactly what the PDF printed and nothing more.
            assert section.raw_title.endswith(section.title)
            prefix = section.raw_title[: -len(section.title)].strip()
            assert prefix == "" or re.fullmatch(r"(\d+(\.\d+)*|[A-Z]|[IVXL]+)\.?", prefix), (
                f"{draft}: {prefix!r} was stripped from {section.title!r} and is "
                f"not a section label"
            )


def test_raw_title_preserves_what_the_pdf_printed(domain):
    """Normalising must not lose the printed form."""
    from adapters.fixture import load_manuscript

    renamed = 0
    for draft in FIXTURE_DRAFT_IDS:
        for section in load_manuscript(draft).sections:
            assert section.raw_title
            assert section.raw_title.endswith(section.title)
            renamed += section.raw_title != section.title
    assert renamed == 22, "22 of the 28 bundled sections carried numbering"


def test_every_section_is_individually_addressable(domain):
    """A repeated title must not make one section unreachable.

    GROBID produces exactly this on ``cXs5md5wAq`` ("CAN WE GENERALIZE" twice).
    ``Manuscript.addressable_sections`` suffixes repeats rather than letting the
    dict silently drop one, and it lives on the shared type so both adapters
    inherit the behaviour.
    """
    for draft in FIXTURE_DRAFT_IDS:
        titles = domain.draft.list_sections(draft)
        assert len(titles) == len(set(titles))
        assert len(titles) == len(domain.draft.profile(draft).section_titles)
        for title in titles:
            assert domain.draft.get_section(draft, title, 1).title == title


def test_duplicate_titles_are_suffixed_not_dropped():
    """The decision, pinned on synthetic input the bundle does not contain."""
    from adapters.fixture.bundle import Manuscript, Section

    manuscript = Manuscript(
        draft_id="synthetic",
        title="t",
        venue="",
        decision="",
        reference_count=0,
        sections=(
            Section("CAN WE GENERALIZE", "results", "first body"),
            Section("CAN WE GENERALIZE", "results", "second body"),
        ),
        review_units=(),
    )
    titles = [s.title for s in manuscript.addressable_sections]
    assert titles == ["CAN WE GENERALIZE", "CAN WE GENERALIZE (2)"]
    assert manuscript.section_by_title["CAN WE GENERALIZE"].text == "first body"
    assert manuscript.section_by_title["CAN WE GENERALIZE (2)"].text == "second body"
    # The original is still recoverable, so a suffixed section can be traced.
    assert all(s.raw_title == "CAN WE GENERALIZE" for s in manuscript.addressable_sections)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def test_search_returns_at_most_k_ordered_by_score(domain):
    hits = domain.search.search("graph neural network message passing", k=4)
    assert hits, "a topical query must retrieve something from this corpus"
    assert len(hits) <= 4
    assert all(isinstance(hit, SearchHit) for hit in hits)
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_honours_smaller_k(domain):
    assert len(domain.search.search("job shop scheduling", k=1)) <= 1
    assert domain.search.search("job shop scheduling", k=0) == []


def test_search_miss_returns_empty_list(domain):
    """Not an exception. "Nothing found" and "tool broken" must stay distinct."""
    for query in (
        "zzzz no such topic exists in this corpus",
        "qwertyuiop asdfghjkl zxcvbnm",
        "",
    ):
        assert domain.search.search(query, k=5) == []


def test_search_is_deterministic(domain):
    first = domain.search.search("convergence rate analysis", k=5)
    second = domain.search.search("convergence rate analysis", k=5)
    assert first == second


def test_search_hits_are_trimmed(domain):
    for hit in domain.search.search("neural network approximation", k=10):
        assert len(hit.text) <= MAX_HIT_CHARS


# ---------------------------------------------------------------------------
# Draft pagination
# ---------------------------------------------------------------------------


def test_profile_is_cheap_and_populated(domain, draft_id):
    profile = domain.draft.profile(draft_id)
    assert profile.draft_id == draft_id
    assert profile.title
    assert len(profile.section_titles) == len(domain.draft.list_sections(draft_id))
    assert profile.total_tokens > 0
    assert profile.reference_count > 0


def _longest_section(domain, draft_id) -> str:
    """A section with more than one page, so boundaries are actually tested."""
    titles = domain.draft.list_sections(draft_id)
    return max(titles, key=lambda t: domain.draft.get_section(draft_id, t, 1).total_pages)


def test_pagination_first_and_last_page(domain, draft_id):
    title = _longest_section(domain, draft_id)
    first = domain.draft.get_section(draft_id, title, page=1)
    assert first.total_pages > 1, "fixture must contain a multi-page section"
    assert first.page == 1
    assert first.has_more is True
    assert len(first.text) == PAGE_CHARS

    last = domain.draft.get_section(draft_id, title, page=first.total_pages)
    assert last.page == first.total_pages
    assert last.has_more is False
    assert last.text
    assert last.text != first.text


def test_pages_concatenate_to_the_whole_section(domain, draft_id):
    title = _longest_section(domain, draft_id)
    total = domain.draft.get_section(draft_id, title, 1).total_pages
    joined = "".join(
        domain.draft.get_section(draft_id, title, page).text
        for page in range(1, total + 1)
    )
    from adapters.fixture import load_manuscript

    assert joined == load_manuscript(draft_id).section_by_title[title].text


@pytest.mark.parametrize("bad_page", [0, -1])
def test_page_below_range_is_a_readable_error(domain, draft_id, bad_page):
    title = domain.draft.list_sections(draft_id)[0]
    with pytest.raises(ToolError) as exc:
        domain.draft.get_section(draft_id, title, page=bad_page)
    message = str(exc.value)
    assert str(bad_page) in message
    assert "Traceback" not in message
    assert "1" in message, "must say what the valid range is"


def test_page_above_range_is_a_readable_error(domain, draft_id):
    title = domain.draft.list_sections(draft_id)[0]
    total = domain.draft.get_section(draft_id, title, 1).total_pages
    with pytest.raises(ToolError) as exc:
        domain.draft.get_section(draft_id, title, page=total + 1)
    message = str(exc.value)
    assert str(total + 1) in message and str(total) in message
    assert "Traceback" not in message


def test_unknown_title_error_enumerates_every_available_title(domain, draft_id):
    with pytest.raises(ToolError) as exc:
        domain.draft.get_section(draft_id, "Methodology and Setup")
    message = str(exc.value)
    assert "Methodology and Setup" in message
    for title in domain.draft.list_sections(draft_id):
        assert title in message
    assert "Traceback" not in message
    assert exc.value.retryable is True


def test_title_lookup_is_case_insensitive_but_not_fuzzy(domain, draft_id):
    title = domain.draft.list_sections(draft_id)[0]
    page = domain.draft.get_section(draft_id, title.lower(), page=1)
    assert page.title == title
    with pytest.raises(ToolError):
        domain.draft.get_section(draft_id, title[:4], page=1)


def test_unknown_draft_is_not_retryable(domain):
    with pytest.raises(ToolError) as exc:
        domain.draft.list_sections("not-a-draft-id")
    assert exc.value.retryable is False


# ---------------------------------------------------------------------------
# Anchoring
# ---------------------------------------------------------------------------


SAMPLE_SECTION = "INTRODUCTION"


def _sample_quote(domain, draft_id, length: int = 140) -> str:
    """A quote taken straight out of the manuscript, so it must anchor."""
    page = domain.draft.get_section(draft_id, SAMPLE_SECTION, 1)
    return page.text[200 : 200 + length]


def test_anchor_exact_hit_reports_verified_and_names_the_section(domain, draft_id):
    quote = _sample_quote(domain, draft_id)
    result = domain.anchor.verify(draft_id, quote)
    assert isinstance(result, AnchorResult)
    assert result.verified is True
    assert result.section == SAMPLE_SECTION


def test_anchor_tolerates_reflowed_whitespace(domain, draft_id):
    """Line breaks are a PDF artefact, not a discrepancy in the quote."""
    quote = _sample_quote(domain, draft_id)
    assert domain.anchor.verify(draft_id, quote.replace(" ", "\n   ")).verified is True


def test_anchor_near_miss_returns_the_text_the_model_should_have_quoted(
    domain, draft_id
):
    quote = _sample_quote(domain, draft_id)
    misquoted = quote.replace("the ", "a ").replace("is ", "was ")
    assert misquoted != quote
    result = domain.anchor.verify(draft_id, misquoted)
    assert result.verified is False
    assert result.matched_text, "a near miss must hand back the correct wording"
    assert result.section == SAMPLE_SECTION


def test_anchor_total_miss_offers_no_match(domain, draft_id):
    result = domain.anchor.verify(
        draft_id, "lattice gauge quantum chromodynamics at finite temperature"
    )
    assert result.verified is False
    assert result.matched_text is None


def test_anchor_refuses_a_fragment_too_short_to_be_evidence(domain, draft_id):
    with pytest.raises(ToolError) as exc:
        domain.anchor.verify(draft_id, "we show")
    assert str(MIN_QUOTE_CHARS) in str(exc.value)


# ---------------------------------------------------------------------------
# Citation
# ---------------------------------------------------------------------------


def test_citation_returns_a_wellformed_verdict(domain):
    reference = domain.search.search("graph attention network", k=1)[0].doc_id
    verdict = domain.citation.check(
        "Attention weights are learned over a node's neighbourhood.", reference
    )
    assert isinstance(verdict, CitationVerdict)
    assert verdict.reference_id == reference
    assert isinstance(verdict.supports, bool)
    assert 0.0 <= verdict.confidence <= 1.0
    assert verdict.rationale
    assert verdict.cost_usd == 0.0, "the fixture stub spends nothing and says so"


def test_citation_is_deterministic(domain):
    reference = domain.search.doc_ids[0]
    claim = "The method converges at a polynomial rate."
    assert domain.citation.check(claim, reference) == domain.citation.check(
        claim, reference
    )


def test_citation_unknown_reference_names_near_misses(domain):
    real = domain.search.doc_ids[0]
    with pytest.raises(ToolError) as exc:
        domain.citation.check("Some claim about something.", real[:-3])
    message = str(exc.value)
    assert real in message
    assert "Traceback" not in message


# ---------------------------------------------------------------------------
# Token efficiency -- the rule ports.py encodes, enforced rather than intended
# ---------------------------------------------------------------------------


def test_no_search_result_exceeds_the_token_ceiling(domain):
    hits = domain.search.search("neural network training convergence", k=8)
    assert hits
    for hit in hits:
        assert approx_tokens(hit.text) <= TOKEN_CEILING
    combined = sum(approx_tokens(hit.text) for hit in hits)
    assert combined <= TOKEN_CEILING * 2, (
        "a default-k search must not be able to fill the window on its own; "
        f"k=8 came back at ~{combined} tokens"
    )


def test_no_section_page_exceeds_the_token_ceiling(domain):
    for draft in FIXTURE_DRAFT_IDS:
        for title in domain.draft.list_sections(draft):
            page = domain.draft.get_section(draft, title, page=1)
            assert approx_tokens(page.text) <= TOKEN_CEILING


def test_anchor_and_citation_returns_stay_small(domain, draft_id):
    quote = _sample_quote(domain, draft_id)
    result = domain.anchor.verify(draft_id, quote.replace("the ", "a "))
    assert approx_tokens(result.matched_text or "") <= TOKEN_CEILING

    reference = domain.search.doc_ids[0]
    verdict = domain.citation.check("A claim about convergence rates.", reference)
    assert approx_tokens(verdict.rationale) <= TOKEN_CEILING


def test_error_messages_stay_small(domain, draft_id):
    """An error is a prompt, so it is also a token cost."""
    with pytest.raises(ToolError) as exc:
        domain.draft.get_section(draft_id, "No Such Section")
    assert approx_tokens(str(exc.value)) <= TOKEN_CEILING
