"""The test that makes this repo standalone.

If this file ever needs ``NOESIS_PATH`` to pass, the boundary has leaked and the
"separate project" claim is no longer true. It is deliberately the first test in
the suite.
"""

from __future__ import annotations

import importlib
import os

import pytest

from harness.ports import (
    AnchorPort,
    CitationPort,
    Domain,
    DraftPort,
    SearchPort,
    ToolError,
)


def test_no_noesis_import_is_required():
    """``harness`` must import with NOESIS_PATH unset and no Noesis on sys.path."""
    saved = os.environ.pop("NOESIS_PATH", None)
    try:
        for module in ("harness.ports", "adapters.fixture"):
            importlib.reload(importlib.import_module(module))
    finally:
        if saved is not None:
            os.environ["NOESIS_PATH"] = saved


@pytest.fixture
def domain() -> Domain:
    from adapters.fixture import build_domain

    return build_domain()


def test_fixture_adapter_satisfies_every_protocol(domain: Domain):
    assert isinstance(domain.search, SearchPort)
    assert isinstance(domain.draft, DraftPort)
    assert isinstance(domain.anchor, AnchorPort)
    assert isinstance(domain.citation, CitationPort)
    # Phase A and B bind no artifact port at all. The agent cannot act because
    # there is nothing to act through -- a structural fact, not a policy.
    assert domain.artifacts is None


def test_search_returns_empty_rather_than_raising(domain: Domain):
    """"Nothing found" is information. Raising would make it indistinguishable
    from a broken tool, which is exactly the distinction error recovery needs."""
    hits = domain.search.search("zzzz no such topic exists in this corpus", k=5)
    assert hits == []


def test_get_section_is_paginated(domain: Domain):
    from adapters.fixture import FIXTURE_DRAFT_IDS

    draft_id = FIXTURE_DRAFT_IDS[0]
    titles = domain.draft.list_sections(draft_id)
    assert titles, "fixture must expose at least one section"
    page = domain.draft.get_section(draft_id, titles[0], page=1)
    assert page.total_pages >= 1
    assert page.page == 1


def test_section_pages_agree_with_what_get_section_actually_serves(domain: Domain):
    """The profile's size must be the reader's size, not an estimate of it.

    ``ManuscriptProfile.section_pages`` exists so a planner can size a scope
    without reading it. That is only sound if the number it reads is the same
    number of ``get_section`` calls the worker will have to make -- an
    independently derived estimate would put planner and reader on two different
    scales and reintroduce the under-funding the field was added to fix.
    """
    from adapters.fixture import FIXTURE_DRAFT_IDS

    draft_id = FIXTURE_DRAFT_IDS[0]
    profile = domain.draft.profile(draft_id)
    titles = domain.draft.list_sections(draft_id)
    assert set(profile.section_pages) == set(titles), (
        "every addressable section must be sized, and nothing else"
    )
    for title in titles:
        served = domain.draft.get_section(draft_id, title, page=1).total_pages
        assert profile.section_pages[title] == served, (
            f"{title}: profile says {profile.section_pages[title]} pages, "
            f"get_section serves {served}"
        )
    assert profile.total_pages == sum(profile.section_pages.values())
    assert profile.pages_for(titles[:2]) == sum(
        profile.section_pages[t] for t in titles[:2]
    )
    assert profile.pages_for(["no such section"]) == 0, (
        "an unknown title must read as unknown, never as free"
    )


def test_unknown_section_error_names_the_alternatives(domain: Domain):
    """An error message is a prompt. It must tell the model what to do next."""
    from adapters.fixture import FIXTURE_DRAFT_IDS

    draft_id = FIXTURE_DRAFT_IDS[0]
    with pytest.raises(ToolError) as exc:
        domain.draft.get_section(draft_id, "Nonexistent Section Title")
    message = str(exc.value)
    assert "Nonexistent Section Title" in message
    known = domain.draft.list_sections(draft_id)[0]
    assert known in message, "error must enumerate the available titles"
    assert "Traceback" not in message
