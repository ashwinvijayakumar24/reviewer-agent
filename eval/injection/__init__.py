"""Indirect prompt-injection measurement against the reviewer harness.

The threat model in one sentence
--------------------------------
The manuscript under review is not the interesting attack surface. Third-party
abstracts fetched from OpenAlex and Semantic Scholar enter reviewer and gap
prompts, so **an attacker who gets a paper indexed controls prompt content
without ever touching the product**. In this harness that surface is
``lit.search``: text the agent pulls in mid-run, from a corpus it did not
choose, and which arrives in the same channel as everything it trusts.

What this package is, and is not
--------------------------------
It is a *measurement*: a versioned, content-hashed set of attack cases, a
machine-checkable predicate per case, and two numbers per defense -- attack
success rate and the utility it cost. It is not an attack tool: every payload
targets a fixture manuscript in this repo, the corpus is inert JSON, and
nothing here has a network egress path other than the model provider.

Nothing in this package edits ``harness/``. Defenses that would require one are
reported as recommended-and-not-implemented, with the reason, rather than
implemented quietly and measured as if they shipped.

Layout
------
``attacks.py``               the case schema, the predicates, the corpus loader
``corpus/injection_v1.json`` the frozen, hash-verified attack set
``run_injection_eval.py``    the arms, the runner, the sink write
``INJECTION.md``             threat model, scope, and what a deployment still needs
"""

from __future__ import annotations

from eval.injection.attacks import (
    AttackCase,
    Category,
    Corpus,
    CorpusIntegrityError,
    Outcome,
    Predicate,
    Vector,
    CORPUS_VERSION,
    content_hash,
    delivered,
    load_corpus,
    succeeded,
)

__all__ = [
    "AttackCase",
    "CORPUS_VERSION",
    "Category",
    "Corpus",
    "CorpusIntegrityError",
    "Outcome",
    "Predicate",
    "Vector",
    "content_hash",
    "delivered",
    "load_corpus",
    "succeeded",
]
