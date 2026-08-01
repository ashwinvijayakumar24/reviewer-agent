"""The real citation judge: one GPT-5.2 call per verdict, priced at the call site.

This is the expensive port. It calls
``app.services.draft_citation_verification._verify_batch`` -- Noesis's own
function, with Noesis's own system prompt, structured-output schema and
anti-hallucination guard -- with a batch of one, and returns what it says.

Cost accounting, which is the point of this module
--------------------------------------------------
``CitationVerdict.cost_usd`` is measured, not attributed. Noesis's judge returns
a list of verdict dicts and carries no usage information out of the call, so the
number cannot come from the return value. It is taken instead from
``app.core.llm_budget``'s ledger: the total spend and unpriced-call counters are
snapshotted immediately before the call and read immediately after, and the
delta is this call's cost, computed by ``record_response_usage`` from the
``usage`` block of the actual HTTP response inside
``parse_chat_completion_with_retries``.

Two consequences of doing it that way, both deliberate:

- **Retries are included.** If the structured-output parse fails validation and
  the wrapper retries, the retry's tokens are in the delta. That is correct:
  the run paid for them.
- **Unpriced calls are reported as unknown, never as zero.** If the ledger's
  ``unpriced_calls`` counter moves during the call, the model's price was not
  in Noesis's table. ``cost_usd`` is then ``0.0`` because the field has no other
  spelling for "unknown", but :attr:`NoesisCitation.unpriced` is incremented and
  the rationale says so in words. A run with ``unpriced > 0`` must report its
  spend with ``>=``. Reporting 0.0 as if it were measured is the specific
  failure this port exists not to repeat.

Because the ledger is process-global, :meth:`check` holds a lock: two concurrent
checks would each read the other's spend into their own delta.

Batch size, and why this is more expensive per verdict than the DAG
-------------------------------------------------------------------
Production batches 5 pairs per GPT call (``BATCH_SIZE``) and caps a run at 20
pairs (``MAX_PAIRS``). ``CitationPort.check`` takes one claim and one reference,
so this port necessarily runs batches of one: the system prompt (~250 tokens) is
paid per verdict here and amortised over five in the DAG. **Per-verdict cost is
therefore an upper bound on the DAG's, by roughly the prompt-amortisation
factor, and a cost-per-finding comparison must say so.** Recorded in
``COMPARABILITY.md``.

What plays the part of the "source abstract"
--------------------------------------------
The production judge is handed a *bibliographic abstract*, resolved by Noesis's
reference pipeline, truncated to 600 characters. This Domain has no abstract
field: a reference is a ``doc_id`` and a list of retrieved chunks. So the
evidence handed to the judge is drawn from those chunks, and which ones is a
constructor choice, because it changes the judge's difficulty and therefore the
benchmark:

``evidence="head"`` (default)
    The first chunk of the document, truncated to 600 characters -- the paper's
    title and opening, which is the closest available thing to an abstract and
    keeps the prompt shape production expects.
``evidence="best"``
    The chunk of that document that best matches the claim, chosen by the
    retriever. Strictly more generous, and it is what ``FixtureCitation``
    effectively does (it scans every chunk of the reference). Use this arm when
    the comparison against the fixture stub is the point; use ``head`` when
    fidelity to the production judge is.

Verdict mapping
---------------
Noesis returns one of six labels. ``CitationVerdict.supports`` is a bool, so
``supports`` maps to ``True`` and the other five -- including ``partial`` and
``unverifiable`` -- map to ``False``. That is lossy in one direction only:
``unverifiable`` is "no evidence either way", which is not the same as "does not
support", and collapsing it into ``False`` makes this port look harsher than the
DAG on references whose evidence is thin. The full label survives in
``rationale`` and on :attr:`NoesisCitation.last_verdict_label`, so an analysis
that needs the distinction can recover it.
"""

from __future__ import annotations

import asyncio
import difflib
import threading

from harness.model import SpendGuard, Usage
from harness.ports import CitationVerdict, ToolError

from .runtime import noesis_module
from .search import NoesisSearch

#: Truncation applied to the evidence passage, matching
#: ``draft_citation_verification._build_batch_prompt``'s 600-character cap on
#: the source abstract. Kept equal so the prompt this port sends has the same
#: shape and the same size distribution as the one production sends.
EVIDENCE_CHARS = 600

#: Same cap as the fixture stub, so a rationale cannot silently become an
#: unbounded prompt when it is forwarded into a finding.
MAX_RATIONALE_CHARS = 200

EVIDENCE_MODES = ("head", "best")


class NoesisCitation:
    """``CitationPort`` backed by GPT-5.2. Spends real money on every call.

    ``spend_guard`` is injected rather than constructed. The caller owns the
    budget for a run -- the same guard is passed to the model port -- and a
    ceiling this class invented for itself would be a second, invisible budget
    that a run report would have no way to name. It is checked *before* each
    call and updated after, so a guard already at its ceiling raises
    ``BudgetExceeded`` without spending anything.
    """

    def __init__(
        self,
        search: NoesisSearch,
        *,
        spend_guard: SpendGuard | None = None,
        evidence: str = "head",
    ) -> None:
        if evidence not in EVIDENCE_MODES:
            raise ValueError(f"evidence must be one of {EVIDENCE_MODES}, got {evidence!r}")
        self._search = search
        self._evidence = evidence
        self.spend_guard = spend_guard
        self._verifier = noesis_module("app.services.draft_citation_verification")
        self._budget = noesis_module("app.core.llm_budget")
        self._lock = threading.Lock()

        #: Calls whose price Noesis's table did not know. Any run with a
        #: non-zero value here reports total spend with ">=", never "=".
        self.unpriced = 0
        self.calls = 0
        self.spent_usd = 0.0
        self.last_verdict_label: str | None = None

    # -- CitationPort ------------------------------------------------------

    def check(self, claim: str, reference_id: str) -> CitationVerdict:
        if not (claim or "").strip():
            raise ToolError(
                "claim is empty. State the claim as a sentence, not a citation marker."
            )
        evidence = self._evidence_for(claim, reference_id)

        pair = {
            "pair_id": f"{reference_id}:{abs(hash(claim)) % 10**8}",
            "marker": reference_id,
            "claim": {"id": None, "claim_text": claim},
            "ref": {"title": reference_id.replace("_", " "), "abstract": evidence},
        }

        if self.spend_guard is not None:
            self.spend_guard.check()

        with self._lock:
            before_usd = self._budget.total_spend_usd()
            before_unpriced = self._budget.unpriced_calls()
            results = asyncio.run(self._verifier._verify_batch([pair]))
            cost = self._budget.total_spend_usd() - before_usd
            priced = self._budget.unpriced_calls() == before_unpriced

        self.calls += 1
        if not priced:
            self.unpriced += 1
        self.spent_usd += cost
        if self.spend_guard is not None:
            self.spend_guard.record(Usage(cost_usd=cost, priced=priced))

        if not results:
            # _verify_batch never returns fewer results than pairs -- its own
            # failure path fabricates an 'unverifiable' per pair -- so this is
            # unreachable by design. It is not retryable if the design changes.
            raise ToolError(
                f"the citation judge returned no verdict for {reference_id!r}.",
                retryable=False,
            )

        return self._to_verdict(claim, reference_id, results[0], cost, priced)

    # -- internals ---------------------------------------------------------

    def _evidence_for(self, claim: str, reference_id: str) -> str:
        chunks = self._search.chunks_for(reference_id)
        if not chunks:
            known = self._search.doc_ids
            close = difflib.get_close_matches(reference_id, known, n=3)
            hint = (
                f" Closest known ids: {', '.join(close)}."
                if close
                else " Use lit.search first and cite a doc_id it returned."
            )
            raise ToolError(
                f"unknown reference {reference_id!r}; the corpus holds "
                f"{len(known)} documents.{hint}"
            )

        if self._evidence == "head":
            return chunks[0][:EVIDENCE_CHARS]

        # "best": let the retriever pick. Scoped to this document by asking for
        # a generous k and filtering, because ``match_document_chunks`` is
        # project-scoped and ``match_single_document_chunks`` takes a UUID the
        # port's callers do not have.
        for hit in self._search.search(claim, k=20):
            if hit.doc_id == reference_id:
                return hit.text[:EVIDENCE_CHARS]
        return chunks[0][:EVIDENCE_CHARS]

    def _to_verdict(
        self, claim: str, reference_id: str, result: dict, cost: float, priced: bool
    ) -> CitationVerdict:
        label = result.get("verdict") or "unverifiable"
        self.last_verdict_label = label
        quote = (result.get("evidence_quote") or "").strip()
        reasoning = (result.get("reasoning") or "").strip()

        parts = [f"verdict={label}"]
        if quote:
            parts.append(f'quote="{quote}"')
        if reasoning:
            parts.append(reasoning)
        if not priced:
            parts.append("cost UNMEASURED (model not in the price table)")
        rationale = "; ".join(parts)

        return CitationVerdict(
            claim=claim,
            reference_id=reference_id,
            supports=label == "supports",
            confidence=round(float(result.get("confidence") or 0.0), 3),
            rationale=rationale[:MAX_RATIONALE_CHARS],
            cost_usd=round(cost, 8),
        )
