"""The other system: Noesis's 18-node draft-analysis DAG, run on the same papers.

``AGENT_HARNESS_PLAN.md`` sets one acceptance test for this repository -- *if it
cannot be scored against the Noesis DAG on the same labels, it is a toy* -- and
``BENCHMARKS.md`` §6.2 records that test as not run. This module is the DAG half
of it. ``eval/run_headtohead.py`` is the comparison; everything here is about
getting a real DAG run out of a real Noesis checkout without lying about what
was real.

What "running the DAG" means here
---------------------------------
Noesis's production entry point is ``analyze_draft_with_langgraph``, which wraps
the graph in Supabase persistence: it wants a ``drafts`` row, a project, a
storage object and an ingest. This module calls the layer underneath it,
``app.workflows.draft_analysis.graph.run_draft_analysis_workflow``, which is the
same 18 nodes and the same prompts, and which hard-codes ``stage_only=True`` so
no node persists anything. **Every LLM call is live.** Nothing about the
reviewing is replayed.

Two things the service layer does are reproduced here rather than skipped,
because the DAG's findings do not exist without them: ``build_revision_tasks``
turns reviewer issues, diagnostics, gaps and structural feedback into the
canonical task list, and the post-processing chain (evidence manifest, stale
search, ``reconcile_tasks_against_evidence``, source sanitation, ``repair_anchor``,
``strip_unanchored_findings``) prunes it. All of those are pure functions of
state and are called here in the deployed order. Two are **not** reproduced --
``_apply_parse_artifact_anchors`` and ``_map_revision_task_pages`` -- because
both read Supabase rows that a staged run does not have. Neither adds or removes
a task; they attach page coordinates. That omission is recorded in
:data:`OMITTED_POST_PROCESSING` and in ``HEADTOHEAD.md``.

What is replayed, and what that costs the comparison
----------------------------------------------------
One thing: the *input*. ``draft_content`` and ``parse_artifact`` are read from
the node-state fixtures under ``EVAL_STATE_DIR``
(``scripts/eval/cache/state/<paper>/extract_structure.json``), which is the
state the first node saw during an earlier real ingest. Reproducing the ingest
would mean creating a project, a draft row and a storage object in the local
Supabase, which is more mutation of the Noesis stack than a measurement is worth.

The cost of that choice is bounded and is stated rather than waved at: the
ingest is from an earlier date, so the DAG reads the manuscript text that ingest
produced, not text produced today. It is *not* a cached DAG **result** -- no
node output, no LLM response and no cost figure in this module comes from a
cache. See ``HEADTOHEAD.md`` §"Confounds", row ``I1``.

Safety
------
``runtime.configure`` points the backend at loopback Supabase before any ``app.*``
import and asserts it, with no override. :func:`run_dag` asserts it again
immediately before invoking the graph, because this module is the one that makes
the graph *write* -- staged or not, it is the largest blast radius in the repo.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from harness.model import Usage

from adapters.noesis.runtime import (
    NoesisUnavailable,
    assert_local_only,
    configure,
    noesis_root,
)

__all__ = [
    "DAG_ENV",
    "DagItem",
    "DagRun",
    "OMITTED_POST_PROCESSING",
    "available",
    "dag_items",
    "load_input_state",
    "noesis_module_path",
    "pipeline_identity",
    "run_dag",
    "verbatim_in",
]

#: The two behaviour flags ``Makefile:16`` sets for every scored Noesis eval run.
#: Set here for the same reason: a head-to-head against a differently-configured
#: DAG is a head-to-head against a different system. They are recorded in the
#: config hash, not just applied.
#:
#: ``EVAL_SKIP_EXTERNAL_SOURCE_DISCOVERY`` disables OpenAlex lookups (network,
#: unbudgeted, and absent from the agent's world). ``EVAL_DISABLE_PRE_REVIEWER_HALT``
#: disables the preliminary anchor-coverage gate, which would otherwise stop some
#: runs before the reviewer panel and produce a zero-finding run that is a fact
#: about the gate rather than about the reviewer.
DAG_ENV: dict[str, str] = {
    "EVAL_SKIP_EXTERNAL_SOURCE_DISCOVERY": "1",
    "EVAL_DISABLE_PRE_REVIEWER_HALT": "1",
}

#: Steps of the deployed post-graph chain this module does not run, and why.
#: Published rather than commented: an omission nobody can find is
#: indistinguishable from a bug.
OMITTED_POST_PROCESSING: tuple[tuple[str, str], ...] = (
    (
        "_apply_parse_artifact_anchors",
        "reads the draft_parse_artifacts row; a staged run has none. Attaches "
        "anchor coordinates to existing tasks; adds and removes none.",
    ),
    (
        "_map_revision_task_pages",
        "reads draft_chunks for page numbers. Attaches coordinates; adds and "
        "removes none.",
    ),
    (
        "enrich_revision_tasks_with_sources",
        "already disabled by EVAL_SKIP_EXTERNAL_SOURCE_DISCOVERY on every "
        "scored Noesis eval run, so this matches the Makefile, not a shortcut.",
    ),
)

#: Where the input-state fixtures live inside a Noesis checkout, relative to the
#: root. ``EVAL_STATE_DIR`` overrides it, matching ``Makefile:16``'s spelling.
_STATE_SUBDIR = ("scripts", "eval", "cache", "state")

#: The fixture whose payload is the *input* to the graph: ``_dump_eval_state``
#: writes each file at the top of a node wrapper, so ``extract_structure.json``
#: is the state before any node has run.
_INPUT_FIXTURE = "extract_structure.json"


def available() -> bool:
    """True when a DAG run has a chance of succeeding. Never raises.

    Deliberately weaker than "will succeed": it checks the checkout and the
    input fixtures, not Supabase, GROBID or the API key. A missing checkout is a
    skip; a checkout that is present and broken is a failure, which is the
    honest outcome and matches ``adapters.noesis.runtime.available``.
    """
    try:
        root = noesis_root()
    except NoesisUnavailable:
        return False
    return (root / Path(*_STATE_SUBDIR)).is_dir()


def state_dir() -> Path:
    """The node-state fixture root. ``EVAL_STATE_DIR`` wins, as in the Makefile."""
    raw = os.environ.get("EVAL_STATE_DIR")
    return Path(raw) if raw else noesis_root().joinpath(*_STATE_SUBDIR)


def noesis_module_path() -> Path:
    """Put the Noesis *root* on ``sys.path`` so ``scripts.eval.*`` imports.

    ``runtime.configure`` adds ``services/backend`` -- enough for ``app.*`` and
    nothing else. The eval package lives one level up and the label loader and
    the matcher both live in it.
    """
    configure()
    root = noesis_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def pipeline_identity() -> dict[str, str]:
    """What identifies the *other* system, for the config hash.

    A head-to-head row that names only the harness's configuration cannot be
    interpreted a month later: half of what it measured is the DAG, and the DAG
    changes. ``pipeline_version`` is Noesis's own content hash over
    ``app/workflows/draft_analysis/`` -- graph, nodes and the prompts inlined in
    them -- so a prompt edit on that side separates the rows.

    It does **not** cover ``app/services/*``, which is where the evidence gate
    and the revision-task chain live, so the git SHA of the checkout is recorded
    beside it. Two identifiers, both incomplete, and the pair is much harder to
    fool than either.
    """
    noesis_module_path()
    from scripts.eval import pipeline_cache  # type: ignore[import-not-found]

    identity = {
        "noesis_pipeline_version": pipeline_cache.pipeline_version(),
        "noesis_git_sha": _git_sha(noesis_root()),
    }
    identity.update({f"noesis_env:{k}": v for k, v in sorted(DAG_ENV.items())})
    return identity


def _git_sha(root: Path) -> str:
    """The checkout's HEAD, or ``"unknown"``. Never raises, never shells out far."""
    head = root / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
    except OSError:
        return "unknown"
    if ref.startswith("ref: "):
        target = root / ".git" / ref[5:]
        try:
            return target.read_text().strip()[:12]
        except OSError:
            return "unknown"
    return ref[:12]


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


def load_input_state(draft_id: str) -> dict[str, Any]:
    """The graph's input state for one manuscript, from the node fixtures.

    Raises ``NoesisUnavailable`` naming the file rather than a ``KeyError`` four
    frames in: a missing fixture is an operator problem, not a model problem.
    """
    path = state_dir() / draft_id / _INPUT_FIXTURE
    if not path.is_file():
        raise NoesisUnavailable(
            f"no input state fixture for {draft_id!r} at {path}. It is written by "
            f"a Noesis eval run with EVAL_STATE_DIR set (see Makefile:16); "
            f"available ids: "
            f"{', '.join(sorted(p.name for p in state_dir().iterdir() if p.is_dir())) or 'none'}."
        )
    payload = json.loads(path.read_text())
    if not payload.get("draft_content"):
        raise NoesisUnavailable(f"input state fixture {path} carries no draft_content")
    return payload


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DagItem:
    """One DAG finding, in the shape the harness's findings are counted in.

    ``anchor_text`` is Noesis's quote field. It is **not** optional in the same
    sense the agent's ``QUOTE:`` line is: ``strip_unanchored_findings`` has
    already deleted any item whose anchor was non-empty and not verbatim, so a
    surviving non-empty anchor is one that passed a gate. An *empty* anchor
    passes that gate untouched, which is why :meth:`quoted` is a separate
    question from "did it survive".
    """

    item_id: str
    source: str
    text: str
    anchor_text: str
    severity: str = ""

    @property
    def quoted(self) -> bool:
        return bool(self.anchor_text.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.item_id,
            "source": self.source,
            "text": self.text,
            "anchor_text": self.anchor_text,
            "severity": self.severity,
        }


def _critique_text(item: dict[str, Any]) -> str:
    """``judge_openreview._critique_text``, reused rather than reimplemented."""
    noesis_module_path()
    from scripts.eval import judge_openreview  # type: ignore[import-not-found]

    return judge_openreview._critique_text(item)


def dag_items(final_state: dict[str, Any]) -> list[DagItem]:
    """The DAG's findings: canonical revision tasks, plus the coverage gaps.

    Mirrors ``judge_openreview.extract_noesis_items`` -- the function Noesis's
    own scoreboard uses -- with one deliberate narrowing. That function reads
    revision tasks *and* raw reviewer-panel issues, so an issue that the task
    builder merged away is still counted. Counting both would inflate the DAG's
    finding count with its own duplicates and flatter its recall, so only the
    canonical tasks are taken. The direction of that choice is against the DAG,
    and it is recorded in ``HEADTOHEAD.md``.
    """
    items: list[DagItem] = []
    for task in final_state.get("revision_tasks") or []:
        text = _critique_text(task)
        if not text:
            continue
        items.append(
            DagItem(
                item_id=str(task.get("id") or f"task-{len(items)}"),
                source="revision_task",
                text=text,
                anchor_text=str(task.get("anchor_text") or task.get("text_snippet") or ""),
                severity=str(task.get("severity") or ""),
            )
        )
    for gap in final_state.get("coverage_gaps") or []:
        text = gap.get("description") or gap.get("reasoning")
        if not text:
            continue
        items.append(
            DagItem(
                item_id=str(gap.get("id") or f"gap-{len(items)}"),
                source="coverage_gap",
                text=str(text),
                anchor_text=str(gap.get("text_snippet") or ""),
                severity=str(gap.get("severity") or ""),
            )
        )
    return items


def verbatim_in(quote: str, haystack: str) -> bool:
    """Noesis's own verbatim test, against a haystack the caller chooses.

    ``draft_evidence_gate._is_verbatim`` and not a substring check, because the
    two disagree: the gate collapses whitespace and **exempts** any quote under
    3 words *and* under 24 characters, returning ``True`` without looking. That
    exemption is ``COMPARABILITY.md`` row A1 and is the reason any grounding
    rate measured with this function has to be reported next to the count of
    quotes that hit it.
    """
    noesis_module_path()
    from app.services import draft_evidence_gate  # type: ignore[import-not-found]

    return bool(draft_evidence_gate._is_verbatim(quote, haystack))


def short_anchor_exempt(quote: str) -> bool:
    """Whether ``verbatim_in`` would exempt this quote instead of checking it.

    Transcribed from ``draft_evidence_gate.py`` rather than imported: the module
    expresses the rule inline in ``_is_verbatim`` and there is no predicate to
    call. Kept next to :func:`verbatim_in` so the two cannot drift unnoticed --
    ``tests/test_baseline.py`` asserts they still agree.
    """
    stripped = (quote or "").strip()
    return len(stripped.split()) < 3 and len(stripped) < 24


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DagRun:
    """One live DAG run over one manuscript."""

    draft_id: str
    items: tuple[DagItem, ...]
    usages: tuple[Usage, ...]
    wall_clock_s: float
    draft_content: str
    reviewer_count: int
    diagnostic_count: int
    raw_task_count: int
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def findings(self) -> int:
        return len(self.items)

    @property
    def quoted(self) -> int:
        return sum(1 for item in self.items if item.quoted)


def _usages_from_budget(events: Sequence[Any]) -> list[Usage]:
    """Noesis's ledger events as harness ``Usage``.

    A straight field rename, and it is only legitimate because the two
    accountings already agree: both take ``prompt_tokens`` as inclusive of
    cached, both bill reasoning inside ``completion_tokens``, and both price
    ``gpt-5.2`` at 1.75 / 14.00 / 0.175 (``llm_budget.MODEL_PRICING_USD_PER_1M``
    against ``run_benchmarks.GPT52_PRICE``). If either table moves, this
    conversion becomes a lie and ``tests/test_baseline.py`` fails.
    """
    out: list[Usage] = []
    for event in events:
        priced = event.estimated_usd is not None
        out.append(
            Usage(
                input_tokens=int(event.prompt_tokens or 0),
                output_tokens=int(event.completion_tokens or 0),
                cached_input_tokens=int(event.cached_tokens or 0),
                cost_usd=float(event.estimated_usd or 0.0),
                priced=priced,
            )
        )
    return out


def _build_tasks(final_state: dict[str, Any], draft_content: str) -> tuple[list[dict], int]:
    """The deployed post-graph chain, in the deployed order.

    Transcribed from ``draft_analysis_langgraph.py`` lines 1279-1360. Every call
    here is a pure function of state; the two DB-backed steps are skipped and
    named in :data:`OMITTED_POST_PROCESSING`. Returns the tasks and the
    pre-pruning count, so the write-up can report how much the chain removed.
    """
    from app.services.draft_analysis_langgraph import (  # type: ignore[import-not-found]
        sanitize_revision_task_sources,
    )
    from app.services.draft_evidence_gate import (  # type: ignore[import-not-found]
        strip_unanchored_findings,
    )
    from app.services.draft_evidence_manifest import (  # type: ignore[import-not-found]
        build_evidence_manifest,
        stale_search_task,
    )
    from app.services.draft_task_evidence import (  # type: ignore[import-not-found]
        reconcile_tasks_against_evidence,
        repair_anchor,
    )
    from app.workflows.draft_analysis.revision_tasks import (  # type: ignore[import-not-found]
        build_revision_tasks,
    )
    import datetime

    profile = final_state.get("manuscript_profile") or {}
    tasks = build_revision_tasks(
        diagnostic_findings=final_state.get("diagnostic_findings") or [],
        reviewer_outputs=(
            final_state.get("judged_reviewer_outputs") or final_state.get("reviewer_outputs") or []
        ),
        claims=final_state.get("claims") or [],
        gaps=final_state.get("coverage_gaps") or [],
        structural_feedback=final_state.get("structural_feedback") or [],
        structure=final_state.get("structure"),
        parser_quality=final_state.get("parser_quality") or {},
        manuscript_profile=profile,
        meta_review=final_state.get("meta_review") or {},
    )
    raw_count = len(tasks)

    manifest = build_evidence_manifest(draft_content)
    stale = stale_search_task(manifest, datetime.datetime.utcnow().year)
    if stale and not any(t.get("dedupe_category") == "search_currency" for t in tasks):
        tasks.append(stale)
    tasks, _rebuttal = reconcile_tasks_against_evidence(
        tasks, full_text=draft_content, manuscript_profile=profile, manifest=manifest
    )
    tasks, _safety = sanitize_revision_task_sources(
        tasks, manuscript_profile=profile, analysis_quality_judge=None
    )
    tasks = [repair_anchor(t, draft_content) for t in tasks]
    tasks = strip_unanchored_findings(tasks, draft_content)
    return tasks, raw_count


def run_dag(draft_id: str, *, max_spend_usd: float | None = None) -> DagRun:
    """Run all 18 nodes live over one manuscript and return its findings.

    ``max_spend_usd`` sets ``NOESIS_LLM_MAX_SPEND_USD``, which Noesis checks
    before every call and trips *after* the call that crosses it -- so it can
    overshoot by one call and is a ceiling on the caller's intent rather than on
    the bill. Passing ``None`` leaves whatever the environment already carries;
    it does not remove a ceiling.

    The Supabase target is asserted loopback again here, immediately before the
    graph runs. ``runtime.configure`` already did it, and doing it twice is the
    point: this is the only module in the repo that makes Noesis nodes execute.
    """
    noesis_module_path()
    assert_local_only(os.environ["SUPABASE_URL"])
    for key, value in DAG_ENV.items():
        os.environ[key] = value
    if max_spend_usd is not None:
        os.environ["NOESIS_LLM_MAX_SPEND_USD"] = f"{max_spend_usd}"

    from app.core import llm_budget  # type: ignore[import-not-found]
    from app.workflows.draft_analysis.graph import (  # type: ignore[import-not-found]
        run_draft_analysis_workflow,
    )

    state = load_input_state(draft_id)
    draft_content = state["draft_content"]

    before = len(llm_budget.events())
    started = time.perf_counter()
    final_state = asyncio.run(
        run_draft_analysis_workflow(
            draft_id=state["draft_id"],
            project_id=state["project_id"],
            user_id=state["user_id"],
            draft_content=draft_content,
            checkpoint_enabled=False,
            paper_type=state.get("paper_type"),
            citation_style=state.get("citation_style"),
            parse_artifact=state.get("parse_artifact"),
            parser_quality=state.get("parser_quality"),
        )
    )
    tasks, raw_count = _build_tasks(dict(final_state), draft_content)
    elapsed = time.perf_counter() - started
    # Sliced rather than reset: the caller may be running several manuscripts in
    # one process and a reset would discard the earlier ones' spend, which is
    # the accounting mistake this repo has already published once.
    usages = _usages_from_budget(llm_budget.events()[before:])

    merged = dict(final_state)
    merged["revision_tasks"] = tasks
    notes: list[str] = []
    if not (final_state.get("reviewer_outputs") or []):
        notes.append("no reviewer output: the panel did not run or returned nothing")
    if not tasks:
        notes.append("zero revision tasks after the evidence gate")

    return DagRun(
        draft_id=draft_id,
        items=tuple(dag_items(merged)),
        usages=tuple(usages),
        wall_clock_s=elapsed,
        draft_content=draft_content,
        reviewer_count=len(final_state.get("reviewer_outputs") or []),
        diagnostic_count=len(final_state.get("diagnostic_findings") or []),
        raw_task_count=raw_count,
        notes=tuple(notes),
    )
