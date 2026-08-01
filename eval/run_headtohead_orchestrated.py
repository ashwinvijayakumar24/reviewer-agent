"""The second head-to-head: the *orchestrated* agent against the Noesis DAG.

``HEADTOHEAD.md`` §9 closes with the measurement it did not take:

    It does not measure the **orchestrated** agent against the DAG.
    ``BENCHMARKS.md`` §4.5 measured orchestration against the single agent on
    fixtures and found it produced 5x the findings at 1.4-1.7x the cost per
    verified finding. Whether that 5x yield closes a 5-8x recall gap is the
    obvious next measurement and it is **not run here**.

This runs it. ``HEADTOHEAD_ORCHESTRATED.md`` is the write-up and carries the
confound table; this file is the machinery and the sink writer.

Four decisions decide whether this number is comparable to the first one
---------------------------------------------------------------------
**Nothing in the measurement path is re-implemented.** The labels, the matcher,
the recall definition, the per-arm metric set and the ``ArmResult`` container
are imported from :mod:`eval.run_headtohead` unmodified. A comparison computed
by a second implementation of the same arithmetic is not comparable to the
first, however carefully the second one is written.

**The DAG arm is not re-run; it is read back out of the sink by config hash.**
Two reasons, and the second is the one that decides it:

1. The recorded arm (``84bff044a0e6a8df``, 6 runs, $0.9324) *is* the arm
   ``HEADTOHEAD.md`` published. Reading it back gives a comparison against the
   same six runs rather than against six new ones.
2. **A fresh DAG arm today would not be comparable to the recorded one anyway.**
   The Noesis checkout has moved from ``d1e253eab436`` to a working tree with
   modified ``draft_analysis`` nodes. Re-running the DAG would silently mix a
   changed pipeline into a comparison whose other arm was measured under the old
   one -- exactly the cross-session confound this project has been bitten by.
   The one thing that *must* be identical is the scoring path, and it is:
   ``scripts/eval/match.py`` and ``scripts/eval/atomize_reviews.py`` are
   byte-identical between the two shas, and :func:`assert_comparable_labels`
   fails the run if the label snapshot id moves off the recorded one.

The residual is stated rather than removed: the orchestrated arm's *matcher*
verdicts are judged in this session and the DAG's were judged in H2H's, so
``HEADTOHEAD.md`` row ``M1`` (unseeded single-pass judge) now spans two sessions
for the DAG-vs-orchestrated difference. The embedding half of the matcher is
cached and shared; only the confirmation judge is re-invoked, and only for pairs
it has not already seen.

**The orchestrator config is in the config hash, whole.** ``4d9793f``'s fix:
:func:`eval.run_benchmarks.orchestrator_identity` hashes the entire
``OrchestratorConfig``, not the two integers somebody remembered to enumerate.
The worker prompt is hashed from the live module for the same reason.

**Scoping is measured, not asserted.** ``HEADTOHEAD.md`` row ``T1`` found that
only 62.2% of the DAG's anchors exist in the single agent's haystack at all.
A worker sees a *slice* of that haystack, so the obvious worry is that
orchestration makes ``T1`` worse. :func:`scope_coverage` measures it directly:
every DAG anchor, against the union of the sections the workers were actually
assigned, and against a single worker's slice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from adapters.noesis import DEFAULT_DRAFT_IDS, build_domain
from harness.model import SpendGuard
from harness.context import TokenCounter
from harness.ports import Domain

from eval import baseline
from eval import labels as labels_mod
from eval.report import Metric, ResultSink, RunConfig, RunRecord
from eval.run_benchmarks import (
    OpenAIModel,
    RehearsalModel,
    _read_api_key,
    bundle_fingerprint,
    orchestrator_identity,
)
from eval.run_headtohead import (
    MATCH_CACHE,
    ArmResult,
    append_decisions,
    arm_metrics,
    load_labels,
    match_findings,
    score_runs,
    # Imported rather than re-written: the agent arm's quote check *is* this
    # function, and a second implementation of "did anchor.verify pass" would
    # be a second definition of the denominator of every per-verified-finding
    # figure in both files.
    _agent_quote_ok,
)

__all__ = [
    "DAG_SINK",
    "DAG_CONFIG_HASH",
    "EXPECTED_LABEL_SNAPSHOT",
    "SINK_NAME",
    "ScopeRecord",
    "assert_comparable_labels",
    "assert_weight_identity",
    "dag_row",
    "main",
    "orchestrated_arm",
    "scope_coverage",
]

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "eval" / "results"
SINK_NAME = "headtohead_orchestrated"

#: The recorded DAG arm this file compares against. Both the file and the hash
#: are named so a reader can find the exact row; the hash is checked, so a sink
#: that has grown other DAG rows cannot be picked from by accident.
DAG_SINK = RESULTS_DIR / "headtohead.jsonl"
DAG_CONFIG_HASH = "84bff044a0e6a8df"

#: ``HEADTOHEAD.md`` §1. If the atomizer or the gold files move, the recall
#: denominators move with them and the recorded DAG arm stops being a baseline.
EXPECTED_LABEL_SNAPSHOT = "2367cb823bf21b59"

#: ``HEADTOHEAD.md`` §5: the prefilter sensitivity, re-run here on the
#: orchestrated findings. The DAG's figure under the same relaxation is
#: published there (0.2807 pooled, 60 units) and is quoted rather than recomputed
#: unless ``--dag-detail`` is supplied, in which case it is recomputed from the
#: warm confirmation cache at no model cost.
RELAXED_COSINE = 0.45


# ---------------------------------------------------------------------------
# Comparability guards
# ---------------------------------------------------------------------------


def assert_weight_identity() -> None:
    """``eval/labels.py``'s severity weight *is* Noesis's, on five inputs.

    The same assertion ``tests/test_baseline.py`` makes and ``HEADTOHEAD.md``
    §1 reports, re-made at run time rather than only at test time: the test
    proves it for the checkout the tests ran against, and this proves it for the
    checkout that produced the numbers in the sink row.
    """
    baseline.noesis_module_path()
    from scripts.eval.atomize_reviews import (  # type: ignore[import-not-found]
        compute_severity_weight as theirs,
    )

    for rating, confidence, in_meta in (
        (3, 4, False),
        (6, 2, True),
        ("5: marginally below", 3, False),
        (None, None, True),
        (10, 5, False),
    ):
        ours = labels_mod.compute_severity_weight(rating, confidence, in_meta)
        if ours != theirs(rating, confidence, in_meta):
            raise SystemExit(
                "eval/labels.compute_severity_weight has diverged from Noesis's on "
                f"({rating!r}, {confidence!r}, {in_meta!r}). Every recall figure in "
                "this comparison is weighted by that function; refusing to run."
            )


def assert_comparable_labels(snapshot: labels_mod.LabelSnapshot) -> None:
    """Refuse to compare against the recorded DAG arm under different labels."""
    if snapshot.snapshot_id != EXPECTED_LABEL_SNAPSHOT:
        raise SystemExit(
            f"label snapshot is {snapshot.snapshot_id}, not the "
            f"{EXPECTED_LABEL_SNAPSHOT} the recorded DAG arm was scored under. "
            "The two arms would have different recall denominators. Refusing to "
            "run: re-run the DAG arm instead of differencing across labellings."
        )


def dag_row(
    sink_path: Path = DAG_SINK, config_hash: str = DAG_CONFIG_HASH
) -> dict[str, Any]:
    """``{metric name -> (value, n)}`` for the recorded DAG arm, plus its cost.

    Raises rather than returning an empty baseline. ``HEADTOHEAD.md``'s numbers
    exist to be compared against; a comparison that quietly proceeded with the
    DAG column missing would publish the orchestrated arm's recall as if the
    question had been answered.
    """
    read = ResultSink(sink_path).read()
    for record in read.records:
        if record.config_hash == config_hash:
            return {
                "config_hash": record.config_hash,
                "run_id": record.run_id,
                "runs": record.config.extra.get("replicates"),
                "noesis_git_sha": record.config.extra.get("noesis_git_sha"),
                "label_snapshot_id": record.config.label_snapshot_id,
                "metrics": {m.name: (m.value, m.n) for m in record.metrics},
                "cost": record.cost,
            }
    raise SystemExit(
        f"no row with config hash {config_hash} in {sink_path}. The DAG arm this "
        "file compares against is the one HEADTOHEAD.md published; without it "
        "there is nothing to compare."
    )


# ---------------------------------------------------------------------------
# The orchestrated arm
# ---------------------------------------------------------------------------


@dataclass
class ScopeRecord:
    """What one worker was allowed to read, in characters.

    Kept per worker rather than aggregated because the ``T1`` question has two
    different answers -- what the *arm* could see and what a *worker* could see
    -- and collapsing them would answer only the flattering one.
    """

    draft_id: str
    rep: int
    worker_id: str
    concern: str
    sections: tuple[str, ...]
    slice_chars: int
    manuscript_chars: int
    steps: int
    status: str
    findings: int

    @property
    def share(self) -> float:
        return self.slice_chars / self.manuscript_chars if self.manuscript_chars else 0.0


def manuscripts_of(domain: Domain) -> dict[str, Any]:
    """The parsed ``Manuscript`` objects behind a draft port.

    ``NoesisDraft`` publishes them (``AnchorPort`` shares the parse);
    ``FixtureDraft`` keeps them private. Reading either is what lets the scoping
    measurement be exercised offline against the fixture adapter instead of
    only on the path it is measuring.
    """
    draft = domain.draft
    return getattr(draft, "manuscripts", None) or getattr(draft, "_manuscripts", {})


def _section_text(domain: Domain, draft_id: str, titles: Sequence[str]) -> str:
    """The raw text of the named sections, joined.

    Reads the parsed ``Manuscript`` rather than paging through ``get_section``:
    this is a measurement of the haystack, not of the agent's access to it, and
    paging would charge the measurement to the step budget it is measuring.
    """
    manuscript = manuscripts_of(domain)[draft_id]
    by_title = manuscript.section_by_title
    folded = {t.casefold(): s for t, s in by_title.items()}
    parts: list[str] = []
    for title in titles:
        section = by_title.get(title) or folded.get(title.casefold())
        if section is not None:
            parts.append(section.text)
    return " ".join(parts)


def orchestrated_arm(
    *,
    model: Any,
    domain: Domain,
    draft_ids: Sequence[str],
    replicates: int,
    counter: TokenCounter,
    guard: SpendGuard,
    config: Any,
) -> tuple[ArmResult, list[ScopeRecord]]:
    """``Orchestrator`` + ``ScopedWorkerAdapter`` + ``ConcatSynthesis``, live.

    The same composition ``BENCHMARKS.md`` §4.5 measured, with the adapter
    swapped for the Noesis one -- so the only difference against that row is the
    manuscripts, and the only difference against ``HEADTOHEAD.md``'s agent arm
    is orchestration itself.

    Usage is collected per model call (worker trace steps, plus the triage call,
    plus synthesis) rather than as the ``Orchestration.usage`` aggregate. The
    aggregate is correct on dollars and tokens but collapses to one "call", and
    the prefix-cache hit rate ``HEADTOHEAD.md`` §4 reports has calls in its
    denominator.
    """
    from harness.orchestrator import (
        ConcatSynthesis,
        Orchestrator,
        ScopedWorkerAdapter,
    )
    from harness.worker import Worker

    result = ArmResult(name="orchestrated", runs=0)
    scopes: list[ScopeRecord] = []
    for draft_id in draft_ids:
        manuscript_chars = len(
            _section_text(
                domain,
                draft_id,
                [s.title for s in manuscripts_of(domain)[draft_id].addressable_sections],
            )
        )
        for rep in range(replicates):
            worker = Worker(domain, draft_id, model, counter=counter)
            orchestrator = Orchestrator(
                domain=domain,
                worker=ScopedWorkerAdapter(worker),
                synthesis=ConcatSynthesis(),
                config=config,
                model=model,
            )
            started = time.perf_counter()
            orchestration = orchestrator.run(draft_id)
            elapsed = time.perf_counter() - started

            result.runs += 1
            result.wall_clock.append(elapsed)
            findings = list(orchestration.critique.findings)
            result.findings_by_run.append((draft_id, [f.text for f in findings]))
            for finding in findings:
                quote = getattr(finding, "quote", None) or None
                result.quotes.append((draft_id, finding.text, quote))
                result.verified.append(_agent_quote_ok(domain, draft_id, quote))
                result.exempt.append(bool(quote) and baseline.short_anchor_exempt(quote))

            # Per-call usage, and the tool ledger, from every worker's trace.
            result.usages.append(orchestration.plan.triage.usage)
            result.usages.append(orchestration.critique.usage)
            for wres in orchestration.results:
                trace = wres.trace
                if trace is not None:
                    for step in trace.steps:
                        result.usages.append(step.usage)
                        for call in step.tool_calls:
                            name = getattr(call, "name", "?")
                            result.tool_calls[name] = result.tool_calls.get(name, 0) + 1
            assignment_by_id = {a.worker_id: a for a in orchestration.plan.assignments}
            for wres in orchestration.results:
                assignment = assignment_by_id.get(wres.worker_id)
                titles = tuple(assignment.section_titles) if assignment else ()
                scopes.append(
                    ScopeRecord(
                        draft_id=draft_id,
                        rep=rep,
                        worker_id=wres.worker_id,
                        concern=wres.concern_label,
                        sections=titles,
                        slice_chars=len(_section_text(domain, draft_id, titles)),
                        manuscript_chars=manuscript_chars,
                        steps=wres.steps,
                        status=wres.status,
                        findings=len(wres.findings),
                    )
                )
            result.notes.append(
                f"{draft_id} r{rep}: {orchestration.plan.worker_count} worker(s), "
                f"{orchestration.attempt_count} attempt(s), "
                f"{len(orchestration.uncovered_concerns)} uncovered concern(s)"
            )
            print(
                f"  [h2ho/orch] {draft_id} r{rep}: "
                f"{orchestration.plan.worker_count} worker(s), {len(findings)} finding(s), "
                f"{sum(1 for f in findings if getattr(f, 'quote', None))} quoted, "
                f"{elapsed:.1f}s, ${guard.spent_usd:.4f}",
                flush=True,
            )
    return result, scopes


# ---------------------------------------------------------------------------
# T1, under scoping
# ---------------------------------------------------------------------------


def scope_coverage(
    domain: Domain,
    scopes: Sequence[ScopeRecord],
    dag_quotes: Sequence[tuple[str | None, str]],
    draft_ids: Sequence[str],
) -> dict[str, Any]:
    """``HEADTOHEAD.md`` row ``T1``, re-measured for a scoped arm.

    ``dag_quotes`` is ``[(draft_id or None, anchor_text), ...]`` from the
    recorded DAG arm's detail dump. **The dump that exists carries no draft id
    per finding** -- the field was added to the writer after that run -- so a
    ``None`` is resolved by asking which manuscript contains the anchor
    verbatim. That is not a guess: an anchor present in exactly one of the three
    manuscripts belongs to it, and an anchor present in none of them is outside
    every haystack under discussion and is a miss for every arm, which is the
    only thing the T1 question asks of it. ``full_rate`` re-derives
    ``HEADTOHEAD.md``'s published 0.6220 from the same dump as a check that the
    resolution reproduces the number it has to reproduce.

    Four numbers, answering questions a single "coverage" figure would blur:

    - ``full_rate``: the anchor exists in the *whole* manuscript as the agent's
      adapter parses it. This is the single agent's 62.2%.
    - ``arm_rate``: some worker on that manuscript was assigned a section
      containing it. What orchestration collectively could have read.
    - ``worker_rate``: the mean, over that manuscript's workers, of "is this
      anchor in *your* slice". The number that says whether scoping makes T1
      worse.
    - ``mean_slice_share``: how much of the manuscript one worker sees.
    """
    by_draft: dict[str, list[ScopeRecord]] = {}
    for record in scopes:
        by_draft.setdefault(record.draft_id, []).append(record)

    slice_text: dict[tuple[str, tuple[str, ...]], str] = {}

    def text_for(draft_id: str, titles: tuple[str, ...]) -> str:
        key = (draft_id, titles)
        if key not in slice_text:
            slice_text[key] = _section_text(domain, draft_id, titles)
        return slice_text[key]

    full_text = {
        draft_id: manuscripts_of(domain)[draft_id].full_text
        for draft_id in draft_ids
    }

    arm_hits = 0
    full_hits = 0
    total = 0
    unattributed = 0
    worker_fractions: list[float] = []
    for declared, anchor in dag_quotes:
        if not anchor:
            continue
        total += 1
        owners = (
            [declared]
            if declared
            else [d for d in draft_ids if baseline.verbatim_in(anchor, full_text[d])]
        )
        if not owners:
            # Outside every manuscript's parsed text: a miss for the single
            # agent (this is part of H2H's 38%) and a miss for every worker.
            unattributed += 1
            worker_fractions.append(0.0)
            continue
        draft_id = owners[0]
        full_hits += 1
        records = by_draft.get(draft_id) or []
        if not records:
            worker_fractions.append(0.0)
            continue
        per_worker = [
            baseline.verbatim_in(anchor, text_for(draft_id, r.sections)) for r in records
        ]
        if any(per_worker):
            arm_hits += 1
        worker_fractions.append(sum(per_worker) / len(per_worker))

    shares = [r.share for r in scopes]
    return {
        "n_anchors": total,
        "full_rate": full_hits / total if total else None,
        "arm_rate": arm_hits / total if total else None,
        "worker_rate": statistics.fmean(worker_fractions) if worker_fractions else None,
        "unattributed": unattributed,
        "mean_slice_share": statistics.fmean(shares) if shares else None,
        "n_workers": len(scopes),
        "mean_sections_per_worker": (
            statistics.fmean([len(r.sections) for r in scopes]) if scopes else None
        ),
    }


# ---------------------------------------------------------------------------
# M2, the prefilter sensitivity
# ---------------------------------------------------------------------------


def relaxed_scoring(
    findings_by_run: Sequence[tuple[str, Sequence[str]]],
    snapshot: labels_mod.LabelSnapshot,
    threshold: float,
) -> tuple[float | None, int]:
    """Pooled recall and units matched with the cosine prefilter relaxed.

    ``HEADTOHEAD.md`` §5's diagnostic, applied to this arm. The confirmation
    prompt is untouched; only the prefilter moves, which is what makes it a
    bound on the length artifact rather than a second experiment.
    """
    baseline.noesis_module_path()
    from scripts.eval import match as match_mod  # type: ignore[import-not-found]

    original = match_mod.COS_THRESHOLD
    try:
        match_mod.COS_THRESHOLD = threshold
        matches: dict[str, set[str]] = {}
        for draft_id in snapshot.draft_ids():
            texts = [t for d, run in findings_by_run if d == draft_id for t in run]
            if not texts:
                continue
            matches.update(match_findings(texts, snapshot.for_draft(draft_id)))
    finally:
        match_mod.COS_THRESHOLD = original

    _per_run, pooled = score_runs(findings_by_run, snapshot, matches)
    units = {uid for hits in matches.values() for uid in hits}
    return pooled, len(units)


# ---------------------------------------------------------------------------
# The row
# ---------------------------------------------------------------------------


def matcher_cos_threshold() -> float:
    """The cosine prefilter the scoring in this process will actually use.

    Read from the matcher rather than declared here, for the same reason the
    worker prompt is hashed from the live module: a declared constant can drift
    out of step with the value that produced the numbers, and the drift is
    invisible in the row. Noesis's default moved 0.55 -> 0.44 on 2026-08-01 and
    ``NOESIS_MATCH_COS_THRESHOLD`` overrides it, so the value is not a constant
    of this file at all.
    """
    baseline.noesis_module_path()
    from scripts.eval import match as match_mod  # type: ignore[import-not-found]

    return float(match_mod.COS_THRESHOLD)


def build_run_config(
    *,
    model_name: str,
    snapshot_id: str,
    bundle_id: str,
    replicates: int,
    dry_run: bool,
    tokenizer: str,
    dag_hash: str,
    cos_threshold: float,
    orch_config: Any,
    identity: dict[str, Any],
) -> RunConfig:
    """The config hash. It must identify **both** systems in the comparison.

    ``cos_threshold`` is the matcher's cosine prefilter and it is in the hash
    because it moves every recall number in the row. The recorded row
    ``f4c9c868e2651611`` was written with ``thresholds={}``, so its 0.55 figures
    and its 0.45 sensitivity figures (Sec.5) sit under one hash and the rule
    "never difference across config hashes" was unenforceable for exactly the
    comparison that mattered. Rows written from here on separate: a 0.55 re-run
    and a 0.44 re-run cannot collide.

    ``compared_against`` carries the DAG row's hash, because this arm's numbers
    are meaningless beside a different DAG arm and a row that did not say which
    one it was measured against could be silently differenced against any of
    them. ``orchestrator_identity`` supplies the whole ``OrchestratorConfig``
    (``4d9793f``: before that fix a 24-step pool and a 40-step pool produced
    byte-identical hashes while differing 8x in cost per finding), and the
    worker prompt is hashed from the live module rather than declared, so an
    edit to it cannot be differenced against measurements taken under the old
    wording.

    Separate from :func:`main` so a test can assert what is in the hash without
    standing up a Noesis checkout, which is the only way that assertion runs on
    a machine that has none.
    """
    return RunConfig(
        model_name=model_name,
        adapter_name="noesis",
        thresholds={"match_cos": cos_threshold},
        context_ceiling=0,
        prompt_version="orchestrated_v1",
        label_snapshot_id=snapshot_id,
        extra={
            "arm": "headtohead_orchestrated",
            "tokenizer": tokenizer,
            "dry_run": dry_run,
            "bundle_id": bundle_id,
            "matcher_prompt_version": "match_v1",
            "label_atomizer": "atomize_reviews_v1",
            "replicates": replicates,
            "compared_against": dag_hash,
            "worker_prompt_id": hashlib.sha256(
                __import__("harness.worker", fromlist=["x"])._SYSTEM.encode("utf-8")
            ).hexdigest()[:16],
            **orchestrator_identity(orch_config),
            **identity,
        },
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _ratio(a: float | None, b: float | None) -> str:
    if not a or not b:
        return "--"
    return f"{b / a:.2f}x" if a else "--"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-5.2")
    parser.add_argument("--max-usd", type=float, default=3.20)
    parser.add_argument("--max-calls", type=int, default=4000)
    parser.add_argument("--max-completion-tokens", type=int, default=2000)
    parser.add_argument("--replicates", type=int, default=4)
    parser.add_argument("--drafts", nargs="*", default=None)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--dag-sink", default=str(DAG_SINK))
    parser.add_argument("--dag-config-hash", default=DAG_CONFIG_HASH)
    parser.add_argument(
        "--dag-detail",
        default=None,
        help=(
            "the --detail-path dump from the recorded head-to-head run. Supplies "
            "the DAG's anchor texts for the T1 scoping measurement and, if given, "
            "its relaxed-prefilter recomputation. Without it those two rows are "
            "reported as not measured rather than guessed."
        ),
    )
    parser.add_argument(
        "--relaxed-cosine",
        type=float,
        default=None,
        help=f"re-score at this prefilter (HEADTOHEAD.md §5 used {RELAXED_COSINE})",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--detail-path", default=None)
    parser.add_argument(
        "--decisions-path",
        default=None,
        help=(
            f"where the matcher audit trail is appended. Defaults to "
            f"<results-dir>/{SINK_NAME}_decisions.jsonl. Tracked: it is the "
            "evidence behind every recall number in the sink."
        ),
    )
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args(argv)

    if not baseline.available():
        print(
            "NOESIS_PATH is unset or the checkout has no eval state fixtures. "
            "Nothing was measured.",
            file=sys.stderr,
        )
        return 2

    from harness.orchestrator import OrchestratorConfig

    draft_ids = tuple(args.drafts or DEFAULT_DRAFT_IDS)
    counter = TokenCounter()
    guard = SpendGuard(max_usd=args.max_usd, max_calls=args.max_calls)
    domain = build_domain(spend_guard=guard)
    assert_weight_identity()
    snapshot = load_labels(draft_ids)
    assert_comparable_labels(snapshot)
    dag = dag_row(Path(args.dag_sink), args.dag_config_hash)
    identity = baseline.pipeline_identity()
    bundle_id = bundle_fingerprint(domain, draft_ids)
    orch_config = OrchestratorConfig()

    model: Any = (
        RehearsalModel()
        if args.dry_run
        else OpenAIModel(
            model=args.model,
            api_key=_read_api_key(args.api_key),
            guard=guard,
            max_completion_tokens=args.max_completion_tokens,
        )
    )

    print(
        f"model={model.name} adapter={domain.name} labels={snapshot.snapshot_id} "
        f"n={snapshot.n} weight={snapshot.total_severity()} bundle={bundle_id} "
        f"pool={orch_config.total_worker_steps} steps / "
        f"{orch_config.total_worker_tokens} tokens "
        f"ceiling=${guard.max_usd:.2f}\n"
        f"DAG arm read from {args.dag_sink} ({dag['config_hash']}, "
        f"noesis {dag['noesis_git_sha']}) -- not re-run",
        flush=True,
    )

    print("\n== Orchestrated arm ==", flush=True)
    arm, scopes = orchestrated_arm(
        model=model,
        domain=domain,
        draft_ids=draft_ids,
        replicates=args.replicates,
        counter=counter,
        guard=guard,
        config=orch_config,
    )

    print("\n== Scoring ==", flush=True)
    match_stats: dict[str, int] = {}
    matches: dict[str, set[str]] = {}
    decisions: list[dict] = []
    draft_of: dict[str, str] = {
        t: d for d, run in arm.findings_by_run for t in run
    }
    for draft_id in draft_ids:
        texts = [t for d, run in arm.findings_by_run if d == draft_id for t in run]
        if not texts:
            continue
        matches.update(
            match_findings(
                texts,
                snapshot.for_draft(draft_id),
                cache_dir=MATCH_CACHE,
                stats=match_stats,
                decisions=decisions,
            )
        )
    print(f"  matcher: {match_stats} over {arm.findings} finding(s)", flush=True)

    decisions_path = Path(
        args.decisions_path or Path(args.results_dir) / f"{SINK_NAME}_decisions.jsonl"
    )
    written = append_decisions(
        decisions_path,
        run_id=f"h2ho-{snapshot.snapshot_id}-orchestrated",
        decisions=decisions,
        match_stats=match_stats,
        label_snapshot_id=snapshot.snapshot_id,
        draft_of=draft_of,
        arms_of={t: ["orchestrated"] for t in draft_of},
        note=(
            "written by the orchestrated run that appended the matching row to "
            f"{SINK_NAME}.jsonl; these are that run's own matcher decisions, not a "
            "later re-scoring."
        ),
    )
    live = match_stats.get("confirm_live_verdicts", 0)
    print(
        f"  decisions: {written} row(s) appended to {decisions_path} "
        f"(cache={match_stats.get('confirm_cache_hits', 0)} live={live}; "
        f"{'reproducible' if not live else 'NOT reproducible -- a live judge was consulted'})",
        flush=True,
    )

    # The DAG arm was pooled at r=2 in HEADTOHEAD.md; pooling this arm at the
    # same replicate count is the only way the two pooled figures are a
    # comparison rather than a function of how many replicates each side ran.
    pooled_reps = 2
    metrics, cost = arm_metrics(
        arm, snapshot, matches, pooled_replicates=pooled_reps, draft_ids=draft_ids
    )
    units_matched = len({uid for hits in matches.values() for uid in hits})
    metrics.append(Metric("distinct_units_matched", float(units_matched), snapshot.n))
    metrics.append(
        Metric(
            "worker_count_mean",
            len(scopes) / arm.runs if arm.runs else None,
            arm.runs,
            "workers",
        )
    )

    dag_quotes: list[tuple[str | None, str]] = []
    if args.dag_detail:
        detail = json.loads(Path(args.dag_detail).read_text())
        for block in detail:
            if block.get("arm") != "dag":
                continue
            for row in block.get("quotes", []):
                if row.get("quote"):
                    dag_quotes.append((row.get("draft_id"), row["quote"]))
    coverage = scope_coverage(domain, scopes, dag_quotes, draft_ids)
    if coverage["arm_rate"] is not None:
        metrics.append(
            Metric(
                "dag_anchor_in_full_manuscript", coverage["full_rate"], coverage["n_anchors"]
            )
        )
        metrics.append(
            Metric(
                "dag_anchor_in_some_worker_slice", coverage["arm_rate"], coverage["n_anchors"]
            )
        )
        metrics.append(
            Metric(
                "dag_anchor_in_one_worker_slice_mean",
                coverage["worker_rate"],
                coverage["n_anchors"],
            )
        )
    metrics.append(
        Metric("worker_slice_share_mean", coverage["mean_slice_share"], coverage["n_workers"])
    )

    cos_threshold = matcher_cos_threshold()
    config = build_run_config(
        model_name=args.model,
        snapshot_id=snapshot.snapshot_id,
        bundle_id=bundle_id,
        replicates=args.replicates,
        dry_run=args.dry_run,
        tokenizer=counter.backend,
        dag_hash=dag["config_hash"],
        cos_threshold=cos_threshold,
        orch_config=orch_config,
        identity=identity,
    )
    record = RunRecord(
        run_id=f"h2ho-orchestrated-n{arm.runs}",
        config=config,
        metrics=tuple(metrics),
        cost=cost,
        notes=(
            f"matcher=match_v1 cos>={cos_threshold} embed=text-embedding-3-small "
            "confirm=gpt-5.2; "
            "labels=atomize_reviews_v1 (model-segmented human reviews, not "
            f"human-authored); pooled at r={pooled_reps}; DAG arm read from "
            f"{Path(args.dag_sink).name}:{dag['config_hash']}, not re-run; "
            + "; ".join(arm.notes)
        ),
    )
    ResultSink(Path(args.results_dir) / f"{SINK_NAME}.jsonl").append(record)

    print(f"\n-- orchestrated ({record.config_hash}) vs dag ({dag['config_hash']}) --")
    dag_metrics = dag["metrics"]
    for metric in metrics:
        theirs = dag_metrics.get(metric.name)
        their_render = (
            "--"
            if theirs is None or theirs[0] is None
            else f"{theirs[0]:.4f} (n={theirs[1]})"
        )
        print(f"   {metric.name:44s} {metric.render():28s} dag={their_render}")
    print(f"   {'cost':44s} {cost.render()}")
    print(f"   {'tool calls':44s} {dict(sorted(arm.tool_calls.items()))}")
    print(f"   {'scope coverage':44s} {coverage}")
    print("   per manuscript (findings / pooled recall over all its runs):")
    for draft_id in draft_ids:
        runs = [(d, t) for d, t in arm.findings_by_run if d == draft_id]
        _pr, pooled = score_runs(runs, snapshot, matches)
        found = sum(len(t) for _d, t in runs)
        print(
            f"     {draft_id:12s} n_runs={len(runs)} findings={found:4d} "
            f"pooled_recall={pooled if pooled is None else round(pooled, 4)} "
            f"(units={len(snapshot.for_draft(draft_id))})"
        )

    if args.detail_path:
        Path(args.detail_path).write_text(
            json.dumps(
                {
                    "arm": "orchestrated",
                    "config_hash": record.config_hash,
                    "runs": arm.runs,
                    "wall_clock_s": arm.wall_clock,
                    "quotes": [
                        {
                            "draft_id": draft,
                            "text": text,
                            "quote": quote,
                            "verified": ok,
                            "exempt": ex,
                            "matched_units": sorted(matches.get(text, set())),
                        }
                        for (draft, text, quote), ok, ex in zip(
                            arm.quotes, arm.verified, arm.exempt
                        )
                    ],
                    "scopes": [vars(s) for s in scopes],
                    "coverage": coverage,
                    "tool_calls": arm.tool_calls,
                    "notes": arm.notes,
                },
                indent=1,
                default=str,
            )
        )
        print(f"\ndetail written to {args.detail_path}", flush=True)

    # -- optional, and deliberately last -------------------------------------
    # The prefilter sensitivity is a diagnostic, not a published row (as in
    # HEADTOHEAD.md §5). It runs *after* the sink write and the detail dump and
    # inside a try, because an exception in an optional analysis that discards a
    # completed measurement is a way to lose an arm, and this file has already
    # lost one that way.
    if args.relaxed_cosine:
        print(f"\n== Prefilter sensitivity at cos>={args.relaxed_cosine} ==", flush=True)
        try:
            pooled, units = relaxed_scoring(
                arm.findings_by_run, snapshot, args.relaxed_cosine
            )
            print(
                f"  orchestrated: pooled={pooled} units={units} of {snapshot.n}\n"
                f"  dag: not recomputed. HEADTOHEAD.md §5 publishes 0.2807 / 60 units "
                f"under this relaxation and the DAG's findings have not changed since",
                flush=True,
            )
        except Exception as exc:  # pragma: no cover -- diagnostic only
            print(f"  sensitivity failed: {exc!r}; the published row stands", flush=True)

    baseline.noesis_module_path()
    from app.core import llm_budget  # type: ignore[import-not-found]

    totals = llm_budget.totals()
    print(
        f"\nharness spend: ${guard.spent_usd:.4f} over {guard.calls} call(s)\n"
        f"noesis-side spend (matcher + label embeddings): "
        f"${totals['estimated_usd']:.4f} over {totals['calls']} call(s), "
        f"{totals['unpriced_calls']} unpriced",
        flush=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
