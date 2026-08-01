"""The head-to-head: this repo's agent against Noesis's 18-node DAG.

``AGENT_HARNESS_PLAN.md``: *"If it can't be scored against the Noesis DAG on the
same labels, it's a toy. Kill it."* ``BENCHMARKS.md`` §6.2 records that
measurement as not run, because ``adapters/noesis`` landed while the measurement
wave was already in flight. This runs it. ``HEADTOHEAD.md`` is the write-up and
carries the confound table; this file is the machinery and the sink writer.

Four decisions decide whether the number means anything
-------------------------------------------------------
**One label set, and it is the DAG's own.** ``eval/labels.py`` reproduces
Noesis's ``compute_severity_weight`` verbatim for exactly this moment. The units
are loaded through Noesis's ``atomize_reviews.atomize_paper`` against the
OpenReview gold files, which is where the per-review ``rating`` and
``confidence`` live -- the committed fixture bundle carries the same 212 unit
texts but no ratings, so every weight there defaults and "severity-weighted"
would have been a synonym for "unweighted". The unit *texts* are byte-identical
to the bundle's (asserted in ``tests/test_baseline.py``); only the weights
differ, so the snapshot id differs from ``BENCHMARKS.md``'s ``29237d999a88fa15``
and the rows correctly refuse to be differenced.

**One matcher, run live for both arms.** Noesis's ``scripts/eval/match.py``:
cosine prefilter at 0.55 over ``text-embedding-3-small``, then a ``gpt-5.2``
pair-confirmation judge. Its cache is redirected to this repo -- partly because
the Noesis checkout is read-only here, and mostly because Noesis's own 77 MB
match cache is warm for the DAG's findings and cold for the agent's, and
scoring one arm from cache and the other live is a confound in the metric that
decides the whole comparison.

**Recall is reported per run first.** The agent gets more replicates than the
DAG (the DAG costs ~10x more per run), and pooling findings across replicates
raises recall monotonically, so a pooled comparison at unequal replicate counts
would hand the agent free recall. The primary figure is therefore the mean of
per-run recall, ``n`` = runs. A pooled figure at *matched* replicates is
reported beside it.

**Every matcher decision is persisted.** The sink carries metrics and no text,
so for one wave of this benchmark it was impossible to check *which* finding had
been credited against *which* review unit -- 0 of the agent's 56 findings and 2
of the DAG's 99 were recoverable from ``headtohead.jsonl``, and the matcher's
own decisions could not be audited at all. ``eval/results/headtohead_decisions.jsonl``
is the fix: one row per judged pair and one per finding that never cleared the
prefilter, each with both texts, the cosine, the threshold in force, the judge's
verdict and reason, and whether that verdict came from cache or a live call. It
is tracked, because an audit trail nobody else can read is not one.

**Two verification haystacks, both published.** The agent's quotes are checked
by ``NoesisAnchor`` against the manuscript the agent read; the DAG's anchors are
checked by the same ``draft_evidence_gate`` predicate against the
``draft_content`` the DAG read. Those are not the same string -- the DAG's is
6-33% longer (``HEADTOHEAD.md`` row ``T1``) -- so the DAG's anchors are checked
against the agent's haystack as well, and the gap between the two numbers is the
size of that confound rather than an argument about it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from adapters.noesis import DEFAULT_DRAFT_IDS, build_domain
from harness.model import SpendGuard
from harness.context import TokenCounter
from harness.ports import Domain, ToolError

from eval import baseline
from eval import labels as labels_mod
from eval.report import Metric, ResultSink, RunConfig, RunRecord, cost_from_usages
from eval.run_benchmarks import (
    AB_CEILING,
    OpenAIModel,
    PROMPT_VERSION_QUOTE,
    SINGLE_AGENT_SYSTEM_QUOTE,
    SingleAgentRun,
    RehearsalModel,
    _read_api_key,
    bundle_fingerprint,
    single_agent_run,
)

__all__ = [
    "DAG_PROMPT_VERSION",
    "DECISIONS_NAME",
    "DECISION_RECORD_CONTAINS",
    "SINK_NAME",
    "ArmResult",
    "agent_arm",
    "append_decisions",
    "dag_arm",
    "load_labels",
    "main",
    "match_findings",
    "score_runs",
]

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "eval" / "results"
SINK_NAME = "headtohead"

#: The DAG has no prompt version of its own -- its prompts are inlined in the
#: node modules and are covered by ``pipeline_version``. This string names the
#: *system*, so the row is legible without cross-referencing a hash.
DAG_PROMPT_VERSION = "noesis_dag_18node"

#: Where the redirected matcher cache lives. Gitignored: it is 100 kB of
#: regenerable embeddings and judge verdicts, and the sink carries the numbers.
MATCH_CACHE = RESULTS_DIR / ".matchcache"

#: OpenReview gold files, relative to a Noesis checkout root.
_GOLD_SUBDIR = ("scripts", "eval", "openreview", "ICLR.cc_2024_Conference")

#: Basename of the tracked decision record. ``.jsonl``, not ``.trace.jsonl``:
#: the gitignore excludes the latter, and this file is the audit trail for every
#: recall number the sink publishes, so it has to travel with the sink.
DECISIONS_NAME = "headtohead_decisions"

#: Stated in the header of every decision file, because the file carries text
#: rather than numbers and a reader should not have to infer that from the rows.
DECISION_RECORD_CONTAINS = (
    "One row per matcher decision behind the recall figures in the sink. Rows carry "
    "VERBATIM TEXT: 'noesis_text' is a finding written by the system under test about "
    "an ICLR 2024 submission and may quote or paraphrase that manuscript; 'unit_text' is "
    "a segment of a real, publicly posted ICLR 2024 reviewer comment. Neither is "
    "redacted. stage=confirmed means the pair cleared the cosine prefilter and the "
    "gpt-5.2 confirmer said the two raise the same concern; stage=rejected means it "
    "cleared the prefilter and the confirmer said no; stage=below_cosine_threshold means "
    "the finding never reached the confirmer at all and 'unit_text' is the nearest unit "
    "it failed against. Append-only: a re-run appends, it never rewrites."
)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def load_labels(draft_ids: Sequence[str]) -> labels_mod.LabelSnapshot:
    """The 212 review units, with the severity weights the DAG is scored under.

    **Not human-authored labels.** The wording of every unit is a real ICLR 2024
    reviewer's, posted publicly on OpenReview; the segmentation into units is
    ``gpt-5.2``'s, via ``atomize_reviews_v1``. A different segmentation moves
    every recall number computed here. The atomizer's output is content-addressed
    and warm in the Noesis cache for all three manuscripts, so loading costs
    $0.0000 and involves no model call -- but it was a model that drew the
    boundaries, and that is a property of the labels, not of the cache.
    """
    root = baseline.noesis_module_path()
    from scripts.eval import atomize_reviews  # type: ignore[import-not-found]

    gold_dir = root.joinpath(*_GOLD_SUBDIR)
    units: list[labels_mod.ReviewUnit] = []
    for draft_id in sorted(draft_ids):
        gold_path = gold_dir / f"{draft_id}.json"
        if not gold_path.is_file():
            raise baseline.NoesisUnavailable(f"no OpenReview gold file at {gold_path}")
        gold = json.loads(gold_path.read_text())
        for raw in atomize_reviews.atomize_paper(gold):
            units.append(
                labels_mod.ReviewUnit(
                    unit_id=str(raw["unit_id"]),
                    draft_id=draft_id,
                    kind=str(raw["kind"]),
                    text=str(raw["text"]),
                    severity_weight=float(raw["severity_weight"]),
                    reviewer=str(raw.get("reviewer") or "anon"),
                )
            )
    snapshot = labels_mod.snapshot_from_units(units)
    if snapshot.n == 0:
        raise SystemExit(
            "the label snapshot is empty; refusing to run. Every recall figure "
            "would be computed against a zero denominator."
        )
    return snapshot


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def match_findings(
    finding_texts: Sequence[str],
    units: Sequence[labels_mod.ReviewUnit],
    *,
    cache_dir: Path = MATCH_CACHE,
    stats: dict[str, int] | None = None,
    decisions: list[dict] | None = None,
) -> dict[str, set[str]]:
    """``{finding text -> set of unit_ids it was confirmed to raise}``.

    Noesis's matcher, unmodified, called through its supported entry point.
    Deduplicating the finding texts before matching is not an optimisation: the
    matcher is quadratic in its two input lists and a finding restated in three
    runs is one claim, so matching it three times would pay three times for one
    verdict and could return three different ones.

    ``decisions``, when given, is extended with the matcher's audit rows -- see
    :data:`DECISION_RECORD_CONTAINS`.
    """
    baseline.noesis_module_path()
    from scripts.eval import match as match_mod  # type: ignore[import-not-found]

    unique = sorted({text for text in finding_texts if text.strip()})
    if not unique or not units:
        return {text: set() for text in unique}
    items = [{"id": str(i), "text": text} for i, text in enumerate(unique)]
    unit_rows = [{"unit_id": u.unit_id, "text": u.text} for u in units]
    matches = match_mod.match(
        items, unit_rows, cache_dir=cache_dir, stats=stats, decisions=decisions
    )

    out: dict[str, set[str]] = {text: set() for text in unique}
    for row in matches:
        if not row.get("confirmed"):
            continue
        index = int(row["noesis_id"])
        out[unique[index]].add(str(row["unit_id"]))
    return out


def append_decisions(
    path: Path,
    *,
    run_id: str,
    decisions: Sequence[Mapping[str, Any]],
    match_stats: Mapping[str, int],
    label_snapshot_id: str,
    draft_of: Mapping[str, str] | None = None,
    arms_of: Mapping[str, Sequence[str]] | None = None,
    note: str | None = None,
) -> int:
    """Append one header row and one row per decision. Returns rows written.

    Append-only, in the same sense and for the same reason as
    :class:`~eval.report.ResultSink`: opened in ``"a"``, one line per row, no
    method here or anywhere else rewrites an existing line. A re-run of the same
    scoring appends a second, identical block rather than replacing the first --
    which is what makes "the two runs agreed" a checkable claim about the file
    instead of a claim about a process nobody watched.

    The header carries ``verdict_source`` counts and, from them, ``reproducible``.
    A block whose verdicts all came from cache is exactly reproducible; one with
    a live verdict in it is not, because the confirmation judge is not
    deterministic at ``temperature=0``. The header says which this block was
    rather than leaving a reader to assume the good case.

    No timestamp, deliberately -- same rule as the board. Two runs over a warm
    cache must produce byte-identical blocks, and a clock in the header would
    make that untestable.

    ``note`` is for provenance that the rows cannot carry themselves -- chiefly,
    whether a block came from the run that wrote the sink row or from a later
    re-scoring of the same findings. Those are different claims and a block that
    does not distinguish them is not an audit trail.
    """
    live = int(match_stats.get("confirm_live_verdicts", 0) or 0)
    cached = int(match_stats.get("confirm_cache_hits", 0) or 0)
    header = {
        "record_kind": "header",
        "run_id": run_id,
        "contains": DECISION_RECORD_CONTAINS,
        "label_snapshot_id": label_snapshot_id,
        "decisions": len(decisions),
        "verdict_source_counts": {"cache": cached, "live": live},
        "reproducible": live == 0,
        "reproducibility_note": (
            "Reproducibility here is a property of the confirm cache being complete, "
            "not of the judge being deterministic. temperature=0 is not a guarantee: a "
            "re-run under an identical config hash previously moved the DAG arm 56->57 "
            "confirmed units. A verdict, once cached, is authoritative for its key and "
            "is never re-judged."
        ),
        "match_stats": dict(match_stats),
    }
    if note:
        header["note"] = note
    rows: list[dict[str, Any]] = [header]
    for decision in decisions:
        text = str(decision.get("noesis_text") or "")
        row: dict[str, Any] = {"record_kind": "decision", "run_id": run_id}
        if draft_of is not None:
            row["draft_id"] = draft_of.get(text)
        if arms_of is not None:
            # Which arm(s) produced this finding. Both arms are matched against
            # the same units in one call, so without this a row cannot be
            # attributed to the system whose recall it moved.
            row["arms"] = sorted(arms_of.get(text, ()))
        row.update(decision)
        rows.append(row)

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows
    )
    with path.open("a", encoding="utf-8") as handle:
        handle.write(payload)
    return len(rows)


def severity_recall(
    matched_unit_ids: Iterable[str], units: Sequence[labels_mod.ReviewUnit]
) -> float | None:
    """Matched severity weight over total severity weight, for one manuscript.

    ``judge_openreview._recall``'s definition, and ``eval/labels.py`` supplies
    the same weights the DAG's own scoreboard uses. ``None`` when there are no
    units, because a recall against nothing is not zero.
    """
    total = sum(u.severity_weight for u in units)
    if total <= 0:
        return None
    matched = {str(uid) for uid in matched_unit_ids}
    hit = sum(u.severity_weight for u in units if u.unit_id in matched)
    return hit / total


def score_runs(
    findings_by_run: Sequence[tuple[str, Sequence[str]]],
    snapshot: labels_mod.LabelSnapshot,
    matches: dict[str, set[str]],
) -> tuple[list[float], float | None]:
    """Per-run severity-weighted recall, and the pooled figure over all runs.

    ``findings_by_run`` is ``[(draft_id, [finding text, ...]), ...]``. The pooled
    figure unions every run's matched units across the whole snapshot, so it
    answers "what did this system find at this replicate count", which is a
    different question from the per-run mean and is only comparable between arms
    at equal replicate counts.
    """
    per_run: list[float] = []
    pooled: set[str] = set()
    for draft_id, texts in findings_by_run:
        units = snapshot.for_draft(draft_id)
        hit: set[str] = set()
        for text in texts:
            hit |= matches.get(text, set())
        pooled |= hit
        value = severity_recall(hit, units)
        if value is not None:
            per_run.append(value)
    return per_run, severity_recall(pooled, snapshot.units)


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------


@dataclass
class ArmResult:
    """One system's runs, reduced to what the sink and the write-up need."""

    name: str
    runs: int
    findings_by_run: list[tuple[str, list[str]]] = field(default_factory=list)
    #: ``(draft_id, finding text, quote)`` per finding, in run order. The draft
    #: id is carried per finding rather than inferred from run order so that the
    #: detail dump can be re-scored later without reconstructing the schedule.
    quotes: list[tuple[str, str, str | None]] = field(default_factory=list)
    verified: list[bool] = field(default_factory=list)
    usages: list[Any] = field(default_factory=list)
    wall_clock: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    #: Offered quotes that ``draft_evidence_gate`` would exempt from being
    #: checked at all -- ``COMPARABILITY.md`` row A1. Reported beside every
    #: grounding rate, because a rate whose denominator includes free passes is
    #: not the rate it looks like.
    exempt: list[bool] = field(default_factory=list)
    #: Tool name -> call count. Empty for the DAG, which has no tool loop.
    tool_calls: dict[str, int] = field(default_factory=dict)

    @property
    def findings(self) -> int:
        return sum(len(texts) for _d, texts in self.findings_by_run)

    @property
    def offered(self) -> int:
        return sum(1 for _d, _t, q in self.quotes if q)

    @property
    def failed(self) -> int:
        """Offered quotes that did not verify.

        Only offered ones: a finding with no quote did not fail verification, it
        was never submitted to it, and counting it as a failure would make the
        unverified-quote rate a function of how often the model declines to
        quote rather than of how often its quotes are wrong.
        """
        return sum(1 for (_d, _t, q), ok in zip(self.quotes, self.verified) if q and not ok)

    @property
    def verified_findings(self) -> int:
        return sum(1 for ok in self.verified if ok)

    @property
    def unverified_quote_rate(self) -> float | None:
        """``None`` when no quote was offered: unmeasurable, which is not zero."""
        return self.failed / self.offered if self.offered else None


def agent_arm(
    *,
    model: Any,
    domain: Domain,
    draft_ids: Sequence[str],
    replicates: int,
    max_steps: int,
    counter: TokenCounter,
    guard: SpendGuard,
) -> ArmResult:
    """The unscoped single agent, on the Noesis-backed domain.

    The same composition ``BENCHMARKS.md`` §4.5 measured -- ``v2`` descriptions,
    the 32k ceiling, ``single_agent_v2_quote`` -- so that the only thing changed
    against that row is the adapter. Orchestration is deliberately not the arm
    here: §4.5 already settled that comparison, and the question this file
    exists for is agent-versus-DAG.
    """
    result = ArmResult(name="agent", runs=0)
    for draft_id in draft_ids:
        for rep in range(replicates):
            started = time.perf_counter()
            run: SingleAgentRun = single_agent_run(
                model=model,
                domain=domain,
                draft_id=draft_id,
                descriptions="v2",
                context_ceiling=AB_CEILING,
                max_steps=max_steps,
                counter=counter,
                system_prompt=SINGLE_AGENT_SYSTEM_QUOTE,
                run_id=f"h2h-agent-{draft_id}-r{rep}-{uuid.uuid4().hex[:6]}",
            )
            result.wall_clock.append(time.perf_counter() - started)
            result.runs += 1
            result.findings_by_run.append((draft_id, [text for text, _q in run.quote_pairs]))
            for text, quote in run.quote_pairs:
                result.quotes.append((draft_id, text, quote))
                result.verified.append(_agent_quote_ok(domain, draft_id, quote))
                result.exempt.append(bool(quote) and baseline.short_anchor_exempt(quote))
            result.usages.extend(step.usage for step in run.trace.steps)
            for step in run.trace.steps:
                for call in step.tool_calls:
                    name = getattr(call, "name", "?")
                    result.tool_calls[name] = result.tool_calls.get(name, 0) + 1
            print(
                f"  [h2h/agent] {draft_id} r{rep}: {len(run.quote_pairs)} finding(s), "
                f"{sum(1 for _t, q in run.quote_pairs if q)} quoted, "
                f"{result.wall_clock[-1]:.1f}s, ${guard.spent_usd:.4f}",
                flush=True,
            )
    return result


def _agent_quote_ok(domain: Domain, draft_id: str, quote: str | None) -> bool:
    """``anchor.verify``, with a missing quote counted as unverified.

    A finding with no quote is still a finding (the prompt says so) but it is
    not a *verified* one, and folding it in with the verified ones is how a
    per-verified-finding cost gets quietly cheaper than it is.
    """
    if not quote:
        return False
    try:
        return bool(domain.anchor.verify(draft_id, quote).verified)
    except ToolError:
        return False


def dag_arm(
    *,
    domain: Domain,
    draft_ids: Sequence[str],
    replicates: int,
    max_spend_usd: float | None,
) -> tuple[ArmResult, list[bool]]:
    """The 18-node DAG, live, once per manuscript per replicate.

    Returns the arm and a parallel list of "does this anchor also verify against
    the *agent's* haystack", which is the measurement of confound ``T1`` rather
    than an argument about it.
    """
    result = ArmResult(name="dag", runs=0)
    cross_haystack: list[bool] = []
    for draft_id in draft_ids:
        for rep in range(replicates):
            run = baseline.run_dag(draft_id, max_spend_usd=max_spend_usd)
            result.runs += 1
            result.wall_clock.append(run.wall_clock_s)
            result.findings_by_run.append((draft_id, [item.text for item in run.items]))
            result.usages.extend(run.usages)
            result.notes.extend(f"{draft_id} r{rep}: {note}" for note in run.notes)
            for item in run.items:
                quote = item.anchor_text or None
                result.quotes.append((draft_id, item.text, quote))
                # The DAG's native check: its own gate, against its own text.
                result.verified.append(
                    bool(quote) and baseline.verbatim_in(item.anchor_text, run.draft_content)
                )
                result.exempt.append(bool(quote) and baseline.short_anchor_exempt(quote))
                cross_haystack.append(_agent_quote_ok(domain, draft_id, quote))
            print(
                f"  [h2h/dag] {draft_id} r{rep}: {run.findings} finding(s) "
                f"({run.raw_task_count} before the evidence chain), {run.quoted} anchored, "
                f"{run.wall_clock_s:.1f}s",
                flush=True,
            )
    return result, cross_haystack


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def arm_metrics(
    arm: ArmResult,
    snapshot: labels_mod.LabelSnapshot,
    matches: dict[str, set[str]],
    *,
    pooled_replicates: int,
    draft_ids: Sequence[str],
) -> tuple[list[Metric], Any]:
    """Every published number for one arm, each with the ``n`` it was measured on.

    ``n`` is never the run count by default: a recall's ``n`` is runs, a
    quote rate's ``n`` is quotes, a per-finding cost's ``n`` is findings, and a
    per-verified-finding cost's ``n`` is the verified ones. Flattening them
    would make a ratio over 20 findings look as solid as one over 200.
    """
    per_run, _pooled_all = score_runs(arm.findings_by_run, snapshot, matches)
    matched_subset = _first_n_per_draft(arm.findings_by_run, draft_ids, pooled_replicates)
    _pr, pooled_matched = score_runs(matched_subset, snapshot, matches)

    cost = cost_from_usages(arm.usages)
    tokens = cost.input_tokens + cost.output_tokens
    findings = arm.findings
    verified = arm.verified_findings

    metrics = [
        Metric(
            "severity_weighted_recall_per_run_mean",
            statistics.fmean(per_run) if per_run else None,
            len(per_run),
        ),
        Metric(
            "severity_weighted_recall_per_run_stdev",
            statistics.stdev(per_run) if len(per_run) > 1 else None,
            len(per_run),
        ),
        Metric(
            f"severity_weighted_recall_pooled_r{pooled_replicates}",
            pooled_matched,
            snapshot.n,
        ),
        Metric("findings_total", float(findings), arm.runs),
        Metric(
            "findings_per_run_mean", findings / arm.runs if arm.runs else None, arm.runs
        ),
        Metric(
            "quote_carrying_rate", arm.offered / findings if findings else None, findings
        ),
        Metric("unverified_quote_rate", arm.unverified_quote_rate, arm.offered),
        Metric("verified_findings", float(verified), findings),
        Metric(
            "tokens_per_finding", tokens / findings if findings else None, findings, "tokens"
        ),
        Metric(
            "cost_per_finding",
            cost.total_usd / findings if findings else None,
            findings,
            "usd",
            cost.is_lower_bound,
        ),
        Metric(
            "tokens_per_verified_finding",
            tokens / verified if verified else None,
            verified,
            "tokens",
        ),
        Metric(
            "cost_per_verified_finding",
            cost.total_usd / verified if verified else None,
            verified,
            "usd",
            cost.is_lower_bound,
        ),
        Metric(
            "wall_clock_per_manuscript_mean",
            statistics.fmean(arm.wall_clock) if arm.wall_clock else None,
            len(arm.wall_clock),
            "s",
        ),
        Metric(
            "cache_hit_rate",
            cost.cached_input_tokens / cost.input_tokens if cost.input_tokens else None,
            cost.calls,
        ),
        Metric(
            "short_anchor_exempt_rate",
            sum(1 for e in arm.exempt if e) / arm.offered if arm.offered else None,
            arm.offered,
        ),
    ]
    total_calls = sum(arm.tool_calls.values())
    if total_calls:
        metrics.append(
            Metric(
                "lit_search_call_share",
                arm.tool_calls.get("lit.search", 0) / total_calls,
                total_calls,
            )
        )
    return metrics, cost


def _first_n_per_draft(
    findings_by_run: Sequence[tuple[str, Sequence[str]]],
    draft_ids: Sequence[str],
    limit: int,
) -> list[tuple[str, list[str]]]:
    """The first ``limit`` runs of each manuscript, in run order.

    Pooled recall rises with replicate count, so the two arms are pooled at the
    replicate count of the *smaller* one. Taking the first runs rather than the
    best is the only choice that does not select on the outcome.
    """
    seen: dict[str, int] = {}
    out: list[tuple[str, list[str]]] = []
    for draft_id, texts in findings_by_run:
        count = seen.get(draft_id, 0)
        if count >= limit:
            continue
        seen[draft_id] = count + 1
        out.append((draft_id, list(texts)))
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-5.2")
    parser.add_argument("--max-usd", type=float, default=8.00)
    parser.add_argument("--max-calls", type=int, default=4000)
    parser.add_argument("--max-completion-tokens", type=int, default=2000)
    parser.add_argument("--agent-replicates", type=int, default=4)
    parser.add_argument("--dag-replicates", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--drafts", nargs="*", default=None)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--dag-max-usd", type=float, default=4.00)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="scripted model for the agent arm; the DAG arm is skipped and said so",
    )
    parser.add_argument(
        "--detail-path",
        default=None,
        help=(
            "optional JSON dump of every finding, quote and verdict. Not written "
            "into eval/results by default: the sink holds the published numbers, "
            "and this is the working evidence behind them."
        ),
    )
    parser.add_argument(
        "--decisions-path",
        default=None,
        help=(
            f"where the matcher audit trail is appended. Defaults to "
            f"<results-dir>/{DECISIONS_NAME}.jsonl. Tracked, unlike --detail-path: "
            "it is the evidence behind every recall number in the sink."
        ),
    )
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args(argv)
    detail: list[dict[str, Any]] = []

    if not baseline.available():
        print(
            "NOESIS_PATH is unset or the checkout has no eval state fixtures. "
            "This benchmark is the one thing in the repo that cannot run without "
            "a Noesis checkout; nothing was measured.",
            file=sys.stderr,
        )
        return 2

    draft_ids = tuple(args.drafts or DEFAULT_DRAFT_IDS)
    counter = TokenCounter()
    guard = SpendGuard(max_usd=args.max_usd, max_calls=args.max_calls)
    domain = build_domain()
    snapshot = load_labels(draft_ids)
    identity = baseline.pipeline_identity()
    bundle_id = bundle_fingerprint(domain, draft_ids)
    not_measured: list[str] = []

    model: Any
    if args.dry_run:
        model = RehearsalModel()
    else:
        model = OpenAIModel(
            model=args.model,
            api_key=_read_api_key(args.api_key),
            guard=guard,
            max_completion_tokens=args.max_completion_tokens,
        )

    print(
        f"model={model.name} adapter={domain.name} labels={snapshot.snapshot_id} "
        f"n={snapshot.n} weight={snapshot.total_severity()} bundle={bundle_id} "
        f"pipeline={identity['noesis_pipeline_version'][:16]} "
        f"ceiling=${guard.max_usd:.2f}",
        flush=True,
    )

    print("\n== Agent arm ==", flush=True)
    agent = agent_arm(
        model=model,
        domain=domain,
        draft_ids=draft_ids,
        replicates=args.agent_replicates,
        max_steps=args.max_steps,
        counter=counter,
        guard=guard,
    )

    dag: ArmResult | None = None
    cross: list[bool] = []
    if args.dry_run:
        not_measured.append("DAG arm -- --dry-run cannot fake an 18-node live pipeline")
    else:
        print("\n== DAG arm ==", flush=True)
        dag, cross = dag_arm(
            domain=domain,
            draft_ids=draft_ids,
            replicates=args.dag_replicates,
            max_spend_usd=args.dag_max_usd,
        )

    pooled_reps = min(args.agent_replicates, args.dag_replicates if dag else args.agent_replicates)

    print("\n== Scoring ==", flush=True)
    match_stats: dict[str, int] = {}
    arms = [a for a in (agent, dag) if a is not None]
    all_texts = [t for arm in arms for _d, texts in arm.findings_by_run for t in texts]
    per_draft_matches: dict[str, set[str]] = {}
    decisions: list[dict] = []
    draft_of: dict[str, str] = {}
    arms_of: dict[str, set[str]] = {}
    for arm in arms:
        for d, run_texts in arm.findings_by_run:
            for t in run_texts:
                draft_of[t] = d
                arms_of.setdefault(t, set()).add(arm.name)
    for draft_id in draft_ids:
        texts = [
            t
            for arm in arms
            for d, run_texts in arm.findings_by_run
            if d == draft_id
            for t in run_texts
        ]
        per_draft_matches.update(
            match_findings(
                texts,
                snapshot.for_draft(draft_id),
                stats=match_stats,
                decisions=decisions,
            )
        )
    print(f"  matcher: {match_stats} over {len(all_texts)} finding(s)", flush=True)

    decisions_path = Path(args.decisions_path or Path(args.results_dir) / f"{DECISIONS_NAME}.jsonl")
    written = append_decisions(
        decisions_path,
        run_id=f"h2h-{snapshot.snapshot_id}-{'+'.join(a.name for a in arms)}",
        decisions=decisions,
        match_stats=match_stats,
        label_snapshot_id=snapshot.snapshot_id,
        draft_of=draft_of,
        arms_of={k: sorted(v) for k, v in arms_of.items()},
        note=(
            "written by the head-to-head run that appended the matching rows to "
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

    sink = ResultSink(Path(args.results_dir) / f"{SINK_NAME}.jsonl")
    matcher_note = (
        f"matcher=match_v1 cos>=0.55 embed=text-embedding-3-small confirm=gpt-5.2; "
        f"labels=atomize_reviews_v1 (model-segmented human reviews, not human-authored); "
        f"pooled at r={pooled_reps}"
    )

    for arm in arms:
        metrics, cost = arm_metrics(
            arm,
            snapshot,
            per_draft_matches,
            pooled_replicates=pooled_reps,
            draft_ids=draft_ids,
        )
        if arm.name == "dag" and cross:
            metrics.append(
                Metric(
                    "anchor_verified_on_agent_haystack",
                    sum(1 for ok in cross if ok) / len(cross) if cross else None,
                    len(cross),
                )
            )
        config = RunConfig(
            model_name=args.model,
            adapter_name="noesis" if arm.name == "agent" else "noesis_dag",
            thresholds=({"max_steps": float(args.max_steps)} if arm.name == "agent" else {}),
            context_ceiling=AB_CEILING if arm.name == "agent" else 0,
            prompt_version=(
                PROMPT_VERSION_QUOTE if arm.name == "agent" else DAG_PROMPT_VERSION
            ),
            label_snapshot_id=snapshot.snapshot_id,
            extra={
                "arm": f"headtohead_{arm.name}",
                "tokenizer": counter.backend,
                "dry_run": args.dry_run,
                "bundle_id": bundle_id,
                "matcher_prompt_version": "match_v1",
                "label_atomizer": "atomize_reviews_v1",
                "replicates": (
                    args.agent_replicates if arm.name == "agent" else args.dag_replicates
                ),
                **identity,
            },
        )
        record = RunRecord(
            run_id=f"h2h-{arm.name}-n{arm.runs}",
            config=config,
            metrics=tuple(metrics),
            cost=cost,
            notes=matcher_note + ("; " + "; ".join(arm.notes) if arm.notes else ""),
        )
        sink.append(record)
        print(f"\n-- {arm.name} ({record.config_hash}) --", flush=True)
        for metric in metrics:
            print(f"   {metric.name:44s} {metric.render()}")
        print(f"   {'cost':44s} {cost.render()}")
        if arm.tool_calls:
            print(f"   {'tool calls':44s} {dict(sorted(arm.tool_calls.items()))}")
        print("   per manuscript (findings / pooled recall over all its runs):")
        for draft_id in draft_ids:
            runs = [(d, t) for d, t in arm.findings_by_run if d == draft_id]
            _pr, pooled = score_runs(runs, snapshot, per_draft_matches)
            found = sum(len(t) for _d, t in runs)
            units = len(snapshot.for_draft(draft_id))
            print(
                f"     {draft_id:12s} n_runs={len(runs)} findings={found:4d} "
                f"pooled_recall={pooled if pooled is None else round(pooled, 4)} "
                f"(units={units})"
            )
        if args.detail_path:
            detail.append(
                {
                    "arm": arm.name,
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
                            "matched_units": sorted(per_draft_matches.get(text, set())),
                        }
                        for (draft, text, quote), ok, ex in zip(
                            arm.quotes, arm.verified, arm.exempt
                        )
                    ],
                    "tool_calls": arm.tool_calls,
                    "notes": arm.notes,
                }
            )

    if args.detail_path:
        Path(args.detail_path).write_text(json.dumps(detail, indent=1))
        print(f"\ndetail written to {args.detail_path}", flush=True)

    baseline.noesis_module_path()
    from app.core import llm_budget  # type: ignore[import-not-found]

    totals = llm_budget.totals()
    print(
        f"\nharness spend: ${guard.spent_usd:.4f} over {guard.calls} call(s)\n"
        f"noesis-side spend (DAG + matcher + label embeddings): "
        f"${totals['estimated_usd']:.4f} over {totals['calls']} call(s), "
        f"{totals['unpriced_calls']} unpriced",
        flush=True,
    )
    for line in not_measured:
        print(f"NOT MEASURED: {line}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
