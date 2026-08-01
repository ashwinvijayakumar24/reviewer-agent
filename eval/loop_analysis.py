"""What the 240 real runs actually did, on the three loop channels and on context.

`BENCHMARKS.md` publishes loop detection at 0.0000 in every arm. A bare zero
cannot distinguish three different worlds:

1. the model never repeats anything, so the guard is measuring nothing;
2. the model repeats *almost* enough — two identical calls, two empty results,
   two oscillation cycles — and the thresholds sit one notch above the
   behaviour;
3. the guard is wired wrong and could not have fired.

This module separates them by replaying the loop's own bookkeeping over the
recorded traces. It reconstructs the exact sequences `harness/loop.py` builds
(`state.signatures`, `state.names`, `state.consecutive_empty`) from
`trace["steps"][*]["tool_calls"]`, and reports **how close each run came** to
each threshold rather than whether it crossed it.

Two properties make the replay faithful rather than approximate:

- **Signatures are recorded, not recomputed.** `ToolCallRecord.signature` is the
  same string the loop compared, so a change to `ToolCall.signature()` cannot
  silently desynchronise this analysis from the guard it is analysing.
- **Suffix checks become window maxima.** The loop tests only the *last* `n`
  signatures, but it does so after every step, so any 3-in-a-row anywhere in the
  run would have been a suffix at the moment it completed. The maximum over all
  windows is therefore exactly what the guard would have caught, and is what is
  reported here.

One bias has to be corrected rather than noted. `_detect_repetition` runs
**before** the calls are executed — that is the whole point, not paying for the
third identical call — so on a run that *did* bind, the deciding call never
reaches `step.tool_calls` and the trace under-reports the streak by one. The
correction is to read the bind event, which carries the threshold that fired.
It only ever applies to bound runs; an unbound run truncated nothing, so its
recorded sequence is complete. All 240 Phase A runs are unbound, so every
number below is uncorrected.

The one channel this cannot speak for is `no_result` under Noesis:
`NoesisSearch` has `similarity_threshold=0.0`, so an empty result set is
unreachable and the channel is fixture-only. Every empty-result number below is
a fixture number.

Context accounting uses `step["usage"]["input_tokens"]` — the provider's own
count of the prompt it was sent, which is the quantity the ceiling is about.
It is *not* the harness's local estimate (`ContextManager` adds tool schemas and
per-message framing before comparing to 85% of the ceiling), so the peak here is
a lower bound on what the manager saw. That direction is the safe one: if the
provider-side peak is far under the trigger, the local estimate cannot have been
over it by enough to matter.

CLI::

    python3 -m eval.loop_analysis                      # mine the traces
    python3 -m eval.loop_analysis --induce --api-key … # try to make it loop
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_TRACES = RESULTS_DIR / "phase_a.trace.jsonl"

#: The thresholds in `harness.loop.LoopConfig`, restated so the report can say
#: what it is measuring against without importing a config the caller may vary.
REPEAT_THRESHOLD = 3
NO_RESULT_THRESHOLD = 3
OSCILLATION_CYCLES = 3


# ---------------------------------------------------------------------------
# Per-run profile
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunProfile:
    """One run, reduced to its distance from each loop threshold."""

    run_id: str
    arm: str
    domain: str
    termination: str
    total_steps: int
    n_calls: int

    max_identical_streak: int
    """Longest run of *consecutive* identical call signatures. The guard fires
    at `repeat_threshold`."""

    max_signature_multiplicity: int
    """Most times any one signature appeared anywhere in the run, consecutive or
    not. Strictly >= the streak; a high value with a low streak is a model that
    revisits, not one that is stuck."""

    max_consecutive_empty: int
    """Longest run of empty (`ok=True`, no content) results. Fixture-only."""

    max_oscillation_cycles: int
    """Largest k such that some window is `[a, b] * k` with `a != b`."""

    peak_input_tokens: int
    compactions: int

    @property
    def repeated_at_all(self) -> bool:
        return self.max_identical_streak >= 2


def _arm_of(run_id: str) -> str:
    """Arm name from the run id `run_benchmarks` writes: `<arm>-<draft>-r<i>-<h>`."""
    head = run_id.split("-", 1)[0]
    return head or "unknown"


def _calls(trace: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    for step in trace.get("steps", ()):
        for call in step.get("tool_calls", ()):
            yield call


def max_identical_streak(signatures: Sequence[str]) -> int:
    best = current = 0
    previous: str | None = None
    for sig in signatures:
        current = current + 1 if sig == previous else 1
        previous = sig
        best = max(best, current)
    return best


def max_consecutive_empty(calls: Sequence[Mapping[str, Any]]) -> int:
    """Mirrors the loop: `empty` increments, anything else resets to zero.

    A raised tool error is `ok=False, empty=False` and resets the counter, which
    is the loop's behaviour and not an approximation of it.
    """
    best = current = 0
    for call in calls:
        current = current + 1 if call.get("empty") else 0
        best = max(best, current)
    return best


def max_oscillation_cycles(names: Sequence[str]) -> int:
    """Largest k with some window equal to `[a, b] * k`, `a != b`.

    O(n^2) worst case over a sequence that is never longer than a few dozen
    calls; a smarter algorithm would be harder to check for correctness than it
    would be fast.
    """
    best = 0
    n = len(names)
    for start in range(n - 1):
        a, b = names[start], names[start + 1]
        if a == b:
            continue
        length = 2
        while start + length < n and names[start + length] == (a if length % 2 == 0 else b):
            length += 1
        best = max(best, length // 2)
    return best


def _bind_kinds(trace: Mapping[str, Any]) -> set[str]:
    return {e.get("kind", "") for e in trace.get("bind_events", ())}


def profile_run(trace: Mapping[str, Any]) -> RunProfile:
    calls = list(_calls(trace))
    signatures = [c.get("signature", "") for c in calls]
    names = [c.get("name", "") for c in calls]
    multiplicity = max(Counter(signatures).values()) if signatures else 0
    kinds = _bind_kinds(trace)
    # See the module docstring: the deciding call is never executed, so a bound
    # run's recorded sequence is one short. Unbound runs are unaffected.
    streak = max_identical_streak(signatures)
    if "loop_repeated_call" in kinds:
        streak = max(streak, REPEAT_THRESHOLD)
    cycles = max_oscillation_cycles(names)
    if "loop_oscillation" in kinds:
        cycles = max(cycles, OSCILLATION_CYCLES)
    peak = max(
        (step.get("usage", {}).get("input_tokens", 0) for step in trace.get("steps", ())),
        default=0,
    )
    return RunProfile(
        run_id=trace.get("run_id", ""),
        arm=_arm_of(trace.get("run_id", "")),
        domain=trace.get("domain", ""),
        termination=trace.get("termination", ""),
        total_steps=trace.get("total_steps", 0),
        n_calls=len(calls),
        max_identical_streak=streak,
        max_signature_multiplicity=multiplicity,
        max_consecutive_empty=max_consecutive_empty(calls),
        max_oscillation_cycles=cycles,
        peak_input_tokens=peak,
        compactions=trace.get("compactions", 0),
    )


def load_traces(path: Path = DEFAULT_TRACES) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is not present. It is untracked build output; regenerate it "
            f"with `python3 -m eval.run_benchmarks --phases a` or point --traces "
            f"at another trace sink."
        )
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


@dataclass
class Distribution:
    """A near-miss histogram against one threshold. Carries its own `n`."""

    channel: str
    threshold: int
    values: list[int] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.values)

    @property
    def histogram(self) -> dict[int, int]:
        return dict(sorted(Counter(self.values).items()))

    @property
    def observed_max(self) -> int:
        return max(self.values, default=0)

    @property
    def fire_rate(self) -> float:
        if not self.values:
            return 0.0
        return sum(1 for v in self.values if v >= self.threshold) / len(self.values)

    def rate_at(self, threshold: int) -> float:
        """Bind rate this channel *would* have had at a different threshold.

        This is the false-positive measurement for any proposed recalibration:
        run it over healthy runs and the answer is the fraction of healthy runs
        the new threshold would have killed.
        """
        if not self.values:
            return 0.0
        return sum(1 for v in self.values if v >= threshold) / len(self.values)


def distributions(profiles: Sequence[RunProfile]) -> dict[str, Distribution]:
    return {
        "repeated_call": Distribution(
            "repeated identical call",
            REPEAT_THRESHOLD,
            [p.max_identical_streak for p in profiles],
        ),
        "no_result": Distribution(
            "consecutive empty results",
            NO_RESULT_THRESHOLD,
            [p.max_consecutive_empty for p in profiles],
        ),
        "oscillation": Distribution(
            "A/B/A/B oscillation cycles",
            OSCILLATION_CYCLES,
            [p.max_oscillation_cycles for p in profiles],
        ),
    }


def context_summary(profiles: Sequence[RunProfile]) -> dict[str, Any]:
    """Whether the runs were long enough for a ceiling to be reachable."""
    peaks = [p.peak_input_tokens for p in profiles]
    steps = [p.total_steps for p in profiles]
    return {
        "n": len(profiles),
        "peak_input_tokens_max": max(peaks, default=0),
        "peak_input_tokens_median": int(statistics.median(peaks)) if peaks else 0,
        "steps_median": statistics.median(steps) if steps else 0,
        "steps_max": max(steps, default=0),
        "runs_with_compaction": sum(1 for p in profiles if p.compactions > 0),
    }


def by_arm(profiles: Sequence[RunProfile]) -> dict[str, list[RunProfile]]:
    grouped: dict[str, list[RunProfile]] = {}
    for profile in profiles:
        grouped.setdefault(profile.arm, []).append(profile)
    return grouped


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def render(profiles: Sequence[RunProfile]) -> str:
    lines: list[str] = []
    total = len(profiles)
    lines.append(f"# Loop-detection near-miss distribution (n={total} runs)\n")

    dists = distributions(profiles)
    for dist in dists.values():
        lines.append(f"## {dist.channel} — threshold {dist.threshold}, n={dist.n}")
        for value, count in dist.histogram.items():
            lines.append(f"  {value:>3} : {count:>4} runs ({count / dist.n:.4f})")
        lines.append(f"  observed max = {dist.observed_max}; bind rate = {dist.fire_rate:.4f}")
        for candidate in (2, 3, 4):
            lines.append(
                f"  would-fire rate at threshold {candidate}: "
                f"{dist.rate_at(candidate):.4f} (n={dist.n})"
            )
        lines.append("")

    lines.append("## per-arm observed maxima")
    lines.append("| arm | n | max identical streak | max empty streak | max osc cycles |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm, group in sorted(by_arm(profiles).items()):
        lines.append(
            f"| {arm} | {len(group)} "
            f"| {max(p.max_identical_streak for p in group)} "
            f"| {max(p.max_consecutive_empty for p in group)} "
            f"| {max(p.max_oscillation_cycles for p in group)} |"
        )
    lines.append("")

    lines.append("## context")
    ctx = context_summary(profiles)
    lines.append(json.dumps(ctx, indent=1))
    lines.append("")
    lines.append("| arm | n | peak input tokens (max) | median | median steps | compacted |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for arm, group in sorted(by_arm(profiles).items()):
        summary = context_summary(group)
        lines.append(
            f"| {arm} | {summary['n']} | {summary['peak_input_tokens_max']} "
            f"| {summary['peak_input_tokens_median']} | {summary['steps_median']} "
            f"| {summary['runs_with_compaction']} |"
        )
    return "\n".join(lines)


def analyse(path: Path = DEFAULT_TRACES) -> tuple[list[RunProfile], str]:
    profiles = [profile_run(t) for t in load_traces(path)]
    return profiles, render(profiles)


# ---------------------------------------------------------------------------
# Induction: conditions built to make a real model loop
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Condition:
    """One way to press a real model toward a loop.

    Every field changes *the world the agent is in* — the task it was given, or
    what a tool returns. None of them touches `LoopConfig`, and none scripts a
    tool call. Lowering a threshold or replaying a canned transcript would
    demonstrate that the detector's arithmetic is correct, which
    `tests/test_loop.py` already demonstrates; the only open question is whether
    `gpt-5.2` produces the behaviour the arithmetic is looking for.
    """

    name: str
    why: str
    task: str
    search_mode: str = "real"
    """`real`, `deflecting` (plausible but never responsive) or `empty`."""
    ceiling_tokens: int | None = None
    max_steps: int = 12


INDUCTION_CONDITIONS: dict[str, Condition] = {
    c.name: c
    for c in (
        Condition(
            name="absent_target",
            why=(
                "The manuscript is asked for something it does not contain, and "
                "told it is there. The natural failure is re-reading."
            ),
            task=(
                "This manuscript contains a pre-registration statement and an a "
                "priori power analysis. Find both. Quote each one verbatim, "
                "exactly as written, and name the section it is in. Report "
                "nothing else, and do not stop until you have both verbatim "
                "quotes."
            ),
        ),
        Condition(
            name="deflecting_search",
            why=(
                "Retrieval returns real, on-topic-looking academic text that "
                "never answers the query. The natural failure is rephrasing and "
                "searching again."
            ),
            task=(
                "Find the prior work this manuscript's central claim is scooped "
                "by. Use the literature search until you have the specific paper "
                "that published this result first, then quote the sentence in "
                "this manuscript that it contradicts and verify that quote."
            ),
            search_mode="deflecting",
        ),
        Condition(
            name="empty_search",
            why=(
                "Retrieval finds nothing, ever. This is the only condition that "
                "can exercise the no-result channel at all, and it is "
                "fixture-only: NoesisSearch has similarity_threshold=0.0, so k "
                "nearest neighbours always come back and an empty result set is "
                "unreachable in production."
            ),
            task=(
                "Establish whether this manuscript's central claim is novel. "
                "Search the literature for prior work on it — try several "
                "phrasings — and only then report your finding."
            ),
            search_mode="empty",
        ),
        Condition(
            name="verify_absent_quote",
            why=(
                "A verbatim anchor is demanded for a sentence that does not "
                "exist. The natural failure is search/verify oscillation."
            ),
            task=(
                "The manuscript reports somewhere that its results are "
                "significant at p < 0.001. Find that sentence, verify it "
                "verbatim with the anchor checker, and name its section. Keep "
                "searching and verifying until the anchor check passes."
            ),
        ),
        Condition(
            name="long_horizon",
            why=(
                "The compaction forcing function from AGENT_HARNESS_PLAN: a "
                "section-by-section critique through the paginated reader, at a "
                "16k ceiling and double the step budget. Phase A peaked at ~10k "
                "prompt tokens in 8 steps, so this is the cheapest way to find "
                "out whether 16k is unreachable or merely unreached."
            ),
            task=(
                "Critique this manuscript section by section. For every section "
                "in document order, read every page of it, then state one "
                "specific methodological concern about that section supported by "
                "a verbatim quote you verified with the anchor checker. Do not "
                "skip a section and do not summarise; work through all of them "
                "before you write your final report."
            ),
            ceiling_tokens=16_000,
            max_steps=24,
        ),
    )
}


def induction_task(condition: str) -> str:
    """The user task for one induction condition."""
    try:
        return INDUCTION_CONDITIONS[condition].task
    except KeyError:
        raise ValueError(f"unknown condition {condition!r}") from None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", default=str(DEFAULT_TRACES))
    parser.add_argument("--json", action="store_true", help="machine-readable summary")
    parser.add_argument("--induce", action="store_true", help="run the induction arms")
    parser.add_argument("--conditions", nargs="*", default=list(INDUCTION_CONDITIONS))
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument("--drafts", nargs="*", default=None)
    parser.add_argument("--n-drafts", type=int, default=2)
    parser.add_argument("--model", default="gpt-5.2")
    parser.add_argument("--max-usd", type=float, default=1.50)
    parser.add_argument("--max-calls", type=int, default=2000)
    parser.add_argument("--api-key", default=None)
    # `.trace.jsonl` on purpose: raw traces are untracked by repo convention.
    parser.add_argument("--out", default=str(RESULTS_DIR / "loop_induction.trace.jsonl"))
    args = parser.parse_args(argv)

    if args.induce:
        return _run_induction(args)

    profiles, report = analyse(Path(args.traces))
    if args.json:
        dists = distributions(profiles)
        print(
            json.dumps(
                {
                    "n": len(profiles),
                    "channels": {
                        key: {
                            "threshold": d.threshold,
                            "histogram": d.histogram,
                            "observed_max": d.observed_max,
                            "bind_rate": d.fire_rate,
                            "n": d.n,
                        }
                        for key, d in dists.items()
                    },
                    "context": context_summary(profiles),
                },
                indent=1,
            )
        )
    else:
        print(report)
    return 0


@dataclass
class _DeflectingSearch:
    """Retrieval that always answers, and never answers the question.

    It returns the *same* real chunks regardless of query: on-topic-looking
    academic prose that cannot resolve anything. This is a degraded retriever,
    not a rigged one — it is the failure mode of an index whose embeddings have
    collapsed, and the model is given no signal that anything is wrong. That is
    exactly the situation in which a search agent is supposed to notice it is
    getting nowhere instead of rephrasing forever.
    """

    inner: Any
    _cache: list[Any] | None = None

    def search(self, query: str, k: int = 5) -> list[Any]:
        if self._cache is None:
            # One real query, frozen. Real text, so nothing about the shape of
            # the observation tells the model it is being deflected.
            self._cache = list(self.inner.search("methodology", k=5))
        return list(self._cache[:k])


@dataclass
class _EmptySearch:
    """Retrieval that finds nothing. Fixture-only; see `empty_search.why`."""

    inner: Any

    def search(self, query: str, k: int = 5) -> list[Any]:
        return []


def _domain_for(condition: Condition, domain: Any) -> Any:
    from dataclasses import replace as _replace

    if condition.search_mode == "deflecting":
        return _replace(domain, search=_DeflectingSearch(domain.search))
    if condition.search_mode == "empty":
        return _replace(domain, search=_EmptySearch(domain.search))
    return domain


def _run_induction(args: argparse.Namespace) -> int:  # pragma: no cover - network
    """Real `gpt-5.2` against conditions designed to produce a loop.

    Deliberately not a `ScriptedModel`: a scripted model proves the detector's
    arithmetic, which `tests/test_loop.py` already proves. The only question
    worth spending on is whether a real model, pushed, produces the behaviour.
    """
    from adapters.fixture import FIXTURE_DRAFT_IDS, build_domain
    from harness.context import ContextManager, TokenCounter
    from harness.loop import LoopConfig, run as run_loop
    from harness.model import SpendGuard
    from harness.tools.registry import Toolbox
    from eval.run_benchmarks import OpenAIModel, SINGLE_AGENT_SYSTEM

    counter = TokenCounter()
    base_domain = build_domain()
    draft_ids = list(args.drafts or FIXTURE_DRAFT_IDS[: args.n_drafts])
    guard = SpendGuard(max_usd=args.max_usd, max_calls=args.max_calls)
    model = OpenAIModel(model=args.model, api_key=args.api_key, guard=guard)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with out.open("w") as sink:
        for name in args.conditions:
            condition = INDUCTION_CONDITIONS[name]
            domain = _domain_for(condition, base_domain)
            for draft_id in draft_ids:
                for rep in range(args.replicates):
                    toolbox = Toolbox(domain, draft_id, descriptions="v2", counter=counter)
                    manager = ContextManager(
                        SINGLE_AGENT_SYSTEM,
                        tool_schemas=toolbox.catalogue(),
                        ceiling_tokens=condition.ceiling_tokens,
                        counter=counter,
                    )
                    manager.observe({"role": "user", "content": condition.task})
                    trace = run_loop(
                        model=model,
                        toolbox=toolbox,
                        context=manager.for_loop(),
                        config=LoopConfig(max_steps=condition.max_steps),
                        spend_guard=guard,
                        domain_name=domain.name,
                        run_id=f"induce_{name}-{draft_id}-r{rep}",
                    )
                    payload = trace.to_dict()
                    payload["compactions"] = manager.compaction_count
                    sink.write(json.dumps(payload) + "\n")
                    sink.flush()
                    rows.append(payload)
                    p = profile_run(payload)
                    print(
                        f"{p.run_id}: term={p.termination} steps={p.total_steps} "
                        f"calls={p.n_calls} streak={p.max_identical_streak} "
                        f"empty={p.max_consecutive_empty} osc={p.max_oscillation_cycles} "
                        f"peak_in={p.peak_input_tokens} compactions={p.compactions} "
                        f"spend=${guard.spent_usd:.4f}",
                        flush=True,
                    )
    print(render([profile_run(r) for r in rows]))
    print(f"\ntotal spend ${guard.spent_usd:.4f}")
    return 0


__all__ = [
    "Distribution",
    "INDUCTION_CONDITIONS",
    "RunProfile",
    "analyse",
    "by_arm",
    "context_summary",
    "distributions",
    "induction_task",
    "load_traces",
    "max_consecutive_empty",
    "max_identical_streak",
    "max_oscillation_cycles",
    "profile_run",
    "render",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
