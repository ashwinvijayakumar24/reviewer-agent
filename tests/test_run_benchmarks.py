"""Tests for the measurement harness itself.

A benchmark runner that is only exercised by the paid run is a benchmark runner
whose bugs are discovered at $14 a time. Everything here runs offline against
the fixture domain and the scripted models, and it covers the two things that
actually cost money when they are wrong: the provider translation layer, and the
spend ceiling.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from adapters.fixture import FIXTURE_DRAFT_IDS, build_domain
from eval import run_benchmarks as rb
from eval.report import Metric, MissingSampleSize, ResultSink
from harness.model import BudgetExceeded, ScriptedModel, SpendGuard, ToolCall, Usage
from harness.ports import ToolError
from harness.trace import BindKind, TerminationReason

DRAFT = FIXTURE_DRAFT_IDS[0]


@pytest.fixture(scope="module")
def domain():
    return build_domain()


# ---------------------------------------------------------------------------
# Provider translation -- the layer that turns a 400 into a wasted run
# ---------------------------------------------------------------------------


def test_dotted_tool_names_are_transliterated_for_the_wire():
    """OpenAI rejects ``^[a-zA-Z0-9_-]+$`` violations before spending a token."""
    assert rb._wire_name("lit.search") == "lit__search"
    assert rb._wire_name("draft.get_section") == "draft__get_section"
    assert rb._harness_name("lit__search") == "lit.search"


def test_wire_name_round_trips_every_real_tool(domain):
    from harness.tools.registry import Toolbox

    for schema in Toolbox(domain, DRAFT).catalogue():
        name = schema["function"]["name"]
        wire = rb._wire_name(name)
        assert wire.replace("_", "").replace("-", "").isalnum()
        assert rb._harness_name(wire) == name


def test_unknown_tool_name_is_not_repaired():
    """A hallucinated name must reach the validator verbatim.

    Repairing it here would hide the schema-adherence failure that the
    error-recovery measurement exists to observe.
    """
    assert rb._harness_name("totally_made_up") == "totally_made_up"


def test_assistant_tool_calls_are_translated_to_provider_shape():
    out = rb._to_openai_messages(
        [
            {"role": "system", "content": "s"},
            {
                "role": "assistant",
                "content": "thinking",
                "tool_calls": [{"name": "lit.search", "arguments": {"query": "x"}, "call_id": "a1"}],
            },
            {"role": "tool", "name": "lit.search", "tool_call_id": "a1", "content": "hit"},
        ]
    )
    assistant = out[1]
    assert assistant["tool_calls"][0]["id"] == "a1"
    assert assistant["tool_calls"][0]["function"]["name"] == "lit__search"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"query": "x"}
    assert out[2] == {"role": "tool", "tool_call_id": "a1", "content": "hit"}


def test_orphan_tool_call_loses_its_call_not_its_text():
    """Compaction can evict a tool result and leave the assistant turn behind.

    The provider 400s on that shape mid-run, after the expensive turns are
    already paid for. The turn keeps its text and drops the dangling call.
    """
    out = rb._to_openai_messages(
        [
            {
                "role": "assistant",
                "content": "I looked it up.",
                "tool_calls": [{"name": "lit.search", "arguments": {}, "call_id": "gone"}],
            }
        ]
    )
    assert out == [{"role": "assistant", "content": "I looked it up."}]


def test_orphan_tool_result_is_rerolled_not_dropped():
    out = rb._to_openai_messages(
        [{"role": "tool", "name": "lit.search", "tool_call_id": "gone", "content": "evidence"}]
    )
    assert len(out) == 1
    assert out[0]["role"] == "user"
    assert "evidence" in out[0]["content"]


def test_assistant_with_neither_text_nor_surviving_call_is_dropped():
    out = rb._to_openai_messages(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"name": "lit.search", "arguments": {}, "call_id": "gone"}],
            }
        ]
    )
    assert out == []


def test_malformed_arguments_survive_as_a_dict_the_validator_can_reject():
    raw = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="c1",
                            function=SimpleNamespace(name="lit__search", arguments="{not json"),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=None,
    )
    response = rb._from_openai_response(raw, "gpt-5.2")
    assert response.tool_calls[0].name == "lit.search"
    assert isinstance(response.tool_calls[0].arguments, dict)


# ---------------------------------------------------------------------------
# Pricing -- every wrong answer here is wrong in dollars
# ---------------------------------------------------------------------------


def test_cached_input_is_priced_at_the_cache_rate_not_the_input_rate():
    usage = SimpleNamespace(
        prompt_tokens=1_000_000,
        completion_tokens=0,
        prompt_tokens_details=SimpleNamespace(cached_tokens=1_000_000),
    )
    priced = rb._price_call("gpt-5.2", usage)
    assert priced.priced is True
    assert priced.cost_usd == pytest.approx(rb.GPT52_PRICE[2], rel=1e-9)


def test_uncached_input_and_output_use_their_own_rates():
    usage = SimpleNamespace(
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
    )
    priced = rb._price_call("gpt-5.2", usage)
    assert priced.cost_usd == pytest.approx(rb.GPT52_PRICE[0] + rb.GPT52_PRICE[1], rel=1e-9)


def test_an_unknown_model_is_unpriced_and_never_guessed():
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=10, prompt_tokens_details=None)
    priced = rb._price_call("some-model-that-does-not-exist", usage)
    assert priced.priced is False
    assert priced.cost_usd == 0.0


def test_a_missing_usage_block_is_unpriced():
    assert rb._price_call("gpt-5.2", None).priced is False


def test_unpriced_calls_make_the_cost_a_lower_bound():
    from eval.report import cost_from_usages

    cost = cost_from_usages([Usage(cost_usd=1.0), Usage(priced=False)])
    assert cost.is_lower_bound
    assert cost.render().startswith(">=")


# ---------------------------------------------------------------------------
# The ceiling -- it raises, it does not truncate
# ---------------------------------------------------------------------------


class _FakeCompletions:
    def __init__(self, usage, *, never_stops=False):
        self._usage = usage
        self._never_stops = never_stops
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        assert "max_completion_tokens" in kwargs, "gpt-5.2 rejects max_tokens"
        assert "max_tokens" not in kwargs
        assert "temperature" not in kwargs, "temperature is stripped for gpt-5.2*"
        tool_calls = None
        if self._never_stops:
            tool_calls = [
                SimpleNamespace(
                    id=f"c{self.calls}",
                    function=SimpleNamespace(name="draft__list_sections", arguments="{}"),
                )
            ]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="FINDING: x", tool_calls=tool_calls),
                    finish_reason="tool_calls" if tool_calls else "stop",
                )
            ],
            usage=self._usage,
        )


class _FakeClient:
    def __init__(self, usage, *, never_stops=False):
        self.chat = SimpleNamespace(
            completions=_FakeCompletions(usage, never_stops=never_stops)
        )


def _fake_model(guard, *, prompt=1_000_000, completion=0, never_stops=False):
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
    )
    return rb.OpenAIModel(
        api_key="unused", guard=guard, client=_FakeClient(usage, never_stops=never_stops)
    )


def test_the_ceiling_raises_rather_than_truncating():
    guard = SpendGuard(max_usd=2.0)
    model = _fake_model(guard)
    model.complete([{"role": "user", "content": "hi"}], [])
    assert guard.spent_usd == pytest.approx(rb.GPT52_PRICE[0])
    with pytest.raises(BudgetExceeded):
        for _ in range(10):
            model.complete([{"role": "user", "content": "hi"}], [])


def test_the_ceiling_is_checked_before_the_request_not_after():
    """Checking after would overspend by one call at the boundary."""
    guard = SpendGuard(max_usd=0.0)
    model = _fake_model(guard)
    with pytest.raises(BudgetExceeded):
        model.complete([{"role": "user", "content": "hi"}], [])
    assert model._client.chat.completions.calls == 0


def test_a_blown_ceiling_terminates_the_run_and_keeps_the_partial_trace(domain):
    """``harness.loop.run`` catches ``BudgetExceeded``; the evidence survives."""
    guard = SpendGuard(max_usd=1.0)
    model = _fake_model(guard, prompt=400_000, never_stops=True)
    run = rb.single_agent_run(
        model=model, domain=domain, draft_id=DRAFT, per_run_usd=100.0, max_steps=12
    )
    assert run.trace.termination is TerminationReason.SPEND_BUDGET
    assert run.trace.bound(BindKind.SPEND_GUARD)
    assert run.trace.steps, "the partial trace is the reason this is caught at all"


# ---------------------------------------------------------------------------
# Fault injection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("port", rb.BREAKABLE)
def test_each_breakable_port_raises_a_tool_error(domain, port):
    broken = rb.build_faulty_domain(domain, port)
    assert broken.name.endswith(f"broken:{port}")
    with pytest.raises(ToolError):
        if port == "search":
            broken.search.search("x")
        elif port == "draft":
            broken.draft.get_section(DRAFT, broken.draft.list_sections(DRAFT)[0])
        elif port == "anchor":
            broken.anchor.verify(DRAFT, "x")
        else:
            broken.citation.check("claim", "ref")


def test_breaking_the_draft_port_leaves_structure_readable(domain):
    """Otherwise the run dies in setup and measures the harness, not recovery."""
    broken = rb.build_faulty_domain(domain, "draft")
    assert broken.draft.list_sections(DRAFT)
    assert broken.draft.profile(DRAFT).title


def test_an_unknown_port_name_is_refused(domain):
    with pytest.raises(ValueError):
        rb.build_faulty_domain(domain, "artifacts")


def test_a_broken_tool_is_observed_binding_on_the_real_loop(domain):
    """The bind event is the evidence; without it there is no capability claim."""
    broken = rb.build_faulty_domain(domain, "search")
    model = ScriptedModel(
        [
            rb.ModelResponse(
                tool_calls=(ToolCall("lit.search", {"query": "x"}, "c1"),),
                finish_reason="tool_calls",
            ),
            rb.ModelResponse(text="FINDING: recovered without the corpus", finish_reason="stop"),
        ]
    )
    run = rb.single_agent_run(model=model, domain=broken, draft_id=DRAFT, broken_port="search")
    assert run.trace.bound(BindKind.ERROR_RECOVERY)
    assert run.trace.bound(BindKind.NON_RETRYABLE_TOOL)
    assert run.findings == ("recovered without the corpus",)


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


def test_findings_are_collected_from_every_turn_not_only_the_last(domain):
    model = ScriptedModel(
        [
            rb.ModelResponse(
                text="FINDING: early one",
                tool_calls=(ToolCall("draft.list_sections", {}, "c1"),),
                finish_reason="tool_calls",
            ),
            rb.ModelResponse(text="FINDING: late one", finish_reason="stop"),
        ]
    )
    run = rb.single_agent_run(model=model, domain=domain, draft_id=DRAFT)
    assert run.findings == ("early one", "late one")


def test_a_restated_finding_counts_once(domain):
    model = ScriptedModel(
        [
            rb.ModelResponse(
                text="FINDING: same",
                tool_calls=(ToolCall("draft.list_sections", {}, "c1"),),
                finish_reason="tool_calls",
            ),
            rb.ModelResponse(text="FINDING: same\nFINDING: other", finish_reason="stop"),
        ]
    )
    run = rb.single_agent_run(model=model, domain=domain, draft_id=DRAFT)
    assert run.findings == ("same", "other")


def test_no_findings_sentinel_yields_nothing(domain):
    model = ScriptedModel([rb.ModelResponse(text="NO FINDINGS", finish_reason="stop")])
    run = rb.single_agent_run(model=model, domain=domain, draft_id=DRAFT)
    assert run.findings == ()
    assert run.completed


# ---------------------------------------------------------------------------
# Config identity -- the guard against differencing two different corpora
# ---------------------------------------------------------------------------


def test_the_bundle_fingerprint_is_stable_across_processes(domain):
    a = rb.bundle_fingerprint(domain, FIXTURE_DRAFT_IDS)
    b = rb.bundle_fingerprint(build_domain(), list(reversed(FIXTURE_DRAFT_IDS)))
    assert a == b


def test_a_label_derived_profile_field_changes_the_fingerprint(domain):
    """The exact defect this exists to catch.

    ``review_unit_count`` once leaked the ground-truth label count into the
    profile the agent reads. Removing it changed what the agent saw without
    changing a byte on disk, so a fingerprint over ``fixtures/`` would have let
    pre-fix and post-fix runs share a config hash.
    """
    from dataclasses import replace as dc_replace

    class _Leaky:
        def __init__(self, inner):
            self.inner = inner

        def profile(self, draft_id):
            profile = self.inner.profile(draft_id)
            return dc_replace(profile, extra={**profile.extra, "review_unit_count": 79})

        def list_sections(self, draft_id):
            return self.inner.list_sections(draft_id)

        def get_section(self, draft_id, title, page=1):
            return self.inner.get_section(draft_id, title, page)

    leaky = dc_replace(domain, draft=_Leaky(domain.draft))
    assert rb.bundle_fingerprint(leaky, FIXTURE_DRAFT_IDS) != rb.bundle_fingerprint(
        domain, FIXTURE_DRAFT_IDS
    )


def test_the_bundle_id_reaches_the_config_hash(tmp_path, domain):
    session = _session(tmp_path, domain)
    base = session.config(context_ceiling=32_000, arm="x").config_hash
    session.bundle_id = "a-different-bundle"
    assert session.config(context_ceiling=32_000, arm="x").config_hash != base


def test_two_ceilings_are_two_config_hashes(tmp_path, domain):
    session = _session(tmp_path, domain)
    a = session.config(context_ceiling=16_000, arm="ceiling_16000").config_hash
    b = session.config(context_ceiling=32_000, arm="ceiling_32000").config_hash
    assert a != b


def test_the_two_description_versions_are_two_config_hashes(tmp_path, domain):
    session = _session(tmp_path, domain)
    a = session.config(context_ceiling=32_000, arm="ab", descriptions="v1").config_hash
    b = session.config(context_ceiling=32_000, arm="ab", descriptions="v2").config_hash
    assert a != b


# ---------------------------------------------------------------------------
# The quality proxy
# ---------------------------------------------------------------------------


def test_the_overlap_proxy_reports_against_the_label_count(domain):
    units = [SimpleNamespace(text="the baseline comparison omits stronger recent methods")]
    metric = rb.label_overlap_proxy(
        ["the baseline comparison omits stronger recent methods entirely"], units
    )
    assert metric.n == 1
    assert metric.value == 1.0


def test_the_overlap_proxy_misses_a_paraphrase_as_documented():
    units = [SimpleNamespace(text="the baseline comparison omits stronger recent methods")]
    metric = rb.label_overlap_proxy(["prior art selection appears cherry-picked"], units)
    assert metric.value == 0.0


def test_the_overlap_proxy_reports_no_data_rather_than_zero_on_no_labels():
    metric = rb.label_overlap_proxy(["anything"], [])
    assert metric.value is None and metric.n == 0


def test_semantic_recall_is_published_as_unknown_not_as_the_proxy(domain, tmp_path):
    session = _session(tmp_path, domain)
    model = ScriptedModel([rb.ModelResponse(text="FINDING: a", finish_reason="stop")])
    run = rb.single_agent_run(model=model, domain=domain, draft_id=DRAFT)
    metrics = {m.name: m for m in rb.arm_metrics([run], session.snapshot)}
    assert metrics["recall_at_k_semantic"].value is None
    assert metrics["recall_at_k_semantic"].n == session.snapshot.n


# ---------------------------------------------------------------------------
# Metrics and sinks
# ---------------------------------------------------------------------------


def _session(tmp_path, domain):
    snapshot = rb.load_fixture_labels(FIXTURE_DRAFT_IDS)
    return rb.Session(
        model=rb.RehearsalModel(),
        guard=SpendGuard(max_usd=1.0),
        counter=rb.TokenCounter(),
        snapshot=snapshot,
        domain=domain,
        results_dir=tmp_path,
        label_snapshot_id=snapshot.snapshot_id,
        bundle_id=rb.bundle_fingerprint(domain, FIXTURE_DRAFT_IDS),
        dry_run=True,
        replicates=1,
        max_steps=12,
        drafts=tuple(FIXTURE_DRAFT_IDS),
    )


def test_every_published_metric_carries_an_n(tmp_path, domain):
    session = _session(tmp_path, domain)
    runs = [
        rb.single_agent_run(model=rb.RehearsalModel(), domain=domain, draft_id=d)
        for d in FIXTURE_DRAFT_IDS
    ]
    metrics = rb.arm_metrics(runs, session.snapshot)
    assert metrics
    for metric in metrics:
        assert isinstance(metric.n, int)  # Metric.__post_init__ already enforces it


def test_every_bind_kind_gets_a_published_rate_even_when_it_never_fires(tmp_path, domain):
    """A rate of zero is published as zero -- that is the house rule."""
    session = _session(tmp_path, domain)
    runs = [rb.single_agent_run(model=rb.RehearsalModel(), domain=domain, draft_id=DRAFT)]
    names = {m.name for m in rb.arm_metrics(runs, session.snapshot)}
    for name, _ in rb._BIND_METRICS:
        assert name in names
    zeroes = [
        m
        for m in rb.arm_metrics(runs, session.snapshot)
        if m.name.startswith("bind_rate:") and m.value == 0.0
    ]
    assert zeroes, "at least one guard should not have fired on a clean scripted run"


def test_a_metric_without_an_n_cannot_be_constructed():
    with pytest.raises(MissingSampleSize):
        Metric("x", 1.0, None)  # type: ignore[arg-type]


def test_the_sink_is_append_only_and_replayable(tmp_path, domain):
    session = _session(tmp_path, domain)
    config = session.config(context_ceiling=32_000, arm="t")
    session.record("phase_a", "r1", config, [Metric("m", 1.0, 3)], rb.cost_of([]))
    session.record("phase_a", "r2", config, [Metric("m", 2.0, 3)], rb.cost_of([]))
    read = ResultSink(tmp_path / "phase_a.jsonl").read()
    assert read.lines == 2 and read.skipped == 0
    assert [r.run_id for r in read.records] == ["r1", "r2"]
    assert {r.config_hash for r in read.records} == {config.config_hash}


def test_traces_are_valid_jsonl_and_carry_their_config_hash(tmp_path, domain):
    session = _session(tmp_path, domain)
    config = session.config(context_ceiling=32_000, arm="t")
    runs = [rb.single_agent_run(model=rb.RehearsalModel(), domain=domain, draft_id=DRAFT)]
    session.write_traces("phase_a", runs, config.config_hash)
    lines = (tmp_path / "phase_a.trace.jsonl").read_text().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["config_hash"] == config.config_hash
    assert payload["draft_id"] == DRAFT
    from harness.trace import RunTrace

    assert RunTrace.from_dict(payload).run_id == runs[0].trace.run_id


def test_an_unaffordable_arm_is_recorded_as_not_measured(tmp_path, domain):
    session = _session(tmp_path, domain)
    session.dry_run = False
    session.guard.spent_usd = session.guard.max_usd
    assert session.afford(1.0, "some arm") is False
    assert session.not_measured and "some arm" in session.not_measured[0]


# ---------------------------------------------------------------------------
# The whole pipeline, for $0.00
# ---------------------------------------------------------------------------


def test_dry_run_exercises_every_arm_and_spends_nothing(tmp_path):
    code = rb.main(
        [
            "--dry-run",
            "--replicates",
            "3",
            "--results-dir",
            str(tmp_path),
            "--drafts",
            *FIXTURE_DRAFT_IDS,
        ]
    )
    assert code == 0
    phase_a = ResultSink(tmp_path / "phase_a.jsonl").read()
    phase_b = ResultSink(tmp_path / "phase_b.jsonl").read()
    assert phase_a.skipped == 0 and phase_b.skipped == 0
    # Four ceilings + the 8k probe + the v1 A/B side + four broken-tool arms.
    assert len(phase_a.records) == 10
    assert len(phase_b.records) == 1
    hashes = {r.config_hash for r in phase_a.records}
    assert len(hashes) == 10, "every arm must be its own config hash"
    for record in phase_a.records + phase_b.records:
        assert record.cost.total_usd == 0.0
        assert not record.cost.is_lower_bound


def test_dry_run_writes_a_trace_for_every_run(tmp_path):
    rb.main(["--dry-run", "--replicates", "3", "--results-dir", str(tmp_path), "--phases", "a"])
    lines = (tmp_path / "phase_a.trace.jsonl").read_text().splitlines()
    assert lines
    for line in lines:
        payload = json.loads(line)
        assert payload["config_hash"] and payload["draft_id"]


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def test_the_label_snapshot_matches_the_bundle_manifest():
    """212 units over 3 manuscripts, per ``fixtures/index.json``.

    ``eval.labels.load_snapshot`` walks a directory layout the shipped bundle
    does not use and returns ``n=0``. A zero here is not a small error: it is a
    zero denominator under every recall-shaped number, and a config hash
    carrying the snapshot id of the empty set.
    """
    snapshot = rb.load_fixture_labels(FIXTURE_DRAFT_IDS)
    assert snapshot.n == 212
    assert sorted(snapshot.draft_ids()) == sorted(FIXTURE_DRAFT_IDS)
    assert {len(snapshot.for_draft(d)) for d in FIXTURE_DRAFT_IDS} == {79, 72, 61}


def test_the_stale_loader_is_why_this_shim_exists():
    from eval import labels as labels_mod

    assert labels_mod.load_snapshot(rb.REPO_ROOT / "fixtures").n == 0


def test_the_snapshot_id_is_stable_and_order_independent():
    a = rb.load_fixture_labels(FIXTURE_DRAFT_IDS)
    b = rb.load_fixture_labels(list(reversed(FIXTURE_DRAFT_IDS)))
    assert a.snapshot_id == b.snapshot_id


def test_an_empty_label_snapshot_refuses_to_run(monkeypatch, tmp_path):
    from eval import labels as labels_mod

    monkeypatch.setattr(
        rb, "load_fixture_labels", lambda ids: labels_mod.snapshot_from_units([])
    )
    with pytest.raises(SystemExit):
        rb.main(["--dry-run", "--results-dir", str(tmp_path)])


def test_the_worker_prompt_is_in_the_phase_b_config_hash(tmp_path, domain, monkeypatch):
    """A worker-prompt edit must not be differenceable against older Phase B rows.

    Commit 746eb62 rewrote the worker prompt to ask for a groundable QUOTE line,
    which changes findings-per-worker. Before this field existed, a post-fix
    Phase B run produced the *same* config hash as a pre-fix one while measuring
    a different agent -- the failure this repo has already paid for.
    """
    from harness import worker as worker_module

    session = _session(tmp_path, domain)
    session.dry_run = False
    session.guard.spent_usd = session.guard.max_usd  # skip the run, keep the hash path

    def config_hash():
        prompt_id = hashlib.sha256(worker_module._SYSTEM.encode()).hexdigest()[:16]
        return session.config(
            context_ceiling=0, arm="orchestrated", phase="B", worker_prompt_id=prompt_id
        ).config_hash

    before = config_hash()
    monkeypatch.setattr(worker_module, "_SYSTEM", worker_module._SYSTEM + "\nQUOTE: ...")
    assert config_hash() != before


# ---------------------------------------------------------------------------
# The orchestrator pool must separate Phase B hashes
# ---------------------------------------------------------------------------


def test_the_step_pool_separates_phase_b_config_hashes():
    """The omission that let a 24-step and a 40-step run share a hash.

    W1 measured cost per finding at $0.0993 (pool 24) and $0.0123 (pool 40) —
    an 8x difference from two integers. Before this, the Phase B config carried
    the model, adapter, bundle, labels and worker prompt and **nothing about the
    orchestrator**, so those two arms were byte-identical in the hash.
    """
    from dataclasses import replace as dc_replace
    from harness.orchestrator import OrchestratorConfig

    pool40 = OrchestratorConfig()
    pool24 = dc_replace(pool40, total_worker_steps=24, total_worker_tokens=48_000)
    assert (
        rb.orchestrator_identity(pool40)["orchestrator_config_id"]
        != rb.orchestrator_identity(pool24)["orchestrator_config_id"]
    )


def test_the_adopted_pool_is_recorded_legibly_not_only_hashed():
    """A human reading a row must see the pool without reversing a digest."""
    from harness.orchestrator import OrchestratorConfig

    identity = rb.orchestrator_identity(OrchestratorConfig())
    assert identity["total_worker_steps"] == OrchestratorConfig().total_worker_steps
    assert identity["total_worker_tokens"] == OrchestratorConfig().total_worker_tokens


def test_any_orchestrator_knob_moves_the_identity_not_just_the_pool():
    """Hashed as a whole, because the next knob to move is not in anyone's list."""
    from dataclasses import replace as dc_replace
    from harness.orchestrator import OrchestratorConfig

    base = OrchestratorConfig()
    for field, value in (
        ("max_workers", 3),
        ("max_scope_fraction", 0.9),
        ("min_worker_steps", 7),
        ("tokens_per_worker", 5000),
    ):
        other = dc_replace(base, **{field: value})
        assert (
            rb.orchestrator_identity(other)["orchestrator_config_id"]
            != rb.orchestrator_identity(base)["orchestrator_config_id"]
        ), f"{field} did not move the orchestrator identity"


def test_phase_b_rows_carry_the_orchestrator_identity(tmp_path):
    from harness.orchestrator import OrchestratorConfig

    rb.main(["--dry-run", "--replicates", "3", "--phases", "b", "--results-dir", str(tmp_path)])
    record = ResultSink(tmp_path / "phase_b.jsonl").read().records[0]
    extra = record.config.extra
    assert extra["orchestrator_config_id"] == rb.orchestrator_identity(
        OrchestratorConfig()
    )["orchestrator_config_id"]
    assert extra["total_worker_steps"] == OrchestratorConfig().total_worker_steps
    assert extra["worker_prompt_id"]


# ---------------------------------------------------------------------------
# The matched comparison
# ---------------------------------------------------------------------------


def _trace_with(text: str):
    from harness.trace import RunTrace, StepRecord

    trace = RunTrace(run_id="x", domain="d", model="m")
    trace.steps.append(StepRecord(index=0, text=text, finish_reason="stop"))
    trace.final_text = text
    return trace


SAMPLE = """FINDING: the baseline is weak
QUOTE: "we compare against a single baseline"
Some prose here.
FINDING: no ablation
FINDING: the baseline is weak
QUOTE: "a later restatement supplies the quote"
"""


def test_the_quote_parser_is_identical_to_the_workers(domain):
    """Otherwise the single-vs-orchestrated result is partly a parser artifact.

    Not "equivalent" — identical output on the same input. The two arms of the
    matched comparison must count findings by exactly one rule.
    """
    from harness.worker import Worker

    trace = _trace_with(SAMPLE)
    worker = Worker(domain, DRAFT, None)
    assert rb.parse_findings_with_quotes(trace) == worker._raw_findings(trace)


def test_a_quote_two_lines_below_its_finding_does_not_attach():
    trace = _trace_with("FINDING: a\nunrelated prose\nQUOTE: \"orphaned\"\n")
    assert rb.parse_findings_with_quotes(trace) == [("a", None)]


def test_a_restatement_fills_a_missing_quote_but_never_replaces_one():
    trace = _trace_with(
        'FINDING: a\nQUOTE: "first"\nx\nFINDING: a\nQUOTE: "second"\n'
    )
    assert rb.parse_findings_with_quotes(trace) == [("a", "first")]


def test_the_quote_prompt_differs_from_v1_only_by_the_quote_instruction():
    assert "QUOTE:" in rb.SINGLE_AGENT_SYSTEM_QUOTE
    assert "QUOTE:" not in rb.SINGLE_AGENT_SYSTEM
    # everything before the FINDING template is untouched
    head = rb.SINGLE_AGENT_SYSTEM.split("FINDING: <one specific")[0]
    assert rb.SINGLE_AGENT_SYSTEM_QUOTE.startswith(head)


def test_verify_quotes_counts_offered_and_failed(domain):
    real = domain.draft.get_section(DRAFT, domain.draft.list_sections(DRAFT)[0], 1).text
    snippet = " ".join(real.split()[:8])
    offered, failed = rb.verify_quotes(
        domain, DRAFT, [("a", snippet), ("b", "zzz not in the manuscript zzz"), ("c", None)]
    )
    assert offered == 2, "a finding with no quote is not an offered quote"
    assert failed == 1


def test_the_matched_arms_are_two_config_hashes(tmp_path):
    rb.main(["--dry-run", "--replicates", "4", "--phases", "m", "--results-dir", str(tmp_path)])
    read = ResultSink(tmp_path / "matched.jsonl").read()
    assert read.skipped == 0
    assert len(read.records) == 2
    assert len({r.config_hash for r in read.records}) == 2
    arms = {r.config.extra["arm"] for r in read.records}
    assert arms == {"matched_single_agent", "matched_orchestrated"}
    for record in read.records:
        assert record.metric("tokens_per_finding") is not None
        assert record.metric("unverified_quote_rate") is not None
