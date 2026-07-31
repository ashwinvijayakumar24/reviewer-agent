"""The append-only result sink, and the board it regenerates.

Why this module is shaped the way it is
---------------------------------------
The companion project lost its entire eval history twice: once because
``run_eval.py`` overwrote ``scoreboard.json`` in place, and once because the
append-only sinks that replaced it were gitignored. The fix that stuck was a
small, tracked, byte-stable board distilled from append-only sinks. The same
shape is carried here, but the honesty rules are moved out of the renderer and
into the types, so a caller cannot route around them:

1. **Append-only.** :meth:`ResultSink.append` opens the file in ``"a"`` mode
   and writes one line. There is no update, no delete, and no reorder. Reading
   preserves file order.

2. **Config-hash keyed.** :meth:`RunConfig.config_hash` is a SHA-256 over a
   canonical JSON encoding of the full configuration -- model, adapter,
   thresholds, context ceiling, prompt version, label snapshot id, and any
   extra. ``sort_keys=True`` is what makes it independent of dict insertion
   order, and SHA-256 is what makes it independent of ``PYTHONHASHSEED``.
   Python's builtin ``hash()`` is salted per process and is never used here.

3. **A metric without its ``n`` raises.** :class:`Metric` validates in
   ``__post_init__`` and :meth:`Metric.from_dict` requires the key. This is the
   enforced version of "no number without a sample size" -- there is no code
   path in this package that yields a bare float.

4. **Cost is a lower bound.** :class:`Usage` carries ``priced``. One unpriced
   call anywhere in a run sets ``cost_is_lower_bound`` and the figure renders
   as ``>= $0.0000``. It never renders as an equality on a guess.

5. **Trends only within a config hash.** :meth:`Board.trend` takes exactly one
   hash. There is deliberately no ``diff(hash_a, hash_b)`` and no method that
   subtracts across groups: two hashes are two different measurements, and
   making that subtraction easy is how it starts happening by accident.

6. **Skipped lines are counted, not dropped.** A truncated final line -- the
   process was killed mid-write -- is indistinguishable from corruption, so
   both take the same path: counted, reasoned, and reported on the board.

There is no generation timestamp anywhere in the rendered board, and
:class:`RunRecord` carries no wall-clock field. That is on purpose: identical
inputs must produce byte-identical output so that regenerating the board after
a no-op change shows an empty diff.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from harness.model import Usage

#: Bumped when the JSONL row shape changes incompatibly. It is part of the
#: config hash, so an incompatible schema can never be differenced against an
#: older one by accident.
SCHEMA_VERSION = 1

#: Length of the truncated hex digest used for hashes and snapshot ids. Long
#: enough that a collision is not a practical concern at this scale, short
#: enough to read in a table.
HASH_LEN = 16


class MissingSampleSize(ValueError):
    """Raised when a metric is submitted without its ``n``.

    A distinct type rather than a bare ``ValueError`` so the test suite can
    assert that this specific rule fired, and so a caller cannot swallow it
    with a broad ``except ValueError`` meant for something else.
    """


# ---------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Metric:
    """One measured number, inseparable from its sample size.

    ``value`` may be ``None`` -- "we tried to measure this and there was
    nothing to measure" is a real outcome, and it is not the same as zero. But
    ``n`` may never be ``None``: without it the number cannot be compared to
    anything, so the object refuses to exist.

    ``lower_bound`` marks a figure that is known to be incomplete, which is how
    a cost derived from any unpriced call is carried around. It survives into
    the rendered board as ``>=``.
    """

    name: str
    value: float | None
    n: int
    unit: str = ""
    lower_bound: bool = False

    def __post_init__(self) -> None:
        if self.n is None or isinstance(self.n, bool) or not isinstance(self.n, int):
            raise MissingSampleSize(
                f"metric {self.name!r} was submitted without an integer n; "
                "a number without a sample size is not a measurement"
            )
        if self.n < 0:
            raise MissingSampleSize(f"metric {self.name!r} has a negative n: {self.n}")

    def render(self, places: int = 4) -> str:
        """Human-readable form. Always carries ``n``; never loses ``>=``."""
        if self.value is None:
            body = f"no data (n={self.n:,})"
        else:
            body = f"{self.value:.{places}f}"
            if self.unit:
                body = f"{body} {self.unit}"
            if self.lower_bound:
                body = f">= {body}"
            body = f"{body} (n={self.n:,})"
        return body

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "n": self.n,
            "unit": self.unit,
            "lower_bound": self.lower_bound,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Metric":
        if "n" not in payload:
            raise MissingSampleSize(
                f"metric row {payload.get('name')!r} has no 'n' key; refusing to load it"
            )
        return cls(
            name=str(payload.get("name", "")),
            value=None if payload.get("value") is None else float(payload["value"]),
            n=payload["n"],
            unit=str(payload.get("unit", "")),
            lower_bound=bool(payload.get("lower_bound", False)),
        )


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CostSummary:
    """Spend for a run, plus the reason it may be understated."""

    total_usd: float = 0.0
    calls: int = 0
    unpriced_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0

    @property
    def is_lower_bound(self) -> bool:
        return self.unpriced_calls > 0

    def render(self) -> str:
        text = f"${self.total_usd:.4f}"
        if self.unpriced_calls:
            plural = "s" if self.unpriced_calls != 1 else ""
            return f">= {text} ({self.unpriced_calls} unpriced call{plural})"
        return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_usd": self.total_usd,
            "calls": self.calls,
            "unpriced_calls": self.unpriced_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cost_is_lower_bound": self.is_lower_bound,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CostSummary":
        return cls(
            total_usd=float(payload.get("total_usd", 0.0)),
            calls=int(payload.get("calls", 0)),
            unpriced_calls=int(payload.get("unpriced_calls", 0)),
            input_tokens=int(payload.get("input_tokens", 0)),
            output_tokens=int(payload.get("output_tokens", 0)),
            cached_input_tokens=int(payload.get("cached_input_tokens", 0)),
        )


def cost_from_usages(usages: Iterable[Usage]) -> CostSummary:
    """Fold per-call :class:`~harness.model.Usage` into a run's cost.

    Deliberately the only supported way to build a :class:`CostSummary` from
    real calls: attributing cost after the fact is exactly how the companion
    project's matcher spend became unrecoverable.
    """
    total = 0.0
    calls = 0
    unpriced = 0
    tokens_in = 0
    tokens_out = 0
    tokens_cached = 0
    for usage in usages:
        calls += 1
        total += usage.cost_usd
        tokens_in += usage.input_tokens
        tokens_out += usage.output_tokens
        tokens_cached += usage.cached_input_tokens
        if not usage.priced:
            unpriced += 1
    return CostSummary(
        total_usd=round(total, 10),
        calls=calls,
        unpriced_calls=unpriced,
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        cached_input_tokens=tokens_cached,
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunConfig:
    """Everything that could make two runs incomparable, in one object.

    If a knob can change a number, it belongs here -- otherwise two runs that
    differ by that knob share a hash and get differenced against each other,
    which is the failure the hash exists to prevent. ``extra`` is the escape
    hatch for a knob a later wave adds; it is hashed like everything else.
    """

    model_name: str
    adapter_name: str
    thresholds: Mapping[str, float] = field(default_factory=dict)
    context_ceiling: int = 0
    prompt_version: str = ""
    label_snapshot_id: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)

    def canonical(self) -> str:
        """The exact bytes that are hashed.

        ``sort_keys=True`` removes dict-ordering dependence; ``default=str``
        keeps an unexpected value type from silently dropping out of the hash.
        Exposed rather than inlined so a failing hash test can print it.
        """
        payload = {
            "schema": SCHEMA_VERSION,
            "model_name": self.model_name,
            "adapter_name": self.adapter_name,
            "thresholds": {str(k): self.thresholds[k] for k in sorted(self.thresholds)},
            "context_ceiling": self.context_ceiling,
            "prompt_version": self.prompt_version,
            "label_snapshot_id": self.label_snapshot_id,
            "extra": self.extra,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)

    @property
    def config_hash(self) -> str:
        """Stable across processes and machines. Never ``hash()``."""
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()[:HASH_LEN]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "adapter_name": self.adapter_name,
            "thresholds": dict(self.thresholds),
            "context_ceiling": self.context_ceiling,
            "prompt_version": self.prompt_version,
            "label_snapshot_id": self.label_snapshot_id,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunConfig":
        return cls(
            model_name=str(payload.get("model_name", "")),
            adapter_name=str(payload.get("adapter_name", "")),
            thresholds=dict(payload.get("thresholds") or {}),
            context_ceiling=int(payload.get("context_ceiling", 0)),
            prompt_version=str(payload.get("prompt_version", "")),
            label_snapshot_id=str(payload.get("label_snapshot_id", "")),
            extra=dict(payload.get("extra") or {}),
        )


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunRecord:
    """One measured run: what it was configured as, and what it produced.

    There is no timestamp field. Ordering is file order, which an append-only
    sink already gives for free, and adding a clock would make the board's
    output differ between two runs that measured exactly the same thing.
    """

    run_id: str
    config: RunConfig
    metrics: Sequence[Metric] = field(default_factory=tuple)
    cost: CostSummary = field(default_factory=CostSummary)
    notes: str = ""

    @property
    def config_hash(self) -> str:
        return self.config.config_hash

    def metric(self, name: str) -> Metric | None:
        for metric in self.metrics:
            if metric.name == name:
                return metric
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "run_id": self.run_id,
            "config_hash": self.config_hash,
            "config": self.config.to_dict(),
            "metrics": [m.to_dict() for m in self.metrics],
            "cost": self.cost.to_dict(),
            "cost_is_lower_bound": self.cost.is_lower_bound,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunRecord":
        return cls(
            run_id=str(payload.get("run_id", "")),
            config=RunConfig.from_dict(payload.get("config") or {}),
            metrics=tuple(Metric.from_dict(m) for m in payload.get("metrics") or ()),
            cost=CostSummary.from_dict(payload.get("cost") or {}),
            notes=str(payload.get("notes", "")),
        )


# ---------------------------------------------------------------------------
# Sink
# ---------------------------------------------------------------------------


@dataclass
class SinkRead:
    """The result of reading a sink, including what could not be read.

    ``skipped`` is reported on the board rather than logged and forgotten. A
    board that silently drops three malformed lines is a board whose ``n`` is
    wrong by three.
    """

    path: str
    present: bool = False
    lines: int = 0
    records: list[RunRecord] = field(default_factory=list)
    skipped: int = 0
    #: ``(line number, reason)``, capped so one corrupt file cannot flood the
    #: board. The count above is never capped.
    skip_reasons: list[tuple[int, str]] = field(default_factory=list)

    def note_skip(self, line_no: int, reason: str) -> None:
        self.skipped += 1
        if len(self.skip_reasons) < 5:
            self.skip_reasons.append((line_no, reason))

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "present": self.present,
            "lines": self.lines,
            "records": len(self.records),
            "skipped_lines": self.skipped,
            "skip_reasons": [{"line": n, "reason": r} for n, r in self.skip_reasons],
        }


class ResultSink:
    """An append-only JSONL file of :class:`RunRecord` rows.

    The class has no method that rewrites, reorders, or removes a row. That is
    the whole guarantee, and it is enforced by the absence of the methods
    rather than by a comment asking people not to call them.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, record: RunRecord) -> RunRecord:
        """Write one row. Returns the record so callers can chain.

        Serialisation happens before the file is opened, so a record that
        cannot be encoded never leaves a half-written line behind.
        """
        line = json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return record

    def read(self) -> SinkRead:
        """Read every row in file order, counting what could not be parsed."""
        out = SinkRead(path=str(self.path))
        if not self.path.exists():
            return out
        out.present = True
        try:
            text = self.path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:  # pragma: no cover -- unreadable file
            out.note_skip(0, f"unreadable: {exc}")
            return out
        for line_no, raw in enumerate(text.splitlines(), start=1):
            out.lines += 1
            stripped = raw.strip()
            if not stripped:
                out.note_skip(line_no, "blank")
                continue
            try:
                payload = json.loads(stripped)
            except (ValueError, TypeError) as exc:
                out.note_skip(line_no, f"not JSON: {exc}")
                continue
            if not isinstance(payload, dict):
                out.note_skip(line_no, f"not an object: {type(payload).__name__}")
                continue
            try:
                out.records.append(RunRecord.from_dict(payload))
            except (MissingSampleSize, TypeError, ValueError) as exc:
                out.note_skip(line_no, f"unusable record: {exc}")
        return out

    def board(self) -> "Board":
        return Board(self.read())


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


class Board:
    """Grouped, read-only view over a sink. Cross-hash differencing is absent.

    The API offers ``hashes()``, ``group()`` and ``trend()``. Each takes at
    most one hash. Comparing two configurations is still possible -- print both
    groups and read them -- but it cannot be done by calling a method, which is
    the intended amount of friction. Rule 5 of the module docstring.
    """

    def __init__(self, read: SinkRead) -> None:
        self.read = read
        groups: dict[str, list[RunRecord]] = {}
        for record in read.records:
            groups.setdefault(record.config_hash, []).append(record)
        self._groups = groups

    def hashes(self) -> list[str]:
        """Config hashes present, sorted -- so rendering is deterministic."""
        return sorted(self._groups)

    def group(self, config_hash: str) -> list[RunRecord]:
        """Every run under one hash, in append order."""
        return list(self._groups.get(config_hash, ()))

    def trend(self, config_hash: str, metric_name: str) -> list[Metric]:
        """One metric over successive runs of a *single* configuration.

        Takes one hash by signature. There is no two-hash variant, and adding
        one would undo the guarantee this class exists to provide.
        """
        out: list[Metric] = []
        for record in self.group(config_hash):
            metric = record.metric(metric_name)
            if metric is not None:
                out.append(metric)
        return out

    def metric_names(self, config_hash: str) -> list[str]:
        names: set[str] = set()
        for record in self.group(config_hash):
            names.update(m.name for m in record.metrics)
        return sorted(names)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    if not rows:
        return ["_(no rows)_"]
    out = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return out


def to_markdown(board: Board) -> str:
    """Regenerate the benchmark board.

    Deterministic by construction: config hashes are sorted, runs appear in
    file order, metric names are sorted, and **nothing here reads a clock**.
    Two calls on the same input produce byte-identical output, so regenerating
    after a no-op change gives an empty diff. Match the companion project's
    ``docs/BENCHMARKS.md`` on this point -- it is why that file is trustworthy.
    """
    read = board.read
    lines: list[str] = [
        "# Benchmarks",
        "",
        "Regenerated from the append-only sink. Do not hand-edit.",
        "",
        "Nothing here reads a clock, on purpose: identical inputs produce",
        "byte-identical output, so a rerun that changed nothing shows an empty",
        "diff.",
        "",
        "House rules, enforced by `eval/report.py` rather than by convention:",
        "",
        "- no metric appears without its `n` -- `Metric` refuses to exist without one;",
        "- every cost figure is a lower bound and renders with `>=` if any call went unpriced;",
        "- trends are drawn only within a config hash; two hashes are two different",
        "  measurements and are never differenced;",
        "- skipped or malformed lines are counted here, never dropped silently.",
        "",
        "## Source",
        "",
    ]
    lines.extend(
        _table(
            ["file", "state", "lines", "records", "skipped"],
            [
                [
                    f"`{read.path}`",
                    "present" if read.present else "absent",
                    str(read.lines),
                    str(len(read.records)),
                    str(read.skipped),
                ]
            ],
        )
    )
    if read.skip_reasons:
        lines.extend(["", "Skipped lines:", ""])
        lines.extend(
            _table(
                ["line", "reason"],
                [[str(n), reason] for n, reason in read.skip_reasons],
            )
        )

    hashes = board.hashes()
    lines.extend(["", "## Runs by config hash", ""])
    if not hashes:
        lines.append("_(no runs recorded)_")
    for config_hash in hashes:
        records = board.group(config_hash)
        head = records[0].config
        lines.extend(
            [
                "",
                f"### `{config_hash}`",
                "",
                f"- model: `{head.model_name}`",
                f"- adapter: `{head.adapter_name}`",
                f"- prompt version: `{head.prompt_version}`",
                f"- label snapshot: `{head.label_snapshot_id}`",
                f"- context ceiling: {head.context_ceiling}",
                "- thresholds: "
                + (
                    ", ".join(f"`{k}={head.thresholds[k]}`" for k in sorted(head.thresholds))
                    or "_(none)_"
                ),
                f"- runs: {len(records)}",
                "",
            ]
        )
        rows: list[list[str]] = []
        for record in records:
            for metric in sorted(record.metrics, key=lambda m: m.name):
                rows.append([record.run_id, metric.name, metric.render()])
        lines.extend(_table(["run_id", "metric", "value"], rows))
        lines.extend(["", "Cost:", ""])
        lines.extend(
            _table(
                ["run_id", "cost", "calls", "unpriced", "lower bound"],
                [
                    [
                        record.run_id,
                        record.cost.render(),
                        str(record.cost.calls),
                        str(record.cost.unpriced_calls),
                        "yes" if record.cost.is_lower_bound else "no",
                    ]
                    for record in records
                ],
            )
        )
    return "\n".join(lines) + "\n"
