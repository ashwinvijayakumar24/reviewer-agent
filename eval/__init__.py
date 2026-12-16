"""Measurement, kept honest by construction rather than by discipline.

The house rules in docs/METHODOLOGY.md are not comments in this package; they are API
constraints. ``Metric`` cannot be built without its ``n``. ``ResultSink`` only
appends. ``Board.trend`` refuses to span two config hashes. ``to_markdown``
carries no timestamp, so a rerun that measured nothing new produces an empty
diff.

Nothing here imports a domain module or a network client. The whole package is
importable, and its tests pass, with ``NOESIS_PATH`` unset.
"""

from __future__ import annotations

from eval.labels import (
    LabelSnapshot,
    ReviewUnit,
    compute_severity_weight,
    load_snapshot,
)
from eval.report import (
    Board,
    CostSummary,
    Metric,
    MissingSampleSize,
    ResultSink,
    RunConfig,
    RunRecord,
    SinkRead,
    cost_from_usages,
    to_markdown,
)

__all__ = [
    "Board",
    "CostSummary",
    "LabelSnapshot",
    "Metric",
    "MissingSampleSize",
    "ResultSink",
    "ReviewUnit",
    "RunConfig",
    "RunRecord",
    "SinkRead",
    "compute_severity_weight",
    "cost_from_usages",
    "load_snapshot",
    "to_markdown",
]
