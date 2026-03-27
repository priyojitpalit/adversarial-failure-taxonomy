from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aftax.eval.metrics import ExperimentMetrics


@dataclass(slots=True)
class ExperimentArtifacts:
    run_id: str
    run_dir: Path
    metrics: ExperimentMetrics
    all_events: list[dict[str, Any]]
    failure_records: list[dict[str, Any]]


def new_run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
