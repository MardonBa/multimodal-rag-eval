"""Report input: runs, aggregate metrics, timings and provenance, from the database or a bundle."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy import Engine, select

from mmrag.db import schema as s
from mmrag.export.collect import BundleTables, collect_tables, select_run_ids
from mmrag.export.reader import Bundle
from mmrag.export.schema import CONFIGS, METRICS, RUNS, TIMINGS

Row = dict[str, Any]
STAGES = ("embed_query", "search", "rerank", "total")


@dataclass(frozen=True)
class Skipped:
    label: str
    reason: str


@dataclass
class ReportInput:
    title: str
    manifest: dict[str, Any]
    runs: list[Row]
    metrics: list[Row]
    timings: list[Row]
    configs: list[Row]
    unfinished: list[Skipped] = field(default_factory=lambda: [])
    skipped: list[Skipped] = field(default_factory=lambda: [])
    plan_given: bool = False
    source: str = "database"
    generated_at: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    )


def _input(
    title: str, manifest: dict[str, Any], tables: dict[str, Any], source: str
) -> ReportInput:
    return ReportInput(
        title=title,
        manifest=manifest,
        runs=tables[RUNS].to_pylist(),
        metrics=tables[METRICS].to_pylist(),
        timings=tables[TIMINGS].to_pylist(),
        configs=tables[CONFIGS].to_pylist(),
        source=source,
    )


def load_from_db(
    engine: Engine, *, experiment: str | None = None, run_ids: Sequence[int] | None = None
) -> ReportInput:
    """Complete runs of an experiment (latest per config) or the given runs."""
    ids = select_run_ids(engine, run_ids=run_ids, experiment=experiment)
    tables: BundleTables = collect_tables(engine, ids)
    named = tables.named()
    exps = sorted({r["experiment"] for r in named[RUNS].to_pylist() if r["experiment"]})
    title = experiment or ", ".join(exps) or "runs"
    report = _input(title, tables.manifest, named, "database")
    if experiment:
        with engine.connect() as conn:
            rows = conn.execute(
                select(s.run.c.id, s.run.c.status, s.run.c.notes, s.run.c["metadata"])
                .where(
                    s.run.c["metadata"]["experiment"].as_string() == experiment,
                    s.run.c.status != "complete",
                )
                .order_by(s.run.c.id)
            ).all()
        report.unfinished = [
            Skipped(
                f"run {r.id}: {r.metadata.get('label', 'unlabelled')}",
                f"status {r.status}" + (f": {r.notes}" if r.notes else ""),
            )
            for r in rows
        ]
    return report


def load_from_bundle(bundle: Bundle) -> ReportInput:
    tables = {n: bundle.table(n) for n in (CONFIGS, RUNS, TIMINGS, METRICS)}
    manifest = bundle.manifest()
    experiments = sorted({r["experiment"] for r in tables[RUNS].to_pylist() if r["experiment"]})
    return _input(", ".join(experiments) or "bundle", manifest, tables, "bundle")


# --------------------------------------------------------------------------- lookups


class MetricIndex:
    """Aggregate metric rows keyed by (run, stage, policy, metric, k, tag); latest row wins."""

    def __init__(self, rows: Sequence[Row], policy: str) -> None:
        self._rows: dict[tuple[Any, ...], Row] = {}
        for r in rows:
            if r["query_external_id"] is None and r["relevance_policy"] == policy:
                self._rows[(r["run_id"], r["stage"], r["metric"], r["k"], r["tag"])] = r

    def get(
        self, run_id: int, stage: str, metric: str, k: int | None = None, tag: str | None = None
    ) -> Row | None:
        return self._rows.get((run_id, stage, metric, k, tag))

    def tags(self, run_id: int, stage: str) -> list[str]:
        return sorted(
            {key[4] for key in self._rows if key[0] == run_id and key[1] == stage and key[4]}
        )

    def budget(self, run_id: int, stage: str, preferred: int) -> int | None:
        """The budget to show: `preferred` if scored, else the smallest scored budget."""
        found = sorted(
            {
                k[3]
                for k in self._rows
                if k[0] == run_id and k[1] == stage and k[2] == "recall_at_budget"
            }
        )
        if preferred in found:
            return preferred
        return found[0] if found else None


@dataclass(frozen=True)
class StageLatency:
    n: int
    p50: float
    p95: float


class TimingIndex:
    """Per (run, stage) latency percentiles over the stored repetitions."""

    def __init__(self, rows: Sequence[Row]) -> None:
        grouped: dict[tuple[int, str], list[float]] = defaultdict(list)
        self.network: set[int] = set()
        for r in rows:
            grouped[(r["run_id"], r["stage"])].append(r["ms"])
            if r["includes_network"]:
                self.network.add(r["run_id"])
        self._grouped = grouped

    def stage(self, run_id: int, stage: str) -> StageLatency | None:
        values = self._grouped.get((run_id, stage))
        if not values:
            return None
        arr = np.asarray(values, dtype=np.float64)
        return StageLatency(
            len(values), float(np.percentile(arr, 50)), float(np.percentile(arr, 95))
        )

    def cold_start_ms(self, run_id: int) -> float | None:
        values = self._grouped.get((run_id, "model_load"))
        return float(sum(values)) if values else None
