"""Read-only views over stored runs (`mmrag runs list|show|compare`)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
from sqlalchemy import Engine, func, select

from mmrag.db import schema as s
from mmrag.score import aggregate_rows


@dataclass(frozen=True)
class RunRow:
    id: int
    config: str
    status: str
    n_queries: int
    started_at: datetime
    finished_at: datetime | None


@dataclass(frozen=True)
class StageStats:
    stage: str
    n: int
    p50: float
    p95: float
    mean: float


@dataclass(frozen=True)
class RunDetail:
    row: RunRow
    metadata: dict[str, Any]
    code_version: str
    protocol: dict[str, int]
    hardware: str
    notes: str | None
    model_load_ms: float | None
    n_results: dict[str, int]
    n_metrics: int
    timings: list[StageStats]


def _label(metadata: dict[str, Any], retriever: str, run_id: int) -> str:
    return str(metadata.get("label") or f"{retriever} (run {run_id})")


def list_runs(engine: Engine) -> list[RunRow]:
    n_q = (
        select(func.count(func.distinct(s.run_result.c.query_id)))
        .where(s.run_result.c.run_id == s.run.c.id)
        .scalar_subquery()
    )
    stmt = (
        select(
            s.run.c.id,
            s.run.c.status,
            s.run.c.started_at,
            s.run.c.finished_at,
            s.run.c.metadata,
            s.pipeline_config.c.retriever,
            n_q.label("n_queries"),
        )
        .select_from(s.run.join(s.pipeline_config))
        .order_by(s.run.c.id)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).all()
    return [
        RunRow(
            r.id,
            _label(r.metadata, r.retriever, r.id),
            r.status,
            int(r.n_queries),
            r.started_at,
            r.finished_at,
        )
        for r in rows
    ]


def show_run(engine: Engine, run_id: int) -> RunDetail | None:
    with engine.connect() as conn:
        r = conn.execute(
            select(s.run, s.pipeline_config.c.retriever, s.hardware.c.os, s.hardware.c.device)
            .select_from(s.run.join(s.pipeline_config).join(s.hardware))
            .where(s.run.c.id == run_id)
        ).first()
        if r is None:
            return None
        n_results = {
            row.stage: int(row.n)
            for row in conn.execute(
                select(s.run_result.c.stage, func.count().label("n"))
                .where(s.run_result.c.run_id == run_id)
                .group_by(s.run_result.c.stage)
            )
        }
        n_metrics = conn.execute(
            select(func.count()).select_from(s.run_metric).where(s.run_metric.c.run_id == run_id)
        ).scalar_one()
        timing_rows = conn.execute(
            select(s.run_timing.c.stage, s.run_timing.c.ms, s.run_timing.c.query_id).where(
                s.run_timing.c.run_id == run_id
            )
        ).all()
        n_queries = conn.execute(
            select(func.count(func.distinct(s.run_result.c.query_id))).where(
                s.run_result.c.run_id == run_id
            )
        ).scalar_one()
    by_stage: dict[str, list[float]] = {}
    model_load: float | None = None
    for t in timing_rows:
        if t.query_id is None:
            model_load = float(t.ms)
        else:
            by_stage.setdefault(t.stage, []).append(float(t.ms))
    order = ["embed_query", "search", "rerank", "total"]
    stats = [
        StageStats(
            st,
            len(by_stage[st]),
            float(np.percentile(by_stage[st], 50)),
            float(np.percentile(by_stage[st], 95)),
            float(np.mean(by_stage[st])),
        )
        for st in order
        if st in by_stage
    ]
    metadata: dict[str, Any] = dict(r.metadata)
    return RunDetail(
        row=RunRow(
            r.id,
            _label(metadata, r.retriever, r.id),
            r.status,
            int(n_queries),
            r.started_at,
            r.finished_at,
        ),
        metadata=metadata,
        code_version=r.code_version,
        protocol={
            "warmup": r.warmup_n,
            "repetitions": r.repetitions,
            "concurrency": r.concurrency,
        },
        hardware=f"{r.device} ({r.os})",
        notes=r.notes,
        model_load_ms=model_load,
        n_results=n_results,
        n_metrics=int(n_metrics),
        timings=stats,
    )


def format_runs(rows: list[RunRow]) -> str:
    if not rows:
        return "no runs"
    lines = [f"{'id':>5}  {'status':<9} {'queries':>7}  {'started':<19} {'finished':<19}  config"]
    for r in rows:
        fin = r.finished_at.strftime("%Y-%m-%d %H:%M:%S") if r.finished_at else "-"
        lines.append(
            f"{r.id:>5}  {r.status:<9} {r.n_queries:>7}  "
            f"{r.started_at.strftime('%Y-%m-%d %H:%M:%S'):<19} {fin:<19}  {r.config}"
        )
    return "\n".join(lines)


def format_run(d: RunDetail) -> str:
    fin = d.row.finished_at.isoformat(timespec="seconds") if d.row.finished_at else "-"
    lines = [
        f"run {d.row.id}: {d.row.config}",
        f"  status: {d.row.status}" + (f" ({d.notes})" if d.notes else ""),
        f"  queries: {d.row.n_queries}  results: {d.n_results}  metrics: {d.n_metrics}",
        f"  started: {d.row.started_at.isoformat(timespec='seconds')}  finished: {fin}",
        f"  code: {d.code_version}  hardware: {d.hardware}",
        "  protocol: " + ", ".join(f"{k}={v}" for k, v in d.protocol.items()),
        f"  final_ks: {d.metadata.get('final_ks')}  candidate_k: {d.metadata.get('candidate_k')}",
    ]
    if d.model_load_ms is not None:
        lines.append(f"  model_load (cold start): {d.model_load_ms:.1f} ms")
    if d.timings:
        lines.append(f"  {'stage':<12} {'n':>6} {'p50 ms':>9} {'p95 ms':>9} {'mean ms':>9}")
        for t in d.timings:
            lines.append(f"  {t.stage:<12} {t.n:>6} {t.p50:>9.3f} {t.p95:>9.3f} {t.mean:>9.3f}")
    return "\n".join(lines)


@dataclass(frozen=True)
class RunComparison:
    """Two runs of one config compared: per-query top-k overlap and aggregate metric drift."""

    a: int
    b: int
    stage: str
    k: int
    n_queries: int
    n_only_a: int
    n_only_b: int
    jaccard_min: float
    jaccard_mean: float
    n_below_threshold: int
    n_metrics: int
    max_metric_diff: float
    worst_metric: str | None

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _final_rankings(engine: Engine, run_id: int) -> tuple[str, dict[str, list[int]]]:
    """The last stage's ranked chunk ids per query external id."""
    with engine.connect() as conn:
        rows = conn.execute(
            select(
                s.query.c.external_id,
                s.run_result.c.stage,
                s.run_result.c.rank,
                s.run_result.c.chunk_id,
            )
            .join(s.query, s.query.c.id == s.run_result.c.query_id)
            .where(s.run_result.c.run_id == run_id)
            .order_by(s.run_result.c.query_id, s.run_result.c.rank)
        ).all()
    stage = "rerank" if any(r.stage == "rerank" for r in rows) else "retrieve"
    ranked: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        if r.stage == stage:
            ranked[r.external_id].append(r.chunk_id)
    return stage, dict(ranked)


def compare_runs(
    engine: Engine, a: int, b: int, *, k: int = 10, threshold: float = 0.99
) -> RunComparison:
    """Jaccard@k of the final-stage top-k per query plus the largest aggregate metric difference.

    Metrics are compared where both runs have a stored aggregate (run `mmrag score` on both).
    """
    stage_a, ranked_a = _final_rankings(engine, a)
    stage_b, ranked_b = _final_rankings(engine, b)
    if stage_a != stage_b:
        raise ValueError(f"run {a} ends at stage {stage_a!r} but run {b} at {stage_b!r}")
    shared = sorted(set(ranked_a) & set(ranked_b))
    jaccards = []
    for q in shared:
        top_a, top_b = set(ranked_a[q][:k]), set(ranked_b[q][:k])
        jaccards.append(len(top_a & top_b) / len(top_a | top_b) if top_a | top_b else 1.0)

    def metrics(run_id: int) -> dict[tuple[Any, ...], float]:
        return {
            (r["stage"], r["policy"], r["policy_version"], r["metric"], r["k"]): r["value"]
            for r in aggregate_rows(engine, run_id)
            if not str(r["metric"]).startswith("lift_")
        }

    ma, mb = metrics(a), metrics(b)
    diffs = {key: abs(ma[key] - mb[key]) for key in ma.keys() & mb.keys()}
    worst = max(diffs, key=lambda key: diffs[key]) if diffs else None
    return RunComparison(
        a=a,
        b=b,
        stage=stage_a,
        k=k,
        n_queries=len(shared),
        n_only_a=len(set(ranked_a) - set(ranked_b)),
        n_only_b=len(set(ranked_b) - set(ranked_a)),
        jaccard_min=min(jaccards, default=1.0),
        jaccard_mean=sum(jaccards) / len(jaccards) if jaccards else 1.0,
        n_below_threshold=sum(1 for j in jaccards if j < threshold),
        n_metrics=len(diffs),
        max_metric_diff=diffs[worst] if worst else 0.0,
        worst_metric="/".join(str(x) for x in worst) if worst else None,
    )


def format_comparison(c: RunComparison) -> str:
    return "\n".join(
        [
            f"run {c.a} vs run {c.b} ({c.stage} stage, {c.n_queries} shared queries; "
            f"only in a: {c.n_only_a}, only in b: {c.n_only_b})",
            f"  jaccard@{c.k}: min {c.jaccard_min:.4f}  mean {c.jaccard_mean:.4f}  "
            f"below threshold: {c.n_below_threshold}",
            f"  metrics compared: {c.n_metrics}  max |diff|: {c.max_metric_diff:.6f}"
            + (f" ({c.worst_metric})" if c.worst_metric else ""),
        ]
    )
