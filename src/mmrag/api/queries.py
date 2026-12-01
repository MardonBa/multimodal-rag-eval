"""Read-only database queries behind the API. Every function takes an Engine and returns models."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from sqlalchemy import Engine, and_, func, select, tuple_

from mmrag.api import models as m
from mmrag.db import schema as s
from mmrag.interfaces.types import GoldItem as CoreGold
from mmrag.interfaces.types import Locator as CoreLocator
from mmrag.run.inspect import show_run
from mmrag.score.policies import get_policy

POLICY = "page"
TEXT_LIMIT = 2000


def _reranker(axes: dict[str, Any]) -> str | None:
    name = axes.get("reranker")
    return None if name in (None, "", "none") else str(name)


def _final_stage(meta: dict[str, Any]) -> str:
    return "rerank" if _reranker(meta.get("axes") or {}) else "retrieve"


def _metric_rows(engine: Engine, run_ids: list[int], names: tuple[str, ...]) -> list[Any]:
    """Untagged, run-level, page-policy metric rows for the given runs."""
    if not run_ids:
        return []
    rm = s.run_metric
    stmt = select(
        rm.c.run_id, rm.c.stage, rm.c.metric, rm.c.k, rm.c.value, rm.c.ci_low, rm.c.ci_high,
        rm.c.params,
    ).where(
        rm.c.run_id.in_(run_ids),
        rm.c.query_id.is_(None),
        rm.c.relevance_policy == POLICY,
        rm.c.metric.in_(names),
        rm.c.params["tag"].as_string().is_(None),
    )  # fmt: skip
    with engine.connect() as conn:
        return list(conn.execute(stmt).all())


def _mv(row: Any) -> m.MetricValue:
    n = (row.params or {}).get("n")
    return m.MetricValue(
        value=float(row.value),
        ci_low=row.ci_low,
        ci_high=row.ci_high,
        n=int(n) if n is not None else None,
    )


def _summaries(engine: Engine, where: Any = None) -> list[m.RunSummary]:
    r, pc, hw = s.run, s.pipeline_config, s.hardware
    stmt = (
        select(
            r.c.id,
            r.c.status,
            r.c.metadata,
            r.c.started_at,
            r.c.finished_at,
            pc.c.retriever,
            hw.c.device,
        )
        .select_from(r.join(pc).join(hw))
        .order_by(r.c.id)
    )
    if where is not None:
        stmt = stmt.where(where)
    with engine.connect() as conn:
        rows = conn.execute(stmt).all()
        ids = [row.id for row in rows]
        p50: dict[int, float] = {}
        if ids:
            p50 = {
                t.run_id: float(t.p50)
                for t in conn.execute(
                    select(
                        s.run_timing.c.run_id,
                        func.percentile_cont(0.5).within_group(s.run_timing.c.ms).label("p50"),
                    )
                    .where(s.run_timing.c.run_id.in_(ids), s.run_timing.c.stage == "total")
                    .group_by(s.run_timing.c.run_id)
                )
            }
    finals = {row.id: _final_stage(row.metadata or {}) for row in rows}
    ndcg: dict[int, m.MetricValue] = {}
    lift: dict[int, m.MetricValue] = {}
    for mr in _metric_rows(engine, ids, ("ndcg", "lift_ndcg")):
        if mr.k != 10:
            continue
        if mr.metric == "ndcg" and mr.stage == finals[mr.run_id]:
            ndcg[mr.run_id] = _mv(mr)
        elif mr.metric == "lift_ndcg":
            lift[mr.run_id] = _mv(mr)
    out = []
    for row in rows:
        meta: dict[str, Any] = row.metadata or {}
        axes: dict[str, Any] = meta.get("axes") or {}
        out.append(
            m.RunSummary(
                id=row.id,
                label=str(meta.get("label") or f"{row.retriever} (run {row.id})"),
                experiment=meta.get("experiment"),
                dataset=meta.get("dataset"),
                query_set=meta.get("query_set"),
                status=row.status,
                chunker=axes.get("chunker"),
                retriever=row.retriever,
                embedder=axes.get("embedder"),
                mode=axes.get("mode"),
                dim=axes.get("dim"),
                reranker=_reranker(axes),
                reranker_mode=axes.get("reranker_mode") if _reranker(axes) else None,
                final_stage=finals[row.id],  # pyright: ignore[reportArgumentType]
                device=row.device,
                ndcg10=ndcg.get(row.id),
                lift_ndcg10=lift.get(row.id),
                total_p50_ms=p50.get(row.id),
                started_at=row.started_at,
                finished_at=row.finished_at,
            )
        )
    return out


def list_experiments(engine: Engine) -> list[m.Experiment]:
    exp = s.run.c.metadata["experiment"].as_string()
    ds = s.run.c.metadata["dataset"].as_string()
    stmt = (
        select(
            exp.label("name"),
            func.count().label("runs"),
            func.count().filter(s.run.c.status == "complete").label("complete"),
            func.array_agg(func.distinct(ds)).label("datasets"),
        )
        .where(exp.is_not(None))
        .group_by(exp)
        .order_by(exp)
    )
    with engine.connect() as conn:
        return [
            m.Experiment(
                name=r.name,
                runs=r.runs,
                complete=r.complete,
                datasets=sorted(d for d in r.datasets if d),
            )
            for r in conn.execute(stmt)
        ]


def list_runs(
    engine: Engine,
    *,
    experiment: str | None = None,
    dataset: str | None = None,
    status: str | None = None,
    offset: int = 0,
    limit: int = 100,
) -> m.RunList:
    conds = []
    if experiment:
        conds.append(s.run.c.metadata["experiment"].as_string() == experiment)
    if dataset:
        conds.append(s.run.c.metadata["dataset"].as_string() == dataset)
    if status:
        conds.append(s.run.c.status == status)
    items = _summaries(engine, and_(*conds) if conds else None)
    return m.RunList(total=len(items), items=items[offset : offset + limit])


def get_run(engine: Engine, run_id: int) -> m.RunDetail | None:
    found = _summaries(engine, s.run.c.id == run_id)
    detail = show_run(engine, run_id)
    if not found or detail is None:
        return None
    summary = found[0]
    metrics: dict[str, m.MetricValue] = {}
    for mr in _metric_rows(engine, [run_id], ("ndcg", "evidence_recall", "mrr", "hit")):
        if mr.stage != summary.final_stage:
            continue
        metrics[mr.metric if mr.k is None else f"{mr.metric}@{mr.k}"] = _mv(mr)
    meta = detail.metadata
    return m.RunDetail(
        summary=summary,
        hardware=detail.hardware,
        code_version=detail.code_version,
        protocol=detail.protocol,
        candidate_k=meta.get("candidate_k"),
        final_ks=list(meta.get("final_ks") or []),
        notes=detail.notes,
        model_load_ms=detail.model_load_ms,
        n_queries=detail.row.n_queries,
        timings=[
            m.StageTiming(stage=t.stage, n=t.n, p50_ms=t.p50, p95_ms=t.p95, mean_ms=t.mean)
            for t in detail.timings
        ],
        metrics=dict(sorted(metrics.items())),
    )


def list_run_queries(
    engine: Engine, run_id: int, *, offset: int = 0, limit: int = 100, sort: str = "ndcg"
) -> m.QueryScoreList | None:
    found = _summaries(engine, s.run.c.id == run_id)
    if not found:
        return None
    stage = found[0].final_stage
    rm, q = s.run_metric, s.query
    score = (
        select(rm.c.query_id, rm.c.value)
        .where(
            rm.c.run_id == run_id,
            rm.c.query_id.is_not(None),
            rm.c.stage == stage,
            rm.c.relevance_policy == POLICY,
            rm.c.metric == "ndcg",
            rm.c.k == 10,
        )
        .subquery()
    )
    ran = select(func.distinct(s.run_result.c.query_id)).where(s.run_result.c.run_id == run_id)
    order = [score.c.value.asc().nulls_last(), q.c.id] if sort == "ndcg" else [q.c.id]
    stmt = (
        select(q.c.id, q.c.external_id, q.c.text, q.c.tags, score.c.value)
        .select_from(q.outerjoin(score, score.c.query_id == q.c.id))
        .where(q.c.id.in_(ran))
        .order_by(*order)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).all()
    items = [
        m.QueryScore(
            query_id=r.id,
            external_id=r.external_id,
            text=r.text,
            tags=list(r.tags or []),
            ndcg10=r.value,
        )
        for r in rows
    ]
    return m.QueryScoreList(total=len(items), items=items[offset : offset + limit])


def _page_images(conn: Any, keys: set[tuple[int, int]]) -> dict[tuple[int, int], str | None]:
    if not keys:
        return {}
    rows = conn.execute(
        select(s.page.c.document_id, s.page.c.page_no, s.page.c.image_blob_hash).where(
            tuple_(s.page.c.document_id, s.page.c.page_no).in_(list(keys))
        )
    ).all()
    return {(r.document_id, r.page_no): r.image_blob_hash for r in rows}


def _loc(row: Any) -> m.Locator:
    return m.Locator(
        document=row.doc_ext,
        page_no=row.page_no,
        char_start=row.char_start,
        char_end=row.char_end,
        bboxes=[list(b) for b in row.bboxes] if row.bboxes else None,
    )


def _core(row: Any) -> CoreLocator:
    return CoreLocator(
        row.doc_ext,
        row.page_no,
        row.char_start,
        row.char_end,
        tuple(tuple(b) for b in row.bboxes) if row.bboxes else None,  # pyright: ignore[reportArgumentType]
    )


def gold_rows(conn: Any, query_id: int) -> list[Any]:
    """A query's `gold_evidence` rows, each with its document's external id (`doc_ext`)."""
    return list(
        conn.execute(
            select(s.gold_evidence, s.document.c.external_id.label("doc_ext"))
            .select_from(s.gold_evidence.join(s.document))
            .where(s.gold_evidence.c.query_id == query_id)
            .order_by(s.gold_evidence.c.id)
        ).all()
    )


def gold_items(conn: Any, golds: list[Any]) -> list[m.GoldItem]:
    images = _page_images(
        conn, {(g.document_id, g.page_no) for g in golds if g.page_no is not None}
    )
    return [
        m.GoldItem(
            locator=_loc(g),
            grade=int(g.grade),
            page_image_blob=images.get((g.document_id, g.page_no)),
        )
        for g in golds
    ]


def describe_chunks(conn: Any, chunk_ids: set[int], golds: list[Any]) -> dict[int, m.ResultChunk]:
    """Each chunk as a `ResultChunk` (rank 0, no score; callers fill those in), with its spans,
    first page image and whether it covers a gold item under the page policy."""
    if not chunk_ids:
        return {}
    rows = conn.execute(
        select(s.chunk.c.id, s.chunk.c.modality, s.chunk.c.text, s.chunk.c.image_blob_hash).where(
            s.chunk.c.id.in_(chunk_ids)
        )
    ).all()
    spans = conn.execute(
        select(s.chunk_span, s.document.c.external_id.label("doc_ext"))
        .select_from(s.chunk_span.join(s.document))
        .where(s.chunk_span.c.chunk_id.in_(chunk_ids))
        .order_by(s.chunk_span.c.id)
    ).all()
    images = _page_images(
        conn, {(sp.document_id, sp.page_no) for sp in spans if sp.page_no is not None}
    )
    spans_by_chunk: dict[int, list[Any]] = defaultdict(list)
    for sp in spans:
        spans_by_chunk[sp.chunk_id].append(sp)
    gold_core = [CoreGold(_core(g), int(g.grade)) for g in golds]
    policy = get_policy(POLICY)
    out: dict[int, m.ResultChunk] = {}
    for r in rows:
        cs = spans_by_chunk.get(r.id, [])
        first = next((sp for sp in cs if sp.page_no is not None), None)
        core_spans = [_core(sp) for sp in cs]
        out[r.id] = m.ResultChunk(
            rank=0,
            score=None,
            chunk_id=r.id,
            modality=r.modality,
            text=(r.text or "")[:TEXT_LIMIT] or None,
            image_blob=r.image_blob_hash,
            spans=[_loc(sp) for sp in cs],
            page_image_blob=images.get((first.document_id, first.page_no)) if first else None,
            relevant=any(policy.covers(core_spans, g) for g in gold_core),
        )
    return out


def get_run_query(engine: Engine, run_id: int, query_id: int) -> m.QueryResults | None:
    found = _summaries(engine, s.run.c.id == run_id)
    if not found:
        return None
    summary = found[0]
    with engine.connect() as conn:
        qrow = conn.execute(
            select(s.query.c.id, s.query.c.external_id, s.query.c.text, s.query.c.tags).where(
                s.query.c.id == query_id
            )
        ).first()
        if qrow is None:
            return None
        results = conn.execute(
            select(
                s.run_result.c.stage,
                s.run_result.c.rank,
                s.run_result.c.score,
                s.run_result.c.chunk_id,
            )
            .where(s.run_result.c.run_id == run_id, s.run_result.c.query_id == query_id)
            .order_by(s.run_result.c.stage, s.run_result.c.rank)
        ).all()
        if not results:
            return None
        golds = gold_rows(conn, query_id)
        chunks = describe_chunks(conn, {r.chunk_id for r in results}, golds)
        gold = gold_items(conn, golds)
        timings = {
            t.stage: float(t.ms)
            for t in conn.execute(
                select(s.run_timing.c.stage, s.run_timing.c.ms).where(
                    s.run_timing.c.run_id == run_id,
                    s.run_timing.c.query_id == query_id,
                    s.run_timing.c.repetition == 0,
                )
            )
        }
        score = conn.execute(
            select(s.run_metric.c.value).where(
                s.run_metric.c.run_id == run_id,
                s.run_metric.c.query_id == query_id,
                s.run_metric.c.stage == summary.final_stage,
                s.run_metric.c.relevance_policy == POLICY,
                s.run_metric.c.metric == "ndcg",
                s.run_metric.c.k == 10,
            )
        ).scalar()

    by_stage: dict[str, list[m.ResultChunk]] = defaultdict(list)
    for r in results:
        by_stage[r.stage].append(
            chunks[r.chunk_id].model_copy(update={"rank": r.rank, "score": r.score})
        )
    return m.QueryResults(
        run_id=run_id,
        query=m.QueryScore(
            query_id=qrow.id,
            external_id=qrow.external_id,
            text=qrow.text,
            tags=list(qrow.tags or []),
            ndcg10=score,
        ),
        gold=gold,
        retrieve=by_stage.get("retrieve", []),
        rerank=by_stage.get("rerank"),
        timings_ms=timings,
    )
