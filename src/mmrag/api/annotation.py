"""Annotation routes (WS-J): hand-labeled query sets, page search, and gold evidence editing."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import Engine, Text, func, literal_column, select
from sqlalchemy.dialects.postgresql import TSQUERY

from mmrag.annotate import store
from mmrag.api.models import Locator
from mmrag.core.blobstore import BlobStore
from mmrag.db import schema as s

# --------------------------------------------------------------------------- models


class QuerySetSummary(BaseModel):
    id: int
    dataset: str
    slug: str
    source: str
    version: str
    queries: int
    labeled: int = Field(description="Queries with at least one gold item.")
    editable: bool


class DatasetSummary(BaseModel):
    slug: str
    name: str
    version: str
    documents: int
    pages: int
    query_sets: list[QuerySetSummary]


class QuerySetCreate(BaseModel):
    dataset: str
    slug: str
    guidelines_uri: str | None = None


class QueryCreate(BaseModel):
    text: str
    tags: list[str] = []
    reference_answer: str | None = None
    language: str | None = None


class QueryPatch(BaseModel):
    text: str | None = None
    tags: list[str] | None = None
    reference_answer: str | None = None


class EvidenceIn(BaseModel):
    document: str
    page_no: int = Field(ge=1)
    grade: int = Field(1, ge=1, le=3)
    bboxes: list[list[float]] | None = None
    char_start: int | None = None
    char_end: int | None = None
    note: str | None = None


class EvidencePut(BaseModel):
    annotator: str | None = None
    items: list[EvidenceIn]


class EvidenceOut(BaseModel):
    locator: Locator
    grade: int
    annotator: str | None
    note: str | None
    page_image_blob: str | None


class AnnotatedQuery(BaseModel):
    id: int
    external_id: str
    text: str | None
    tags: list[str]
    reference_answer: str | None
    evidence: list[EvidenceOut]


class QuerySetDetail(BaseModel):
    summary: QuerySetSummary
    queries: list[AnnotatedQuery]


class PageHit(BaseModel):
    document: str
    page_no: int
    corpus_id: str
    image_blob: str | None
    snippet: str
    rank: float


class PageDetail(BaseModel):
    document: str
    page_no: int
    corpus_id: str
    image_blob: str | None
    width_px: int | None
    height_px: int | None
    text: str | None
    page_count: int | None


class Created(BaseModel):
    id: int


class Saved(BaseModel):
    items: int


class ExportResult(BaseModel):
    path: str
    pages: int
    queries: int
    qrels: int
    valid: bool
    errors: list[str]
    warnings: list[str]


# --------------------------------------------------------------------------- reads


def _set_summaries(engine: Engine, query_set_id: int | None = None) -> list[QuerySetSummary]:
    labeled = (
        select(func.count(func.distinct(s.gold_evidence.c.query_id)))
        .select_from(s.gold_evidence.join(s.query))
        .where(s.query.c.query_set_id == s.query_set.c.id)
        .scalar_subquery()
    )
    n = (
        select(func.count())
        .select_from(s.query)
        .where(s.query.c.query_set_id == s.query_set.c.id)
        .scalar_subquery()
    )
    stmt = (
        select(s.query_set, s.dataset.c.slug.label("dataset"), n.label("n"), labeled.label("lab"))
        .select_from(s.query_set.join(s.dataset))
        .order_by(s.query_set.c.id)
    )
    if query_set_id is not None:
        stmt = stmt.where(s.query_set.c.id == query_set_id)
    with engine.connect() as conn:
        return [
            QuerySetSummary(
                id=r.id,
                dataset=r.dataset,
                slug=r.slug,
                source=r.source,
                version=r.version,
                queries=int(r.n),
                labeled=int(r.lab),
                editable=r.source == "hand_labeled",
            )
            for r in conn.execute(stmt)
        ]


def list_datasets(engine: Engine) -> list[DatasetSummary]:
    sets = _set_summaries(engine)
    docs = (
        select(func.count())
        .select_from(s.document)
        .where(s.document.c.dataset_id == s.dataset.c.id)
        .scalar_subquery()
    )
    pages = (
        select(func.count())
        .select_from(s.page.join(s.document))
        .where(s.document.c.dataset_id == s.dataset.c.id)
        .scalar_subquery()
    )
    with engine.connect() as conn:
        rows = conn.execute(
            select(
                s.dataset.c.slug,
                s.dataset.c.name,
                s.dataset.c.version,
                docs.label("d"),
                pages.label("p"),
            ).order_by(s.dataset.c.slug)
        ).all()
    return [
        DatasetSummary(
            slug=r.slug,
            name=r.name,
            version=r.version,
            documents=int(r.d),
            pages=int(r.p),
            query_sets=[q for q in sets if q.dataset == r.slug],
        )
        for r in rows
    ]


def _evidence(conn: Any, query_ids: list[int]) -> dict[int, list[EvidenceOut]]:
    out: dict[int, list[EvidenceOut]] = {q: [] for q in query_ids}
    if not query_ids:
        return out
    rows = conn.execute(
        select(s.gold_evidence, s.document.c.external_id.label("doc"), s.page.c.image_blob_hash)
        .select_from(
            s.gold_evidence.join(s.document).outerjoin(
                s.page,
                (s.page.c.document_id == s.gold_evidence.c.document_id)
                & (s.page.c.page_no == s.gold_evidence.c.page_no),
            )
        )
        .where(s.gold_evidence.c.query_id.in_(query_ids))
        .order_by(s.gold_evidence.c.id)
    ).all()
    for g in rows:
        out[g.query_id].append(
            EvidenceOut(
                locator=Locator(
                    document=g.doc,
                    page_no=g.page_no,
                    char_start=g.char_start,
                    char_end=g.char_end,
                    bboxes=[list(b) for b in g.bboxes] if g.bboxes else None,
                ),
                grade=g.grade,
                annotator=g.annotator,
                note=g.note,
                page_image_blob=g.image_blob_hash,
            )
        )
    return out


def query_set_detail(engine: Engine, query_set_id: int) -> QuerySetDetail | None:
    found = _set_summaries(engine, query_set_id)
    if not found:
        return None
    with engine.connect() as conn:
        rows = conn.execute(
            select(s.query).where(s.query.c.query_set_id == query_set_id).order_by(s.query.c.id)
        ).all()
        ev = _evidence(conn, [r.id for r in rows])
    return QuerySetDetail(
        summary=found[0],
        queries=[
            AnnotatedQuery(
                id=r.id,
                external_id=r.external_id,
                text=r.text,
                tags=list(r.tags or []),
                reference_answer=r.reference_answer,
                evidence=ev[r.id],
            )
            for r in rows
        ],
    )


def search_pages(engine: Engine, dataset: str, q: str, limit: int) -> list[PageHit] | None:
    """Full-text page search to find evidence pages (a lookup aid, not a benchmark retriever)."""
    # Any word may match (OR), ranked by how many and how close: a lookup aid, so recall first.
    tsq = func.cast(
        func.replace(func.cast(func.plainto_tsquery("english", q), Text), "&", "|"), TSQUERY
    )
    vec = s.page.c.text_tsv  # stored + GIN-indexed (migration 0002)
    rank = func.ts_rank_cd(vec, tsq).label("rank")
    headline = func.ts_headline(
        "english",
        func.coalesce(s.page.c.canonical_text, ""),
        tsq,
        literal_column("'MaxFragments=2, MaxWords=18, MinWords=6, StartSel=«, StopSel=»'"),
    ).label("snippet")
    with engine.connect() as conn:
        ds = conn.execute(
            select(s.dataset.c.id)
            .where(s.dataset.c.slug == dataset)
            .order_by(s.dataset.c.id.desc())
        ).scalar()
        if ds is None:
            return None
        inner = (
            select(s.page.c.id, rank)
            .select_from(s.page.join(s.document))
            .where(s.document.c.dataset_id == ds, vec.op("@@")(tsq))
            .order_by(rank.desc(), s.page.c.id)
            .limit(limit)
            .subquery()
        )
        rows = conn.execute(
            select(
                s.document.c.external_id.label("doc"),
                s.page.c.page_no,
                s.page.c.external_id,
                s.page.c.image_blob_hash,
                inner.c.rank,
                headline,
            )
            .select_from(inner.join(s.page, s.page.c.id == inner.c.id).join(s.document))
            .order_by(inner.c.rank.desc(), s.page.c.id)
        ).all()
    return [
        PageHit(
            document=r.doc,
            page_no=r.page_no,
            corpus_id=r.external_id,
            image_blob=r.image_blob_hash,
            snippet=r.snippet,
            rank=float(r.rank),
        )
        for r in rows
    ]


def page_detail(engine: Engine, dataset: str, document: str, page_no: int) -> PageDetail | None:
    with engine.connect() as conn:
        r = conn.execute(
            select(s.page, s.document.c.external_id.label("doc"), s.document.c.page_count)
            .select_from(s.page.join(s.document).join(s.dataset))
            .where(
                s.dataset.c.slug == dataset,
                s.document.c.external_id == document,
                s.page.c.page_no == page_no,
            )
            .order_by(s.dataset.c.id.desc())
        ).first()
        if r is None:
            return None
        count = (
            r.page_count
            or conn.execute(
                select(func.max(s.page.c.page_no)).where(s.page.c.document_id == r.document_id)
            ).scalar()
        )
    return PageDetail(
        document=r.doc,
        page_no=r.page_no,
        corpus_id=r.external_id,
        image_blob=r.image_blob_hash,
        width_px=r.width_px,
        height_px=r.height_px,
        text=r.canonical_text,
        page_count=count,
    )


# --------------------------------------------------------------------------- routes


def router(engine: Engine, blobs: BlobStore, data_dir: Path) -> APIRouter:
    r = APIRouter(tags=["annotation"])

    def guard(fn: Any, *args: Any, **kw: Any) -> Any:
        try:
            return fn(*args, **kw)
        except store.NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except store.AnnotationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @r.get("/api/datasets", response_model=list[DatasetSummary], tags=["datasets"])
    def datasets() -> list[DatasetSummary]:  # pyright: ignore[reportUnusedFunction]
        return list_datasets(engine)

    @r.get("/api/datasets/{slug}/pages/search", response_model=list[PageHit], tags=["datasets"])
    def page_search(  # pyright: ignore[reportUnusedFunction]
        slug: str,
        q: Annotated[str, Query(min_length=1, max_length=500)],
        limit: Annotated[int, Query(ge=1, le=100)] = 24,
    ) -> list[PageHit]:
        found = search_pages(engine, slug, q, limit)
        if found is None:
            raise HTTPException(status_code=404, detail=f"dataset {slug} not found")
        return found

    @r.get(
        "/api/datasets/{slug}/pages/{document}/{page_no}",
        response_model=PageDetail,
        tags=["datasets"],
    )
    def page(slug: str, document: str, page_no: int) -> PageDetail:  # pyright: ignore[reportUnusedFunction]
        found = page_detail(engine, slug, document, page_no)
        if found is None:
            raise HTTPException(status_code=404, detail=f"page {document} p.{page_no} not found")
        return found

    @r.get("/api/annotation/query-sets/{query_set_id}", response_model=QuerySetDetail)
    def get_set(query_set_id: int) -> QuerySetDetail:  # pyright: ignore[reportUnusedFunction]
        found = query_set_detail(engine, query_set_id)
        if found is None:
            raise HTTPException(status_code=404, detail=f"query set {query_set_id} not found")
        return found

    @r.post("/api/annotation/query-sets", response_model=Created, status_code=201)
    def create_set(body: QuerySetCreate) -> Created:  # pyright: ignore[reportUnusedFunction]
        return Created(
            id=guard(
                store.create_query_set,
                engine,
                body.dataset,
                body.slug,
                guidelines_uri=body.guidelines_uri,
            )
        )

    @r.post(
        "/api/annotation/query-sets/{query_set_id}/queries", response_model=Created, status_code=201
    )
    def add_query(query_set_id: int, body: QueryCreate) -> Created:  # pyright: ignore[reportUnusedFunction]
        q = store.QueryIn(body.text, body.tags, body.reference_answer, body.language)
        return Created(id=guard(store.add_query, engine, query_set_id, q))

    @r.patch("/api/annotation/queries/{query_id}", response_model=Saved)
    def patch_query(query_id: int, body: QueryPatch) -> Saved:  # pyright: ignore[reportUnusedFunction]
        guard(
            store.update_query,
            engine,
            query_id,
            text=body.text,
            tags=body.tags,
            reference_answer=body.reference_answer,
        )
        return Saved(items=1)

    @r.delete("/api/annotation/queries/{query_id}", response_model=Saved)
    def remove_query(query_id: int) -> Saved:  # pyright: ignore[reportUnusedFunction]
        guard(store.delete_query, engine, query_id)
        return Saved(items=1)

    @r.put("/api/annotation/queries/{query_id}/evidence", response_model=Saved)
    def put_evidence(query_id: int, body: EvidencePut) -> Saved:  # pyright: ignore[reportUnusedFunction]
        items = [
            store.Evidence(
                e.document, e.page_no, e.grade, e.bboxes, e.char_start, e.char_end, e.note
            )
            for e in body.items
        ]
        n = guard(store.set_evidence, engine, query_id, items, annotator=body.annotator)
        return Saved(items=n)

    @r.post("/api/annotation/query-sets/{query_set_id}/export", response_model=ExportResult)
    def export(  # pyright: ignore[reportUnusedFunction]
        query_set_id: int, gold_pages_only: bool = False
    ) -> ExportResult:
        from mmrag.annotate.export import export_query_set
        from mmrag.datasets import get_adapter, validate_stream

        found = query_set_detail(engine, query_set_id)
        if found is None:
            raise HTTPException(status_code=404, detail=f"query set {query_set_id} not found")
        if not found.summary.editable:
            raise HTTPException(status_code=400, detail="only hand_labeled sets are exported here")
        out = data_dir / "exports" / f"{found.summary.dataset}__{found.summary.slug}"
        summary = export_query_set(
            engine, blobs, query_set_id, out, gold_pages_only=gold_pages_only, overwrite=True
        )
        # Images were decoded when the base dataset was ingested; skip re-decoding them here.
        report = validate_stream(
            get_adapter(None, str(out)).stream(str(out), None), decode_images=False
        )
        return ExportResult(
            path=str(out),
            pages=summary.pages,
            queries=summary.queries,
            qrels=summary.qrels,
            valid=report.ok,
            errors=[f"{i.code}: {i.message}" for i in report.errors],
            warnings=[f"{i.code}: {i.message}" for i in report.warnings],
        )

    return r
