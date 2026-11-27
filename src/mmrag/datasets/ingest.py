"""Ingest a dataset into the database: documents/pages (streamed shard by shard), queries,
and gold evidence. Idempotent: same (slug, version) adds no rows on a re-run, and an
interrupted corpus pass resumes where it stopped."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Connection, Engine, insert, literal, select, text, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert

from mmrag.core.blobstore import BlobStore
from mmrag.datasets.adapters import get_adapter
from mmrag.datasets.model import ContractStream, DatasetLoadError
from mmrag.datasets.parquet import image_size
from mmrag.datasets.source import default_slug
from mmrag.datasets.validate import ValidationReport, validate_stream
from mmrag.db import schema as s
from mmrag.interfaces.types import CorpusRow, QrelRow

log = logging.getLogger(__name__)

PAGE_BATCH = 64


class IngestValidationError(DatasetLoadError):
    def __init__(self, report: ValidationReport) -> None:
        self.report = report
        detail = "; ".join(f"{i.code}: {i.message}" for i in report.errors[:5])
        super().__init__(f"dataset failed validation ({sorted(report.error_codes)}): {detail}")


@dataclass
class IngestReport:
    dataset_id: int
    query_set_id: int
    slug: str
    version: str
    counts: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _merge_metadata(conn: Connection, table: Any, row_id: int, patch: Mapping[str, Any]) -> None:
    conn.execute(
        update(table)
        .where(table.c.id == row_id)
        .values(metadata=table.c["metadata"].op("||")(literal(dict(patch), JSONB)))
    )


def _ensure_dataset(
    engine: Engine, stream: ContractStream, slug: str, loader: Any
) -> tuple[int, bool]:
    values = {
        "slug": slug,
        "name": stream.name or slug,
        "version": stream.version,
        "work_type": stream.card.work_type,
        "modalities": list(stream.card.modalities),
        "source_url": stream.source_url,
        "license": stream.card.license,
        "loader": loader.name,
        "loader_version": loader.version,
        "contract_version": stream.card.contract_version,
        "metadata": {**stream.metadata, "ingest": {"status": "ingesting"}},
    }
    with engine.begin() as conn:
        new = conn.execute(
            pg_insert(s.dataset)
            .values(**values)
            .on_conflict_do_nothing(index_elements=["slug", "version"])
            .returning(s.dataset.c.id)
        ).scalar()
        if new is not None:
            return int(new), True
        row = conn.execute(
            select(s.dataset.c.id).where(
                s.dataset.c.slug == slug, s.dataset.c.version == stream.version
            )
        ).scalar_one()
        return int(row), False


def _find_dataset(engine: Engine, slug: str, version: str) -> int | None:
    with engine.connect() as conn:
        found = conn.execute(
            select(s.dataset.c.id).where(s.dataset.c.slug == slug, s.dataset.c.version == version)
        ).scalar()
    return None if found is None else int(found)


def _ingest_state(engine: Engine, dataset_id: int) -> dict[str, Any]:
    with engine.connect() as conn:
        meta = conn.execute(
            select(s.dataset.c["metadata"]).where(s.dataset.c.id == dataset_id)
        ).scalar_one()
    return dict(meta.get("ingest", {}))


def _insert_pages(
    engine: Engine,
    blobs: BlobStore,
    stream: ContractStream,
    dataset_id: int,
    rows: list[CorpusRow],
    doc_ids: dict[str, int],
    counts: dict[str, int],
) -> None:
    prepared: list[tuple[CorpusRow, str | None, tuple[int, int] | None]] = []
    for row in rows:
        blob = size = None
        if row.image is not None:
            try:
                size = image_size(row.image)
            except Exception as exc:
                raise DatasetLoadError(f"undecodable image for {row.corpus_id!r}: {exc}") from exc
            blob = blobs.put_bytes(row.image)
        prepared.append((row, blob, size))
    with engine.begin() as conn:
        for row, _, _ in prepared:
            ext = row.doc_id or row.corpus_id
            if ext in doc_ids:
                continue
            res = conn.execute(
                pg_insert(s.document)
                .values(
                    dataset_id=dataset_id,
                    external_id=ext,
                    title=row.title,
                    metadata=dict(stream.document_metadata.get(ext, {})),
                )
                .on_conflict_do_nothing(index_elements=["dataset_id", "external_id"])
                .returning(s.document.c.id)
            ).scalar()
            if res is None:
                res = conn.execute(
                    select(s.document.c.id).where(
                        s.document.c.dataset_id == dataset_id, s.document.c.external_id == ext
                    )
                ).scalar_one()
            else:
                counts["documents_added"] += 1
            doc_ids[ext] = int(res)
        values = [
            {
                "document_id": doc_ids[row.doc_id or row.corpus_id],
                "page_no": row.page_no or 1,
                "external_id": row.corpus_id,
                "image_blob_hash": blob,
                "width_px": size[0] if size else None,
                "height_px": size[1] if size else None,
                "canonical_text": row.text,
                "text_source": stream.text_source if row.text is not None else None,
                "text_extractor": stream.text_extractor if row.text is not None else None,
                "text_extractor_version": (
                    stream.text_extractor_version if row.text is not None else None
                ),
                "metadata": dict(row.metadata),
            }
            for row, blob, size in prepared
        ]
        conn.execute(
            pg_insert(s.page)
            .values(values)
            .on_conflict_do_nothing(index_elements=["document_id", "page_no"])
        )


def _ingest_corpus(
    engine: Engine, blobs: BlobStore, stream: ContractStream, dataset_id: int
) -> dict[str, int]:
    counts = {"documents_added": 0, "pages_added": 0}
    pages_sql = (
        "SELECT count(*) FROM page p JOIN document d ON p.document_id = d.id "
        "WHERE d.dataset_id = :ds"
    )
    with engine.connect() as conn:
        pages_before = int(conn.execute(text(pages_sql), {"ds": dataset_id}).scalar_one())
        doc_ids = {
            r.external_id: int(r.id)
            for r in conn.execute(
                select(s.document.c.id, s.document.c.external_id).where(
                    s.document.c.dataset_id == dataset_id
                )
            )
        }
    batch: list[CorpusRow] = []
    seen = 0
    for row in stream.corpus(True):
        batch.append(row)
        if len(batch) >= PAGE_BATCH:
            _insert_pages(engine, blobs, stream, dataset_id, batch, doc_ids, counts)
            seen += len(batch)
            batch = []
            if seen % (PAGE_BATCH * 10) == 0:
                log.info("ingested %d pages", seen)
    if batch:
        _insert_pages(engine, blobs, stream, dataset_id, batch, doc_ids, counts)
        seen += len(batch)
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE document d SET page_count = "
                "(SELECT count(*) FROM page p WHERE p.document_id = d.id) "
                "WHERE d.dataset_id = :ds"
            ),
            {"ds": dataset_id},
        )
        counts["documents"] = int(
            conn.execute(
                text("SELECT count(*) FROM document WHERE dataset_id = :ds"), {"ds": dataset_id}
            ).scalar_one()
        )
        counts["pages"] = int(conn.execute(text(pages_sql), {"ds": dataset_id}).scalar_one())
        counts["pages_added"] = counts["pages"] - pages_before
    return counts


def _qrel_values(
    qr: QrelRow,
    query_pk: int,
    page: Mapping[str, tuple[int, int]],
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    document_id, page_no = page[qr.corpus_id]
    note = None
    if meta.get("annotators"):
        note = "annotators: " + ",".join(str(a) for a in meta["annotators"])
    return {
        "query_id": query_pk,
        "document_id": document_id,
        "page_no": page_no,
        "char_start": qr.char_start,
        "char_end": qr.char_end,
        "bboxes": [list(b) for b in qr.bboxes] if qr.bboxes else None,
        "grade": qr.score,
        "note": note,
        "metadata": dict(meta),
    }


def _existing_query_set(engine: Engine, dataset_id: int, qs_slug: str, version: str) -> Any:
    with engine.connect() as conn:
        return conn.execute(
            select(s.query_set.c.id, s.query_set.c["metadata"]).where(
                s.query_set.c.dataset_id == dataset_id,
                s.query_set.c.slug == qs_slug,
                s.query_set.c.version == version,
            )
        ).first()


def _completed(engine: Engine, slug: str, version: str, qs_slug: str) -> IngestReport | None:
    """The stored report when this exact (slug, version, query set) is already ingested."""
    dataset_id = _find_dataset(engine, slug, version)
    if dataset_id is None:
        return None
    state = _ingest_state(engine, dataset_id)
    done = _existing_query_set(engine, dataset_id, qs_slug, version)
    if state.get("status") != "complete" or done is None:
        return None
    return IngestReport(
        dataset_id=dataset_id,
        query_set_id=int(done.id),
        slug=slug,
        version=version,
        counts={**state["counts"], **dict(done.metadata.get("ingest", {})), "rows_added": 0},
        warnings=list(done.metadata.get("warnings", [])),
    )


def _ingest_queries(
    engine: Engine,
    blobs: BlobStore,
    stream: ContractStream,
    dataset_id: int,
    qs_slug: str,
    validation: ValidationReport,
) -> tuple[int, dict[str, Any], bool]:
    """Create the query set with its queries and gold in ONE transaction (all or nothing)."""
    existing = _existing_query_set(engine, dataset_id, qs_slug, stream.version)
    if existing is not None:
        return int(existing.id), dict(existing.metadata.get("ingest", {})), False
    labels = stream.labels

    image_hashes = {q.query_id: blobs.put_bytes(q.image) for q in labels.queries if q.image}
    stats = dict(labels.stats)
    qrels = [q for q in labels.qrels if q.score > 0]
    with engine.begin() as conn:
        pages = {
            r.external_id: (int(r.document_id), int(r.page_no))
            for r in conn.execute(
                select(s.page.c.external_id, s.page.c.document_id, s.page.c.page_no)
                .select_from(s.page.join(s.document, s.page.c.document_id == s.document.c.id))
                .where(s.document.c.dataset_id == dataset_id)
            )
        }
        qs_id = int(
            conn.execute(
                insert(s.query_set)
                .values(
                    dataset_id=dataset_id,
                    slug=qs_slug,
                    source="benchmark",
                    version=stream.version,
                    license=stream.card.license,
                )
                .returning(s.query_set.c.id)
            ).scalar_one()
        )
        query_pks: dict[str, int] = {}
        for start in range(0, len(labels.queries), 1000):
            chunk = labels.queries[start : start + 1000]
            rows = conn.execute(
                insert(s.query)
                .values(
                    [
                        {
                            "query_set_id": qs_id,
                            "external_id": q.query_id,
                            "text": q.text,
                            "image_blob_hash": image_hashes.get(q.query_id),
                            "reference_answer": q.answer,
                            "tags": list(q.tags),
                            "language": q.language,
                        }
                        for q in chunk
                    ]
                )
                .returning(s.query.c.id, s.query.c.external_id)
            )
            query_pks.update({r.external_id: int(r.id) for r in rows})
        for start in range(0, len(qrels), 1000):
            conn.execute(
                insert(s.gold_evidence).values(
                    [
                        _qrel_values(
                            qr,
                            query_pks[qr.query_id],
                            pages,
                            labels.qrel_meta.get((qr.query_id, qr.corpus_id), {}),
                        )
                        for qr in qrels[start : start + 1000]
                    ]
                )
            )
        stats |= {
            "queries": len(query_pks),
            "gold_evidence": len(qrels),
            "gold_page_level": sum(1 for q in qrels if not q.bboxes and q.char_start is None),
            "gold_region": sum(1 for q in qrels if q.bboxes),
            "gold_span": sum(1 for q in qrels if q.char_start is not None),
        }
        _merge_metadata(
            conn,
            s.query_set,
            qs_id,
            {
                "ingest": stats,
                "warnings": labels.warnings + [i.message for i in validation.warnings],
            },
        )
    return qs_id, stats, True


def ingest_dataset(
    engine: Engine,
    blobs: BlobStore,
    source: str,
    *,
    adapter: str | None = None,
    revision: str | None = None,
    slug: str | None = None,
    query_language: str | None = None,
    column_map: Mapping[str, str] | None = None,
) -> IngestReport:
    loader = get_adapter(adapter, source, query_language=query_language, column_map=column_map)
    slug = slug or default_slug(source)
    qs_slug = slug if query_language is None else f"{slug}-{query_language}"
    hint = loader.version_hint(source, revision)
    if hint is not None:
        done = _completed(engine, slug, hint, qs_slug)
        if done is not None:
            return done
    stream = loader.stream(source, revision)
    done = _completed(engine, slug, stream.version, qs_slug)
    if done is not None:
        return done
    existing_id = _find_dataset(engine, slug, stream.version)
    state = _ingest_state(engine, existing_id) if existing_id is not None else {}
    validation = validate_stream(stream, decode_images=False)
    if not validation.ok:
        raise IngestValidationError(validation)
    dataset_id, created = _ensure_dataset(engine, stream, slug, loader)
    added = 1 if created else 0
    corpus_counts: dict[str, Any]
    if state.get("status") == "complete":
        corpus_counts = dict(state["counts"])
    else:
        counts = _ingest_corpus(engine, blobs, stream, dataset_id)
        added += counts["documents_added"] + counts["pages_added"]
        corpus_counts = {k: v for k, v in counts.items() if not k.endswith("_added")}
        with engine.begin() as conn:
            _merge_metadata(
                conn,
                s.dataset,
                dataset_id,
                {"ingest": {"status": "complete", "counts": corpus_counts}},
            )
    qs_id, qs_stats, qs_created = _ingest_queries(
        engine, blobs, stream, dataset_id, qs_slug, validation
    )
    if qs_created:
        added += 1 + qs_stats["queries"] + qs_stats["gold_evidence"]
    counts_out = {**corpus_counts, **qs_stats, "rows_added": added}
    warnings = list(stream.labels.warnings) + [i.message for i in validation.warnings]
    log.info("ingested %s@%s: %s", slug, stream.version, counts_out)
    return IngestReport(
        dataset_id=dataset_id,
        query_set_id=qs_id,
        slug=slug,
        version=stream.version,
        counts=counts_out,
        warnings=warnings,
    )
