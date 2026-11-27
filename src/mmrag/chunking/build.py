"""Build (and cache) a `chunk_set` for a dataset by running a chunker over its pages."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from itertools import groupby
from typing import Any

import numpy as np
from sqlalchemy import Connection, Engine, delete, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from mmrag.core.hashing import config_hash
from mmrag.db import schema as s
from mmrag.interfaces.protocols import Chunker
from mmrag.interfaces.types import ChunkOut, DocumentInput, PageInput

log = logging.getLogger(__name__)

FLUSH_CHUNKS = 2000
_LOCK_NAMESPACE = 0x6D6D6368  # "mmch": advisory-lock key space for chunk-set builds


def chunk_set_config_hash(chunker: Chunker, dataset_slug: str, dataset_version: str) -> str:
    """The `chunk_set.config_hash` for `chunker` over `dataset_slug@dataset_version` (pure)."""
    return config_hash(
        chunker.name,
        chunker.version,
        dict(chunker.params),
        {"dataset": f"{dataset_slug}@{dataset_version}"},
    )


def chunk_set_hash(engine: Engine, dataset_id: int, chunker: Chunker) -> str:
    with engine.connect() as conn:
        row = conn.execute(
            select(s.dataset.c.slug, s.dataset.c.version).where(s.dataset.c.id == dataset_id)
        ).first()
    if row is None:
        raise ValueError(f"no dataset with id {dataset_id}")
    return chunk_set_config_hash(chunker, row.slug, row.version)


def build_chunk_set(engine: Engine, dataset_id: int, chunker: Chunker) -> int:
    """Return the id of the chunk set for (dataset, chunker, params), building it if needed.

    Idempotent: a complete set is returned untouched. A set left `pending`/`building`/`failed`
    by an earlier call is rebuilt from scratch. Concurrent builds of the same set serialize on
    a Postgres advisory lock.
    """
    config = chunk_set_hash(engine, dataset_id, chunker)
    with engine.begin() as conn:
        conn.execute(
            pg_insert(s.chunk_set)
            .values(
                dataset_id=dataset_id,
                chunker=chunker.name,
                chunker_version=chunker.version,
                params=dict(chunker.params),
                config_hash=config,
            )
            .on_conflict_do_nothing(index_elements=["config_hash"])
        )
        set_id = int(
            conn.execute(
                select(s.chunk_set.c.id).where(s.chunk_set.c.config_hash == config)
            ).scalar_one()
        )

    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as lock_conn:
        lock_conn.execute(text("SELECT pg_advisory_lock(:ns, :id)"), _lock_key(set_id))
        try:
            return _build_locked(engine, dataset_id, chunker, set_id)
        finally:
            lock_conn.execute(text("SELECT pg_advisory_unlock(:ns, :id)"), _lock_key(set_id))


def _lock_key(set_id: int) -> dict[str, int]:
    return {"ns": _LOCK_NAMESPACE, "id": set_id}


def _build_locked(engine: Engine, dataset_id: int, chunker: Chunker, set_id: int) -> int:
    with engine.begin() as conn:
        status = conn.execute(
            select(s.chunk_set.c.status).where(s.chunk_set.c.id == set_id)
        ).scalar_one()
        if status == "complete":
            return set_id
        conn.execute(delete(s.chunk).where(s.chunk.c.chunk_set_id == set_id))
        conn.execute(
            update(s.chunk_set).where(s.chunk_set.c.id == set_id).values(status="building")
        )

    started = time.perf_counter()
    try:
        with engine.begin() as conn:
            stats = _populate(engine, conn, dataset_id, chunker, set_id)
            stats["build_seconds"] = round(time.perf_counter() - started, 3)
            conn.execute(
                update(s.chunk_set)
                .where(s.chunk_set.c.id == set_id)
                .values(status="complete", stats=stats)
            )
    except BaseException as exc:
        with engine.begin() as conn:
            conn.execute(
                update(s.chunk_set)
                .where(s.chunk_set.c.id == set_id)
                .values(status="failed", stats={"error": f"{type(exc).__name__}: {exc}"})
            )
        raise
    log.info("chunk_set %d complete: %s", set_id, stats)
    return set_id


def _iter_documents(engine: Engine, dataset_id: int) -> Iterator[tuple[int, DocumentInput]]:
    """Stream (document.id, DocumentInput) straight from the page table, pages in order."""
    stmt = (
        select(
            s.document.c.id.label("document_id"),
            s.document.c.external_id.label("doc_external_id"),
            s.page.c.page_no,
            s.page.c.external_id.label("corpus_id"),
            s.page.c.canonical_text,
            s.page.c.image_blob_hash,
            s.page.c.width_px,
            s.page.c.height_px,
        )
        .join(s.page, s.page.c.document_id == s.document.c.id)
        .where(s.document.c.dataset_id == dataset_id)
        .order_by(s.document.c.id, s.page.c.page_no)
    )
    with engine.connect() as read_conn:
        rows = read_conn.execution_options(stream_results=True, yield_per=2000).execute(stmt)
        for document_id, group in groupby(rows, key=lambda r: r.document_id):
            members = list(group)
            pages = tuple(
                PageInput(
                    page_no=r.page_no,
                    corpus_id=r.corpus_id,
                    canonical_text=r.canonical_text,
                    image_blob_hash=r.image_blob_hash,
                    width_px=r.width_px,
                    height_px=r.height_px,
                )
                for r in members
            )
            yield document_id, DocumentInput(external_id=members[0].doc_external_id, pages=pages)


def _populate(
    engine: Engine, conn: Connection, dataset_id: int, chunker: Chunker, set_id: int
) -> dict[str, Any]:
    token_counts: list[int] = []
    n_chunks = n_documents = n_pages = pages_without_text = 0
    buffer: list[tuple[int, ChunkOut]] = []

    for document_id, doc in _iter_documents(engine, dataset_id):
        chunks = chunker.chunk(doc)
        n_documents += 1
        n_pages += len(doc.pages)
        pages_without_text += sum(
            1 for p in doc.pages if not (p.canonical_text and p.canonical_text.strip())
        )
        buffer.extend((document_id, c) for c in chunks)
        token_counts.extend(c.token_count for c in chunks if c.token_count is not None)
        n_chunks += len(chunks)
        if len(buffer) >= FLUSH_CHUNKS:
            _flush(conn, set_id, buffer)
            buffer = []
    _flush(conn, set_id, buffer)

    tokens = np.asarray(token_counts, dtype=np.int64)
    stats: dict[str, Any] = {
        "n_chunks": n_chunks,
        "n_documents": n_documents,
        "n_pages": n_pages,
        "pages_without_text": pages_without_text,
        "tokens": {
            "p50": float(np.percentile(tokens, 50)) if tokens.size else None,
            "p95": float(np.percentile(tokens, 95)) if tokens.size else None,
            "max": int(tokens.max()) if tokens.size else None,
        },
    }
    return stats


def _flush(
    conn: Connection,
    set_id: int,
    buffer: list[tuple[int, ChunkOut]],
) -> None:
    if not buffer:
        return
    rows = [
        {
            "chunk_set_id": set_id,
            "document_id": document_id,
            "ordinal": c.ordinal,
            "modality": c.modality,
            "text": c.text,
            "image_blob_hash": c.image_blob_hash,
            "token_count": c.token_count,
            "metadata": dict(c.metadata),
        }
        for document_id, c in buffer
    ]
    ids = conn.execute(
        insert(s.chunk).returning(s.chunk.c.id, sort_by_parameter_order=True), rows
    ).scalars()
    span_rows: list[dict[str, Any]] = []
    for chunk_id, (document_id, c) in zip(ids, buffer, strict=True):
        for sp in c.spans:
            span_rows.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "page_no": sp.page_no,
                    "char_start": sp.char_start,
                    "char_end": sp.char_end,
                    "bboxes": [list(b) for b in sp.bboxes] if sp.bboxes else None,
                    "t_start_ms": sp.t_start_ms,
                    "t_end_ms": sp.t_end_ms,
                }
            )
    conn.execute(insert(s.chunk_span), span_rows)
