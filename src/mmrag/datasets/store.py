"""Read side of the dataset tables: id lookups, document iteration, listings."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import groupby
from typing import Any

from sqlalchemy import Engine, func, select

from mmrag.db import schema as s
from mmrag.interfaces.types import DocumentInput, PageInput


def dataset_id_for(engine: Engine, slug: str, version: str | None = None) -> int:
    """Id of dataset `slug` at `version` (latest ingested version when None)."""
    stmt = select(s.dataset.c.id).where(s.dataset.c.slug == slug)
    if version is not None:
        stmt = stmt.where(s.dataset.c.version == version)
    with engine.connect() as conn:
        found = conn.execute(stmt.order_by(s.dataset.c.id.desc()).limit(1)).scalar()
    if found is None:
        suffix = f" version {version!r}" if version else ""
        raise LookupError(f"no dataset with slug {slug!r}{suffix}")
    return int(found)


def query_set_id_for(engine: Engine, dataset_id: int, slug: str | None = None) -> int:
    """The dataset's query set named `slug` (latest version), or its default (first ingested)."""
    if slug is not None:
        named = (
            select(s.query_set.c.id)
            .where(s.query_set.c.dataset_id == dataset_id, s.query_set.c.slug == slug)
            .order_by(s.query_set.c.id.desc())
            .limit(1)
        )
        with engine.connect() as conn:
            found = conn.execute(named).scalar()
            have = (
                conn.execute(
                    select(s.query_set.c.slug)
                    .where(s.query_set.c.dataset_id == dataset_id)
                    .order_by(s.query_set.c.id)
                )
                .scalars()
                .all()
            )
        if found is None:
            raise LookupError(
                f"no query set {slug!r} (the dataset has: {', '.join(have)})"
            )
        return int(found)
    stmt = (
        select(s.query_set.c.id)
        .where(s.query_set.c.dataset_id == dataset_id)
        .order_by(s.query_set.c.id)
        .limit(1)
    )
    with engine.connect() as conn:
        found = conn.execute(stmt).scalar()
    if found is None:
        raise LookupError(f"dataset {dataset_id} has no query set")
    return int(found)


def load_documents(engine: Engine, dataset_id: int) -> Iterator[DocumentInput]:
    """Documents with their pages ordered by page_no, streamed from the DB."""
    stmt = (
        select(
            s.document.c.id.label("doc_pk"),
            s.document.c.external_id.label("doc_external"),
            s.page.c.page_no,
            s.page.c.external_id.label("corpus_id"),
            s.page.c.canonical_text,
            s.page.c.image_blob_hash,
            s.page.c.width_px,
            s.page.c.height_px,
        )
        .select_from(s.page.join(s.document, s.page.c.document_id == s.document.c.id))
        .where(s.document.c.dataset_id == dataset_id)
        .order_by(s.document.c.id, s.page.c.page_no)
    )
    with engine.connect() as conn:
        result = conn.execution_options(stream_results=True, yield_per=500).execute(stmt)
        for _, rows in groupby(result, key=lambda r: r.doc_pk):
            group = list(rows)
            yield DocumentInput(
                external_id=group[0].doc_external,
                pages=tuple(
                    PageInput(
                        page_no=r.page_no,
                        corpus_id=r.corpus_id,
                        canonical_text=r.canonical_text,
                        image_blob_hash=r.image_blob_hash,
                        width_px=r.width_px,
                        height_px=r.height_px,
                    )
                    for r in group
                ),
            )


def list_datasets(engine: Engine) -> list[dict[str, Any]]:
    pages = (
        select(func.count())
        .select_from(s.page.join(s.document, s.page.c.document_id == s.document.c.id))
        .where(s.document.c.dataset_id == s.dataset.c.id)
        .scalar_subquery()
    )
    queries = (
        select(func.count())
        .select_from(s.query.join(s.query_set, s.query.c.query_set_id == s.query_set.c.id))
        .where(s.query_set.c.dataset_id == s.dataset.c.id)
        .scalar_subquery()
    )
    stmt = select(
        s.dataset.c.id,
        s.dataset.c.slug,
        s.dataset.c.version,
        s.dataset.c.loader,
        pages.label("pages"),
        queries.label("queries"),
    ).order_by(s.dataset.c.id)
    with engine.connect() as conn:
        return [dict(r._mapping) for r in conn.execute(stmt)]
