"""Hand-labeled query sets: create, edit, label gold evidence (WS-J, IMPLEMENTATION.md §6).

A hand-labeled set belongs to an ingested dataset and points at that dataset's pages, so it can be
scored against the dataset's existing chunk sets and indexes. Gold follows DESIGN.md §6.4: one
`gold_evidence` row per (query, page), its boxes a union, optionally a char span.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Engine, delete, func, insert, select, update

from mmrag.db import schema as s

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")
VERSION = "1"


class AnnotationError(ValueError):
    """A request the store refuses (bad input, wrong kind of query set)."""


class NotFoundError(LookupError):
    pass


@dataclass(frozen=True)
class Evidence:
    document: str  # document external id
    page_no: int
    grade: int = 1
    bboxes: Sequence[Sequence[float]] | None = None
    char_start: int | None = None
    char_end: int | None = None
    note: str | None = None


@dataclass
class QueryIn:
    text: str
    tags: list[str] = field(default_factory=lambda: [])
    reference_answer: str | None = None
    language: str | None = None


def _dataset_id(conn: Any, slug: str) -> int:
    found = conn.execute(
        select(s.dataset.c.id).where(s.dataset.c.slug == slug).order_by(s.dataset.c.id.desc())
    ).scalar()
    if found is None:
        raise NotFoundError(f"dataset {slug!r} not found")
    return int(found)


def _hand_labeled_set(conn: Any, query_set_id: int) -> Any:
    row = conn.execute(select(s.query_set).where(s.query_set.c.id == query_set_id)).first()
    if row is None:
        raise NotFoundError(f"query set {query_set_id} not found")
    if row.source != "hand_labeled":
        raise AnnotationError(
            f"query set {query_set_id} is a {row.source} set; only hand_labeled sets are editable"
        )
    return row


def _query(conn: Any, query_id: int) -> Any:
    row = conn.execute(
        select(s.query, s.query_set.c.source, s.query_set.c.dataset_id)
        .select_from(s.query.join(s.query_set))
        .where(s.query.c.id == query_id)
    ).first()
    if row is None:
        raise NotFoundError(f"query {query_id} not found")
    if row.source != "hand_labeled":
        raise AnnotationError(f"query {query_id} belongs to a {row.source} set; it is read-only")
    return row


def _clean_text(text: str | None, what: str) -> str:
    value = (text or "").strip()
    if not value:
        raise AnnotationError(f"{what} must not be empty")
    return value


def _clean_tags(tags: Sequence[str]) -> list[str]:
    return sorted({t.strip() for t in tags if t and t.strip()})


def create_query_set(
    engine: Engine, dataset: str, slug: str, *, guidelines_uri: str | None = None
) -> int:
    if not SLUG_RE.match(slug):
        raise AnnotationError("slug: lowercase letters, digits, '-' and '_' (max 63)")
    with engine.begin() as conn:
        dataset_id = _dataset_id(conn, dataset)
        taken = conn.execute(
            select(s.query_set.c.id).where(
                s.query_set.c.dataset_id == dataset_id, s.query_set.c.slug == slug
            )
        ).first()
        if taken is not None:
            raise AnnotationError(f"query set {slug!r} already exists for {dataset}")
        return int(
            conn.execute(
                insert(s.query_set)
                .values(
                    dataset_id=dataset_id,
                    slug=slug,
                    source="hand_labeled",
                    version=VERSION,
                    annotation_guidelines_uri=guidelines_uri,
                    metadata={"created_with": "mmrag annotation UI"},
                )
                .returning(s.query_set.c.id)
            ).scalar_one()
        )


def add_query(engine: Engine, query_set_id: int, q: QueryIn) -> int:
    text = _clean_text(q.text, "query text")
    with engine.begin() as conn:
        _hand_labeled_set(conn, query_set_id)
        n = conn.execute(
            select(func.count()).select_from(s.query).where(s.query.c.query_set_id == query_set_id)
        ).scalar_one()
        existing = set(
            conn.execute(
                select(s.query.c.external_id).where(s.query.c.query_set_id == query_set_id)
            ).scalars()
        )
        ordinal = int(n) + 1
        while f"q{ordinal:04d}" in existing:
            ordinal += 1
        return int(
            conn.execute(
                insert(s.query)
                .values(
                    query_set_id=query_set_id,
                    external_id=f"q{ordinal:04d}",
                    text=text,
                    tags=_clean_tags(q.tags),
                    reference_answer=(q.reference_answer or "").strip() or None,
                    language=q.language,
                )
                .returning(s.query.c.id)
            ).scalar_one()
        )


def update_query(
    engine: Engine,
    query_id: int,
    *,
    text: str | None = None,
    tags: Sequence[str] | None = None,
    reference_answer: str | None = None,
) -> None:
    values: dict[str, Any] = {}
    if text is not None:
        values["text"] = _clean_text(text, "query text")
    if tags is not None:
        values["tags"] = _clean_tags(tags)
    if reference_answer is not None:
        values["reference_answer"] = reference_answer.strip() or None
    with engine.begin() as conn:
        _query(conn, query_id)
        if values:
            conn.execute(update(s.query).where(s.query.c.id == query_id).values(**values))


def delete_query(engine: Engine, query_id: int) -> None:
    with engine.begin() as conn:
        _query(conn, query_id)
        used = conn.execute(
            select(func.count())
            .select_from(s.run_result)
            .where(s.run_result.c.query_id == query_id)
        ).scalar_one()
        if used:
            raise AnnotationError(f"query {query_id} has run results; it can't be deleted")
        conn.execute(delete(s.query).where(s.query.c.id == query_id))


def _check_box(box: Sequence[float]) -> list[float]:
    if len(box) != 4:
        raise AnnotationError("a box is [x0, y0, x1, y1]")
    x0, y0, x1, y1 = (float(v) for v in box)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise AnnotationError(f"box {list(box)} must be normalized with x0 < x1 and y0 < y1")
    return [x0, y0, x1, y1]


def set_evidence(
    engine: Engine, query_id: int, items: Sequence[Evidence], *, annotator: str | None
) -> int:
    """Replace a query's gold with `items` (one row per page; repeated pages are merged)."""
    merged: dict[tuple[str, int], Evidence] = {}
    for it in items:
        if not 1 <= it.grade <= 3:
            raise AnnotationError("grade must be 1, 2 or 3")
        boxes = [_check_box(b) for b in it.bboxes or []]
        if (it.char_start is None) != (it.char_end is None):
            raise AnnotationError("give both char_start and char_end, or neither")
        if it.char_start is not None and not 0 <= it.char_start < (it.char_end or 0):
            raise AnnotationError("char span must satisfy 0 <= char_start < char_end")
        key = (it.document, it.page_no)
        prev = merged.get(key)
        if prev is not None:  # one row per (query, page): union the boxes, keep the higher grade
            boxes = [*map(list, prev.bboxes or []), *boxes]
            if it.char_start is not None and prev.char_start is not None:
                raise AnnotationError(f"two char spans on {it.document} p.{it.page_no}")
        merged[key] = Evidence(
            it.document,
            it.page_no,
            max(it.grade, prev.grade if prev else 1),
            boxes or None,
            it.char_start if it.char_start is not None else (prev.char_start if prev else None),
            it.char_end if it.char_end is not None else (prev.char_end if prev else None),
            it.note or (prev.note if prev else None),
        )
    with engine.begin() as conn:
        q = _query(conn, query_id)
        pages = {}
        if merged:
            rows = conn.execute(
                select(
                    s.document.c.id,
                    s.document.c.external_id,
                    s.page.c.page_no,
                    func.length(s.page.c.canonical_text).label("text_len"),
                )
                .select_from(s.page.join(s.document))
                .where(
                    s.document.c.dataset_id == q.dataset_id,
                    s.document.c.external_id.in_({d for d, _ in merged}),
                )
            ).all()
            pages = {(r.external_id, r.page_no): r for r in rows}
        for key, ev in merged.items():
            page = pages.get(key)
            if page is None:
                raise AnnotationError(f"page {key[1]} of document {key[0]!r} isn't in this dataset")
            if ev.char_end is not None and ev.char_end > (page.text_len or 0):
                raise AnnotationError(f"char span past the end of {key[0]} p.{key[1]}'s text")
        conn.execute(delete(s.gold_evidence).where(s.gold_evidence.c.query_id == query_id))
        for key, ev in merged.items():
            conn.execute(
                insert(s.gold_evidence).values(
                    query_id=query_id,
                    document_id=pages[key].id,
                    page_no=ev.page_no,
                    char_start=ev.char_start,
                    char_end=ev.char_end,
                    bboxes=ev.bboxes,
                    grade=ev.grade,
                    annotator=annotator,
                    note=ev.note,
                )
            )
    return len(merged)
