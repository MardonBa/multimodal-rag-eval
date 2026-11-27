from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import Engine, func, insert, select, text

from mmrag.chunking import build_chunk_set, get_chunker
from mmrag.core.hashing import sha256_hex
from mmrag.db import schema as s

pytestmark = pytest.mark.integration

LONG = " ".join(f"word{i}" for i in range(400))


def _dataset(engine: Engine, slug: str) -> int:
    with engine.begin() as conn:
        ds = int(
            conn.execute(
                insert(s.dataset)
                .values(slug=slug, name=slug, version="v1", loader="t", loader_version="1")
                .returning(s.dataset.c.id)
            ).scalar_one()
        )
        spec: list[tuple[str, list[tuple[int, str | None, str | None]]]] = [
            ("docA", [(1, LONG, "hashA1"), (2, None, "hashA2")]),
            ("docB", [(1, "short page ünïcödé 😀", None), (2, "   ", "hashB2")]),
        ]
        for ext, pages in spec:
            doc = int(
                conn.execute(
                    insert(s.document)
                    .values(dataset_id=ds, external_id=ext)
                    .returning(s.document.c.id)
                ).scalar_one()
            )
            for no, txt, blob in pages:
                conn.execute(
                    insert(s.page).values(
                        document_id=doc,
                        page_no=no,
                        external_id=f"{ext}-{no}",
                        canonical_text=txt,
                        image_blob_hash=blob,
                    )
                )
    return ds


def _count(engine: Engine, table: Any) -> int:
    with engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


def test_page_image_build(engine: Engine) -> None:
    ds = _dataset(engine, "chunk_page")
    cs = build_chunk_set(engine, ds, get_chunker("page_image"))
    with engine.connect() as conn:
        row = conn.execute(select(s.chunk_set).where(s.chunk_set.c.id == cs)).one()
        assert row.status == "complete"
        assert row.stats["n_chunks"] == 4
        assert row.stats["pages_without_text"] == 2
        chunks = conn.execute(
            select(s.chunk).where(s.chunk.c.chunk_set_id == cs).order_by(s.chunk.c.id)
        ).all()
        assert [c.modality for c in chunks] == ["mixed", "image", "text", "mixed"]
        spans = conn.execute(
            select(s.chunk_span).join(s.chunk, s.chunk.c.id == s.chunk_span.c.chunk_id)
        ).all()
        assert len(spans) >= 4
        a1 = chunks[0]
        assert a1.image_blob_hash == "hashA1" and a1.text == LONG


def test_fixed_tokens_build_spans_round_trip(engine: Engine) -> None:
    ds = _dataset(engine, "chunk_fixed")
    cs = build_chunk_set(engine, ds, get_chunker("fixed_tokens", {"size": 50, "overlap": 10}))
    with engine.connect() as conn:
        rows = conn.execute(
            select(
                s.chunk.c.text,
                s.chunk_span.c.char_start,
                s.chunk_span.c.char_end,
                s.page.c.canonical_text,
            )
            .join(s.chunk_span, s.chunk_span.c.chunk_id == s.chunk.c.id)
            .join(
                s.page,
                (s.page.c.document_id == s.chunk_span.c.document_id)
                & (s.page.c.page_no == s.chunk_span.c.page_no),
            )
            .where(s.chunk.c.chunk_set_id == cs)
        ).all()
        stats = conn.execute(select(s.chunk_set.c.stats).where(s.chunk_set.c.id == cs)).scalar_one()
    assert rows
    for chunk_text, a, b, canon in rows:
        assert canon[a:b] == chunk_text
    assert stats["n_chunks"] == len(rows)
    assert stats["pages_without_text"] == 2  # docA p2 (no text), docB p2 (blank)
    assert stats["tokens"]["max"] <= 50
    assert stats["build_seconds"] >= 0


def test_idempotent_and_distinct_params(engine: Engine) -> None:
    ds = _dataset(engine, "chunk_idem")
    chunker = get_chunker("fixed_tokens", {"size": 64, "overlap": 8})
    first = build_chunk_set(engine, ds, chunker)
    n = _count(engine, s.chunk)
    assert build_chunk_set(engine, ds, chunker) == first
    assert _count(engine, s.chunk) == n
    other = build_chunk_set(engine, ds, get_chunker("fixed_tokens", {"size": 32, "overlap": 8}))
    assert other != first


def test_failed_build_recovers(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _dataset(engine, "chunk_fail")
    chunker = get_chunker("page_image")
    real = type(chunker).chunk
    calls = {"n": 0}

    def boom(self: Any, document: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("kaboom")
        return real(self, document)

    monkeypatch.setattr(type(chunker), "chunk", boom)
    with pytest.raises(RuntimeError):
        build_chunk_set(engine, ds, chunker)
    with engine.connect() as conn:
        status, stats = conn.execute(
            select(s.chunk_set.c.status, s.chunk_set.c.stats).where(s.chunk_set.c.dataset_id == ds)
        ).one()
        assert status == "failed" and "kaboom" in stats["error"]
        assert (
            conn.execute(
                text(
                    "select count(*) from chunk c join chunk_set cs on cs.id=c.chunk_set_id "
                    "where cs.dataset_id=:d"
                ),
                {"d": ds},
            ).scalar_one()
            == 0
        )
    monkeypatch.setattr(type(chunker), "chunk", real)
    cs = build_chunk_set(engine, ds, chunker)
    with engine.connect() as conn:
        assert (
            conn.execute(select(s.chunk_set.c.status).where(s.chunk_set.c.id == cs)).scalar_one()
            == "complete"
        )
        assert (
            conn.execute(
                select(func.count()).select_from(s.chunk).where(s.chunk.c.chunk_set_id == cs)
            ).scalar_one()
            == 4
        )


def test_hash_depends_on_dataset(engine: Engine) -> None:
    a = build_chunk_set(engine, _dataset(engine, "chunk_h1"), get_chunker("page_image"))
    b = build_chunk_set(engine, _dataset(engine, "chunk_h2"), get_chunker("page_image"))
    assert a != b
    assert sha256_hex(b"x")
