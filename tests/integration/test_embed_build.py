"""Embedding-set builds (resume, stats, caption modes), MRL derivation, OpenAI wiring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sqlalchemy import Engine, func, select, text

from mmrag.core.blobstore import BlobStore
from mmrag.db import schema as s
from mmrag.embed import build_embedding_set, chunk_inputs, derive_truncated
from mmrag.interfaces.fakes import FakeEmbedder
from mmrag.interfaces.types import EmbedInput, InputMode
from tests.integration.test_embed_fixtures import (
    DenseFakeEmbedder,
    TinyMM,
    add_captions,
    make_tiny_mm_chunk_set,
)
from tests.unit.test_embed_openai import MockOpenAI, make_embedder

pytestmark = pytest.mark.integration


class CountingEmbedder(DenseFakeEmbedder):
    """FakeEmbedder that counts calls/items and can fail after N batches."""

    def __init__(self, dim: int = 64, fail_after_batches: int | None = None) -> None:
        super().__init__(dim)
        self.calls = 0
        self.items = 0
        self.seen: list[str] = []
        self.fail_after_batches = fail_after_batches

    def embed_corpus(self, items: Any, mode: InputMode) -> Any:
        if self.fail_after_batches is not None and self.calls >= self.fail_after_batches:
            raise RuntimeError("injected failure")
        self.calls += 1
        self.items += len(items)
        self.seen.extend(i.key for i in items)
        return super().embed_corpus(items, mode)

    @property
    def usage(self) -> dict[str, float]:
        return {"tokens": 10 * self.items, "cost_usd": 0.001 * self.items}


@pytest.fixture()
def blobs(tmp_path: Path) -> BlobStore:
    return BlobStore(tmp_path / "blobs")


@pytest.fixture()
def tiny(engine: Engine, blobs: BlobStore) -> TinyMM:
    return make_tiny_mm_chunk_set(engine, blobs)


def _count(engine: Engine, set_id: int) -> int:
    with engine.connect() as conn:
        return int(
            conn.execute(
                select(func.count())
                .select_from(s.embedding)
                .where(s.embedding.c.embedding_set_id == set_id)
            ).scalar_one()
        )


def _set_row(engine: Engine, set_id: int) -> Any:
    with engine.connect() as conn:
        return conn.execute(select(s.embedding_set).where(s.embedding_set.c.id == set_id)).one()


def test_build_records_stats_and_hardware(engine: Engine, blobs: BlobStore, tiny: TinyMM) -> None:
    emb = CountingEmbedder()
    set_id = build_embedding_set(engine, blobs, tiny.chunk_set_id, emb, "text", batch_size=8)
    row = _set_row(engine, set_id)
    n = len(tiny.chunk_ids)
    assert row.status == "complete" and row.dim == 64 and row.normalized
    assert row.derivation == "inferred" and row.parent_id is None and row.hardware_id
    assert _count(engine, set_id) == n
    st = row.build_stats
    assert st["n"] == n and st["batch_size"] == 8 and st["total_s"] >= 0
    assert st["per_item_ms_p50"] >= 0 and st["per_item_ms_p95"] >= st["per_item_ms_p50"]
    assert st["tokens"] == 10 * n and st["cost_usd"] == pytest.approx(0.001 * n)
    assert st["device"] is None or isinstance(st["device"], str)
    assert st["hardware_fingerprint"]
    with engine.connect() as conn:
        hw = conn.execute(
            select(s.hardware.c.fingerprint_hash).where(s.hardware.c.id == row.hardware_id)
        ).scalar_one()
    assert hw == st["hardware_fingerprint"]


def test_rebuild_is_a_noop(engine: Engine, blobs: BlobStore, tiny: TinyMM) -> None:
    first = CountingEmbedder()
    a = build_embedding_set(engine, blobs, tiny.chunk_set_id, first, "text")
    second = CountingEmbedder()
    b = build_embedding_set(engine, blobs, tiny.chunk_set_id, second, "text")
    assert a == b and second.calls == 0 and _count(engine, a) == len(tiny.chunk_ids)


def test_distinct_configs_make_distinct_sets(
    engine: Engine, blobs: BlobStore, tiny: TinyMM
) -> None:
    a = build_embedding_set(engine, blobs, tiny.chunk_set_id, CountingEmbedder(32), "text")
    b = build_embedding_set(engine, blobs, tiny.chunk_set_id, CountingEmbedder(64), "text")
    c = build_embedding_set(engine, blobs, tiny.chunk_set_id, CountingEmbedder(64), "image")
    assert len({a, b, c}) == 3


def test_kill_and_resume_has_no_duplicates_or_reembedding(
    engine: Engine, blobs: BlobStore, tiny: TinyMM
) -> None:
    n = len(tiny.chunk_ids)
    dying = CountingEmbedder(fail_after_batches=2)
    with pytest.raises(RuntimeError, match="injected"):
        build_embedding_set(engine, blobs, tiny.chunk_set_id, dying, "text", batch_size=4)
    assert dying.items == 8
    with engine.connect() as conn:
        status = conn.execute(
            select(s.embedding_set.c.status).where(
                s.embedding_set.c.chunk_set_id == tiny.chunk_set_id
            )
        ).scalar_one()
    assert status == "failed"

    survivor = CountingEmbedder()
    set_id = build_embedding_set(engine, blobs, tiny.chunk_set_id, survivor, "text", batch_size=4)
    assert survivor.items == n - 8
    assert not set(dying.seen) & set(survivor.seen), "an item was embedded twice"
    assert _count(engine, set_id) == n
    with engine.connect() as conn:
        distinct = conn.execute(
            select(func.count(func.distinct(s.embedding.c.chunk_id))).where(
                s.embedding.c.embedding_set_id == set_id
            )
        ).scalar_one()
    assert distinct == n
    row = _set_row(engine, set_id)
    assert row.status == "complete" and row.build_stats["resumed"] is True
    assert row.build_stats["n"] == n
    assert sum(b[0] for b in row.build_stats["batches"]) == n

    # Resumed build equals a clean build.
    clean = CountingEmbedder()
    fresh = make_tiny_mm_chunk_set(engine, blobs)
    clean_id = build_embedding_set(engine, blobs, fresh.chunk_set_id, clean, "text")
    assert _count(engine, clean_id) == n


def test_derive_truncated_no_model_calls(engine: Engine, blobs: BlobStore, tiny: TinyMM) -> None:
    emb = CountingEmbedder(dim=128)
    parent = build_embedding_set(engine, blobs, tiny.chunk_set_id, emb, "text")
    calls_before = emb.calls
    child = derive_truncated(engine, parent, 32)
    assert emb.calls == calls_before  # derive takes no embedder at all
    row = _set_row(engine, child)
    assert row.derivation == "truncated" and row.parent_id == parent and row.dim == 32
    assert row.status == "complete" and row.normalized and row.hardware_id
    assert row.build_stats["model_calls"] == 0 and row.build_stats["n"] == _count(engine, parent)
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT p.chunk_id, p.vector::text AS pv, c.vector::text AS cv FROM embedding p "
                "JOIN embedding c ON c.chunk_id = p.chunk_id AND c.embedding_set_id = :c "
                "WHERE p.embedding_set_id = :p"
            ),
            {"c": child, "p": parent},
        ).all()
    assert len(rows) == len(tiny.chunk_ids)
    for r in rows:
        pv = np.array(r.pv.strip("[]").split(","), dtype=np.float64)
        cv = np.array(r.cv.strip("[]").split(","), dtype=np.float64)
        assert cv.shape == (32,)
        assert abs(np.linalg.norm(cv) - 1.0) < 1e-5
        expect = pv[:32] / np.linalg.norm(pv[:32])
        np.testing.assert_allclose(cv, expect, atol=1e-5)
    assert derive_truncated(engine, parent, 32) == child


def test_derive_validation(engine: Engine, blobs: BlobStore, tiny: TinyMM) -> None:
    parent = build_embedding_set(engine, blobs, tiny.chunk_set_id, CountingEmbedder(16), "text")
    for bad in (0, 16, 17, -1):
        with pytest.raises(ValueError):
            derive_truncated(engine, parent, bad)
    with pytest.raises(ValueError):
        derive_truncated(engine, 10**9, 8)


def test_caption_modes_use_enrichment_rows(engine: Engine, blobs: BlobStore, tiny: TinyMM) -> None:
    captions = add_captions(engine, tiny, "enr-hash-1")
    ids = [tiny.chunk_ids[c] for c in list(tiny.chunk_ids)[:3]]
    cids = list(tiny.chunk_ids)[:3]
    cap = chunk_inputs(engine, blobs, ids, "caption", enrichment_config_hash="enr-hash-1")
    assert [i.text for i in cap] == [captions[c] for c in cids]
    both = chunk_inputs(engine, blobs, ids, "text+caption", enrichment_config_hash="enr-hash-1")
    for item, c in zip(both, cids, strict=True):
        assert item.text is not None and item.text.endswith("\n\n" + captions[c])
    mixed = chunk_inputs(engine, blobs, ids, "text+image", enrichment_config_hash=None)
    assert all(i.image and i.text for i in mixed)
    img = chunk_inputs(engine, blobs, ids, "image")
    assert all(i.image and i.text is None for i in img)
    with pytest.raises(ValueError, match="no caption"):
        chunk_inputs(engine, blobs, ids, "caption", enrichment_config_hash="other")
    with pytest.raises(ValueError, match="enrichment_config_hash"):
        chunk_inputs(engine, blobs, ids, "caption")
    assert chunk_inputs(engine, blobs, [], "text") == []

    emb = CountingEmbedder()
    set_id = build_embedding_set(
        engine, blobs, tiny.chunk_set_id, emb, "caption", enrichment_config_hash="enr-hash-1"
    )
    assert _set_row(engine, set_id).enrichment_config_hash == "enr-hash-1"
    with pytest.raises(ValueError):
        build_embedding_set(engine, blobs, tiny.chunk_set_id, emb, "caption")


def test_openai_build_records_cost_and_api_dimensions(
    engine: Engine, blobs: BlobStore, tiny: TinyMM
) -> None:
    mock = MockOpenAI()
    emb = make_embedder(mock, dimensions=256)
    set_id = build_embedding_set(engine, blobs, tiny.chunk_set_id, emb, "text", batch_size=10)
    row = _set_row(engine, set_id)
    assert row.derivation == "api_dimensions" and row.dim == 256 and row.parent_id is None
    assert row.build_stats["cost_usd"] > 0 and row.build_stats["tokens"] > 0
    assert row.build_stats["cost_usd"] == pytest.approx(emb.usage["cost_usd"], abs=1e-6)
    native = build_embedding_set(
        engine, blobs, tiny.chunk_set_id, make_embedder(MockOpenAI()), "text"
    )
    assert _set_row(engine, native).derivation == "inferred"


def test_unsupported_mode_and_unknown_chunk_set(engine: Engine, blobs: BlobStore) -> None:
    emb = make_embedder(MockOpenAI(), dimensions=32)
    with pytest.raises(ValueError, match="support"):
        build_embedding_set(engine, blobs, 1, emb, "image")
    with pytest.raises(ValueError, match="unknown chunk_set"):
        build_embedding_set(engine, blobs, 10**9, CountingEmbedder(), "text")


def test_embed_item_keys_are_chunk_ids(engine: Engine, blobs: BlobStore, tiny: TinyMM) -> None:
    emb = CountingEmbedder()
    build_embedding_set(engine, blobs, tiny.chunk_set_id, emb, "text")
    assert sorted(map(int, emb.seen)) == sorted(tiny.chunk_ids.values())
    assert isinstance(EmbedInput("1"), EmbedInput)


def test_derive_rejects_all_zero_prefix(engine: Engine, blobs: BlobStore, tiny: TinyMM) -> None:
    class Sparse(FakeEmbedder):
        def embed_corpus(self, items: Any, mode: InputMode) -> Any:
            m = np.zeros((len(items), 8), dtype=np.float32)
            m[:, 7] = 1.0  # all mass in the last dimension
            return m

    parent = build_embedding_set(engine, blobs, tiny.chunk_set_id, Sparse(8), "text")
    with pytest.raises(ValueError, match="all-zero"):
        derive_truncated(engine, parent, 4)
    with engine.connect() as conn:
        n_children = conn.execute(
            select(func.count())
            .select_from(s.embedding_set)
            .where(s.embedding_set.c.parent_id == parent)
        ).scalar_one()
    assert n_children == 0  # rolled back


def test_chunk_without_text_embeds_as_empty_text(
    engine: Engine, blobs: BlobStore, tiny: TinyMM
) -> None:
    cid = next(iter(tiny.chunk_ids.values()))
    with engine.begin() as conn:
        conn.execute(s.chunk.update().where(s.chunk.c.id == cid).values(text=None))
    (item,) = chunk_inputs(engine, blobs, [cid], "text")
    assert item.text == "" and item.image is None
    emb = CountingEmbedder()
    set_id = build_embedding_set(engine, blobs, tiny.chunk_set_id, emb, "text")
    assert _count(engine, set_id) == len(tiny.chunk_ids)
