"""Exact pgvector search == NumPy brute force; DenseRetriever contract; MRL query handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import Engine, insert, select, text

from mmrag.core.blobstore import BlobStore
from mmrag.db import schema as s
from mmrag.embed import build_embedding_set, derive_truncated
from mmrag.index import DenseRetriever
from mmrag.index.dense import vector_literal
from mmrag.interfaces.contracts.kits import RetrieverContract
from mmrag.interfaces.contracts.samples import samples
from mmrag.interfaces.fakes import FakeEmbedder
from mmrag.interfaces.types import QueryInput
from tests.integration.test_embed_fixtures import (
    DenseFakeEmbedder,
    TinyMM,
    make_tiny_mm_chunk_set,
)

pytestmark = pytest.mark.integration


def _matrix(engine: Engine, set_id: int) -> tuple[np.ndarray, np.ndarray]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(s.embedding.c.chunk_id, s.embedding.c.vector)
            .where(s.embedding.c.embedding_set_id == set_id)
            .order_by(s.embedding.c.chunk_id)
        ).all()
    ids = np.array([r.chunk_id for r in rows], dtype=np.int64)
    return ids, np.stack([np.asarray(r.vector, dtype=np.float32) for r in rows])


def brute_force(ids: np.ndarray, m: np.ndarray, q: np.ndarray, k: int) -> list[int]:
    scores = m.astype(np.float64) @ q.astype(np.float64)
    order = np.lexsort((ids, -scores))
    return [int(ids[i]) for i in order[:k]]


class TestDenseRetrieverContract(RetrieverContract):
    @pytest.fixture(autouse=True)
    def _setup(self, engine: Engine, tmp_path: Path) -> None:
        self.engine = engine
        self.blobs = BlobStore(tmp_path / "blobs")
        self.tiny = make_tiny_mm_chunk_set(engine, self.blobs)
        self.embedder = FakeEmbedder(64)
        self.set_id = build_embedding_set(
            engine, self.blobs, self.tiny.chunk_set_id, self.embedder, "text"
        )

    def make(self) -> DenseRetriever:
        return DenseRetriever(self.engine, self.set_id, self.embedder, "text")


def test_tiny_mm_matches_brute_force(engine: Engine, tmp_path: Path) -> None:
    blobs = BlobStore(tmp_path / "blobs")
    tiny: TinyMM = make_tiny_mm_chunk_set(engine, blobs)
    emb = DenseFakeEmbedder(64)
    set_id = build_embedding_set(engine, blobs, tiny.chunk_set_id, emb, "text")
    ids, m = _matrix(engine, set_id)
    retriever = DenseRetriever(engine, set_id, emb, "text")
    for q in samples().queries:
        for k in (1, 5, 10, len(ids), len(ids) + 5):
            got = [int(r.chunk_key) for r in retriever.search(q, k)]
            assert got == brute_force(ids, m, emb.embed_query(q, "text"), k)


def test_truncated_set_queries_are_truncated_and_renormalized(
    engine: Engine, tmp_path: Path
) -> None:
    blobs = BlobStore(tmp_path / "blobs")
    tiny = make_tiny_mm_chunk_set(engine, blobs)
    emb = DenseFakeEmbedder(128)
    parent = build_embedding_set(engine, blobs, tiny.chunk_set_id, emb, "text")
    child = derive_truncated(engine, parent, 32)
    retriever = DenseRetriever(engine, child, emb, "text")
    ids, m = _matrix(engine, child)
    for q in samples().queries:
        qv = retriever.query_vector(q)
        assert qv.shape == (32,) and abs(float(np.linalg.norm(qv)) - 1.0) < 1e-5
        got = [int(r.chunk_key) for r in retriever.search(q, 10)]
        assert got == brute_force(ids, m, qv, 10)
    with pytest.raises(ValueError, match="dim"):
        DenseRetriever(engine, parent, FakeEmbedder(64), "text").search(samples().queries[0], 3)


def test_rejects_unknown_or_incomplete_set(engine: Engine) -> None:
    with pytest.raises(ValueError, match="unknown"):
        DenseRetriever(engine, 10**9, FakeEmbedder(), "text")


def test_stress_10k_random_vectors_exact(engine: Engine) -> None:
    rng = np.random.default_rng(7)
    n, dim = 10_000, 64
    m = rng.standard_normal((n, dim)).astype(np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    # Exact duplicates force distance ties, which must be broken by chunk id.
    m[5000] = m[10]
    m[7000] = m[10]
    with engine.begin() as conn:
        ds = conn.execute(
            insert(s.dataset)
            .values(
                slug="wsc_stress",
                name="s",
                version=str(rng.integers(1 << 30)),
                loader="t",
                loader_version="1",
            )
            .returning(s.dataset.c.id)
        ).scalar_one()
        doc = conn.execute(
            insert(s.document).values(dataset_id=ds, external_id="d").returning(s.document.c.id)
        ).scalar_one()
        cs = conn.execute(
            insert(s.chunk_set)
            .values(
                dataset_id=ds,
                chunker="t",
                chunker_version="1",
                config_hash=f"stress-{ds}",
                status="complete",
            )
            .returning(s.chunk_set.c.id)
        ).scalar_one()
        chunk_ids = [
            int(x)
            for x in conn.execute(
                insert(s.chunk).returning(s.chunk.c.id),
                [
                    {
                        "chunk_set_id": cs,
                        "document_id": doc,
                        "ordinal": i,
                        "modality": "text",
                        "text": "x",
                    }
                    for i in range(n)
                ],
            ).scalars()
        ]
        model_id = conn.execute(
            insert(s.model)
            .values(
                slug=f"wsc-stress-{ds}",
                role="embedder",
                provider="t",
                model_id="t",
                execution="local",
                modalities=["text"],
            )
            .returning(s.model.c.id)
        ).scalar_one()
        set_id = conn.execute(
            insert(s.embedding_set)
            .values(
                chunk_set_id=cs,
                model_id=model_id,
                input_mode="text",
                dim=dim,
                normalized=True,
                config_hash=f"stress-es-{ds}",
                status="complete",
            )
            .returning(s.embedding_set.c.id)
        ).scalar_one()
        conn.execute(
            insert(s.embedding),
            [
                {"embedding_set_id": set_id, "chunk_id": cid, "vector": v}
                for cid, v in zip(chunk_ids, m, strict=True)
            ],
        )
    ids = np.array(chunk_ids, dtype=np.int64)
    retriever = DenseRetriever(engine, set_id, FakeEmbedder(dim), "text")
    queries = [rng.standard_normal(dim).astype(np.float32) for _ in range(15)] + [m[10]]
    for q in queries:
        q = q / np.linalg.norm(q)
        want = brute_force(ids, m, q, 20)
        got = [int(r.chunk_key) for r in retriever.search_vector(q, 20)]
        assert got == want
    # The duplicated vectors tie exactly with m[10]: ids ascending among the tie.
    top = [int(r.chunk_key) for r in retriever.search_vector(m[10], 3)]
    assert top == sorted(top) == [chunk_ids[10], chunk_ids[5000], chunk_ids[7000]]


def test_no_ann_index_and_plan_is_exact(engine: Engine) -> None:
    with engine.connect() as conn:
        idx = conn.execute(
            text(
                "SELECT indexdef FROM pg_indexes WHERE tablename = 'embedding' "
                "AND (indexdef ILIKE '%hnsw%' OR indexdef ILIKE '%ivfflat%')"
            )
        ).all()
        assert idx == []
        plan = "\n".join(
            r[0]
            for r in conn.execute(
                text(
                    "EXPLAIN SELECT chunk_id, vector <=> CAST(:q AS vector) AS d FROM embedding "
                    "WHERE embedding_set_id = :es ORDER BY d, chunk_id LIMIT 5"
                ),
                {"q": vector_literal(np.ones(4, dtype=np.float32)), "es": 1},
            )
        )
    assert "hnsw" not in plan.lower() and "ivfflat" not in plan.lower()


def test_k_larger_than_corpus_and_query_text_none(engine: Engine, tmp_path: Path) -> None:
    blobs = BlobStore(tmp_path / "blobs")
    tiny = make_tiny_mm_chunk_set(engine, blobs)
    emb = FakeEmbedder(32)
    set_id = build_embedding_set(engine, blobs, tiny.chunk_set_id, emb, "text")
    r = DenseRetriever(engine, set_id, emb, "text")
    assert len(r.search(QueryInput("q", text="chart"), 1000)) == len(tiny.chunk_ids)
    assert r.search(QueryInput("q", text="chart"), -1) == []
