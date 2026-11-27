"""M0 exit criterion: the whole pipeline runs end to end on fakes and writes run rows.

The persistence glue here is deliberately test-local: WS-A (ingest) and WS-G (runner) own the
real versions. This test proves the schema, fakes, blob store, and hashing fit together.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sqlalchemy import Connection, Engine, func, insert, select, text

from mmrag.core.blobstore import BlobStore
from mmrag.core.codeversion import code_version
from mmrag.core.hardware import detect_hardware
from mmrag.core.hashing import config_hash
from mmrag.db import schema as s
from mmrag.interfaces.fakes import (
    FakeChunker,
    FakeDatasetAdapter,
    FakeEmbedder,
    FakePagePolicy,
    FakeReranker,
    FakeRetriever,
)
from mmrag.interfaces.types import (
    DocumentInput,
    EmbedInput,
    GoldItem,
    Locator,
    PageInput,
    QueryInput,
    RerankCandidate,
)

pytestmark = pytest.mark.integration


def _id(conn: Connection, stmt: Any) -> int:
    return int(conn.execute(stmt.returning(text("id"))).scalar_one())


def ingest(conn: Connection, blobs: BlobStore) -> dict[str, Any]:
    adapter = FakeDatasetAdapter()
    tables = adapter.load("tiny_mm")
    version = config_hash("tiny_mm", "1", {"n": len(tables.corpus)})
    ds = _id(
        conn,
        insert(s.dataset).values(
            slug="tiny_mm",
            name="tiny_mm",
            version=version,
            work_type=tables.card.work_type,
            modalities=list(tables.card.modalities),
            license=tables.card.license,
            loader=adapter.name,
            loader_version=adapter.version,
        ),
    )
    doc_ids: dict[str, int] = {}
    pages: dict[str, list[PageInput]] = {}
    for row in tables.corpus:
        doc = row.doc_id or row.corpus_id
        if doc not in doc_ids:
            doc_ids[doc] = _id(
                conn, insert(s.document).values(dataset_id=ds, external_id=doc, title=row.title)
            )
        blob = blobs.put_bytes(row.image) if row.image else None
        conn.execute(
            insert(s.page).values(
                document_id=doc_ids[doc],
                page_no=row.page_no,
                external_id=row.corpus_id,
                image_blob_hash=blob,
                width_px=850,
                height_px=1100,
                canonical_text=row.text,
                text_source="native",
            )
        )
        pages.setdefault(doc, []).append(PageInput(row.page_no or 1, row.corpus_id, row.text, blob))
    qs = _id(
        conn,
        insert(s.query_set).values(dataset_id=ds, slug="tiny_mm", source="synthetic", version="1"),
    )
    q_ids = {
        q.query_id: _id(
            conn,
            insert(s.query).values(
                query_set_id=qs,
                external_id=q.query_id,
                text=q.text,
                reference_answer=q.answer,
                tags=list(q.tags),
                language=q.language,
            ),
        )
        for q in tables.queries
    }
    corpus = {r.corpus_id: r for r in tables.corpus}
    gold: dict[str, list[GoldItem]] = {}
    for qr in tables.qrels:
        row = corpus[qr.corpus_id]
        doc = row.doc_id or row.corpus_id
        bboxes = [list(b) for b in qr.bboxes] if qr.bboxes else None
        conn.execute(
            insert(s.gold_evidence).values(
                query_id=q_ids[qr.query_id],
                document_id=doc_ids[doc],
                page_no=row.page_no,
                char_start=qr.char_start,
                char_end=qr.char_end,
                bboxes=bboxes,
                grade=qr.score,
            )
        )
        gold.setdefault(qr.query_id, []).append(
            GoldItem(Locator(doc, row.page_no, qr.char_start, qr.char_end, qr.bboxes), qr.score)
        )
    docs = [DocumentInput(d, tuple(sorted(p, key=lambda x: x.page_no))) for d, p in pages.items()]
    return {
        "dataset_id": ds,
        "doc_ids": doc_ids,
        "docs": docs,
        "query_set_id": qs,
        "q_ids": q_ids,
        "queries": tables.queries,
        "gold": gold,
        "version": version,
    }


def test_fake_pipeline_end_to_end(engine: Engine, tmp_path: Path) -> None:
    blobs = BlobStore(tmp_path / "blobs")
    chunker, embedder, reranker, policy = (
        FakeChunker(),
        FakeEmbedder(64),
        FakeReranker(),
        FakePagePolicy(),
    )
    hw = detect_hardware()
    with engine.begin() as conn:
        data = ingest(conn, blobs)

        # ---- chunk
        cs_hash = config_hash(
            chunker.name, chunker.version, dict(chunker.params), {"dataset": data["version"]}
        )
        cs = _id(
            conn,
            insert(s.chunk_set).values(
                dataset_id=data["dataset_id"],
                chunker=chunker.name,
                chunker_version=chunker.version,
                params=dict(chunker.params),
                config_hash=cs_hash,
                status="complete",
            ),
        )
        chunk_ids: dict[str, int] = {}
        chunk_spans: dict[str, list[Locator]] = {}
        chunk_text: dict[str, str | None] = {}
        for doc in data["docs"]:
            for c in chunker.chunk(doc):
                cid = _id(
                    conn,
                    insert(s.chunk).values(
                        chunk_set_id=cs,
                        document_id=data["doc_ids"][doc.external_id],
                        ordinal=c.ordinal,
                        modality=c.modality,
                        text=c.text,
                        image_blob_hash=c.image_blob_hash,
                        token_count=c.token_count,
                    ),
                )
                key = str(cid)
                chunk_ids[key], chunk_spans[key], chunk_text[key] = cid, list(c.spans), c.text
                for sp in c.spans:
                    conn.execute(
                        insert(s.chunk_span).values(
                            chunk_id=cid,
                            document_id=data["doc_ids"][sp.document],
                            page_no=sp.page_no,
                            char_start=sp.char_start,
                            char_end=sp.char_end,
                        )
                    )

        # ---- embed (text mode) into pgvector
        hw_id = _id(
            conn,
            insert(s.hardware).values(
                fingerprint_hash=hw.fingerprint_hash,
                os=hw.os,
                cpu=hw.cpu,
                ram_gb=hw.ram_gb,
                accelerator=hw.accelerator,
                device=hw.device,
                in_docker=hw.in_docker,
            ),
        )
        model_id = _id(
            conn,
            insert(s.model).values(
                slug="fake-embedder",
                role="embedder",
                provider="mmrag",
                model_id="fake",
                revision="1",
                execution="local",
                modalities=["text", "image"],
            ),
        )
        es_hash = config_hash(
            embedder.name,
            embedder.version,
            dict(embedder.params),
            {"chunk_set": cs_hash, "input_mode": "text"},
        )
        es = _id(
            conn,
            insert(s.embedding_set).values(
                chunk_set_id=cs,
                model_id=model_id,
                input_mode="text",
                dim=embedder.dim,
                normalized=True,
                config_hash=es_hash,
                hardware_id=hw_id,
                status="complete",
            ),
        )
        keys = sorted(chunk_ids, key=int)
        vecs = embedder.embed_corpus([EmbedInput(k, text=chunk_text[k]) for k in keys], "text")
        conn.execute(
            insert(s.embedding),
            [
                {"embedding_set_id": es, "chunk_id": chunk_ids[k], "vector": v}
                for k, v in zip(keys, vecs, strict=True)
            ],
        )

        # Vectors round-trip through pgvector, and SQL exact search agrees with the fake.
        stored = conn.execute(
            select(s.embedding.c.chunk_id, s.embedding.c.vector)
            .where(s.embedding.c.embedding_set_id == es)
            .order_by(s.embedding.c.chunk_id)
        ).all()
        matrix = np.stack([np.asarray(r.vector, dtype=np.float32) for r in stored])
        np.testing.assert_allclose(matrix, vecs, atol=1e-6)
        retriever = FakeRetriever(embedder, [str(r.chunk_id) for r in stored], matrix, "text")

        # ---- run
        pc_hash = config_hash(
            "pipeline",
            "1",
            {"retriever": "dense", "reranker": reranker.name, "candidate_k": 20, "final_k": 10},
        )
        pc = _id(
            conn,
            insert(s.pipeline_config).values(
                retriever="dense",
                retriever_params={"first_k": 20},
                reranker_params={"candidate_k": 20, "input_mode": "text", "name": reranker.name},
                final_k=10,
                config_hash=pc_hash,
            ),
        )
        run_id = _id(
            conn,
            insert(s.run).values(
                query_set_id=data["query_set_id"],
                pipeline_config_id=pc,
                embedding_set_id=es,
                hardware_id=hw_id,
                config_hash=config_hash(
                    "run", "1", {}, {"pipeline": pc_hash, "embedding_set": es_hash}
                ),
                code_version=str(code_version()),
            ),
        )
        conn.execute(insert(s.run_timing).values(run_id=run_id, stage="model_load", ms=0.0))

        hits = 0
        for q in data["queries"]:
            qi = QueryInput(q.query_id, text=q.text)
            t0 = time.perf_counter()
            qv = embedder.embed_query(qi, "text")
            t1 = time.perf_counter()
            sql_top = conn.execute(
                text(
                    "SELECT chunk_id FROM embedding WHERE embedding_set_id = :es "
                    "ORDER BY vector <=> CAST(:v AS vector), chunk_id LIMIT 1"
                ),
                {"es": es, "v": str(qv.tolist())},
            ).scalar_one()
            retrieved = retriever.search(qi, 20)
            t2 = time.perf_counter()
            assert str(sql_top) == retrieved[0].chunk_key
            cands = [
                RerankCandidate(r.chunk_key, i + 1, r.score, text=chunk_text[r.chunk_key])
                for i, r in enumerate(retrieved)
            ]
            reranked = reranker.rerank(qi, cands, "text")
            t3 = time.perf_counter()
            for stage, ranked in (("retrieve", retrieved), ("rerank", reranked[:10])):
                conn.execute(
                    insert(s.run_result),
                    [
                        {
                            "run_id": run_id,
                            "query_id": data["q_ids"][q.query_id],
                            "stage": stage,
                            "rank": i + 1,
                            "chunk_id": chunk_ids[r.chunk_key],
                            "score": r.score,
                        }
                        for i, r in enumerate(ranked)
                    ],
                )
            conn.execute(
                insert(s.run_timing),
                [
                    {"run_id": run_id, "query_id": data["q_ids"][q.query_id], "stage": st, "ms": ms}
                    for st, ms in (
                        ("embed_query", (t1 - t0) * 1e3),
                        ("search", (t2 - t1) * 1e3),
                        ("rerank", (t3 - t2) * 1e3),
                        ("total", (t3 - t0) * 1e3),
                    )
                ],
            )
            gold = data["gold"][q.query_id]
            if any(policy.covers(chunk_spans[r.chunk_key], g) for r in reranked[:10] for g in gold):
                hits += 1
        conn.execute(
            s.run.update()
            .where(s.run.c.id == run_id)
            .values(status="complete", finished_at=func.now())
        )

    with engine.connect() as conn:
        n_q = len(data["queries"])
        counts = {
            stage: conn.execute(
                select(func.count())
                .select_from(s.run_result)
                .where(s.run_result.c.run_id == run_id, s.run_result.c.stage == stage)
            ).scalar_one()
            for stage in ("retrieve", "rerank")
        }
        assert counts == {"retrieve": n_q * 20, "rerank": n_q * 10}
        timings = conn.execute(
            select(func.count()).select_from(s.run_timing).where(s.run_timing.c.run_id == run_id)
        ).scalar_one()
        assert timings == n_q * 4 + 1
        assert conn.execute(select(s.run.c.status).where(s.run.c.id == run_id)).scalar_one() == (
            "complete"
        )
        assert conn.execute(select(func.count()).select_from(s.page)).scalar_one() >= 30
    # Text-mode fakes are lexical, so most tiny_mm queries should hit at 10.
    assert hits >= n_q // 2, f"only {hits}/{n_q} queries hit gold in the top 10"
