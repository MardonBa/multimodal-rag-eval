"""Shared helpers for WS-C integration tests: a tiny_mm chunk set (page-level) in the test DB."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy import Connection, Engine, insert, text

from mmrag.core.blobstore import BlobStore
from mmrag.core.hashing import config_hash
from mmrag.db import schema as s
from mmrag.fixtures import load_tiny_mm
from mmrag.interfaces.fakes import FakeChunker, FakeEmbedder
from mmrag.interfaces.types import DocumentInput, PageInput


@dataclass(frozen=True)
class TinyMM:
    dataset_id: int
    chunk_set_id: int
    chunk_ids: dict[str, int]  # corpus_id -> chunk id
    page_ids: dict[str, int]  # corpus_id -> page id
    gold: dict[str, dict[str, int]]  # query external id -> {corpus_id: grade}
    queries: dict[str, str]  # query external id -> text


def _id(conn: Connection, stmt: Any) -> int:
    return int(conn.execute(stmt.returning(text("id"))).scalar_one())


def make_tiny_mm_chunk_set(engine: Engine, blobs: BlobStore) -> TinyMM:
    """Insert tiny_mm pages and one page-level chunk per page (unique dataset per call)."""
    tables = load_tiny_mm()
    tag = uuid.uuid4().hex[:8]
    chunker = FakeChunker()
    with engine.begin() as conn:
        ds = _id(
            conn,
            insert(s.dataset).values(
                slug=f"wsc_tiny_{tag}",
                name="tiny_mm",
                version=tag,
                loader="test",
                loader_version="1",
            ),
        )
        doc_ids: dict[str, int] = {}
        pages_by_doc: dict[str, list[PageInput]] = {}
        page_ids: dict[str, int] = {}
        for row in tables.corpus:
            doc = row.doc_id or row.corpus_id
            if doc not in doc_ids:
                doc_ids[doc] = _id(
                    conn, insert(s.document).values(dataset_id=ds, external_id=doc, title=row.title)
                )
            blob = blobs.put_bytes(row.image) if row.image else None
            page_ids[row.corpus_id] = _id(
                conn,
                insert(s.page).values(
                    document_id=doc_ids[doc],
                    page_no=row.page_no or 1,
                    external_id=row.corpus_id,
                    image_blob_hash=blob,
                    canonical_text=row.text,
                ),
            )
            pages_by_doc.setdefault(doc, []).append(
                PageInput(row.page_no or 1, row.corpus_id, row.text, blob)
            )
        cs_hash = config_hash("wsc_test_chunk_set", "1", {}, {"dataset": tag})
        cs = _id(
            conn,
            insert(s.chunk_set).values(
                dataset_id=ds,
                chunker=chunker.name,
                chunker_version=chunker.version,
                config_hash=cs_hash,
                status="complete",
            ),
        )
        chunk_ids: dict[str, int] = {}
        for doc, pages in pages_by_doc.items():
            for c in chunker.chunk(DocumentInput(doc, tuple(pages))):
                page = next(p for p in pages if p.page_no == c.spans[0].page_no)
                cid = _id(
                    conn,
                    insert(s.chunk).values(
                        chunk_set_id=cs,
                        document_id=doc_ids[doc],
                        ordinal=c.ordinal,
                        modality=c.modality,
                        text=c.text,
                        image_blob_hash=c.image_blob_hash,
                        token_count=c.token_count,
                    ),
                )
                chunk_ids[page.corpus_id] = cid
                for sp in c.spans:
                    conn.execute(
                        insert(s.chunk_span).values(
                            chunk_id=cid,
                            document_id=doc_ids[doc],
                            page_no=sp.page_no,
                            char_start=sp.char_start,
                            char_end=sp.char_end,
                        )
                    )
    gold: dict[str, dict[str, int]] = {}
    for qr in tables.qrels:
        if qr.score > 0:
            gold.setdefault(qr.query_id, {})[qr.corpus_id] = max(
                qr.score, gold.get(qr.query_id, {}).get(qr.corpus_id, 0)
            )
    return TinyMM(
        ds, cs, chunk_ids, page_ids, gold, {q.query_id: q.text or "" for q in tables.queries}
    )


def add_captions(engine: Engine, tiny: TinyMM, enrichment_hash: str) -> dict[str, str]:
    """Insert one caption per page; returns corpus_id -> caption text."""
    captions = {cid: f"caption of page {cid} about charts and tables" for cid in tiny.page_ids}
    with engine.begin() as conn:
        for cid, page_id in tiny.page_ids.items():
            conn.execute(
                insert(s.enrichment).values(
                    target_type="page",
                    target_id=page_id,
                    kind="caption",
                    prompt_version="test",
                    config_hash=enrichment_hash,
                    text=captions[cid],
                )
            )
    return captions


class DenseFakeEmbedder(FakeEmbedder):
    """Fake whose text vectors are dense (hash-seeded gaussian), so every prefix is non-zero."""

    def _text_vec(self, text: str | None) -> np.ndarray:
        seed = int.from_bytes((text or "").encode()[:8].ljust(8, b"\0"), "big") ^ hash_text(text)
        return np.random.default_rng(seed).standard_normal(self._dim)


def hash_text(text: str | None) -> int:
    import hashlib

    return int.from_bytes(hashlib.sha256((text or "").encode()).digest()[:6], "big")
