"""`FakeResolver`: the whole pipeline on `mmrag.interfaces.fakes` + a minimal tiny_mm loader.

Used by WS-G's tests (and handy for dry-run demos). It mirrors what the real builders do
(content hashes from `PlanHasher`, status `complete` rows, vectors in pgvector) with just
enough code to run the runner end to end before the other workstreams are wired in.

Names understood in experiments: chunkers `fake_page` (one chunk per page) and `fake_half`
(two chunks per page); embedder `fake-embedder` (dims from the experiment, default 64);
reranker `fake-reranker`; captions kind `fake`; dataset `tiny_mm`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from sqlalchemy import Connection, Engine, insert, select, text

from mmrag.core.blobstore import BlobStore
from mmrag.core.hashing import config_hash
from mmrag.core.registry import ModelSpec
from mmrag.db import schema as s
from mmrag.interfaces.fakes import (
    FakeCaptioner,
    FakeChunker,
    FakeDatasetAdapter,
    FakeEmbedder,
    FakeReranker,
    tokens,
)
from mmrag.interfaces.protocols import Embedder, Reranker, Retriever
from mmrag.interfaces.types import (
    CaptionTarget,
    ChunkOut,
    DocumentInput,
    EmbedInput,
    InputMode,
    Locator,
    PageInput,
    QueryInput,
    RerankCandidate,
    ScoredChunk,
)
from mmrag.run.experiment import CaptionSpec, ChunkerSpec, EmbedderSpec, RerankerSpec
from mmrag.run.plan import PlanHasher
from mmrag.run.resolver import DatasetRef

EMBEDDER_SLUG = "fake-embedder"
RERANKER_SLUG = "fake-reranker"
_MODELS = {
    EMBEDDER_SLUG: ModelSpec(
        EMBEDDER_SLUG, "embedder", "mmrag", "fake", "local", frozenset({"text", "image"}), "1"
    ),
    RERANKER_SLUG: ModelSpec(
        RERANKER_SLUG, "reranker", "mmrag", "fake", "local", frozenset({"text", "image"}), "1"
    ),
}


class _HalfChunker:
    """Two chunks per page: first and second half of the canonical text (page image on both)."""

    name = "fake_half"
    version = "1"
    params: Mapping[str, Any] = {}

    def chunk(self, document: DocumentInput) -> list[ChunkOut]:
        out: list[ChunkOut] = []
        for page in sorted(document.pages, key=lambda p: p.page_no):
            body = page.canonical_text or ""
            mid = len(body) // 2
            for half, (a, b) in enumerate(((0, mid), (mid, len(body)))):
                span = (
                    Locator(document.external_id, page.page_no, a, b)
                    if body
                    else Locator(document.external_id, page.page_no)
                )
                out.append(
                    ChunkOut(
                        ordinal=len(out),
                        modality="mixed"
                        if body and page.image_blob_hash
                        else ("text" if body else "image"),
                        spans=[span],
                        text=body[a:b] or None,
                        image_blob_hash=page.image_blob_hash,
                        token_count=len(tokens(body[a:b])),
                    )
                )
                _ = half
        return out


class _HookedReranker:
    def __init__(self, inner: FakeReranker, hook: Callable[[], None] | None) -> None:
        self._inner = inner
        self._hook = hook
        self.name, self.version, self.params = inner.name, inner.version, inner.params

    def rerank(
        self, query: QueryInput, candidates: Sequence[RerankCandidate], input_mode: InputMode
    ) -> list[ScoredChunk]:
        if self._hook is not None:
            self._hook()
        return self._inner.rerank(query, candidates, input_mode)


class _FakeDense:
    name, version, params = "fake_dense", "1", {}

    def __init__(self, embedder: Embedder, keys: list[str], matrix: np.ndarray, mode: str) -> None:
        self._embedder, self._keys, self._m, self._mode = embedder, keys, matrix, mode

    def search(self, query: QueryInput, k: int) -> list[ScoredChunk]:
        q = np.asarray(self._embedder.embed_query(query, self._mode), dtype=np.float32)  # pyright: ignore[reportArgumentType]
        dim = self._m.shape[1]
        if q.shape[0] > dim:  # truncated set: truncate + renormalise the query
            q = q[:dim] / (np.linalg.norm(q[:dim]) or 1.0)
        scores = self._m @ q
        order = sorted(
            range(len(self._keys)), key=lambda i: (-float(scores[i]), int(self._keys[i]))
        )
        return [ScoredChunk(self._keys[i], float(scores[i])) for i in order[: max(k, 0)]]


class _FakeLexical:
    name, version, params = "fake_lexical", "1", {}

    def __init__(self, docs: Mapping[str, str | None]) -> None:
        self._docs = {k: set(tokens(v)) for k, v in docs.items()}

    def search(self, query: QueryInput, k: int) -> list[ScoredChunk]:
        q = set(tokens(query.text))
        scored = [(len(q & d) / (len(q) or 1), key) for key, d in self._docs.items()]
        scored.sort(key=lambda t: (-t[0], int(t[1])))
        return [ScoredChunk(key, score) for score, key in scored[: max(k, 0)]]


class FakeResolver(PlanHasher):
    def __init__(
        self,
        *,
        on_rerank: Callable[[], None] | None = None,
        unsupported: Mapping[tuple[str, str], str] | None = None,
    ) -> None:
        self.on_rerank = on_rerank
        self.unsupported = dict(unsupported or {})
        self.score_calls: list[tuple[int, tuple[int, ...], tuple[str, ...]]] = []
        self.releases: list[bool] = []
        self.builds: list[str] = []  # artifact kinds built (not served from cache)

    # ---- hashing / skipping

    def skip_reason(self, role: str, slug: str, mode: str | None) -> str | None:
        reason = self.unsupported.get((slug, mode or ""))
        return reason or super().skip_reason(role, slug, mode)

    def model_spec(self, slug: str) -> ModelSpec | None:
        return _MODELS.get(slug)

    # ---- dataset

    def lookup_dataset(self, engine: Engine, slug: str) -> DatasetRef | None:
        with engine.connect() as conn:
            row = conn.execute(
                select(s.dataset.c.id, s.dataset.c.version)
                .where(s.dataset.c.slug == slug)
                .order_by(s.dataset.c.id.desc())
            ).first()
            if row is None:
                return None
            qs = conn.execute(  # the first (benchmark) set, like `query_set_id_for`
                select(s.query_set.c.id)
                .where(s.query_set.c.dataset_id == row.id)
                .order_by(s.query_set.c.id)
                .limit(1)
            ).scalar_one()
        return DatasetRef(slug, int(row.id), int(qs), str(row.version))

    def ingest_dataset(self, engine: Engine, blobs: BlobStore, slug: str) -> DatasetRef:
        if slug != "tiny_mm":
            raise LookupError(f"FakeResolver can only ingest tiny_mm, not {slug!r}")
        tables = FakeDatasetAdapter().load("tiny_mm")
        with engine.begin() as conn:
            ds = _id(
                conn,
                insert(s.dataset).values(
                    slug=slug,
                    name=slug,
                    version=config_hash("tiny_mm", "1", {"n": len(tables.corpus)}, {"ws": "g"}),
                    work_type=tables.card.work_type,
                    modalities=list(tables.card.modalities),
                    license=tables.card.license,
                    loader="fake_local_dir",
                    loader_version="1",
                ),
            )
            doc_ids: dict[str, int] = {}
            page_rows: list[dict[str, Any]] = []
            for row in tables.corpus:
                doc = row.doc_id or row.corpus_id
                if doc not in doc_ids:
                    doc_ids[doc] = _id(
                        conn,
                        insert(s.document).values(dataset_id=ds, external_id=doc, title=row.title),
                    )
                page_rows.append(
                    {
                        "document_id": doc_ids[doc],
                        "page_no": row.page_no or 1,
                        "external_id": row.corpus_id,
                        "image_blob_hash": blobs.put_bytes(row.image) if row.image else None,
                        "canonical_text": row.text,
                        "text_source": "native",
                    }
                )
            conn.execute(insert(s.page), page_rows)
            qs = _id(
                conn,
                insert(s.query_set).values(
                    dataset_id=ds, slug=slug, source="synthetic", version="1"
                ),
            )
            for q in tables.queries:
                conn.execute(
                    insert(s.query).values(
                        query_set_id=qs,
                        external_id=q.query_id,
                        text=q.text,
                        tags=list(q.tags),
                        language=q.language,
                    )
                )
        ref = self.lookup_dataset(engine, slug)
        assert ref is not None
        return ref

    # ---- artifact builders

    def _existing(self, conn: Connection, table: Any, hash_: str) -> int | None:
        row = conn.execute(
            select(table.c.id).where(table.c.config_hash == hash_, table.c.status == "complete")
        ).first()
        return None if row is None else int(row[0])

    def build_chunk_set(self, engine: Engine, dataset_id: int, chunker: ChunkerSpec) -> int:
        impl: Any = {"fake_page": FakeChunker, "fake_half": _HalfChunker}.get(chunker.name)
        if impl is None:
            raise ValueError(f"unknown fake chunker {chunker.name!r}")
        with engine.begin() as conn:
            slug, version = conn.execute(
                select(s.dataset.c.slug, s.dataset.c.version).where(s.dataset.c.id == dataset_id)
            ).one()
            hash_ = self.chunk_set_hash(slug, version, chunker)
            existing = self._existing(conn, s.chunk_set, hash_)
            if existing is not None:
                return existing
            self.builds.append("chunk_set")
            cs = _id(
                conn,
                insert(s.chunk_set).values(
                    dataset_id=dataset_id,
                    chunker=chunker.name,
                    chunker_version="1",
                    params=dict(chunker.params),
                    config_hash=hash_,
                    status="complete",
                ),
            )
            page_rows = conn.execute(
                select(
                    s.document.c.id.label("doc_id"), s.document.c.external_id.label("doc"), s.page
                )
                .select_from(s.document.join(s.page))
                .where(s.document.c.dataset_id == dataset_id)
                .order_by(s.document.c.id, s.page.c.page_no)
            ).all()
            by_doc: dict[int, tuple[str, list[PageInput]]] = {}
            for p in page_rows:
                by_doc.setdefault(p.doc_id, (p.doc, []))[1].append(
                    PageInput(p.page_no, p.external_id, p.canonical_text, p.image_blob_hash)
                )
            chunk_rows: list[dict[str, Any]] = []
            spans: dict[tuple[int, int], Sequence[Locator]] = {}
            for doc_id, (external_id, pages) in by_doc.items():
                for c in impl().chunk(DocumentInput(external_id, tuple(pages))):
                    spans[(doc_id, c.ordinal)] = c.spans
                    chunk_rows.append(
                        {
                            "chunk_set_id": cs,
                            "document_id": doc_id,
                            "ordinal": c.ordinal,
                            "modality": c.modality,
                            "text": c.text,
                            "image_blob_hash": c.image_blob_hash,
                            "token_count": c.token_count,
                        }
                    )
            inserted = conn.execute(
                insert(s.chunk).returning(s.chunk.c.id, s.chunk.c.document_id, s.chunk.c.ordinal),
                chunk_rows,
            ).all()
            conn.execute(
                insert(s.chunk_span),
                [
                    {
                        "chunk_id": r.id,
                        "document_id": r.document_id,
                        "page_no": sp.page_no,
                        "char_start": sp.char_start,
                        "char_end": sp.char_end,
                    }
                    for r in inserted
                    for sp in spans[(r.document_id, r.ordinal)]
                ],
            )
        return cs

    def ensure_captions(
        self, engine: Engine, blobs: BlobStore, dataset_id: int, captions: CaptionSpec
    ) -> str:
        hash_ = self.enrichment_hash(captions)
        captioner = FakeCaptioner()
        with engine.begin() as conn:
            pages = conn.execute(
                select(s.page.c.id, s.page.c.image_blob_hash, s.page.c.canonical_text)
                .select_from(s.page.join(s.document))
                .where(s.document.c.dataset_id == dataset_id, s.page.c.image_blob_hash.is_not(None))
            ).all()
            have = set(
                conn.execute(
                    select(s.enrichment.c.target_id).where(
                        s.enrichment.c.target_type == "page", s.enrichment.c.config_hash == hash_
                    )
                )
                .scalars()
                .all()
            )
            for p in pages:
                if p.id in have:
                    continue
                self.builds.append("enrichment")
                res = captioner.caption(
                    CaptionTarget(
                        "page", str(p.id), blobs.get_bytes(p.image_blob_hash), p.canonical_text
                    ),
                    captions.prompt_version,
                )
                conn.execute(
                    insert(s.enrichment).values(
                        target_type="page",
                        target_id=p.id,
                        kind="caption",
                        prompt_version=captions.prompt_version,
                        config_hash=hash_,
                        text=res.text,
                    )
                )
        return hash_

    def chunk_inputs(
        self,
        engine: Engine,
        blobs: BlobStore,
        chunk_ids: Sequence[int],
        input_mode: str,
        enrichment_hash: str | None,
    ) -> list[EmbedInput]:
        captions: dict[int, str] = {}
        with engine.connect() as conn:
            rows = {
                r.id: r
                for r in conn.execute(select(s.chunk).where(s.chunk.c.id.in_(list(chunk_ids))))
            }
            if enrichment_hash and "caption" in input_mode:
                captions = {
                    int(r.chunk_id): r.text
                    for r in conn.execute(
                        text(
                            "SELECT cs.chunk_id, e.text FROM chunk_span cs JOIN page p "
                            "ON p.document_id = cs.document_id AND p.page_no = cs.page_no "
                            "JOIN enrichment e ON e.target_type = 'page' AND e.target_id = p.id "
                            "WHERE cs.chunk_id = ANY(:ids) AND e.config_hash = :h"
                        ),
                        {"ids": list(chunk_ids), "h": enrichment_hash},
                    )
                }
        out: list[EmbedInput] = []
        for cid in chunk_ids:
            c = rows[cid]
            caption = captions.get(cid)
            body: str | None
            if input_mode == "caption":
                body = caption
            elif input_mode == "text+caption":
                body = " ".join(t for t in (c.text, caption) if t) or None
            else:
                body = c.text
            image = (
                blobs.get_bytes(c.image_blob_hash)
                if "image" in input_mode and c.image_blob_hash
                else None
            )
            out.append(EmbedInput(str(cid), text=body, image=image))
        return out

    def _chunk_ids(self, conn: Connection, chunk_set_id: int) -> list[int]:
        return [
            int(r)
            for r in conn.execute(
                select(s.chunk.c.id)
                .where(s.chunk.c.chunk_set_id == chunk_set_id)
                .order_by(s.chunk.c.id)
            ).scalars()
        ]

    def build_embedding_set(
        self,
        engine: Engine,
        blobs: BlobStore,
        chunk_set_id: int,
        embedder: EmbedderSpec,
        mode: str,
        enrichment_hash: str | None,
    ) -> int:
        with engine.begin() as conn:
            cs_hash = conn.execute(
                select(s.chunk_set.c.config_hash).where(s.chunk_set.c.id == chunk_set_id)
            ).scalar_one()
            hash_ = self.embedding_set_hash(cs_hash, embedder, mode, enrichment_hash)
            existing = self._existing(conn, s.embedding_set, hash_)
            if existing is not None:
                return existing
            ids = self._chunk_ids(conn, chunk_set_id)
        self.builds.append("embedding_set")
        impl = self.get_embedder(embedder)
        inputs = self.chunk_inputs(engine, blobs, ids, mode, enrichment_hash)
        vectors = impl.embed_corpus(inputs, mode)  # pyright: ignore[reportArgumentType]
        with engine.begin() as conn:
            model_id = _model_row(conn, _MODELS[EMBEDDER_SLUG])
            es = _id(
                conn,
                insert(s.embedding_set).values(
                    chunk_set_id=chunk_set_id,
                    model_id=model_id,
                    input_mode=mode,
                    enrichment_config_hash=enrichment_hash if "caption" in mode else None,
                    dim=impl.dim,
                    normalized=True,
                    config_hash=hash_,
                    status="complete",
                ),
            )
            conn.execute(
                insert(s.embedding),
                [
                    {"embedding_set_id": es, "chunk_id": cid, "vector": v}
                    for cid, v in zip(ids, vectors, strict=True)
                ],
            )
        return es

    def derive_truncated(self, engine: Engine, parent_id: int, dim: int) -> int:
        with engine.begin() as conn:
            parent = conn.execute(
                select(s.embedding_set).where(s.embedding_set.c.id == parent_id)
            ).one()
            hash_ = self.truncated_hash(parent.config_hash, parent.input_mode, dim)
            existing = self._existing(conn, s.embedding_set, hash_)
            if existing is not None:
                return existing
            self.builds.append("embedding_set")
            rows = conn.execute(
                select(s.embedding.c.chunk_id, s.embedding.c.vector).where(
                    s.embedding.c.embedding_set_id == parent_id
                )
            ).all()
            es = _id(
                conn,
                insert(s.embedding_set).values(
                    chunk_set_id=parent.chunk_set_id,
                    model_id=parent.model_id,
                    input_mode=parent.input_mode,
                    enrichment_config_hash=parent.enrichment_config_hash,
                    dim=dim,
                    normalized=True,
                    parent_id=parent_id,
                    derivation="truncated",
                    config_hash=hash_,
                    status="complete",
                ),
            )
            batch = []
            for r in rows:
                v = np.asarray(r.vector, dtype=np.float32)[:dim]
                batch.append(
                    {
                        "embedding_set_id": es,
                        "chunk_id": r.chunk_id,
                        "vector": v / (np.linalg.norm(v) or 1.0),
                    }
                )
            conn.execute(insert(s.embedding), batch)
        return es

    def build_lexical_index(
        self,
        engine: Engine,
        chunk_set_id: int,
        mode: str,
        params: Mapping[str, Any],
        enrichment_hash: str | None,
    ) -> int:
        with engine.begin() as conn:
            cs_hash = conn.execute(
                select(s.chunk_set.c.config_hash).where(s.chunk_set.c.id == chunk_set_id)
            ).scalar_one()
            hash_ = self.lexical_index_hash(cs_hash, mode, params, enrichment_hash)
            existing = self._existing(conn, s.lexical_index, hash_)
            if existing is not None:
                return existing
            self.builds.append("lexical_index")
            return _id(
                conn,
                insert(s.lexical_index).values(
                    chunk_set_id=chunk_set_id,
                    method="fake_overlap",
                    params={**params, "enrichment_config_hash": enrichment_hash},
                    input_mode=mode,
                    config_hash=hash_,
                    status="complete",
                ),
            )

    # ---- components

    def get_embedder(self, spec: EmbedderSpec) -> Embedder:
        return FakeEmbedder(int(spec.native_dim or spec.params.get("dim", 64)))

    def preload_embedder(self, embedder: Embedder) -> None:
        return None

    def warm_reranker(self, reranker: Reranker, input_mode: str, n_candidates: int) -> None:
        return None

    def release_memory(self, embedder: bool = False) -> None:
        self.releases.append(embedder)

    def get_reranker(self, spec: RerankerSpec, input_mode: str) -> Reranker:
        return _HookedReranker(FakeReranker(), self.on_rerank)

    def make_retriever(
        self,
        engine: Engine,
        *,
        embedding_set_id: int | None,
        lexical_index_id: int | None,
        embedder: Embedder | None,
        mode: str,
    ) -> Retriever:
        """One side only: the executor fuses a hybrid run's two retrievers itself."""
        if embedding_set_id is not None and lexical_index_id is not None:
            raise ValueError("make_retriever takes one index; hybrid runs fuse two retrievers")
        if lexical_index_id is not None:
            with engine.connect() as conn:
                idx = conn.execute(
                    select(s.lexical_index).where(s.lexical_index.c.id == lexical_index_id)
                ).one()
                ids = self._chunk_ids(conn, idx.chunk_set_id)
            enrichment = idx.params.get("enrichment_config_hash")
            inputs = self.chunk_inputs(engine, _NoBlobs(), ids, _text_only(mode), enrichment)  # pyright: ignore[reportArgumentType]
            return _FakeLexical({i.key: i.text for i in inputs})
        assert embedder is not None
        with engine.connect() as conn:
            rows = conn.execute(
                select(s.embedding.c.chunk_id, s.embedding.c.vector)
                .where(s.embedding.c.embedding_set_id == embedding_set_id)
                .order_by(s.embedding.c.chunk_id)
            ).all()
        matrix = np.stack([np.asarray(r.vector, dtype=np.float32) for r in rows])
        return _FakeDense(embedder, [str(r.chunk_id) for r in rows], matrix, mode)

    def score_run(
        self, engine: Engine, run_id: int, ks: Sequence[int], stages: Sequence[str]
    ) -> int:
        self.score_calls.append((run_id, tuple(ks), tuple(stages)))
        return 0


class _NoBlobs:
    def get_bytes(self, digest: str) -> bytes:
        raise AssertionError("lexical indexes read text only")


def _text_only(mode: str) -> str:
    return (
        "text+caption" if "caption" in mode and mode != "caption" else mode.replace("image", "text")
    )


def _id(conn: Connection, stmt: Any) -> int:
    return int(conn.execute(stmt.returning(text("id"))).scalar_one())


def _model_row(conn: Connection, spec: ModelSpec) -> int:
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    conn.execute(pg_insert(s.model).values(**spec.to_row()).on_conflict_do_nothing())
    return int(conn.execute(select(s.model.c.id).where(s.model.c.slug == spec.slug)).scalar_one())
