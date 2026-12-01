"""`PlaygroundSession`: run ad hoc queries through the pipeline of a completed run.

A playground pipeline is the config of a completed run (dataset, chunker, retriever, embedder,
input mode, dim, reranker and its input mode, candidate depth), so every index it needs already
exists: the playground never builds anything and never writes to the database (no `run`,
`run_result` or `run_timing` rows; IMPLEMENTATION.md §6.2).

Models are big, so the session loads them lazily and keeps at most one embedder and one
reranker warm (switching to a pipeline that needs another model drops the old one first).
Retrievers (a BM25 index in memory, or a dense retriever bound to the warm embedder) are
cached per pipeline, a few at a time. Queries are serialized by one lock: local models are not
thread-safe, and this is a single-user tool.

Per query: `embed_query` (dense and hybrid) -> `search(candidate_k)` -> `rerank` (fetching the
candidates' content, as the executor does) -> top `k`, each stage timed like the executor.
The results are then described for display (spans, page images, and relevance against the
gold when the query matches a dataset query); that lookup is not part of the stage timings.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Engine, case, func, select
from sqlalchemy.orm import aliased

from mmrag.api import models as m
from mmrag.api import queries as q
from mmrag.core.blobstore import BlobStore
from mmrag.db import schema as s
from mmrag.interfaces.protocols import Embedder, Reranker, Retriever, Vectors
from mmrag.interfaces.types import EmbedInput, InputMode, QueryInput, RerankCandidate, ScoredChunk
from mmrag.run.experiment import EmbedderSpec, RerankerSpec
from mmrag.run.resolver import Resolver
from mmrag.run.timing import elapsed_ms, now_ns

SUPPORTED_RETRIEVERS = ("bm25", "dense", "hybrid")
DENSE_RETRIEVERS = ("dense", "hybrid")  # need the query embedder
MAX_RETRIEVERS = 4
MAX_QUERY_CHARS = 4000
_RERANK_META = ("name", "input_mode", "candidate_k")


class PlaygroundError(Exception):
    status = 400
    code = "bad_request"


class BadQuery(PlaygroundError):
    pass


class PipelineUnsupported(PlaygroundError):
    pass


class PipelineNotFound(PlaygroundError):
    status, code = 404, "not_found"


class QueryNotFound(PlaygroundError):
    status, code = 404, "not_found"


@dataclass(frozen=True)
class Pipeline:
    """Everything needed to rebuild a completed run's pipeline (read from its DB rows)."""

    run_id: int
    run_ids: tuple[int, ...]
    dataset: str
    dataset_id: int
    query_set_id: int
    label: str
    chunker: str | None
    retriever: str
    embedder: str | None
    mode: str
    dim: int | None
    reranker: str | None
    reranker_mode: str | None
    reranker_params: Mapping[str, Any]
    candidate_k: int
    embedding_set_id: int | None
    lexical_index_id: int | None
    native_dim: int | None
    embedder_params: Mapping[str, Any]
    enrichment_hash: str | None
    ndcg10: float | None = None
    lexical_mode: str | None = None  # hybrid: the BM25 side's input mode
    fusion: Mapping[str, Any] | None = None  # hybrid: {"k", "depth", "weights"}
    reason: str | None = None  # why the playground can't run it (None = supported)

    @property
    def key(self) -> str:
        """Identity of the pipeline (runs that differ only in query set/protocol share it)."""
        return json.dumps(
            [
                self.dataset_id, self.retriever, self.embedding_set_id, self.lexical_index_id,
                self.mode, self.reranker, self.reranker_mode, dict(self.reranker_params),
                self.candidate_k, self.enrichment_hash, self.lexical_mode,
                dict(self.fusion or {}),
            ],
            sort_keys=True,
            default=str,
        )  # fmt: skip

    @property
    def embedder_key(self) -> str | None:
        if self.retriever not in DENSE_RETRIEVERS or self.embedder is None:
            return None
        return json.dumps([self.embedder, dict(self.embedder_params)], sort_keys=True)

    @property
    def reranker_key(self) -> str | None:
        if self.reranker is None or self.reranker_mode is None:
            return None
        return json.dumps(
            [self.reranker, self.reranker_mode, dict(self.reranker_params)], sort_keys=True
        )

    def to_model(self, warm: bool) -> m.PlaygroundPipeline:
        return m.PlaygroundPipeline(
            id=self.run_id,
            run_ids=list(self.run_ids),
            dataset=self.dataset,
            label=self.label,
            chunker=self.chunker,
            retriever=self.retriever,
            embedder=self.embedder,
            mode=self.mode,
            dim=self.dim,
            reranker=self.reranker,
            reranker_mode=self.reranker_mode,
            candidate_k=self.candidate_k,
            ndcg10=self.ndcg10,
            supported=self.reason is None,
            reason=self.reason,
            warm=warm,
        )


class _ReplayEmbedder:
    """Hands the retriever the query vector the session just computed (so `search` times only
    the index lookup, as in the executor); otherwise delegates to the real embedder."""

    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self.next: Vectors | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def embed_corpus(self, items: Sequence[EmbedInput], mode: InputMode) -> Vectors:
        return self.inner.embed_corpus(items, mode)

    def embed_query(self, query: QueryInput, mode: InputMode) -> Vectors:
        vec, self.next = self.next, None
        return vec if vec is not None else self.inner.embed_query(query, mode)


@dataclass
class _Loaded:
    embedder: tuple[str, _ReplayEmbedder] | None = None
    reranker: tuple[str, Reranker] | None = None
    retrievers: OrderedDict[str, Retriever] = field(default_factory=OrderedDict[str, Retriever])


@dataclass(frozen=True)
class _Ranked:
    retrieved: list[ScoredChunk]
    reranked: list[ScoredChunk] | None
    timings: dict[str, float]
    load_ms: float
    loaded: list[str]


class PlaygroundSession:
    """In-process playground; the API's `/api/playground/*` routes are thin wrappers over it."""

    def __init__(self, engine: Engine, blobs: BlobStore, resolver: Resolver) -> None:
        self.engine = engine
        self.blobs = blobs
        self.resolver = resolver
        self._lock = threading.Lock()
        self._loaded = _Loaded()
        self._pipelines: dict[int, Pipeline] = {}  # completed runs never change

    # ------------------------------------------------------------------ pipelines

    def _load_pipelines(self, where: Any) -> list[Pipeline]:
        r, pc, qs, ds = s.run, s.pipeline_config, s.query_set, s.dataset
        es, parent = s.embedding_set, aliased(s.embedding_set)
        stmt = (
            select(
                r.c.id,
                r.c.metadata,
                r.c.query_set_id,
                r.c.embedding_set_id,
                r.c.lexical_index_id,
                pc.c.retriever,
                pc.c.retriever_params,
                pc.c.reranker_params,
                qs.c.dataset_id,
                ds.c.slug,
                es.c.dim,
                func.coalesce(parent.c.dim, es.c.dim).label("native_dim"),
                func.coalesce(parent.c.build_stats, es.c.build_stats)["dtype"]
                .as_string()
                .label("dtype"),
                s.lexical_index.c.input_mode.label("lexical_mode"),
            )
            .select_from(
                r.join(pc, pc.c.id == r.c.pipeline_config_id)
                .join(qs, qs.c.id == r.c.query_set_id)
                .join(ds, ds.c.id == qs.c.dataset_id)
                .outerjoin(es, es.c.id == r.c.embedding_set_id)
                .outerjoin(parent, parent.c.id == es.c.parent_id)
                .outerjoin(s.lexical_index, s.lexical_index.c.id == r.c.lexical_index_id)
            )
            .where(r.c.status == "complete", where)
            .order_by(r.c.id)
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).all()
        ndcg = self._ndcg10([row.id for row in rows], {row.id: row.metadata for row in rows})
        return [self._pipeline(row, ndcg.get(row.id)) for row in rows]

    def _ndcg10(self, ids: list[int], metas: dict[int, Any]) -> dict[int, float]:
        out: dict[int, float] = {}
        for mr in q._metric_rows(self.engine, ids, ("ndcg",)):  # pyright: ignore[reportPrivateUsage]
            if mr.k == 10 and mr.stage == q._final_stage(metas[mr.run_id] or {}):  # pyright: ignore[reportPrivateUsage]
                out[mr.run_id] = float(mr.value)
        return out

    def _pipeline(self, row: Any, ndcg10: float | None) -> Pipeline:
        meta: dict[str, Any] = row.metadata or {}
        axes: dict[str, Any] = meta.get("axes") or {}
        rr_params: dict[str, Any] = dict(row.reranker_params or {})
        reranker = q._reranker(axes)  # pyright: ignore[reportPrivateUsage]
        reranker_mode = axes.get("reranker_mode") if reranker else None
        candidate_k = int(
            meta.get("candidate_k")
            or rr_params.get("candidate_k")
            or (row.retriever_params or {}).get("first_k")
            or 20
        )
        embedder = axes.get("embedder") if row.retriever in DENSE_RETRIEVERS else None
        mode = str(axes.get("mode") or row.lexical_mode or "text")
        pipe = Pipeline(
            run_id=row.id,
            run_ids=(row.id,),
            dataset=str(meta.get("dataset") or row.slug),
            dataset_id=int(row.dataset_id),
            query_set_id=int(row.query_set_id),
            label=str(meta.get("label") or f"{row.retriever} (run {row.id})"),
            chunker=axes.get("chunker"),
            retriever=str(row.retriever),
            embedder=embedder,
            mode=mode,
            dim=row.dim if row.dim is not None else axes.get("dim"),
            reranker=reranker,
            reranker_mode=reranker_mode,
            reranker_params={k: v for k, v in rr_params.items() if k not in _RERANK_META}
            if reranker
            else {},
            candidate_k=candidate_k,
            embedding_set_id=row.embedding_set_id,
            lexical_index_id=row.lexical_index_id,
            native_dim=row.native_dim,
            embedder_params={"dtype": row.dtype} if row.dtype else {},
            enrichment_hash=meta.get("enrichment_config_hash"),
            ndcg10=ndcg10,
            lexical_mode=(axes.get("bm25_mode") or row.lexical_mode)
            if row.retriever == "hybrid"
            else None,
            fusion={k: v for k, v in (meta.get("fusion") or {}).items() if k != "method"}
            if row.retriever == "hybrid"
            else None,
        )
        return _with_reason(pipe, self._reason(pipe))

    def _reason(self, p: Pipeline) -> str | None:
        if p.retriever not in SUPPORTED_RETRIEVERS:
            return f"the playground can't run {p.retriever!r} retrievers yet"
        if p.retriever == "dense" and (p.embedding_set_id is None or p.embedder is None):
            return "dense run without an embedding set"
        if p.retriever == "bm25" and p.lexical_index_id is None:
            return "bm25 run without a lexical index"
        if p.retriever == "hybrid" and (
            p.embedding_set_id is None or p.lexical_index_id is None or p.embedder is None
        ):
            return "hybrid run without both an embedding set and a lexical index"
        for role, slug, mode in (
            ("embedder", p.embedder, None),
            ("reranker", p.reranker, None),
        ):
            if slug is not None:
                reason = self.resolver.skip_reason(role, slug, mode)
                if reason is not None:
                    return reason
        return None

    def pipelines(self, dataset: str | None = None) -> list[m.PlaygroundPipeline]:
        """Distinct pipelines of completed runs (the latest run of each), by dataset then label."""
        where = s.dataset.c.slug == dataset if dataset else s.run.c.id.is_not(None)
        groups: dict[str, list[Pipeline]] = {}
        for p in self._load_pipelines(where):
            groups.setdefault(p.key, []).append(p)
        out: list[Pipeline] = []
        for runs in groups.values():
            best = runs[-1]  # ordered by id: the latest run represents the pipeline
            out.append(_replace(best, run_ids=tuple(p.run_id for p in runs)))
        for p in out:
            self._pipelines.setdefault(p.run_id, p)
        out.sort(key=lambda p: (p.dataset, p.label, p.run_id))
        return [p.to_model(self._is_warm(p)) for p in out]

    def pipeline(self, run_id: int) -> Pipeline:
        found = self._pipelines.get(run_id)
        if found is None:
            rows = self._load_pipelines(s.run.c.id == run_id)
            if not rows:
                raise PipelineNotFound(f"pipeline {run_id} not found (no completed run {run_id})")
            found = self._pipelines.setdefault(run_id, rows[0])
        return found

    def _is_warm(self, p: Pipeline) -> bool:
        lo = self._loaded
        emb = lo.embedder[0] if lo.embedder is not None else None
        rr = lo.reranker[0] if lo.reranker is not None else None
        return (
            p.key in lo.retrievers
            and p.embedder_key in (None, emb)
            and p.reranker_key in (None, rr)
        )

    # ------------------------------------------------------------------ queries

    def dataset_queries(
        self, dataset: str, needle: str = "", limit: int = 50
    ) -> list[m.PlaygroundQueryOption]:
        """Queries of every query set of `dataset` (latest version), filtered by a substring."""
        qt, qs, ge = s.query, s.query_set, s.gold_evidence
        latest = (
            select(s.dataset.c.id)
            .where(s.dataset.c.slug == dataset)
            .order_by(s.dataset.c.id.desc())
            .limit(1)
            .scalar_subquery()
        )
        n_gold = (
            select(func.count()).where(ge.c.query_id == qt.c.id).correlate(qt).scalar_subquery()
        )
        stmt = (
            select(qt.c.id, qt.c.external_id, qt.c.text, qs.c.slug, n_gold.label("n_gold"))
            .select_from(qt.join(qs, qs.c.id == qt.c.query_set_id))
            .where(qs.c.dataset_id == latest, qt.c.text.is_not(None))
            .order_by(qs.c.id, qt.c.id)
            .limit(limit)
        )
        if needle.strip():
            stmt = stmt.where(qt.c.text.ilike(f"%{_escape_like(needle.strip())}%", escape="\\"))
        with self.engine.connect() as conn:
            return [
                m.PlaygroundQueryOption(
                    query_id=r.id,
                    external_id=r.external_id,
                    text=r.text,
                    query_set=r.slug,
                    n_gold=int(r.n_gold),
                )
                for r in conn.execute(stmt)
            ]

    def _match_query(
        self, p: Pipeline, text: str | None, query_id: int | None
    ) -> tuple[Any | None, str, bytes | None]:
        """(the dataset query row or None, the query text, the query image)."""
        qt, qs = s.query, s.query_set
        cols = (qt.c.id, qt.c.external_id, qt.c.text, qt.c.tags, qt.c.image_blob_hash)
        in_dataset = qt.c.query_set_id.in_(select(qs.c.id).where(qs.c.dataset_id == p.dataset_id))
        with self.engine.connect() as conn:
            if query_id is not None:
                row = conn.execute(select(*cols).where(qt.c.id == query_id, in_dataset)).first()
                if row is None:
                    raise QueryNotFound(f"query {query_id} not found in dataset {p.dataset}")
                image = self.blobs.get_bytes(row.image_blob_hash) if row.image_blob_hash else None
                if not (row.text or "").strip() and image is None:
                    raise BadQuery(f"query {query_id} has no text or image")
                return row, row.text or "", image
            text = (text or "").strip()
            if not text:
                raise BadQuery("the query is empty")
            if len(text) > MAX_QUERY_CHARS:
                raise BadQuery(f"the query is longer than {MAX_QUERY_CHARS} characters")
            row = conn.execute(
                select(*cols)
                .where(qt.c.text == text, in_dataset)
                .order_by(case((qt.c.query_set_id == p.query_set_id, 0), else_=1), qt.c.id)
                .limit(1)
            ).first()
        return row, text, None

    def query(
        self,
        pipeline: int,
        text: str | None = None,
        *,
        query_id: int | None = None,
        k: int = 10,
        candidate_k: int | None = None,
    ) -> m.PlaygroundResults:
        p = self.pipeline(pipeline)
        if p.reason is not None:
            raise PipelineUnsupported(f"pipeline {pipeline}: {p.reason}")
        row, query_text, image = self._match_query(p, text, query_id)
        depth = max(candidate_k or p.candidate_k, k)
        qin = QueryInput(row.external_id if row is not None else "playground", query_text or None,
                         image)  # fmt: skip
        ranked = self._run(p, qin, depth)
        return self._describe(p, row, query_text, ranked, k, depth)

    # ------------------------------------------------------------------ execution

    def _run(self, p: Pipeline, qin: QueryInput, depth: int) -> _Ranked:
        with self._lock:
            load_ms, loaded, embedder, reranker, retriever = self._components(p)
            timings: dict[str, float] = {}
            mode: InputMode = p.mode  # pyright: ignore[reportAssignmentType]
            t_start = now_ns()
            if embedder is not None:
                t0 = now_ns()
                embedder.next = embedder.inner.embed_query(qin, mode)
                timings["embed_query"] = elapsed_ms(t0, now_ns())
            t0 = now_ns()
            try:
                retrieved = retriever.search(qin, depth)
            finally:
                if embedder is not None:
                    embedder.next = None
            timings["search"] = elapsed_ms(t0, now_ns())
            reranked: list[ScoredChunk] | None = None
            if reranker is not None and p.reranker_mode is not None:
                t0 = now_ns()
                reranked = self._rerank(p, reranker, qin, retrieved)
                timings["rerank"] = elapsed_ms(t0, now_ns())
            timings["total"] = elapsed_ms(t_start, now_ns())
        return _Ranked(retrieved, reranked, timings, load_ms, loaded)

    def _rerank(
        self, p: Pipeline, reranker: Reranker, qin: QueryInput, retrieved: Sequence[ScoredChunk]
    ) -> list[ScoredChunk]:
        if not retrieved:
            return []
        mode: InputMode = p.reranker_mode  # pyright: ignore[reportAssignmentType]
        inputs = self.resolver.chunk_inputs(
            self.engine, self.blobs, [int(r.chunk_key) for r in retrieved], mode, p.enrichment_hash
        )
        by_key = {i.key: i for i in inputs}
        candidates = [
            RerankCandidate(
                r.chunk_key,
                rank,
                r.score,
                text=by_key[r.chunk_key].text if r.chunk_key in by_key else None,
                image=by_key[r.chunk_key].image if r.chunk_key in by_key else None,
            )
            for rank, r in enumerate(retrieved, start=1)
        ]
        return reranker.rerank(qin, candidates, mode)

    def _components(
        self, p: Pipeline
    ) -> tuple[float, list[str], _ReplayEmbedder | None, Reranker | None, Retriever]:
        """Load (or reuse) what `p` needs. Caller holds the lock."""
        lo, loaded = self._loaded, []
        t_all = now_ns()
        embedder: _ReplayEmbedder | None = None
        if p.embedder_key is not None:
            if lo.embedder is None or lo.embedder[0] != p.embedder_key:
                self._drop_embedder()
                spec = EmbedderSpec(
                    model=p.embedder,  # pyright: ignore[reportArgumentType]
                    native_dim=p.native_dim,
                    params=dict(p.embedder_params),
                )
                inner = self.resolver.get_embedder(spec)
                self.resolver.preload_embedder(inner)
                lo.embedder = (p.embedder_key, _ReplayEmbedder(inner))
                loaded.append(f"embedder {p.embedder}")
            embedder = lo.embedder[1]
        reranker: Reranker | None = None
        if p.reranker_key is not None:
            if lo.reranker is None or lo.reranker[0] != p.reranker_key:
                lo.reranker = None
                self.resolver.release_memory()
                spec_rr = RerankerSpec(
                    p.reranker,  # pyright: ignore[reportArgumentType]
                    (p.reranker_mode,),  # pyright: ignore[reportArgumentType]
                    dict(p.reranker_params),
                )
                rr = self.resolver.get_reranker(spec_rr, p.reranker_mode)  # pyright: ignore[reportArgumentType]
                self.resolver.warm_reranker(rr, p.reranker_mode, 1)  # pyright: ignore[reportArgumentType]
                lo.reranker = (p.reranker_key, rr)
                loaded.append(f"reranker {p.reranker}")
            reranker = lo.reranker[1]
        retriever = lo.retrievers.get(p.key)
        if retriever is None:
            retriever = self._make_retriever(p, embedder)
            lo.retrievers[p.key] = retriever
            while len(lo.retrievers) > MAX_RETRIEVERS:
                lo.retrievers.popitem(last=False)
            loaded.append(f"{p.retriever} index")
        else:
            lo.retrievers.move_to_end(p.key)
        return (
            (elapsed_ms(t_all, now_ns()) if loaded else 0.0),
            loaded,
            embedder,
            reranker,
            retriever,
        )

    def _make_retriever(self, p: Pipeline, embedder: _ReplayEmbedder | None) -> Retriever:
        if p.retriever != "hybrid":
            return self.resolver.make_retriever(
                self.engine,
                embedding_set_id=p.embedding_set_id if p.retriever == "dense" else None,
                lexical_index_id=p.lexical_index_id if p.retriever == "bm25" else None,
                embedder=embedder,  # pyright: ignore[reportArgumentType]
                mode=p.mode,
            )
        from mmrag.index.hybrid import DEFAULT_RRF_K, HybridRetriever

        fusion = dict(p.fusion or {})
        dense = self.resolver.make_retriever(
            self.engine,
            embedding_set_id=p.embedding_set_id,
            lexical_index_id=None,
            embedder=embedder,  # pyright: ignore[reportArgumentType]
            mode=p.mode,
        )
        lexical = self.resolver.make_retriever(
            self.engine,
            embedding_set_id=None,
            lexical_index_id=p.lexical_index_id,
            embedder=None,
            mode=p.lexical_mode or "text",
        )
        return HybridRetriever(
            dense,
            lexical,
            rrf_k=int(fusion.get("k", DEFAULT_RRF_K)),
            depth=int(fusion.get("depth") or p.candidate_k),
            weights=fusion.get("weights"),
        )

    def _drop_embedder(self) -> None:
        """Free the warm embedder and the dense retrievers bound to it."""
        lo = self._loaded
        if lo.embedder is None:
            return
        lo.embedder = None
        for key in [k for k in lo.retrievers if json.loads(k)[1] in DENSE_RETRIEVERS]:
            del lo.retrievers[key]
        self.resolver.release_memory(embedder=True)

    # ------------------------------------------------------------------ display

    def _describe(
        self, p: Pipeline, row: Any | None, text: str, ranked: _Ranked, k: int, depth: int
    ) -> m.PlaygroundResults:
        retrieved = ranked.retrieved[:k]
        reranked = ranked.reranked[:k] if ranked.reranked is not None else None
        first_rank = {r.chunk_key: i for i, r in enumerate(ranked.retrieved, start=1)}
        ids = {int(r.chunk_key) for r in retrieved} | {int(r.chunk_key) for r in reranked or []}
        with self.engine.connect() as conn:
            golds = q.gold_rows(conn, row.id) if row is not None else []
            chunks = q.describe_chunks(conn, ids, golds)
            gold = q.gold_items(conn, golds)
            score = None
            if row is not None:
                score = conn.execute(
                    select(s.run_metric.c.value).where(
                        s.run_metric.c.run_id == p.run_id,
                        s.run_metric.c.query_id == row.id,
                        s.run_metric.c.stage == ("rerank" if p.reranker else "retrieve"),
                        s.run_metric.c.relevance_policy == q.POLICY,
                        s.run_metric.c.metric == "ndcg",
                        s.run_metric.c.k == 10,
                    )
                ).scalar()

        def cards(items: Sequence[ScoredChunk], reranked: bool) -> list[m.PlaygroundChunk]:
            out = []
            for rank, r in enumerate(items, start=1):
                base = chunks.get(int(r.chunk_key))
                if base is None:  # a chunk deleted since the index was built
                    continue
                out.append(
                    m.PlaygroundChunk(
                        **base.model_dump(exclude={"rank", "score"}),
                        rank=rank,
                        score=float(r.score),
                        first_stage_rank=first_rank.get(r.chunk_key) if reranked else None,
                    )
                )
            return out

        return m.PlaygroundResults(
            pipeline=p.to_model(warm=True),
            query_text=text,
            query=m.QueryScore(
                query_id=row.id,
                external_id=row.external_id,
                text=row.text,
                tags=list(row.tags or []),
                ndcg10=score,
            )
            if row is not None
            else None,
            gold=gold,
            k=k,
            candidate_k=depth,
            retrieve=cards(retrieved, False),
            rerank=cards(reranked, True) if reranked is not None else None,
            timings_ms=ranked.timings,
            model_load_ms=ranked.load_ms,
            loaded=ranked.loaded,
        )


def _replace(p: Pipeline, **changes: Any) -> Pipeline:
    import dataclasses

    return dataclasses.replace(p, **changes)


def _with_reason(p: Pipeline, reason: str | None) -> Pipeline:
    return p if reason is None else _replace(p, reason=reason)


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
