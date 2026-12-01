"""Run executor: build missing artifacts, run every config's queries, record timings.

Protocol per config (DESIGN.md §8): warm-up queries (full pipeline, discarded) -> for each
query and repetition: `embed_query` -> `search(candidate_k)` -> `rerank` -> `total`, timed with
`perf_counter_ns`. Notes on what each stage covers:

- `embed_query` is dense-only; the retriever is handed a wrapper that replays the vector the
  runner just computed, so `search` measures only the index lookup (DB round trip / BM25).
- `rerank` includes fetching candidate content (`chunk_inputs`), since a deployed pipeline
  must do that too. The `none` reranker records no `rerank` stage and stores no rerank rows.
- `model_load` (query_id NULL) is the cold start of embedder + reranker + retriever, measured
  when first loaded; components are reused (one embedder, one reranker) across consecutive
  configs, and the recorded value is the original load time.
- Resumable: identity is `run.config_hash`. A query is persisted atomically (results and
  timings in one transaction), so on resume exactly the queries without a `total` timing
  are executed. Transient database errors (`OperationalError`) are retried with back-off.
- Captions are never produced here: a config that needs captions the dataset does not have
  completely is skipped ("captions incomplete: X/Y pages (run `mmrag caption run ...`)").
- `queries: {sample: N, seed: S}` (experiment level or per reranker) runs a deterministic
  sample of the query set; it is part of the run hash and stored in `run.metadata["queries"]`.
- `hybrid` builds (or reuses) both the embedding set and the lexical index, records both ids on
  the `run` row, and wraps the resolver's dense and BM25 retrievers in `HybridRetriever` (RRF).
  `embed_query` is the dense side's query embedding; `search` covers both index lookups plus the
  fusion (`run_timing.stage` allows no sub-stages, so they are not split out).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from typing import Any

from sqlalchemy import Engine, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import OperationalError

from mmrag.core.blobstore import BlobStore
from mmrag.core.codeversion import code_version
from mmrag.core.hardware import detect_hardware
from mmrag.core.registry import ModelSpec
from mmrag.core.sampling import sample_external_ids
from mmrag.db import schema as s
from mmrag.interfaces.protocols import Embedder, Reranker, Retriever, Vectors
from mmrag.interfaces.types import (
    EmbedInput,
    InputMode,
    QueryInput,
    RerankCandidate,
    ScoredChunk,
)
from mmrag.run.experiment import NO_RERANKER, EmbedderSpec, Experiment
from mmrag.run.plan import Plan, RunSpec, apply_caption_skips, build_plan, expand
from mmrag.run.resolver import CaptionsIncomplete, DatasetRef, DefaultResolver, Resolver
from mmrag.run.timing import elapsed_ms, now_ns

log = logging.getLogger(__name__)

DB_RETRY_DELAYS_S = (2.0, 10.0, 30.0, 60.0, 120.0)


class WarmupError(RuntimeError):
    """The warm-up did not cover a reranker input shape used by the measured queries."""


class BuildError(RuntimeError):
    pass


def _retry_db[T](what: str, fn: Callable[[], T], engine: Engine) -> T:
    """Run a database operation, retrying transient connection errors (e.g. a Postgres restart)."""
    for delay in DB_RETRY_DELAYS_S:
        try:
            return fn()
        except OperationalError as exc:
            log.warning(
                "%s: database error (%s); retrying in %.0fs", what, type(exc).__name__, delay
            )
            engine.dispose()
            time.sleep(delay)
    return fn()


@dataclass(frozen=True)
class RunOutcome:
    run_hash: str
    label: str
    status: str  # complete | already_complete | skipped | failed | cancelled
    run_id: int | None = None
    resumed: bool = False
    queries_executed: int = 0
    n_metrics: int = 0
    reason: str | None = None


@dataclass(frozen=True)
class RunSummary:
    plan: Plan
    dry_run: bool
    outcomes: tuple[RunOutcome, ...] = ()

    @property
    def failed(self) -> list[RunOutcome]:
        return [o for o in self.outcomes if o.status in ("failed", "cancelled")]

    @property
    def executed(self) -> list[RunOutcome]:
        return [o for o in self.outcomes if o.status == "complete"]


# --------------------------------------------------------------------------- components


class _PrimedEmbedder:
    """Wraps an embedder so the vector the runner computed is replayed once to the retriever."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self._primed: dict[tuple[str, str], Vectors] = {}
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def version(self) -> str:
        return self._inner.version

    @property
    def params(self) -> Mapping[str, Any]:
        return self._inner.params

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def normalized(self) -> bool:
        return self._inner.normalized

    @property
    def supported_modes(self) -> frozenset[InputMode]:
        return self._inner.supported_modes

    def embed_corpus(self, items: Sequence[EmbedInput], mode: InputMode) -> Vectors:
        return self._inner.embed_corpus(items, mode)

    def prime(self, query: QueryInput, mode: InputMode) -> None:
        vec = self._inner.embed_query(query, mode)
        with self._lock:
            self._primed[(query.query_id, mode)] = vec

    def embed_query(self, query: QueryInput, mode: InputMode) -> Vectors:
        with self._lock:
            vec = self._primed.pop((query.query_id, mode), None)
        return vec if vec is not None else self._inner.embed_query(query, mode)


@dataclass
class _Components:
    embedder: _PrimedEmbedder | None
    reranker: Reranker | None
    retriever: Retriever
    load_ms: float
    embed_network: bool
    rerank_network: bool


def _is_network(component: Any, spec: ModelSpec | None) -> bool:
    declared = dict(component.params).get("includes_network") if component is not None else None
    if declared is not None:
        return bool(declared)
    return spec is not None and spec.execution == "api"


def _retries(component: Any) -> int:
    return int(getattr(component, "last_retries", 0) or 0)


@dataclass
class _Cache:
    """Keeps the latest embedder and reranker alive across consecutive configs that use them."""

    embedder: tuple[str, Embedder, float] | None = None
    reranker: tuple[str, Reranker, float] | None = None


@dataclass(frozen=True)
class _Prepared:
    ref: DatasetRef
    chunk_set_id: int
    embedding_set_id: int | None
    lexical_index_id: int | None
    enrichment_hash: str | None


@dataclass(frozen=True)
class _QueryRow:
    id: int
    query: QueryInput


@dataclass
class _QueryResult:
    retrieved: list[ScoredChunk]
    reranked: list[ScoredChunk] | None
    timings: list[tuple[int, str, float, bool, int]]  # (repetition, stage, ms, network, retries)
    shape: tuple[str, int] | None = None


# --------------------------------------------------------------------------- the executor


class Executor:
    def __init__(
        self, engine: Engine, blobs: BlobStore, resolver: Resolver, experiment: Experiment
    ) -> None:
        self.engine = engine
        self.blobs = blobs
        self.resolver = resolver
        self.exp = experiment
        self._memo: dict[tuple[str, ...], Any] = {}
        self._cache = _Cache()

    # ---- artifacts

    def _memoized(self, key: tuple[str, ...], build: Callable[[], Any]) -> Any:
        if key not in self._memo:
            self._memo[key] = build()
        return self._memo[key]

    def prepare(self, spec: RunSpec, ref: DatasetRef) -> _Prepared:
        r, ds = self.resolver, ref.dataset_id
        embedder_spec = spec.embedder
        enrichment = spec.enrichment_hash
        if spec.captions is not None:
            enrichment = self._memoized(
                ("captions", str(ds), spec.enrichment_hash or ""),
                lambda: r.ensure_captions(self.engine, self.blobs, ds, spec.captions),  # pyright: ignore[reportArgumentType]
            )
        chunk_set_id = self._memoized(
            ("chunk_set", str(ds), spec.chunk_set_hash),
            lambda: r.build_chunk_set(self.engine, ds, spec.chunker),
        )
        embedding_set_id = lexical_index_id = None
        if spec.retriever in ("dense", "hybrid") and embedder_spec is not None:
            parent = self._memoized(
                ("embedding_set", str(chunk_set_id), spec.parent_embedding_hash or ""),
                lambda: r.build_embedding_set(
                    self.engine,
                    self.blobs,
                    chunk_set_id,
                    embedder_spec,
                    spec.mode,
                    enrichment,
                ),
            )
            embedding_set_id = parent
            if spec.truncated and spec.dim is not None:
                dim = spec.dim
                embedding_set_id = self._memoized(
                    ("truncated", str(parent), str(dim)),
                    lambda: r.derive_truncated(self.engine, parent, dim),
                )
            self._check_dim(embedder_spec, spec.dim, parent, embedding_set_id)
        if spec.lexical_hash is not None:  # bm25, or the BM25 side of a hybrid
            lexical_index_id = self._memoized(
                ("lexical", str(chunk_set_id), spec.lexical_hash),
                lambda: r.build_lexical_index(
                    self.engine,
                    chunk_set_id,
                    spec.lexical_input_mode,
                    spec.lexical_params,
                    enrichment,
                ),
            )
        return _Prepared(ref, chunk_set_id, embedding_set_id, lexical_index_id, enrichment)

    def _check_dim(
        self, embedder: EmbedderSpec, dim: int | None, parent_id: int, set_id: int
    ) -> None:
        with self.engine.connect() as conn:
            dims = dict(
                conn.execute(
                    select(s.embedding_set.c.id, s.embedding_set.c.dim).where(
                        s.embedding_set.c.id.in_([parent_id, set_id])
                    )
                ).all()
            )
        if embedder.native_dim is not None and dims[parent_id] != embedder.native_dim:
            raise BuildError(
                f"{embedder.model}: native dim is {dims[parent_id]}, experiment declares "
                f"{embedder.native_dim}"
            )
        if dim is not None and dims[set_id] != dim:
            raise BuildError(
                f"{embedder.model}: embedding set has dim {dims[set_id]}, wanted {dim}"
            )

    # ---- DB rows

    def _model_id(self, slug: str) -> int | None:
        spec = self.resolver.model_spec(slug)
        if spec is None:
            return None
        with self.engine.begin() as conn:
            conn.execute(pg_insert(s.model).values(**spec.to_row()).on_conflict_do_nothing())
            return conn.execute(select(s.model.c.id).where(s.model.c.slug == slug)).scalar_one()

    def _hardware_id(self) -> int:
        hw = detect_hardware()
        with self.engine.begin() as conn:
            conn.execute(
                pg_insert(s.hardware)
                .values(
                    fingerprint_hash=hw.fingerprint_hash,
                    os=hw.os,
                    cpu=hw.cpu,
                    ram_gb=hw.ram_gb,
                    accelerator=hw.accelerator,
                    device=hw.device,
                    in_docker=hw.in_docker,
                    details={"device_source": hw.device_source},
                )
                .on_conflict_do_nothing(index_elements=["fingerprint_hash"])
            )
            return conn.execute(
                select(s.hardware.c.id).where(s.hardware.c.fingerprint_hash == hw.fingerprint_hash)
            ).scalar_one()

    def _pipeline_config_id(self, spec: RunSpec) -> int:
        rr = spec.reranker
        model_id = None if rr.name == NO_RERANKER else self._model_id(rr.name)
        with self.engine.begin() as conn:
            conn.execute(
                pg_insert(s.pipeline_config)
                .values(
                    retriever=spec.retriever,
                    retriever_params={
                        "first_k": spec.candidate_k,
                        **(
                            {"fusion": "rrf", **spec.fusion, "bm25_mode": spec.lexical_input_mode}
                            if spec.retriever == "hybrid"
                            else {}
                        ),
                    },
                    reranker_model_id=model_id,
                    reranker_params={
                        "name": rr.name,
                        "candidate_k": spec.candidate_k,
                        "input_mode": spec.reranker_mode,
                        **rr.params,
                    },
                    final_k=spec.candidate_k,  # stored depth; see plan.py
                    config_hash=spec.pipeline_hash,
                )
                .on_conflict_do_nothing(index_elements=["config_hash"])
            )
            return conn.execute(
                select(s.pipeline_config.c.id).where(
                    s.pipeline_config.c.config_hash == spec.pipeline_hash
                )
            ).scalar_one()

    def _open_run(self, spec: RunSpec, prep: _Prepared) -> tuple[int, bool, bool]:
        """Return (run_id, resumed, already_complete)."""
        with self.engine.begin() as conn:
            row = conn.execute(
                select(s.run.c.id, s.run.c.status)
                .where(s.run.c.config_hash == spec.run_hash)
                .order_by(s.run.c.id.desc())
            ).first()
            if row is not None and row.status == "complete":
                return int(row.id), False, True
            if row is not None:
                conn.execute(
                    update(s.run)
                    .where(s.run.c.id == row.id)
                    .values(status="running", finished_at=None, notes=None)
                )
                return int(row.id), True, False
        pipeline_id, hardware_id = self._pipeline_config_id(spec), self._hardware_id()
        meta = {
            "experiment": self.exp.name,
            "label": spec.label,
            "axes": spec.axes,
            "final_ks": list(spec.final_ks),
            "candidate_k": spec.candidate_k,
            "dataset": spec.dataset,
            "chunk_set_id": prep.chunk_set_id,
            "enrichment_config_hash": prep.enrichment_hash,
            "queries": spec.queries.to_metadata() if spec.queries else None,
        }
        if spec.query_set is not None:
            meta["query_set"] = spec.query_set
        if spec.retriever == "hybrid":
            meta["fusion"] = {"method": "rrf", **spec.fusion}
        with self.engine.begin() as conn:
            run_id = conn.execute(
                insert(s.run)
                .values(
                    query_set_id=prep.ref.query_set_id,
                    pipeline_config_id=pipeline_id,
                    embedding_set_id=prep.embedding_set_id,
                    lexical_index_id=prep.lexical_index_id,
                    hardware_id=hardware_id,
                    config_hash=spec.run_hash,
                    code_version=str(code_version()),
                    warmup_n=spec.latency.warmup,
                    repetitions=spec.latency.repetitions,
                    concurrency=spec.latency.concurrency,
                    status="running",
                    metadata=json.loads(json.dumps(meta)),
                )
                .returning(s.run.c.id)
            ).scalar_one()
        return int(run_id), False, False

    def _set_status(self, run_id: int, status: str, notes: str | None = None) -> None:
        values: dict[str, Any] = {"status": status, "notes": notes}
        if status == "complete":
            values["finished_at"] = func.now()
        with self.engine.begin() as conn:
            conn.execute(update(s.run).where(s.run.c.id == run_id).values(**values))

    # ---- components

    def _load_components(self, spec: RunSpec, prep: _Prepared) -> _Components:
        embedder: _PrimedEmbedder | None = None
        embedder_ms = reranker_ms = 0.0
        embed_model: ModelSpec | None = None
        if spec.retriever in ("dense", "hybrid") and spec.embedder is not None:
            key = json.dumps([spec.embedder.model, dict(spec.embedder.params)], sort_keys=True)
            cached = self._cache.embedder
            if cached is None or cached[0] != key:
                self._cache.embedder = None
                self.resolver.release_memory(embedder=True)
                t0 = now_ns()
                inner = self.resolver.get_embedder(spec.embedder)
                self.resolver.preload_embedder(inner)
                self._cache.embedder = (key, inner, elapsed_ms(t0, now_ns()))
            _, inner, embedder_ms = self._cache.embedder  # pyright: ignore[reportGeneralTypeIssues]
            embedder = _PrimedEmbedder(inner)
            embed_model = self.resolver.model_spec(spec.embedder.model)
        elif self._cache.embedder is not None:  # this config needs no embedder: free it now
            self._cache.embedder = None
            self.resolver.release_memory(embedder=True)
        reranker: Reranker | None = None
        rr_model: ModelSpec | None = None
        if spec.reranker_mode is None and self._cache.reranker is not None:
            self._cache.reranker = None
            self.resolver.release_memory()
        if spec.reranker_mode is not None:
            key = json.dumps(
                [spec.reranker.name, spec.reranker_mode, dict(spec.reranker.params)], sort_keys=True
            )
            cached_rr = self._cache.reranker
            if cached_rr is None or cached_rr[0] != key:
                self._cache.reranker = None
                self.resolver.release_memory()
                t0 = now_ns()
                loaded = self.resolver.get_reranker(spec.reranker, spec.reranker_mode)
                self.resolver.warm_reranker(
                    loaded, spec.reranker_mode, self._rerank_depth(spec, prep)
                )
                self._cache.reranker = (key, loaded, elapsed_ms(t0, now_ns()))
            _, reranker, reranker_ms = self._cache.reranker  # pyright: ignore[reportGeneralTypeIssues]
            rr_model = self.resolver.model_spec(spec.reranker.name)
        t0 = now_ns()
        retriever = self._make_retriever(spec, prep, embedder)
        load_ms = embedder_ms + reranker_ms + elapsed_ms(t0, now_ns())
        return _Components(
            embedder=embedder,
            reranker=reranker,
            retriever=retriever,
            load_ms=load_ms,
            embed_network=_is_network(embedder, embed_model) if embedder else False,
            rerank_network=_is_network(reranker, rr_model) if reranker else False,
        )

    def _make_retriever(
        self, spec: RunSpec, prep: _Prepared, embedder: _PrimedEmbedder | None
    ) -> Retriever:
        if spec.retriever != "hybrid":
            return self.resolver.make_retriever(
                self.engine,
                embedding_set_id=prep.embedding_set_id,
                lexical_index_id=prep.lexical_index_id,
                embedder=embedder,
                mode=spec.mode,
            )
        from mmrag.index.hybrid import HybridRetriever

        if prep.embedding_set_id is None or prep.lexical_index_id is None:
            raise BuildError("a hybrid run needs both an embedding set and a lexical index")
        dense = self.resolver.make_retriever(
            self.engine,
            embedding_set_id=prep.embedding_set_id,
            lexical_index_id=None,
            embedder=embedder,
            mode=spec.mode,
        )
        lexical = self.resolver.make_retriever(
            self.engine,
            embedding_set_id=None,
            lexical_index_id=prep.lexical_index_id,
            embedder=None,
            mode=spec.lexical_input_mode,
        )
        return HybridRetriever(
            dense,
            lexical,
            rrf_k=int(spec.fusion["k"]),
            depth=int(spec.fusion["depth"]),
            weights=spec.fusion["weights"],
        )

    def _rerank_depth(self, spec: RunSpec, prep: _Prepared) -> int:
        """Candidates a rerank call receives: `candidate_k`, or every chunk of a smaller set."""
        with self.engine.connect() as conn:
            n_chunks = conn.execute(
                select(func.count())
                .select_from(s.chunk)
                .where(s.chunk.c.chunk_set_id == prep.chunk_set_id)
            ).scalar_one()
        return min(spec.candidate_k, int(n_chunks))

    # ---- queries

    def _queries(self, query_set_id: int, spec: RunSpec) -> list[_QueryRow]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(
                    s.query.c.id, s.query.c.external_id, s.query.c.text, s.query.c.image_blob_hash
                )
                .where(s.query.c.query_set_id == query_set_id)
                .order_by(s.query.c.id)
            ).all()
        if spec.queries is not None:
            keep = sample_external_ids(
                (r.external_id for r in rows), spec.queries.sample, spec.queries.seed
            )
            rows = [r for r in rows if r.external_id in keep]
        return [
            _QueryRow(
                r.id,
                QueryInput(
                    r.external_id,
                    text=r.text,
                    image=self.blobs.get_bytes(r.image_blob_hash) if r.image_blob_hash else None,
                ),
            )
            for r in rows
        ]

    def _once(
        self, spec: RunSpec, prep: _Prepared, comps: _Components, q: QueryInput, rep: int
    ) -> _QueryResult:
        timings: list[tuple[int, str, float, bool, int]] = []
        t_start = now_ns()
        if comps.embedder is not None:
            t0 = now_ns()
            comps.embedder.prime(q, spec.mode)  # pyright: ignore[reportArgumentType]
            timings.append((rep, "embed_query", elapsed_ms(t0, now_ns()), comps.embed_network,
                            _retries(comps.embedder)))  # fmt: skip
        t0 = now_ns()
        retrieved = comps.retriever.search(q, spec.candidate_k)
        timings.append((rep, "search", elapsed_ms(t0, now_ns()), False, 0))
        reranked: list[ScoredChunk] | None = None
        shape = None
        if comps.reranker is not None and spec.reranker_mode is not None:
            t0 = now_ns()
            reranked = self._rerank(spec, prep, comps.reranker, q, retrieved)
            timings.append((rep, "rerank", elapsed_ms(t0, now_ns()), comps.rerank_network,
                            _retries(comps.reranker)))  # fmt: skip
            shape = (spec.reranker_mode, len(retrieved))
        timings.append((rep, "total", elapsed_ms(t_start, now_ns()), False, 0))
        return _QueryResult(retrieved, reranked, timings, shape)

    def _rerank(
        self,
        spec: RunSpec,
        prep: _Prepared,
        reranker: Reranker,
        q: QueryInput,
        retrieved: Sequence[ScoredChunk],
    ) -> list[ScoredChunk]:
        assert spec.reranker_mode is not None
        mode: InputMode = spec.reranker_mode  # pyright: ignore[reportAssignmentType]
        inputs = self.resolver.chunk_inputs(
            self.engine,
            self.blobs,
            [int(r.chunk_key) for r in retrieved],
            mode,
            prep.enrichment_hash,
        )
        by_key = {i.key: i for i in inputs}
        candidates = [
            RerankCandidate(
                r.chunk_key,
                rank,
                r.score,
                text=by_key[r.chunk_key].text,
                image=by_key[r.chunk_key].image,
            )
            for rank, r in enumerate(retrieved, start=1)
        ]
        ranked = reranker.rerank(q, candidates, mode)
        if sorted(r.chunk_key for r in ranked) != sorted(c.chunk_key for c in candidates):
            raise RuntimeError(f"{reranker.name}: output is not a permutation of the candidates")
        return ranked

    def _warmup(
        self, spec: RunSpec, prep: _Prepared, comps: _Components, queries: Sequence[_QueryRow]
    ) -> None:
        n = spec.latency.warmup
        if n == 0 or not queries:
            return
        shapes: set[tuple[str, int]] = set()
        for i in range(n):
            res = self._once(spec, prep, comps, queries[i % len(queries)].query, 0)
            if res.shape is not None:
                shapes.add(res.shape)
        if spec.reranker_mode is None:
            return
        needed = (spec.reranker_mode, self._rerank_depth(spec, prep))
        if needed not in shapes:
            raise WarmupError(
                f"warm-up covered reranker shapes {sorted(shapes)} but runs need {needed}; "
                "increase latency.warmup"
            )

    def _persist(self, run_id: int, qrow: _QueryRow, res: _QueryResult, reps: int) -> None:
        results: list[dict[str, Any]] = []
        for stage, ranked in (("retrieve", res.retrieved), ("rerank", res.reranked)):
            if ranked is None:
                continue
            results += [
                {
                    "run_id": run_id,
                    "query_id": qrow.id,
                    "stage": stage,
                    "rank": rank,
                    "chunk_id": int(r.chunk_key),
                    "score": r.score,
                }
                for rank, r in enumerate(ranked, start=1)
            ]
        with self.engine.begin() as conn:
            if results:
                conn.execute(insert(s.run_result), results)
            conn.execute(
                insert(s.run_timing),
                [
                    {
                        "run_id": run_id,
                        "query_id": qrow.id,
                        "repetition": rep,
                        "stage": stage,
                        "ms": ms,
                        "includes_network": net,
                        "retries": retries,
                    }
                    for rep, stage, ms, net, retries in res.timings
                ],
            )

    def _measure(
        self, spec: RunSpec, prep: _Prepared, comps: _Components, qrow: _QueryRow
    ) -> _QueryResult:
        first = self._once(spec, prep, comps, qrow.query, 0)
        for rep in range(1, spec.latency.repetitions):
            first.timings += self._once(spec, prep, comps, qrow.query, rep).timings
        return first

    def _done_queries(self, run_id: int) -> set[int]:
        with self.engine.connect() as conn:
            return set(
                conn.execute(
                    select(s.run_timing.c.query_id).where(
                        s.run_timing.c.run_id == run_id, s.run_timing.c.stage == "total"
                    )
                )
                .scalars()
                .all()
            )

    def _run_queries(self, spec: RunSpec, prep: _Prepared, comps: _Components, run_id: int) -> int:
        queries = _retry_db(
            "load queries", lambda: self._queries(prep.ref.query_set_id, spec), self.engine
        )
        self._warmup(spec, prep, comps, queries)
        done = _retry_db("done queries", lambda: self._done_queries(run_id), self.engine)
        pending = [q for q in queries if q.id not in done]
        workers = spec.latency.concurrency
        executed = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for batch in _batched(pending, workers):
                if workers == 1:
                    results = [self._measure(spec, prep, comps, batch[0])]
                else:
                    results = list(pool.map(lambda q: self._measure(spec, prep, comps, q), batch))
                for qrow, res in zip(batch, results, strict=True):
                    _retry_db(
                        "persist query",
                        lambda q=qrow, r=res: self._persist(run_id, q, r, spec.latency.repetitions),  # type: ignore[misc]
                        self.engine,
                    )
                    executed += 1
        return executed

    # ---- one config

    def run_config(self, spec: RunSpec, ref: DatasetRef) -> RunOutcome:
        run_id: int | None = None
        try:
            try:
                prep = self.prepare(spec, ref)
            except CaptionsIncomplete as exc:
                return RunOutcome(spec.run_hash, spec.label, "skipped", reason=str(exc))
            run_id, resumed, complete = _retry_db(
                "open run", lambda: self._open_run(spec, prep), self.engine
            )
            if complete:
                return RunOutcome(spec.run_hash, spec.label, "already_complete", run_id)
            comps = self._load_components(spec, prep)
            self._record_model_load(run_id, comps.load_ms)
            executed = self._run_queries(spec, prep, comps, run_id)
            _retry_db("finish run", lambda: self._set_status(run_id, "complete"), self.engine)
        except KeyboardInterrupt:
            if run_id is not None:
                self._set_status(run_id, "cancelled", "interrupted")
            raise
        except Exception as exc:
            log.exception("run config failed: %s", spec.label)
            if run_id is not None:
                self._set_status(run_id, "failed", f"{type(exc).__name__}: {exc}")
            return RunOutcome(
                spec.run_hash, spec.label, "failed", run_id, reason=f"{type(exc).__name__}: {exc}"
            )
        stages = ("retrieve",) if spec.reranker_mode is None else ("retrieve", "rerank")
        n_metrics, reason = 0, None
        try:
            n_metrics = _retry_db(
                "score run",
                lambda: self.resolver.score_run(self.engine, run_id, spec.final_ks, stages),
                self.engine,
            )
        except Exception as exc:
            log.exception("scoring failed for run %s", run_id)
            reason = f"scoring failed: {type(exc).__name__}: {exc}"
        return RunOutcome(
            spec.run_hash, spec.label, "complete", run_id, resumed, executed, n_metrics, reason
        )

    def _record_model_load(self, run_id: int, load_ms: float) -> None:
        with self.engine.begin() as conn:
            exists = conn.execute(
                select(func.count())
                .select_from(s.run_timing)
                .where(s.run_timing.c.run_id == run_id, s.run_timing.c.stage == "model_load")
            ).scalar_one()
            if not exists:
                conn.execute(
                    insert(s.run_timing).values(
                        run_id=run_id, query_id=None, repetition=0, stage="model_load", ms=load_ms
                    )
                )


def _batched(items: Sequence[_QueryRow], n: int) -> Iterator[list[_QueryRow]]:
    it = iter(items)
    while batch := list(islice(it, n)):
        yield batch


# --------------------------------------------------------------------------- entry point


def _lookup_all(
    resolver: Resolver, engine: Engine, slugs: Sequence[str], query_set: str | None
) -> dict[str, DatasetRef]:
    out: dict[str, DatasetRef] = {}
    for slug in slugs:
        ref = resolver.lookup_dataset(engine, slug)
        if ref is not None:
            out[slug] = _with_query_set(engine, ref, query_set)
    return out


def _with_query_set(engine: Engine, ref: DatasetRef, query_set: str | None) -> DatasetRef:
    """Point the ref at the experiment's named query set (raises LookupError if it's missing)."""
    if query_set is None:
        return ref
    from mmrag.datasets import query_set_id_for

    try:
        qs_id = query_set_id_for(engine, ref.dataset_id, query_set)
    except LookupError as exc:
        raise LookupError(f"{ref.slug}: {exc}") from exc
    return dataclasses.replace(ref, query_set_id=qs_id)


def execute(
    experiment: Experiment,
    *,
    engine: Engine,
    blobs: BlobStore,
    dry_run: bool = False,
    resolver: Resolver | None = None,
    on_plan: Callable[[Plan], None] | None = None,
) -> RunSummary:
    """Plan, then (unless `dry_run`) build missing artifacts and run every runnable config."""
    res: Resolver = resolver or DefaultResolver()  # pyright: ignore[reportAssignmentType]
    refs = _lookup_all(res, engine, experiment.datasets, experiment.query_set)

    def plan_for(found: Mapping[str, DatasetRef]) -> Plan:
        ids = {k: v.dataset_id for k, v in found.items()}
        specs = expand(
            experiment, hasher=res, dataset_versions={k: v.version for k, v in found.items()}
        )
        specs = apply_caption_skips(specs, res, engine, ids)
        return build_plan(experiment, specs, engine, dataset_ids=ids)

    plan = plan_for(refs)
    if on_plan is not None:
        on_plan(plan)
    if dry_run:
        return RunSummary(plan, True)

    outcomes: dict[str, RunOutcome] = {}
    unavailable: dict[str, str] = {}
    needed = [d for d in experiment.datasets if any(sp.dataset == d for sp in plan.runnable)]
    for slug in needed:
        if slug not in refs:
            try:
                refs[slug] = _with_query_set(
                    engine, res.ingest_dataset(engine, blobs, slug), experiment.query_set
                )
            except Exception as exc:
                log.exception("ingest failed: %s", slug)
                unavailable[slug] = f"dataset unavailable: {type(exc).__name__}: {exc}"
    plan = plan_for(refs)

    executor = Executor(engine, blobs, res, experiment)
    for spec in plan.runnable:
        if spec.dataset in unavailable:
            outcomes[spec.run_hash] = RunOutcome(
                spec.run_hash, spec.label, "failed", reason=unavailable[spec.dataset]
            )
            continue
        outcomes[spec.run_hash] = executor.run_config(spec, refs[spec.dataset])
    return RunSummary(plan, False, tuple(outcomes.values()))


def format_summary(summary: RunSummary) -> str:
    lines = []
    for o in summary.outcomes:
        extra = f" ({o.reason})" if o.reason else ""
        tag = "resumed" if o.resumed else ""
        lines.append(f"  [{o.status:>16}] run {o.run_id} {o.label} {tag}{extra}".rstrip())
    n_done = len(summary.executed)
    n_skip = len(summary.plan.skipped) + sum(o.status == "skipped" for o in summary.outcomes)
    n_cached = sum(o.status == "already_complete" for o in summary.outcomes)
    lines.append(
        f"{n_done} executed, {n_cached} already complete, {len(summary.failed)} failed, "
        f"{n_skip} skipped"
    )
    return "\n".join(lines)


__all__ = ["BuildError", "Executor", "RunOutcome", "RunSummary", "WarmupError", "execute"]
