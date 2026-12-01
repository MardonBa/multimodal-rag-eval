"""The Resolver: every component construction and index build goes through one object.

`DefaultResolver` calls the other workstreams' seam functions lazily (imports inside the
methods, so this module imports with none of them installed). Tests use `FakeResolver`
(`mmrag.run.fake_resolver`).
"""

from __future__ import annotations

import gc
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy import Engine, select

from mmrag.core.blobstore import BlobStore
from mmrag.core.registry import REGISTRY, ModelSpec
from mmrag.db import schema as s
from mmrag.interfaces.protocols import Embedder, Reranker, Retriever
from mmrag.interfaces.types import EmbedInput
from mmrag.run.experiment import CaptionSpec, ChunkerSpec, EmbedderSpec, RerankerSpec
from mmrag.run.plan import Hasher, PlanHasher, captions_progress
from mmrag.run.skips import missing_key_reason

# Ingest sources of the datasets an experiment may name by slug (`mmrag dataset ingest` takes any
# other source). A `vidore_v3_*` slug maps to the ViDoRe Hub repo of the same name.
DATASET_SOURCES: dict[str, str] = {"tiny_mm": "tiny_mm", "scifact": "BeIR/scifact"}
VIDORE_V3_PREFIX = "vidore_v3_"


def dataset_source(slug: str) -> str:
    if slug in DATASET_SOURCES:
        return DATASET_SOURCES[slug]
    if slug.startswith(VIDORE_V3_PREFIX):
        return f"vidore/{slug}"
    raise LookupError(
        f"no known source for dataset {slug!r}; run `mmrag dataset ingest <source> --slug {slug}`"
    )


def _one_index(embedding_set_id: int | None, lexical_index_id: int | None) -> None:
    """`make_retriever` builds one side; the executor fuses the two sides of a hybrid run."""
    if embedding_set_id is not None and lexical_index_id is not None:
        raise ValueError(
            "make_retriever takes one index; hybrid runs fuse two retrievers (HybridRetriever)"
        )


class CaptionsIncomplete(RuntimeError):
    """The dataset's pages are not all captioned for this config (the runner never captions)."""

    def __init__(self, done: int, total: int) -> None:
        super().__init__(f"captions incomplete: {done}/{total} pages (run `mmrag caption run ...`)")
        self.done = done
        self.total = total


@dataclass(frozen=True)
class DatasetRef:
    slug: str
    dataset_id: int
    query_set_id: int
    version: str


class Resolver(Hasher, Protocol):
    """Everything the runner needs from the rest of the system."""

    def lookup_dataset(self, engine: Engine, slug: str) -> DatasetRef | None: ...

    def ingest_dataset(self, engine: Engine, blobs: BlobStore, slug: str) -> DatasetRef: ...

    def build_chunk_set(self, engine: Engine, dataset_id: int, chunker: ChunkerSpec) -> int: ...

    def ensure_captions(
        self, engine: Engine, blobs: BlobStore, dataset_id: int, captions: CaptionSpec
    ) -> str:
        """The enrichment config hash; raises `CaptionsIncomplete` unless every page has one."""
        ...

    def build_embedding_set(
        self,
        engine: Engine,
        blobs: BlobStore,
        chunk_set_id: int,
        embedder: EmbedderSpec,
        mode: str,
        enrichment_hash: str | None,
    ) -> int: ...

    def derive_truncated(self, engine: Engine, parent_id: int, dim: int) -> int: ...

    def build_lexical_index(
        self,
        engine: Engine,
        chunk_set_id: int,
        mode: str,
        params: Mapping[str, Any],
        enrichment_hash: str | None,
    ) -> int: ...

    def get_embedder(self, spec: EmbedderSpec) -> Embedder: ...

    def get_reranker(self, spec: RerankerSpec, input_mode: str) -> Reranker: ...

    def make_retriever(
        self,
        engine: Engine,
        *,
        embedding_set_id: int | None,
        lexical_index_id: int | None,
        embedder: Embedder | None,
        mode: str,
    ) -> Retriever: ...

    def chunk_inputs(
        self,
        engine: Engine,
        blobs: BlobStore,
        chunk_ids: Sequence[int],
        input_mode: str,
        enrichment_hash: str | None,
    ) -> list[EmbedInput]: ...

    def score_run(
        self, engine: Engine, run_id: int, ks: Sequence[int], stages: Sequence[str]
    ) -> int: ...

    def model_spec(self, slug: str) -> ModelSpec | None: ...

    def preload_embedder(self, embedder: Embedder) -> None:
        """Load model weights now (so `model_load` times the real cold start)."""
        ...

    def warm_reranker(self, reranker: Reranker, input_mode: str, n_candidates: int) -> None:
        """One throwaway rerank per timed input shape."""
        ...

    def release_memory(self, embedder: bool = False) -> None:
        """Called after the runner dropped a model: free what it held (and the shared embedder)."""
        ...


class DefaultResolver(PlanHasher):
    """Wires the real components (every seam function is imported lazily)."""

    def __init__(self) -> None:
        self._hash_embedders: dict[str, Embedder] = {}
        self._embedder: tuple[str, Embedder] | None = None

    # ---- hashing / skipping: the builders' own pure `*_config_hash` functions

    def chunk_set_hash(self, dataset: str, dataset_version: str, chunker: ChunkerSpec) -> str:
        from mmrag.chunking import chunk_set_config_hash, get_chunker

        return chunk_set_config_hash(
            get_chunker(chunker.name, chunker.params), dataset, dataset_version
        )

    def enrichment_hash(self, captions: CaptionSpec) -> str:
        if missing_key_reason(captions.kind) is not None:
            return super().enrichment_hash(captions)
        from mmrag.enrich import caption_config_hash, get_captioner

        captioner = get_captioner(captions.kind, **captions.params)
        return caption_config_hash(captioner, captions.prompt_version)

    def embedding_set_hash(
        self,
        chunk_set_hash: str,
        embedder: EmbedderSpec,
        mode: str,
        enrichment_hash: str | None,
    ) -> str:
        if missing_key_reason(embedder.model) is not None:
            return super().embedding_set_hash(chunk_set_hash, embedder, mode, enrichment_hash)
        from mmrag.embed import embedding_set_config_hash, get_embedder

        key = json.dumps([embedder.model, dict(embedder.params)], sort_keys=True)
        if key not in self._hash_embedders:  # construction is cheap; weights load lazily
            self._hash_embedders[key] = get_embedder(embedder.model, **embedder.params)
        return embedding_set_config_hash(
            self._hash_embedders[key],
            mode,  # pyright: ignore[reportArgumentType]
            chunk_set_hash,
            enrichment_hash,
        )

    def truncated_hash(self, parent_hash: str, mode: str, dim: int) -> str:
        from mmrag.embed import truncated_config_hash

        return truncated_config_hash(parent_hash, mode, dim)  # pyright: ignore[reportArgumentType]

    def lexical_index_hash(
        self,
        chunk_set_hash: str,
        mode: str,
        params: Mapping[str, Any],
        enrichment_hash: str | None,
    ) -> str:
        from mmrag.index import lexical_index_config_hash

        return lexical_index_config_hash(
            chunk_set_hash,
            mode,  # pyright: ignore[reportArgumentType]
            params or None,
            enrichment_hash,
        )

    def captions_incomplete_reason(
        self, engine: Engine, dataset_id: int, enrichment_hash: str
    ) -> str | None:
        done, total = captions_progress(engine, dataset_id, enrichment_hash)
        return None if done == total else str(CaptionsIncomplete(done, total))

    def skip_reason(self, role: str, slug: str, mode: str | None) -> str | None:
        reason = missing_key_reason(slug)
        if reason is not None or mode is None:
            return reason
        spec = self.model_spec(slug)
        if spec is None:
            return None
        needs = "image" if mode in ("image", "text+image") else "text"
        if needs not in spec.modalities:
            return f"{slug} does not support input mode {mode!r}"
        return None

    def model_spec(self, slug: str) -> ModelSpec | None:
        for module in ("mmrag.embed", "mmrag.rerank"):
            try:
                __import__(module)
            except ImportError:
                continue
        return REGISTRY.get(slug) if slug in REGISTRY else None

    # ---- datasets

    def lookup_dataset(self, engine: Engine, slug: str) -> DatasetRef | None:
        from mmrag.datasets import dataset_id_for, query_set_id_for

        try:
            dataset_id = dataset_id_for(engine, slug)
        except LookupError:
            return None
        with engine.connect() as conn:
            version = conn.execute(
                select(s.dataset.c.version).where(s.dataset.c.id == dataset_id)
            ).scalar_one()
        return DatasetRef(slug, dataset_id, query_set_id_for(engine, dataset_id), str(version))

    def ingest_dataset(self, engine: Engine, blobs: BlobStore, slug: str) -> DatasetRef:
        from mmrag.datasets import ingest_dataset

        ingest_dataset(engine, blobs, dataset_source(slug), slug=slug)
        ref = self.lookup_dataset(engine, slug)
        if ref is None:
            raise LookupError(f"dataset {slug!r} not found after ingest")
        return ref

    # ---- artifacts

    def build_chunk_set(self, engine: Engine, dataset_id: int, chunker: ChunkerSpec) -> int:
        from mmrag.chunking import build_chunk_set, get_chunker

        return build_chunk_set(engine, dataset_id, get_chunker(chunker.name, chunker.params))

    def ensure_captions(
        self, engine: Engine, blobs: BlobStore, dataset_id: int, captions: CaptionSpec
    ) -> str:
        hash_ = self.enrichment_hash(captions)
        done, total = captions_progress(engine, dataset_id, hash_)
        if done != total:
            raise CaptionsIncomplete(done, total)
        return hash_

    def build_embedding_set(
        self,
        engine: Engine,
        blobs: BlobStore,
        chunk_set_id: int,
        embedder: EmbedderSpec,
        mode: str,
        enrichment_hash: str | None,
    ) -> int:
        from mmrag.embed import build_embedding_set

        return build_embedding_set(
            engine,
            blobs,
            chunk_set_id,
            self.get_embedder(embedder),
            mode,  # pyright: ignore[reportArgumentType]
            enrichment_config_hash=enrichment_hash,
        )

    def derive_truncated(self, engine: Engine, parent_id: int, dim: int) -> int:
        from mmrag.embed import derive_truncated

        return derive_truncated(engine, parent_id, dim)

    def build_lexical_index(
        self,
        engine: Engine,
        chunk_set_id: int,
        mode: str,
        params: Mapping[str, Any],
        enrichment_hash: str | None,
    ) -> int:
        from mmrag.index import build_lexical_index

        return build_lexical_index(
            engine,
            chunk_set_id,
            mode,  # pyright: ignore[reportArgumentType]
            params or None,
            enrichment_config_hash=enrichment_hash,
        )

    # ---- components

    def get_embedder(self, spec: EmbedderSpec) -> Embedder:
        """The (single, shared) embedder for `spec`: the builder and the retriever use one model."""
        from mmrag.embed import get_embedder

        key = json.dumps([spec.model, dict(spec.params)], sort_keys=True)
        if self._embedder is None or self._embedder[0] != key:
            self._embedder = None  # release the previous model before constructing another
            self._embedder = (key, get_embedder(spec.model, **spec.params))
        return self._embedder[1]

    def preload_embedder(self, embedder: Embedder) -> None:
        load = getattr(embedder, "load", None)
        if callable(load):
            load()

    def release_memory(self, embedder: bool = False) -> None:
        if embedder:
            self._embedder = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def get_reranker(self, spec: RerankerSpec, input_mode: str) -> Reranker:
        from mmrag.rerank import get_reranker

        return get_reranker(spec.name, input_mode=input_mode, **spec.params)

    def warm_reranker(self, reranker: Reranker, input_mode: str, n_candidates: int) -> None:
        from mmrag.rerank import warmup

        warmup(reranker, [(input_mode, n_candidates)])  # pyright: ignore[reportArgumentType]

    def make_retriever(
        self,
        engine: Engine,
        *,
        embedding_set_id: int | None,
        lexical_index_id: int | None,
        embedder: Embedder | None,
        mode: str,
    ) -> Retriever:
        from mmrag.index import BM25Retriever, DenseRetriever

        _one_index(embedding_set_id, lexical_index_id)
        if lexical_index_id is not None:
            return BM25Retriever(engine, lexical_index_id)
        if embedding_set_id is None or embedder is None:
            raise ValueError("a dense retriever needs an embedding set and an embedder")
        return DenseRetriever(engine, embedding_set_id, embedder, mode)  # pyright: ignore[reportArgumentType]

    def chunk_inputs(
        self,
        engine: Engine,
        blobs: BlobStore,
        chunk_ids: Sequence[int],
        input_mode: str,
        enrichment_hash: str | None,
    ) -> list[EmbedInput]:
        from mmrag.embed import chunk_inputs

        return chunk_inputs(
            engine,
            blobs,
            chunk_ids,
            input_mode,  # pyright: ignore[reportArgumentType]
            enrichment_config_hash=enrichment_hash,
        )

    def score_run(
        self, engine: Engine, run_id: int, ks: Sequence[int], stages: Sequence[str]
    ) -> int:
        from mmrag.score import score_run

        return score_run(engine, run_id, ks=tuple(ks), stages=tuple(stages))
