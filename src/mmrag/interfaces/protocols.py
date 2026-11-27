"""Frozen component interfaces (IMPLEMENTATION.md §3.2).

Every implementation, fake or real, must pass the matching contract kit in
`mmrag.interfaces.contracts`. Changing a Protocol after M0 requires updating its contract kit
and adding an entry to the DESIGN.md Decisions log.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from mmrag.interfaces.types import (
    CaptionResult,
    CaptionTarget,
    ChunkOut,
    ContractTables,
    DocumentInput,
    EmbedInput,
    GoldItem,
    InputMode,
    Locator,
    QueryInput,
    RerankCandidate,
    ScoredChunk,
)

Vectors = npt.NDArray[np.float32]


@runtime_checkable
class Component(Protocol):
    """Shared identity: `name` + `version` + `params` feed `config_hash`."""

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def params(self) -> Mapping[str, Any]: ...


@runtime_checkable
class DatasetAdapter(Component, Protocol):
    def load(self, source: str, revision: str | None = None) -> ContractTables:
        """Load `source` into contract tables. Must never execute code from the source."""
        ...


@runtime_checkable
class Chunker(Component, Protocol):
    def chunk(self, document: DocumentInput) -> list[ChunkOut]:
        """Deterministic. Every chunk has >= 1 span; char spans index canonical text."""
        ...


@runtime_checkable
class Captioner(Component, Protocol):
    def caption(self, target: CaptionTarget, prompt: str) -> CaptionResult: ...

    def caption_batch(
        self, targets: Sequence[CaptionTarget], prompt: str
    ) -> list[CaptionResult]: ...


@runtime_checkable
class Embedder(Component, Protocol):
    @property
    def dim(self) -> int: ...

    @property
    def normalized(self) -> bool: ...

    @property
    def supported_modes(self) -> frozenset[InputMode]: ...

    def embed_corpus(self, items: Sequence[EmbedInput], mode: InputMode) -> Vectors:
        """Shape (len(items), dim), float32. Unit-norm rows when `normalized`."""
        ...

    def embed_query(self, query: QueryInput, mode: InputMode) -> Vectors:
        """Shape (dim,), float32. `mode` is the corpus input mode being searched."""
        ...


@runtime_checkable
class Retriever(Component, Protocol):
    def search(self, query: QueryInput, k: int) -> list[ScoredChunk]:
        """At most k unique chunks, scores non-increasing."""
        ...


@runtime_checkable
class Reranker(Component, Protocol):
    def rerank(
        self, query: QueryInput, candidates: Sequence[RerankCandidate], input_mode: InputMode
    ) -> list[ScoredChunk]:
        """A permutation of `candidates`; ties broken by retrieval rank."""
        ...


@runtime_checkable
class RelevancePolicy(Component, Protocol):
    def covers(self, chunk_spans: Sequence[Locator], gold: GoldItem) -> bool:
        """Pure function: does a chunk with these spans cover this gold item?"""
        ...
