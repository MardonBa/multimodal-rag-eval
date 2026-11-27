"""Dense retrieval: exact cosine search over pgvector (no ANN index; DESIGN.md §1, §6.3)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from sqlalchemy import Engine, select, text

from mmrag.db import schema as s
from mmrag.interfaces.protocols import Embedder
from mmrag.interfaces.types import InputMode, QueryInput, ScoredChunk

# Distance ties are broken by chunk id so results match a NumPy brute-force ranking.
_SEARCH_SQL = text(
    "SELECT chunk_id, vector <=> CAST(:q AS vector) AS dist FROM embedding "
    "WHERE embedding_set_id = :es ORDER BY dist, chunk_id LIMIT :k"
)


def truncate_renormalize(vec: np.ndarray, dim: int) -> np.ndarray:
    out = np.asarray(vec, dtype=np.float64)[:dim]
    out = out / max(float(np.linalg.norm(out)), 1e-12)
    return out.astype(np.float32)


def vector_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.8g}" for x in vec) + "]"


class DenseRetriever:
    def __init__(
        self, engine: Engine, embedding_set_id: int, embedder: Embedder, input_mode: InputMode
    ) -> None:
        with engine.connect() as conn:
            row = conn.execute(
                select(
                    s.embedding_set.c.dim,
                    s.embedding_set.c.input_mode,
                    s.embedding_set.c.derivation,
                    s.embedding_set.c.status,
                ).where(s.embedding_set.c.id == embedding_set_id)
            ).one_or_none()
        if row is None:
            raise ValueError(f"unknown embedding_set {embedding_set_id}")
        if row.status != "complete":
            raise ValueError(f"embedding_set {embedding_set_id} is {row.status}, not complete")
        self._engine = engine
        self._set_id = embedding_set_id
        self._embedder = embedder
        self._mode: InputMode = input_mode
        self._dim = int(row.dim)
        self._truncated = row.derivation == "truncated"
        self._set_mode = row.input_mode

    @property
    def name(self) -> str:
        return "dense_exact"

    @property
    def version(self) -> str:
        return "1"

    @property
    def params(self) -> Mapping[str, Any]:
        return {
            "embedding_set_id": self._set_id,
            "embedder": self._embedder.name,
            "input_mode": self._mode,
            "dim": self._dim,
            "metric": "cosine",
        }

    def query_vector(self, query: QueryInput) -> np.ndarray:
        """Query embedding in the set's dimension (truncated + renormalized for MRL children)."""
        vec = np.asarray(self._embedder.embed_query(query, self._mode), dtype=np.float32)
        if vec.shape[0] == self._dim:
            return vec
        if self._truncated and vec.shape[0] > self._dim:
            return truncate_renormalize(vec, self._dim)
        raise ValueError(f"query dim {vec.shape[0]} does not match embedding set dim {self._dim}")

    def search_vector(self, vec: np.ndarray, k: int) -> list[ScoredChunk]:
        if k <= 0:
            return []
        with self._engine.connect() as conn:
            rows = conn.execute(
                _SEARCH_SQL, {"q": vector_literal(vec), "es": self._set_id, "k": k}
            ).all()
        return [ScoredChunk(str(r.chunk_id), 1.0 - float(r.dist)) for r in rows]

    def search(self, query: QueryInput, k: int) -> list[ScoredChunk]:
        if k <= 0:
            return []
        return self.search_vector(self.query_vector(query), k)
