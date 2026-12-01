"""Hybrid retrieval: Reciprocal Rank Fusion of a dense and a lexical (BM25) ranking (WS-L).

RRF (Cormack et al., 2009): each chunk scores `sum_i w_i / (k + rank_i)` over the rankings it
appears in (1-based ranks; a ranking that doesn't contain the chunk contributes nothing). Raw
retriever scores are ignored, so cosine similarities and BM25 scores need no normalisation.
Defaults are plain RRF: k = 60, both weights 1. Each side retrieves `depth` candidates (default:
the requested k) before fusion. Ties (equal fused score) are broken by chunk id, ascending
(numerically when both ids are integers), so the fused order is deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from mmrag.interfaces.protocols import Retriever
from mmrag.interfaces.types import QueryInput, ScoredChunk

DEFAULT_RRF_K = 60
HYBRID_VERSION = "1"


def _tie_key(chunk_key: str) -> tuple[int, int, str]:
    return (0, int(chunk_key), "") if chunk_key.isdigit() else (1, 0, chunk_key)


def rrf_fuse(
    rankings: Sequence[Sequence[ScoredChunk]],
    *,
    k: int = DEFAULT_RRF_K,
    weights: Sequence[float] | None = None,
    limit: int | None = None,
) -> list[ScoredChunk]:
    """Fuse ranked lists with RRF; returns at most `limit` chunks, best first.

    A chunk listed twice in one ranking counts once, at its best rank. Scores are summed with
    `math.fsum`, so the result doesn't depend on the order of the rankings.
    """
    if k < 0:
        raise ValueError(f"RRF k must be >= 0, got {k}")
    ws = [1.0] * len(rankings) if weights is None else [float(w) for w in weights]
    if len(ws) != len(rankings):
        raise ValueError(f"{len(ws)} weights for {len(rankings)} rankings")
    parts: dict[str, list[float]] = {}
    for w, ranking in zip(ws, rankings, strict=True):
        seen: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            if item.chunk_key in seen:
                continue
            seen.add(item.chunk_key)
            parts.setdefault(item.chunk_key, []).append(w / (k + rank))
    fused = [(key, math.fsum(contribs)) for key, contribs in parts.items()]
    fused.sort(key=lambda kv: (-kv[1], _tie_key(kv[0])))
    if limit is not None:
        fused = fused[: max(limit, 0)]
    return [ScoredChunk(key, score) for key, score in fused]


class HybridRetriever:
    """RRF over a dense and a lexical retriever (each searched to `depth`, default k)."""

    def __init__(
        self,
        dense: Retriever,
        lexical: Retriever,
        *,
        rrf_k: int = DEFAULT_RRF_K,
        depth: int | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        if depth is not None and depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        w = {"dense": 1.0, "bm25": 1.0, **(weights or {})}
        self._dense = dense
        self._lexical = lexical
        self._k = rrf_k
        self._depth = depth
        self._weights = (float(w["dense"]), float(w["bm25"]))

    @property
    def name(self) -> str:
        return "hybrid_rrf"

    @property
    def version(self) -> str:
        return HYBRID_VERSION

    @property
    def params(self) -> Mapping[str, Any]:
        return {
            "k": self._k,
            "depth": self._depth,
            "weights": {"dense": self._weights[0], "bm25": self._weights[1]},
            "dense": {"name": self._dense.name, **dict(self._dense.params)},
            "bm25": {"name": self._lexical.name, **dict(self._lexical.params)},
        }

    def search_both(self, query: QueryInput, k: int) -> tuple[list[ScoredChunk], list[ScoredChunk]]:
        """The two candidate lists fused by `search` (dense, lexical)."""
        depth = self._depth or k
        return self._dense.search(query, depth), self._lexical.search(query, depth)

    def search(self, query: QueryInput, k: int) -> list[ScoredChunk]:
        if k <= 0:
            return []
        dense, lexical = self.search_both(query, k)
        return rrf_fuse([dense, lexical], k=self._k, weights=self._weights, limit=k)
