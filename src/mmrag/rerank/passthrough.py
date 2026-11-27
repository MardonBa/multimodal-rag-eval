"""`none` (retrieval order, the no-rerank control) and `fake` rerankers."""

from __future__ import annotations

from collections.abc import Sequence

from mmrag.interfaces.fakes import FakeReranker
from mmrag.interfaces.types import InputMode, QueryInput, RerankCandidate, ScoredChunk
from mmrag.rerank.base import RerankerBase


class NoneReranker(RerankerBase):
    _name = "none"
    kind = "none"

    def __init__(self, *, input_mode: InputMode = "text") -> None:
        super().__init__(input_mode=input_mode)
        self._params.update({"batch_mode": "sequential", "includes_network": False})

    def rerank(
        self, query: QueryInput, candidates: Sequence[RerankCandidate], input_mode: InputMode
    ) -> list[ScoredChunk]:
        self._check_mode(input_mode)
        ordered = sorted(candidates, key=lambda c: c.retrieval_rank)
        return [ScoredChunk(c.chunk_key, c.retrieval_score) for c in ordered]


class FakeOverlapReranker(RerankerBase):
    """`fake` slug: the token-overlap `FakeReranker`, with the params every reranker exposes."""

    _name = "fake_overlap"
    kind = "fake"

    def __init__(self, *, input_mode: InputMode = "text") -> None:
        super().__init__(input_mode=input_mode)
        self._params.update({"batch_mode": "sequential", "includes_network": False})
        self._inner = FakeReranker()

    def rerank(
        self, query: QueryInput, candidates: Sequence[RerankCandidate], input_mode: InputMode
    ) -> list[ScoredChunk]:
        self._check_mode(input_mode)
        return self._inner.rerank(query, candidates, input_mode)
