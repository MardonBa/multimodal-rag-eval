"""`cross_encoder` reranker: BAAI/bge-reranker-v2-m3 through sentence-transformers (text only).

Scores are raw logits (no sigmoid) so strongly confident pairs do not saturate into ties.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from mmrag.core.registry import REGISTRY
from mmrag.interfaces.types import InputMode, QueryInput, RerankCandidate, ScoredChunk
from mmrag.rerank.base import RerankerBase, order_by_score

SLUG = "bge-reranker-v2-m3"


def resolve_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class CrossEncoderReranker(RerankerBase):
    _name = SLUG
    kind = "cross_encoder"
    supported_modes = frozenset({"text", "caption", "text+caption"})

    def __init__(
        self,
        *,
        input_mode: InputMode = "text",
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 1024,
        model: Any = None,
    ) -> None:
        super().__init__(input_mode=input_mode)
        spec = REGISTRY.get(SLUG)
        self._device = device
        self._model = model
        self.batch_size = batch_size
        self.max_length = max_length
        self._params.update(
            {
                "batch_mode": "packed",
                "includes_network": False,
                "revision": spec.revision,
                "batch_size": batch_size,
                "max_length": max_length,
                "dtype": "float32",
            }
        )

    @property
    def model(self) -> Any:
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            spec = REGISTRY.get(SLUG)
            self._model = CrossEncoder(
                spec.model_id,
                revision=spec.require_pinned(),
                device=self._device or resolve_device(),
                max_length=self.max_length,
                activation_fn=torch.nn.Identity(),
            )
        return self._model

    def rerank(
        self, query: QueryInput, candidates: Sequence[RerankCandidate], input_mode: InputMode
    ) -> list[ScoredChunk]:
        self._prepare(candidates, input_mode)
        if not candidates:
            return []
        pairs = [(query.text or "", c.text or "") for c in candidates]
        start = time.perf_counter()
        raw = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        self.stats.last_ms = (time.perf_counter() - start) * 1000
        self.stats.calls += 1
        self.stats.requests += len(pairs)
        return order_by_score(candidates, [float(s) for s in raw])
