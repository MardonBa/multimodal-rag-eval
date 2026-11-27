"""Rerankers (WS-E): `get_reranker(slug, **params)` plus warm-up and relevance templates."""

from __future__ import annotations

from typing import Any

from mmrag.interfaces.protocols import Reranker
from mmrag.rerank.models import register_all
from mmrag.rerank.warmup import WarmupReport, assert_warm, is_warm, warmup

register_all()

SLUGS: tuple[str, ...] = (
    "d1-2b",
    "d1-2b-llamacpp",
    "jev",
    "bge-reranker-v2-m3",
    "none",
    "fake",
)


def get_reranker(slug: str, **params: Any) -> Reranker:
    """Build a reranker. `params` always accept `input_mode`; the rest is per-slug."""
    # Imports are lazy so listing/hashing rerankers never imports torch or transformers.
    if slug == "d1-2b":
        from mmrag.rerank.d1 import D1Reranker

        return D1Reranker(**params)
    if slug == "d1-2b-llamacpp":
        from mmrag.rerank.d1_llamacpp import D1LlamaCppReranker

        return D1LlamaCppReranker(**params)
    if slug == "jev":
        from mmrag.rerank.jev import JevReranker

        return JevReranker(**params)
    if slug == "bge-reranker-v2-m3":
        from mmrag.rerank.cross_encoder import CrossEncoderReranker

        return CrossEncoderReranker(**params)
    if slug == "none":
        from mmrag.rerank.passthrough import NoneReranker

        return NoneReranker(**params)
    if slug == "fake":
        from mmrag.rerank.passthrough import FakeOverlapReranker

        return FakeOverlapReranker(**params)
    raise KeyError(f"unknown reranker {slug!r}; known: {list(SLUGS)}")


__all__ = [
    "SLUGS",
    "WarmupReport",
    "assert_warm",
    "get_reranker",
    "is_warm",
    "warmup",
]
