"""Embedders, resumable embedding-set builds, and MRL derivation (WS-C)."""

from __future__ import annotations

from typing import Any

from mmrag.embed.build import (
    build_embedding_set,
    derive_truncated,
    embedding_set_config_hash,
    truncated_config_hash,
)
from mmrag.embed.inputs import chunk_inputs
from mmrag.embed.specs import register_specs
from mmrag.interfaces.fakes import FakeEmbedder
from mmrag.interfaces.protocols import Embedder

register_specs()

__all__ = [
    "build_embedding_set",
    "chunk_inputs",
    "derive_truncated",
    "embedding_set_config_hash",
    "get_embedder",
    "truncated_config_hash",
]


def get_embedder(slug: str, **params: Any) -> Embedder:
    """Construct an embedder by registry slug (`embeddinggemma-2`, `openai-te3-*`, `fake`)."""
    if slug == "embeddinggemma-2":
        from mmrag.embed.gemma import EmbeddingGemma2Embedder

        return EmbeddingGemma2Embedder(**params)
    if slug in ("openai-te3-large", "openai-te3-small"):
        from mmrag.embed.openai_embedder import OpenAIEmbedder

        return OpenAIEmbedder("text-embedding-3-" + slug.rsplit("-", 1)[-1], **params)
    if slug == "fake":
        return FakeEmbedder(**params)
    raise KeyError(f"unknown embedder {slug!r}")
