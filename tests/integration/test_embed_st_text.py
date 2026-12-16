"""Text-only sentence-transformers embedders (Qwen3-Embedding-0.6B, BGE-M3): `model` tier."""

from __future__ import annotations

import pytest

from mmrag.embed.st_text import SentenceTransformerTextEmbedder
from mmrag.interfaces.contracts.kits import EmbedderContract

pytestmark = [pytest.mark.integration, pytest.mark.model]


class TestQwen3Contract(EmbedderContract):
    def make(self) -> SentenceTransformerTextEmbedder:
        return SentenceTransformerTextEmbedder("qwen3-embedding-0.6b", device="cpu")


class TestBgeM3Contract(EmbedderContract):
    def make(self) -> SentenceTransformerTextEmbedder:
        return SentenceTransformerTextEmbedder("bge-m3", device="cpu")
