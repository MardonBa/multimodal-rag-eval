"""Every reranker passes the Reranker contract kit (offline stand-ins for model backends)."""

from __future__ import annotations

from typing import ClassVar

import httpx
import pytest

from mmrag.interfaces.contracts import RerankerContract
from mmrag.interfaces.types import InputMode
from mmrag.rerank import get_reranker
from tests.unit.test_rerank_support import FakePredictModel, SpyD1Model, systemone_handler


class TestNone(RerankerContract):
    def make(self):
        return get_reranker("none")


class TestFake(RerankerContract):
    def make(self):
        return get_reranker("fake")


class TestD1Text(RerankerContract):
    def make(self):
        return get_reranker("d1-2b", model=SpyD1Model())


class TestD1Image(RerankerContract):
    input_mode: ClassVar[InputMode] = "image"

    def make(self):
        return get_reranker("d1-2b", input_mode="image", model=SpyD1Model())


class TestD1TextImage(RerankerContract):
    input_mode: ClassVar[InputMode] = "text+image"

    def make(self):
        return get_reranker("d1-2b", input_mode="text+image", model=SpyD1Model())


class TestD1Graded(RerankerContract):
    def make(self):
        return get_reranker("d1-2b", prompt_version="relevance_graded_v1", model=SpyD1Model())


class TestBge(RerankerContract):
    def make(self):
        return get_reranker("bge-reranker-v2-m3", model=FakePredictModel())


class TestJev(RerankerContract):
    @pytest.fixture(autouse=True)
    def _key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")

    def make(self):
        transport = httpx.MockTransport(systemone_handler([]))
        return get_reranker("jev", transport=transport, sleep=lambda _s: None)


class TestLlamaCpp(RerankerContract):
    def make(self):
        transport = httpx.MockTransport(systemone_handler([]))
        return get_reranker("d1-2b-llamacpp", transport=transport, sleep=lambda _s: None)


class TestLlamaCppImage(RerankerContract):
    input_mode: ClassVar[InputMode] = "image"

    def make(self):
        transport = httpx.MockTransport(systemone_handler([]))
        return get_reranker(
            "d1-2b-llamacpp", input_mode="image", transport=transport, sleep=lambda _s: None
        )
