from __future__ import annotations

import json

import httpx
import numpy as np
import openai
import pytest

from mmrag.core.registry import REGISTRY
from mmrag.embed import get_embedder
from mmrag.embed.openai_embedder import MissingApiKeyError, OpenAIEmbedder
from mmrag.interfaces.contracts.kits import EmbedderContract
from mmrag.interfaces.types import EmbedInput, QueryInput


def _vec(text: str, dim: int) -> list[float]:
    rng = np.random.default_rng(sum(map(ord, text)))
    v = rng.standard_normal(dim)
    return list(v / np.linalg.norm(v) * 1.0003)  # slightly off unit norm on purpose


class MockOpenAI:
    """httpx mock of POST /embeddings; `fail_first` is a list of status codes to return first."""

    def __init__(self, fail_first: list[int] | None = None) -> None:
        self.requests: list[dict] = []
        self.fail_first = list(fail_first or [])

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if self.fail_first:
            code = self.fail_first.pop(0)
            return httpx.Response(code, json={"error": {"message": "boom", "type": "x"}})
        dim = body.get("dimensions", 3072)
        inputs = body["input"]
        data = [
            {"object": "embedding", "index": i, "embedding": _vec(t, dim)}
            for i, t in reversed(list(enumerate(inputs)))  # out of order on purpose
        ]
        tokens = sum(len(t.split()) for t in inputs)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": data,
                "model": body["model"],
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            },
        )


def make_embedder(
    mock: MockOpenAI, model: str = "text-embedding-3-large", **kw: object
) -> OpenAIEmbedder:
    client = openai.OpenAI(
        api_key="test",
        base_url="http://mock.invalid/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(mock.handler)),  # pyright: ignore[reportArgumentType]
    )
    return OpenAIEmbedder(model, client=client, sleep=kw.pop("sleep", lambda s: None), **kw)  # type: ignore[arg-type]


class TestOpenAIContract(EmbedderContract):
    def make(self) -> OpenAIEmbedder:
        return make_embedder(MockOpenAI(), dimensions=256)


def test_dimensions_sent_only_below_native() -> None:
    mock = MockOpenAI()
    e = make_embedder(mock, dimensions=256)
    e.embed_corpus([EmbedInput("a", text="hello world")], "text")
    assert mock.requests[-1]["dimensions"] == 256 and e.dim == 256 and e.native_dim == 3072
    mock2 = MockOpenAI()
    n = make_embedder(mock2)
    n.embed_corpus([EmbedInput("a", text="hello")], "text")
    assert "dimensions" not in mock2.requests[-1] and n.dim == 3072


def test_order_preserved_and_unit_norm() -> None:
    mock = MockOpenAI()
    e = make_embedder(mock, dimensions=64)
    items = [EmbedInput(str(i), text=f"doc number {i}") for i in range(5)]
    m = e.embed_corpus(items, "text")
    np.testing.assert_allclose(np.linalg.norm(m, axis=1), 1.0, atol=1e-6)
    single = e.embed_corpus([items[3]], "text")
    np.testing.assert_allclose(m[3], single[0], atol=1e-6)


def test_batching() -> None:
    mock = MockOpenAI()
    e = make_embedder(mock, dimensions=32, request_batch_size=4)
    e.embed_corpus([EmbedInput(str(i), text=f"t{i}") for i in range(10)], "text")
    assert [len(r["input"]) for r in mock.requests] == [4, 4, 2]


def test_retries_with_exponential_backoff_and_counts() -> None:
    sleeps: list[float] = []
    mock = MockOpenAI(fail_first=[429, 500, 429])
    e = make_embedder(mock, dimensions=32, sleep=sleeps.append, base_delay_s=1.0)
    e.embed_corpus([EmbedInput("a", text="x y z")], "text")
    assert len(sleeps) == 3 and e.usage["retries"] == 3
    # jitter is in [0.5, 1.0) of base * 2**attempt
    for attempt, s in enumerate(sleeps):
        assert 0.5 * 2**attempt <= s <= 1.0 * 2**attempt
    assert len(mock.requests) == 4


def test_gives_up_after_max_retries() -> None:
    mock = MockOpenAI(fail_first=[500] * 10)
    e = make_embedder(mock, dimensions=32, max_retries=2)
    with pytest.raises(openai.InternalServerError):
        e.embed_corpus([EmbedInput("a", text="x")], "text")
    assert len(mock.requests) == 3


def test_client_errors_are_not_retried() -> None:
    mock = MockOpenAI(fail_first=[400])
    e = make_embedder(mock, dimensions=32)
    with pytest.raises(openai.BadRequestError):
        e.embed_corpus([EmbedInput("a", text="x")], "text")
    assert len(mock.requests) == 1


@pytest.mark.parametrize(
    ("model", "price"), [("text-embedding-3-large", 0.13), ("text-embedding-3-small", 0.02)]
)
def test_cost_recorded(model: str, price: float) -> None:
    mock = MockOpenAI()
    e = make_embedder(mock, model, dimensions=32)
    e.embed_corpus([EmbedInput("a", text="one two three four")], "text")
    e.embed_query(QueryInput("q", text="five six"), "text")
    assert e.usage["tokens"] == 6
    assert e.usage["cost_usd"] == pytest.approx(6 * price / 1e6)


def test_long_text_truncated_and_counted() -> None:
    mock = MockOpenAI()
    e = make_embedder(mock, dimensions=32)
    e.embed_corpus([EmbedInput("a", text="word " * 20000)], "text")
    assert e.usage["n_truncated"] == 1
    assert len(e._enc.encode(mock.requests[0]["input"][0])) <= 8191  # pyright: ignore[reportPrivateUsage]


def test_empty_text_is_sent_as_space() -> None:
    mock = MockOpenAI()
    e = make_embedder(mock, dimensions=32)
    e.embed_corpus([EmbedInput("a", text="")], "text")
    assert mock.requests[0]["input"] == [" "]


def test_image_mode_unsupported() -> None:
    e = make_embedder(MockOpenAI(), dimensions=32)
    with pytest.raises(ValueError):
        e.embed_corpus([EmbedInput("a", text="x")], "image")
    with pytest.raises(ValueError):
        e.embed_corpus([EmbedInput("a", text="x")], "text+image")


def test_invalid_dimensions_rejected() -> None:
    with pytest.raises(ValueError):
        make_embedder(MockOpenAI(), dimensions=4096)


def test_missing_key_skips_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingApiKeyError, match="OPENAI_API_KEY"):
        get_embedder("openai-te3-large")


def test_get_embedder_slugs_and_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    small = get_embedder("openai-te3-small", dimensions=512)
    assert small.name == "openai-te3-small" and small.dim == 512
    for slug in ("embeddinggemma-2", "openai-te3-large", "openai-te3-small", "fake_embedder"):
        assert REGISTRY.get(slug).role == "embedder"
    assert REGISTRY.get("embeddinggemma-2").require_pinned().startswith("f9972ac2")
    with pytest.raises(KeyError):
        get_embedder("nope")


@pytest.mark.api
def test_real_openai_embeds() -> None:  # pragma: no cover - needs a key
    import os

    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")
    e = get_embedder("openai-te3-small", dimensions=256)
    v = e.embed_query(QueryInput("q", text="exact search"), "text")
    assert v.shape == (256,)
