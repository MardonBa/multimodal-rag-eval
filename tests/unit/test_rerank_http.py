from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from mmrag.interfaces.contracts import samples
from mmrag.interfaces.types import QueryInput, RerankCandidate
from mmrag.rerank import get_reranker
from mmrag.rerank.base import MissingApiKeyError, RerankError
from mmrag.rerank.jev import JevReranker
from mmrag.rerank.systemone import parse_answer
from tests.unit.test_rerank_support import systemone_handler

QUERY = QueryInput("q", text="quarterly revenue table")


def _cands(n: int) -> list[RerankCandidate]:
    rows = (list(samples().tables.corpus) * 3)[:n]
    return [
        RerankCandidate(r.corpus_id + f"-{i}", i + 1, 1.0 - i / 100, text=r.text, image=r.image)
        for i, r in enumerate(rows)
    ]


def _jev(handler: Any, **kw: Any) -> JevReranker:
    return get_reranker(  # pyright: ignore[reportReturnType]
        "jev", transport=httpx.MockTransport(handler), sleep=lambda _s: None, **kw
    )


@pytest.fixture(autouse=True)
def _keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYPESAFE_API_KEY", "k-typesafe")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k-openrouter")
    monkeypatch.delenv("TYPESAFE_ENDPOINT", raising=False)


def test_jev_params_and_request() -> None:
    seen: list[dict[str, Any]] = []
    rr = _jev(systemone_handler(seen))
    assert rr.params["includes_network"] is True
    assert rr.params["batch_mode"] == "concurrent"
    assert rr.params["concurrency"] == 8
    out = rr.rerank(QUERY, _cands(6), "text")
    assert len(out) == 6 and len(seen) == 6
    first = seen[0]
    assert first["url"] == "https://api.typesafe.ai/v1/systemone"
    assert first["headers"]["authorization"] == "Bearer k-typesafe"
    assert first["body"]["model"] == "jev-1.14.0"
    assert set(first["body"]["state"]) == {"query", "document"}
    assert first["body"]["questions"]["relevant"]["type"] == "noul"
    assert rr.stats.requests == 6 and rr.stats.retries == 0 and rr.stats.errors == 0


def test_jev_openrouter_route() -> None:
    seen: list[dict[str, Any]] = []
    rr = _jev(systemone_handler(seen), route="openrouter")
    rr.rerank(QUERY, _cands(2), "text")
    assert seen[0]["url"] == "https://openrouter.ai/api/v1/systemone"
    assert seen[0]["headers"]["authorization"] == "Bearer k-openrouter"
    assert seen[0]["body"]["model"] == "typesafe/jev-1.13"


def test_jev_custom_endpoint_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYPESAFE_ENDPOINT", "https://example.test/")
    seen: list[dict[str, Any]] = []
    _jev(systemone_handler(seen)).rerank(QUERY, _cands(1), "text")
    assert seen[0]["url"] == "https://example.test/v1/systemone"


def test_jev_missing_key_raises_before_any_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY")
    seen: list[dict[str, Any]] = []
    rr = _jev(systemone_handler(seen))
    with pytest.raises(MissingApiKeyError):
        rr.rerank(QUERY, _cands(3), "text")
    assert seen == []
    assert rr.rerank(QUERY, [], "text") == []  # nothing to score, nothing to authenticate


def test_jev_retries_counted_and_backoff() -> None:
    seen: list[dict[str, Any]] = []
    sleeps: list[float] = []
    rr = JevReranker(
        transport=httpx.MockTransport(systemone_handler(seen, fail_first=3, status=429)),
        sleep=sleeps.append,
        concurrency=1,
        backoff_s=1.0,
    )
    out = rr.rerank(QUERY, _cands(2), "text")
    assert len(out) == 2
    assert rr.stats.retries == 3 and rr.stats.last_retries == 3 and rr.stats.errors == 0
    assert sleeps == [1.0, 2.0, 4.0]
    assert len(seen) == 2 + 3


def test_jev_gives_up_and_counts_errors() -> None:
    rr = _jev(systemone_handler([], fail_first=100, status=503), max_retries=2, concurrency=1)
    with pytest.raises(RerankError, match="giving up"):
        rr.rerank(QUERY, _cands(1), "text")
    assert rr.stats.retries == 2 and rr.stats.errors == 1


def test_jev_client_error_not_retried() -> None:
    rr = _jev(systemone_handler([], fail_first=100, status=401), concurrency=1)
    with pytest.raises(RerankError, match="HTTP 401"):
        rr.rerank(QUERY, _cands(1), "text")
    assert rr.stats.retries == 0 and rr.stats.errors == 1


def test_jev_transport_error_retried() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("boom")
        return httpx.Response(200, json={"answers": {"relevant": {"noul": 0.7}}})

    rr = _jev(handler, concurrency=1)
    out = rr.rerank(QUERY, _cands(1), "text")
    assert out[0].score == 0.7 and rr.stats.retries == 1


def test_jev_bad_payload_counts_error() -> None:
    rr = _jev(lambda r: httpx.Response(200, json={"nope": 1}), concurrency=1)
    with pytest.raises(RerankError, match="answers"):
        rr.rerank(QUERY, _cands(1), "text")
    assert rr.stats.errors == 1


def test_jev_concurrency_is_bounded() -> None:
    import threading
    import time

    state = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.02)
        with lock:
            state["now"] -= 1
        return httpx.Response(200, json={"answers": {"relevant": {"noul": 0.5}}})

    _jev(handler, concurrency=3).rerank(QUERY, _cands(12), "text")
    assert 1 < state["peak"] <= 3


def test_jev_scores_clamped_and_ordered() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        doc = json.loads(request.content)["state"]["document"]
        p = 1.2 if "revenue" in doc else 0.1
        return httpx.Response(200, json={"answers": {"relevant": {"noul": p}}})

    cands = [
        RerankCandidate("a", 1, 0.9, text="other"),
        RerankCandidate("b", 2, 0.8, text="revenue"),
    ]
    out = _jev(handler).rerank(QUERY, cands, "text")
    assert [(x.chunk_key, x.score) for x in out] == [("b", 1.0), ("a", 0.1)]


def test_llamacpp_text_and_image_requests() -> None:
    seen: list[dict[str, Any]] = []
    transport = httpx.MockTransport(systemone_handler(seen))
    rr = get_reranker("d1-2b-llamacpp", transport=transport, input_mode="text+image")
    assert rr.params["batch_mode"] == "sequential" and rr.params["includes_network"] is False
    rr.rerank(QUERY, _cands(2), "text+image")
    assert seen[0]["url"] == "http://127.0.0.1:8080/v1/systemone"
    assert seen[0]["body"]["images"][0].startswith("data:image/jpeg;base64,")
    assert "document" in seen[0]["body"]["state"]
    seen.clear()
    get_reranker("d1-2b-llamacpp", transport=transport, input_mode="image").rerank(
        QUERY, _cands(1), "image"
    )
    assert set(seen[0]["body"]["state"]) == {"query"}


def test_llamacpp_remote_url_includes_network() -> None:
    rr = get_reranker("d1-2b-llamacpp", base_url="http://gpu-box:8080", concurrency=4)
    assert rr.params["includes_network"] is True and rr.params["batch_mode"] == "concurrent"


def test_parse_answer_is_tolerant() -> None:
    assert parse_answer({"answers": {"relevant": {"noul": 0.3}}})["noul"] == 0.3
    assert parse_answer({"result": {"answers": {"relevant": {"noul": 0.4}}}})["noul"] == 0.4
    assert parse_answer({"data": {"answers": {"relevant": 0.5}}})["noul"] == 0.5
    with pytest.raises(RerankError):
        parse_answer({"answers": {"other": {}}})
    with pytest.raises(RerankError):
        parse_answer([1, 2])
