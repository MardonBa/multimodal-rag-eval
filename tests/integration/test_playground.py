"""Playground routes and session on the fake tiny_mm runs (FakeResolver): listing, queries,
gold overlays, errors, read-only, and the §6.3 overhead benchmark."""

from __future__ import annotations

import statistics
import time
from collections.abc import Iterator
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from mmrag.api.app import create_app
from mmrag.core.settings import Settings
from mmrag.db import schema as s
from mmrag.playground import PlaygroundSession
from mmrag.run.fake_resolver import FakeResolver
from tests.integration.test_export_env import Env, build_env

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Env]:
    yield from build_env(tmp_path_factory)


def _client(env: Env, resolver: FakeResolver | None = None) -> TestClient:
    settings = Settings(database_url=env.url, data_dir=env.blobs.root.parent)
    app = create_app(
        settings,
        engine=env.engine,
        static_dir=None,
        blobs=env.blobs,
        resolver=resolver or FakeResolver(),
    )
    return TestClient(app)


@pytest.fixture(scope="module")
def client(env: Env) -> TestClient:
    return _client(env)


def _pipelines(client: TestClient, **params: Any) -> list[dict[str, Any]]:
    res = client.get("/api/playground/pipelines", params=params)
    assert res.status_code == 200
    return res.json()


def _pick(client: TestClient, retriever: str, reranked: bool) -> dict[str, Any]:
    return next(
        p
        for p in _pipelines(client)
        if p["retriever"] == retriever and bool(p["reranker"]) == reranked
    )


def _query(client: TestClient, **body: Any) -> dict[str, Any]:
    res = client.post("/api/playground/query", json=body)
    assert res.status_code == 200, res.text
    return res.json()


def _row_counts(env: Env) -> tuple[int, ...]:
    with env.engine.connect() as conn:
        return tuple(
            conn.execute(select(func.count()).select_from(t)).scalar_one()
            for t in (s.run, s.run_result, s.run_timing, s.run_metric)
        )


def test_pipelines_list_completed_runs_deduped(client: TestClient, env: Env) -> None:
    pipes = _pipelines(client)
    # 2 chunkers x (dense d64, dense d32, bm25) x (none, fake-reranker): all distinct
    assert len(pipes) == len(env.run_ids) == 12
    assert sorted(p["id"] for p in pipes) == sorted(env.run_ids)
    for p in pipes:
        assert p["dataset"] == "tiny_mm" and p["supported"] and p["reason"] is None
        assert p["run_ids"] == [p["id"]] and p["candidate_k"] == 20
        assert p["ndcg10"] is not None and 0 <= p["ndcg10"] <= 1
        assert (p["embedder"] == "fake-embedder") == (p["retriever"] == "dense")
    assert {p["dim"] for p in pipes if p["retriever"] == "dense"} == {64, 32}
    assert _pipelines(client, dataset="tiny_mm") == pipes
    assert _pipelines(client, dataset="nope") == []


def test_dataset_queries_search(client: TestClient) -> None:
    all_q = client.get("/api/playground/queries", params={"dataset": "tiny_mm"}).json()
    assert all_q and all(q["n_gold"] > 0 and q["text"] for q in all_q)
    word = all_q[0]["text"].split()[0]
    found = client.get("/api/playground/queries", params={"dataset": "tiny_mm", "q": word}).json()
    assert found and all(word.lower() in q["text"].lower() for q in found)
    none = client.get("/api/playground/queries", params={"dataset": "tiny_mm", "q": "%_zz"})
    assert none.json() == []


def test_query_matches_stored_run_results_with_gold(client: TestClient, env: Env) -> None:
    before = _row_counts(env)
    pipe = _pick(client, "dense", reranked=True)
    qopt = client.get("/api/playground/queries", params={"dataset": "tiny_mm"}).json()[0]
    body = _query(client, pipeline=pipe["id"], query=qopt["text"], k=5)
    # exact text match -> the dataset query, its gold, and relevance flags
    assert body["query"]["query_id"] == qopt["query_id"] and body["gold"]
    assert body["query_text"] == qopt["text"] and body["k"] == 5 and body["candidate_k"] == 20
    assert len(body["retrieve"]) == 5 and body["rerank"] is not None and len(body["rerank"]) == 5
    assert [c["rank"] for c in body["rerank"]] == [1, 2, 3, 4, 5]
    assert all(c["first_stage_rank"] is not None for c in body["rerank"])
    assert all(c["first_stage_rank"] is None for c in body["retrieve"])
    assert {"embed_query", "search", "rerank", "total"} <= set(body["timings_ms"])
    assert body["pipeline"]["id"] == pipe["id"] and body["pipeline"]["warm"]
    # the same ranking the benchmark run stored (fakes are deterministic)
    stored = client.get(f"/api/runs/{pipe['id']}/queries/{qopt['query_id']}").json()
    assert [c["chunk_id"] for c in body["retrieve"]] == [
        c["chunk_id"] for c in stored["retrieve"][:5]
    ]
    assert [c["chunk_id"] for c in body["rerank"]] == [c["chunk_id"] for c in stored["rerank"][:5]]
    assert [c["relevant"] for c in body["rerank"]] == [c["relevant"] for c in stored["rerank"][:5]]
    for c in body["rerank"]:
        assert c["spans"] and c["page_image_blob"]
    # query_id gives the same answer as its text
    by_id = _query(client, pipeline=pipe["id"], query_id=qopt["query_id"], k=5)
    assert [c["chunk_id"] for c in by_id["rerank"]] == [c["chunk_id"] for c in body["rerank"]]
    assert _row_counts(env) == before  # read-only


def test_free_text_bm25_has_no_gold(client: TestClient) -> None:
    pipe = _pick(client, "bm25", reranked=False)
    body = _query(client, pipeline=pipe["id"], query="  revenue growth in the third quarter  ")
    assert body["query"] is None and body["gold"] == []
    assert body["query_text"] == "revenue growth in the third quarter"
    assert body["rerank"] is None and len(body["retrieve"]) <= 10
    assert not any(c["relevant"] for c in body["retrieve"])
    assert "embed_query" not in body["timings_ms"] and "search" in body["timings_ms"]
    scores = [c["score"] for c in body["retrieve"]]
    assert scores == sorted(scores, reverse=True)


def test_models_load_once_and_report_warm(env: Env) -> None:
    client = _client(env)
    pipe = _pick(client, "dense", reranked=True)
    assert not pipe["warm"]
    first = _query(client, pipeline=pipe["id"], query="anything")
    assert set(first["loaded"]) == {
        "embedder fake-embedder",
        "reranker fake-reranker",
        "dense index",
    }
    assert first["model_load_ms"] > 0
    second = _query(client, pipeline=pipe["id"], query="anything else")
    assert second["loaded"] == [] and second["model_load_ms"] == 0
    assert next(p for p in _pipelines(client) if p["id"] == pipe["id"])["warm"]
    # another pipeline on the same embedder: only its index loads
    other = next(
        p
        for p in _pipelines(client)
        if p["retriever"] == "dense" and p["dim"] == pipe["dim"] and p["id"] != pipe["id"]
        and p["chunker"] != pipe["chunker"] and p["reranker"]
    )  # fmt: skip
    assert _query(client, pipeline=other["id"], query="x")["loaded"] == ["dense index"]


def test_errors(client: TestClient, env: Env) -> None:
    pipe = _pick(client, "bm25", reranked=False)
    res = client.post("/api/playground/query", json={"pipeline": 999_999, "query": "x"})
    assert res.status_code == 404 and res.json()["error"]["code"] == "not_found"
    for text in ("", "   "):
        res = client.post("/api/playground/query", json={"pipeline": pipe["id"], "query": text})
        assert res.status_code == 400 and res.json()["error"]["code"] == "bad_request"
    res = client.post("/api/playground/query", json={"pipeline": pipe["id"]})
    assert res.status_code == 400
    res = client.post(
        "/api/playground/query", json={"pipeline": pipe["id"], "query": "x", "query_id": 1}
    )
    assert res.status_code == 400
    res = client.post("/api/playground/query", json={"pipeline": pipe["id"], "query_id": 999_999})
    assert res.status_code == 404
    res = client.post("/api/playground/query", json={"pipeline": pipe["id"], "query": "x", "k": 0})
    assert res.status_code == 422 and res.json()["error"]["code"] == "invalid_request"


def test_unsupported_pipeline_is_listed_but_refused(env: Env) -> None:
    client = _client(env, FakeResolver(unsupported={("fake-reranker", ""): "needs a key"}))
    pipes = _pipelines(client)
    bad = [p for p in pipes if p["reranker"]]
    assert bad and all(not p["supported"] and p["reason"] == "needs a key" for p in bad)
    assert all(p["supported"] for p in pipes if not p["reranker"])
    res = client.post("/api/playground/query", json={"pipeline": bad[0]["id"], "query": "x"})
    assert res.status_code == 400 and "needs a key" in res.json()["error"]["message"]


def test_playground_overhead_under_50ms(env: Env) -> None:
    """IMPLEMENTATION.md §6.3: p50(POST /api/playground/query) - p50(session.query) < 50 ms,
    50 queries on tiny_mm with fakes."""
    client = _client(env)
    session: PlaygroundSession = cast(FastAPI, client.app).state.playground
    pipe = _pick(client, "dense", reranked=True)
    texts = [
        q["text"]
        for q in client.get("/api/playground/queries", params={"dataset": "tiny_mm"}).json()
    ]
    texts = [texts[i % len(texts)] for i in range(50)]
    _query(client, pipeline=pipe["id"], query=texts[0])  # load models outside the timing

    def p50(fn: Any) -> float:
        times = []
        for t in texts:
            start = time.perf_counter()
            fn(t)
            times.append((time.perf_counter() - start) * 1000)
        return statistics.median(times)

    in_process = p50(lambda t: session.query(pipe["id"], t))
    http = p50(lambda t: _query(client, pipeline=pipe["id"], query=t))
    overhead = http - in_process
    print(f"playground overhead p50: {overhead:.2f} ms (http {http:.2f}, session {in_process:.2f})")
    assert overhead < 50


def test_hybrid_pipeline_reproduces_its_stored_run(env: Env) -> None:
    """Runs last: it adds hybrid runs to the shared env (other tests count pipelines)."""
    from mmrag.run import execute, parse_experiment
    from mmrag.score import score_run

    exp = parse_experiment(
        {
            "name": "playground-hybrid",
            "datasets": ["tiny_mm"],
            "chunkers": ["fake_page"],
            "embedders": [{"model": "fake-embedder", "modes": ["text"], "dims": [64]}],
            "retrievers": [{"hybrid": {"k": 30, "bm25_mode": "text"}}],
            "rerankers": ["none"],
            "latency": {"warmup": 1, "repetitions": 1},
        }
    )
    out = execute(exp, engine=env.engine, blobs=env.blobs, resolver=FakeResolver()).outcomes[0]
    assert out.status == "complete" and out.run_id is not None
    score_run(env.engine, out.run_id, n_boot=10)

    client = _client(env)
    pipe = next(p for p in _pipelines(client) if p["id"] == out.run_id)
    assert pipe["retriever"] == "hybrid" and pipe["supported"], pipe
    assert pipe["embedder"] == "fake-embedder"
    qopt = client.get("/api/playground/queries", params={"dataset": "tiny_mm"}).json()[0]
    body = _query(client, pipeline=pipe["id"], query=qopt["text"], k=10)
    assert {"embed_query", "search"} <= set(body["timings_ms"])
    stored = client.get(f"/api/runs/{pipe['id']}/queries/{qopt['query_id']}").json()
    assert [c["chunk_id"] for c in body["retrieve"]] == [
        c["chunk_id"] for c in stored["retrieve"][:10]
    ]
