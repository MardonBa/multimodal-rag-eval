"""HTTP API on the fake tiny_mm runs: every route, errors, and the UI fallback."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mmrag.api.app import create_app
from mmrag.core.settings import Settings
from tests.integration.test_export_env import EXPERIMENT, Env, build_env

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Env]:
    yield from build_env(tmp_path_factory)


@pytest.fixture(scope="module")
def client(env: Env) -> TestClient:
    settings = Settings(database_url=env.url, data_dir=env.blobs.root.parent)
    return TestClient(create_app(settings, engine=env.engine, static_dir=None, blobs=env.blobs))


def test_meta_reports_versions_and_device(client: TestClient) -> None:
    body = client.get("/api/meta").json()
    assert body["contract_version"] == 1 and body["device"] in ("mps", "cuda", "cpu")
    assert isinstance(body["api_keys_present"], list)


def test_experiments_and_run_list(client: TestClient, env: Env) -> None:
    exps = client.get("/api/experiments").json()
    assert [e["name"] for e in exps] == [EXPERIMENT]
    assert exps[0]["runs"] == len(env.run_ids) and exps[0]["datasets"] == ["tiny_mm"]
    runs = client.get("/api/runs", params={"experiment": EXPERIMENT}).json()
    assert runs["total"] == len(env.run_ids)
    for r in runs["items"]:
        assert r["ndcg10"] is not None and 0 <= r["ndcg10"]["value"] <= 1
        assert r["ndcg10"]["n"] and r["total_p50_ms"] is not None
        assert r["final_stage"] == ("rerank" if r["reranker"] else "retrieve")
        assert (r["lift_ndcg10"] is not None) == bool(r["reranker"])
    assert client.get("/api/runs", params={"dataset": "nope"}).json()["total"] == 0
    page = client.get("/api/runs", params={"offset": 1, "limit": 2}).json()
    assert page["total"] == len(env.run_ids) and len(page["items"]) == 2


def test_run_detail_and_queries(client: TestClient, env: Env) -> None:
    run_id = env.run_ids[0]
    detail = client.get(f"/api/runs/{run_id}").json()
    assert detail["summary"]["id"] == run_id and "ndcg@10" in detail["metrics"]
    assert {t["stage"] for t in detail["timings"]} >= {"search", "total"}
    qs = client.get(f"/api/runs/{run_id}/queries").json()
    assert qs["total"] == detail["n_queries"] > 0
    scores = [q["ndcg10"] for q in qs["items"]]
    assert scores == sorted(scores)  # worst first, to find failures
    by_id = client.get(f"/api/runs/{run_id}/queries", params={"sort": "id"}).json()
    assert [q["query_id"] for q in by_id["items"]] == sorted(q["query_id"] for q in qs["items"])


def test_query_results_mark_relevant_chunks_and_serve_images(client: TestClient, env: Env) -> None:
    reranked = next(
        r for r in client.get("/api/runs").json()["items"] if r["reranker"] and r["ndcg10"]["value"]
    )
    qs = client.get(f"/api/runs/{reranked['id']}/queries", params={"sort": "id"}).json()["items"]
    found_relevant = False
    body: dict[str, Any] = {}
    for q in qs:
        body = client.get(f"/api/runs/{reranked['id']}/queries/{q['query_id']}").json()
        assert body["query"]["query_id"] == q["query_id"] and body["gold"]
        assert body["rerank"] is not None
        assert sorted(c["chunk_id"] for c in body["rerank"]) == sorted(
            c["chunk_id"] for c in body["retrieve"]
        )
        assert [c["rank"] for c in body["retrieve"]] == list(range(1, len(body["retrieve"]) + 1))
        assert {"search", "total"} <= set(body["timings_ms"])
        for c in body["retrieve"]:
            assert c["spans"] and all(s["document"] for s in c["spans"])
        found_relevant |= any(c["relevant"] for c in body["rerank"])
    assert found_relevant
    blob = next(c["page_image_blob"] for c in body["retrieve"] if c["page_image_blob"])
    img = client.get(f"/api/blobs/{blob}")
    assert img.status_code == 200 and img.headers["content-type"].startswith("image/")
    assert "immutable" in img.headers["cache-control"]
    thumb = client.get(f"/api/blobs/{blob}", params={"w": 64})
    assert thumb.headers["content-type"] == "image/jpeg" and len(thumb.content) < len(img.content)


def test_errors_use_the_envelope(client: TestClient) -> None:
    for url in ("/api/runs/999999", "/api/runs/999999/queries", "/api/runs/1/queries/999999"):
        r = client.get(url)
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert client.get("/api/blobs/" + "0" * 64).status_code == 404
    assert client.get("/api/blobs/not-a-hash").status_code == 404
    bad = client.get("/api/runs", params={"limit": 0})
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid_request"
    assert client.get("/api/report.md").status_code == 422


def test_markdown_report(client: TestClient) -> None:
    r = client.get("/api/report.md", params={"experiment": EXPERIMENT})
    assert r.status_code == 200 and r.text.startswith(f"# Results report: {EXPERIMENT}")


def test_ui_fallback_and_spa_routes(env: Env, tmp_path: Path) -> None:
    settings = Settings(database_url=env.url, data_dir=tmp_path)
    bare = TestClient(create_app(settings, engine=env.engine, static_dir=None))
    assert "isn't built" in bare.get("/").text
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<div id=root></div>")
    (static / "assets" / "app.js").write_text("console.log(1)")
    ui = TestClient(create_app(settings, engine=env.engine, static_dir=static))
    assert ui.get("/").text == "<div id=root></div>"
    assert ui.get("/runs/12").text == "<div id=root></div>"  # client-side route
    assert ui.get("/assets/app.js").text == "console.log(1)"
    # the shell always revalidates (so a rebuilt UI shows up); hashed assets cache forever
    assert ui.get("/runs/12").headers["cache-control"] == "no-cache"
    assert "immutable" in ui.get("/assets/app.js").headers["cache-control"]
    assert "cache-control" not in ui.get("/assets/missing.js").headers
    assert ui.get("/api/nope").status_code == 404
    assert ui.get("/../pyproject.toml").text == "<div id=root></div>"
