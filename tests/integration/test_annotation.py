"""Hand-labeled query sets on tiny_mm: the annotation API, its guards, and the export round trip
(WS-J: export -> `dataset validate` passes -> re-ingest gives identical gold)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select

from mmrag.annotate.export import export_query_set
from mmrag.api.app import create_app
from mmrag.core.blobstore import BlobStore
from mmrag.core.settings import Settings
from mmrag.datasets import get_adapter, ingest_dataset, validate_stream
from mmrag.db import engine as db
from mmrag.db import schema as s

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Engine, BlobStore, Path]]:
    import uuid

    from sqlalchemy import make_url, text

    from mmrag.core.settings import load_settings
    from tests.integration.conftest import _admin_engine  # pyright: ignore[reportPrivateUsage]

    base = load_settings().database_url
    name = f"mmrag_test_annot_{uuid.uuid4().hex[:10]}"
    admin = _admin_engine(base)
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    url = make_url(base).set(database=name).render_as_string(hide_password=False)
    try:
        db.upgrade(url)
        engine = db.make_engine(url)
        root = tmp_path_factory.mktemp("annot")
        blobs = BlobStore(root / "blobs")
        ingest_dataset(engine, blobs, "tiny_mm")
        yield engine, blobs, root
        engine.dispose()
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture(scope="module")
def client(env: tuple[Engine, BlobStore, Path]) -> TestClient:
    engine, blobs, root = env
    settings = Settings(database_url="unused", data_dir=root)
    return TestClient(create_app(settings, engine=engine, static_dir=None, blobs=blobs))


def _pages(engine: Engine) -> Sequence[Any]:
    with engine.connect() as conn:
        return conn.execute(
            select(s.document.c.external_id, s.page.c.page_no, s.page.c.canonical_text)
            .select_from(s.page.join(s.document))
            .order_by(s.page.c.id)
        ).all()


def test_label_a_query_set_through_the_api(
    client: TestClient, env: tuple[Engine, BlobStore, Path]
) -> None:
    engine = env[0]
    pages = _pages(engine)
    ds = next(d for d in client.get("/api/datasets").json() if d["slug"] == "tiny_mm")
    assert ds["pages"] == len(pages) and ds["query_sets"][0]["editable"] is False

    created = client.post(
        "/api/annotation/query-sets", json={"dataset": "tiny_mm", "slug": "hand-v1"}
    )
    assert created.status_code == 201
    qs_id = created.json()["id"]
    dup = client.post("/api/annotation/query-sets", json={"dataset": "tiny_mm", "slug": "hand-v1"})
    assert dup.status_code == 400 and dup.json()["error"]["code"] == "bad_request"

    q1 = client.post(
        f"/api/annotation/query-sets/{qs_id}/queries",
        json={
            "text": "  revenue table  ",
            "tags": ["table", " table", ""],
            "reference_answer": "42",
        },
    ).json()["id"]
    q2 = client.post(
        f"/api/annotation/query-sets/{qs_id}/queries", json={"text": "a chart"}
    ).json()["id"]
    assert (
        client.post(f"/api/annotation/query-sets/{qs_id}/queries", json={"text": " "}).status_code
        == 400
    )

    p0, p1 = pages[0], pages[1]
    text_len = len(p1.canonical_text or "")
    saved = client.put(
        f"/api/annotation/queries/{q1}/evidence",
        json={
            "annotator": "tester",
            "items": [
                {"document": p0.external_id, "page_no": p0.page_no, "grade": 2,
                 "bboxes": [[0.1, 0.1, 0.4, 0.3]]},
                {"document": p0.external_id, "page_no": p0.page_no, "grade": 1,
                 "bboxes": [[0.5, 0.5, 0.9, 0.9]]},
                {"document": p1.external_id, "page_no": p1.page_no, "grade": 1,
                 "char_start": 0, "char_end": min(10, text_len)},
            ],
        },
    )  # fmt: skip
    assert saved.status_code == 200 and saved.json()["items"] == 2  # same page merged

    detail = client.get(f"/api/annotation/query-sets/{qs_id}").json()
    assert detail["summary"]["queries"] == 2 and detail["summary"]["labeled"] == 1
    first = next(q for q in detail["queries"] if q["id"] == q1)
    assert first["text"] == "revenue table" and first["tags"] == ["table"]
    merged = next(e for e in first["evidence"] if e["locator"]["page_no"] == p0.page_no)
    assert merged["grade"] == 2 and len(merged["locator"]["bboxes"]) == 2
    assert merged["annotator"] == "tester" and merged["page_image_blob"]

    # Replacing evidence replaces it; clearing it leaves the query unlabeled.
    assert (
        client.put(f"/api/annotation/queries/{q2}/evidence", json={"items": []}).json()["items"]
        == 0
    )
    patched = client.patch(f"/api/annotation/queries/{q2}", json={"tags": ["chart"]})
    assert patched.status_code == 200


@pytest.mark.parametrize(
    "item, fragment",
    [
        ({"bboxes": [[0.5, 0.1, 0.2, 0.3]]}, "x0 < x1"),
        ({"bboxes": [[0.1, 0.1, 1.2, 0.3]]}, "normalized"),
        ({"char_start": 5}, "both"),
        ({"char_start": 0, "char_end": 10**7}, "past the end"),
        ({"page_no": 999}, "isn't in this dataset"),
    ],
)
def test_bad_evidence_is_rejected(
    client: TestClient, env: tuple[Engine, BlobStore, Path], item: dict[str, Any], fragment: str
) -> None:
    p = _pages(env[0])[0]
    qs = next(
        q for d in client.get("/api/datasets").json() for q in d["query_sets"] if q["editable"]
    )
    qid = client.get(f"/api/annotation/query-sets/{qs['id']}").json()["queries"][0]["id"]
    body = {"items": [{"document": p.external_id, "page_no": p.page_no, **item}]}
    r = client.put(f"/api/annotation/queries/{qid}/evidence", json=body)
    assert r.status_code == 400 and fragment in r.json()["error"]["message"]


def test_benchmark_sets_are_read_only(client: TestClient) -> None:
    bench = next(
        q for d in client.get("/api/datasets").json() for q in d["query_sets"] if not q["editable"]
    )
    qid = client.get(f"/api/annotation/query-sets/{bench['id']}").json()["queries"][0]["id"]
    assert (
        client.post(
            f"/api/annotation/query-sets/{bench['id']}/queries", json={"text": "x"}
        ).status_code
        == 400
    )
    assert (
        client.put(f"/api/annotation/queries/{qid}/evidence", json={"items": []}).status_code == 400
    )
    assert client.delete(f"/api/annotation/queries/{qid}").status_code == 400


def test_page_search_and_detail(client: TestClient, env: tuple[Engine, BlobStore, Path]) -> None:
    p = next(p for p in _pages(env[0]) if p.canonical_text and len(p.canonical_text.split()) > 3)
    word = max(p.canonical_text.split(), key=len).strip(".,:;()")
    hits = client.get("/api/datasets/tiny_mm/pages/search", params={"q": word}).json()
    assert hits and any((h["document"], h["page_no"]) == (p.external_id, p.page_no) for h in hits)
    assert client.get("/api/datasets/nope/pages/search", params={"q": "x"}).status_code == 404
    page = client.get(f"/api/datasets/tiny_mm/pages/{p.external_id}/{p.page_no}").json()
    assert page["text"] == p.canonical_text and page["image_blob"] and page["page_count"] >= 1
    assert client.get(f"/api/datasets/tiny_mm/pages/{p.external_id}/999").status_code == 404


def test_export_validates_and_reingests_with_identical_gold(
    client: TestClient, env: tuple[Engine, BlobStore, Path], tmp_path: Path
) -> None:
    engine, blobs, _ = env
    qs = next(
        q for d in client.get("/api/datasets").json() for q in d["query_sets"] if q["editable"]
    )
    out = tmp_path / "export"
    summary = export_query_set(engine, blobs, qs["id"], out)
    assert summary.queries == qs["queries"] and summary.pages == len(_pages(engine))
    report = validate_stream(get_adapter(None, str(out)).stream(str(out), None))
    assert report.ok, report.errors
    with pytest.raises(FileExistsError):
        export_query_set(engine, blobs, qs["id"], out)

    ingest_dataset(engine, blobs, str(out), slug="tiny_mm_hand")

    def gold(dataset: str, query_set: str) -> set[tuple[Any, ...]]:
        with engine.connect() as conn:
            rows = conn.execute(
                select(
                    s.query.c.external_id,
                    s.query.c.text,
                    s.document.c.external_id,
                    s.gold_evidence.c.page_no,
                    s.gold_evidence.c.bboxes,
                    s.gold_evidence.c.char_start,
                    s.gold_evidence.c.char_end,
                    s.gold_evidence.c.grade,
                )
                .select_from(
                    s.gold_evidence.join(s.query)
                    .join(s.query_set)
                    .join(s.dataset)
                    .join(s.document, s.document.c.id == s.gold_evidence.c.document_id)
                )
                .where(s.dataset.c.slug == dataset, s.query_set.c.slug == query_set)
            ).all()
        return {(*r[:4], str(r[4]), *r[5:]) for r in rows}

    original = gold("tiny_mm", "hand-v1")
    assert original and gold("tiny_mm_hand", "tiny_mm_hand") == original

    # The API route writes under the data dir and reports validation.
    api = client.post(f"/api/annotation/query-sets/{qs['id']}/export").json()
    assert api["valid"] and api["qrels"] == len(original) and Path(api["path"]).is_dir()


def test_delete_query(client: TestClient) -> None:
    qs = next(
        q for d in client.get("/api/datasets").json() for q in d["query_sets"] if q["editable"]
    )
    qid = client.post(
        f"/api/annotation/query-sets/{qs['id']}/queries", json={"text": "temp"}
    ).json()["id"]
    assert client.delete(f"/api/annotation/queries/{qid}").status_code == 200
    assert client.delete(f"/api/annotation/queries/{qid}").status_code == 404
