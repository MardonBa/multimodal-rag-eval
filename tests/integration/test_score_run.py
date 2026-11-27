"""score_run against Postgres: rows, idempotency, rescoring without model calls, CLI."""

from __future__ import annotations

import ast
import importlib
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Connection, Engine, func, insert, select, text
from typer.testing import CliRunner

from mmrag.cli.main import app
from mmrag.core.sampling import sample_external_ids
from mmrag.db import schema as s
from mmrag.score import aggregate_rows, score_run

pytestmark = pytest.mark.integration

runner = CliRunner()


def _id(conn: Connection, stmt: Any) -> int:
    return int(conn.execute(stmt.returning(text("id"))).scalar_one())


@pytest.fixture()
def scored(engine: Engine) -> dict[str, Any]:
    """Two docs, a mixed run: 3 queries (one with no gold) and both stages.

    q1 gold: doc A page 1 (boxed), grade 2 and doc B (document-level), grade 1.
    retrieve: [A-text-chunk(char span, 50 tokens), A-page chunk(image), B page chunk]
    rerank:   [A-page chunk, B page chunk]
    """
    slug = f"score_{uuid.uuid4().hex[:8]}"
    with engine.begin() as conn:
        ds = _id(
            conn,
            insert(s.dataset).values(
                slug=slug,
                name=slug,
                version="1",
                modalities=["text"],
                loader="test",
                loader_version="1",
                license="mit",
            ),
        )
        docs = {n: _id(conn, insert(s.document).values(dataset_id=ds, external_id=n)) for n in "AB"}
        qs = _id(
            conn,
            insert(s.query_set).values(dataset_id=ds, slug=slug, source="synthetic", version="1"),
        )
        q = {
            n: _id(
                conn,
                insert(s.query).values(
                    query_set_id=qs, external_id=n, text=n, tags=["easy"] if n != "q3" else ["hard"]
                ),
            )
            for n in ("q1", "q2", "q3")
        }
        conn.execute(
            insert(s.gold_evidence),
            [
                {
                    "query_id": q["q1"],
                    "document_id": docs["A"],
                    "page_no": 1,
                    "bboxes": [[0.0, 0.0, 1.0, 0.5]],
                    "grade": 2,
                },
                {
                    "query_id": q["q1"],
                    "document_id": docs["B"],
                    "page_no": None,
                    "bboxes": None,
                    "grade": 1,
                },
                {
                    "query_id": q["q2"],
                    "document_id": docs["B"],
                    "page_no": 1,
                    "bboxes": None,
                    "grade": 1,
                },
            ],
        )
        cs = _id(
            conn,
            insert(s.chunk_set).values(
                dataset_id=ds, chunker="t", chunker_version="1", config_hash=slug, status="complete"
            ),
        )
        spec: list[tuple[str, str, int, int | None, dict[str, Any]]] = [
            ("a_text", "A", 0, 50, {"page_no": 1, "char_start": 0, "char_end": 10}),
            ("a_page", "A", 1, None, {"page_no": 1}),
            ("b_page", "B", 0, None, {"page_no": 1}),
        ]
        ch: dict[str, int] = {}
        for name, doc, ordinal, tokens, span in spec:
            modality = "text" if tokens else "mixed"
            ch[name] = _id(
                conn,
                insert(s.chunk).values(
                    chunk_set_id=cs,
                    document_id=docs[doc],
                    ordinal=ordinal,
                    modality=modality,
                    text="x",
                    token_count=tokens,
                ),
            )
            conn.execute(
                insert(s.chunk_span).values(chunk_id=ch[name], document_id=docs[doc], **span)
            )
        hw = _id(
            conn,
            insert(s.hardware).values(
                fingerprint_hash=slug, os="t", cpu="t", ram_gb=1.0, device="cpu", in_docker=False
            ),
        )
        pc = _id(
            conn, insert(s.pipeline_config).values(retriever="bm25", final_k=3, config_hash=slug)
        )
        run_id = _id(
            conn,
            insert(s.run).values(
                query_set_id=qs,
                pipeline_config_id=pc,
                hardware_id=hw,
                config_hash=slug,
                code_version="t",
            ),
        )
        results = {
            "retrieve": ["a_text", "a_page", "b_page"],
            "rerank": ["a_page", "b_page"],
        }
        for stage, names in results.items():
            conn.execute(
                insert(s.run_result),
                [
                    {
                        "run_id": run_id,
                        "query_id": q["q1"],
                        "stage": stage,
                        "rank": i + 1,
                        "chunk_id": ch[n],
                        "score": 1.0 / (i + 1),
                    }
                    for i, n in enumerate(names)
                ],
            )
    return {"run_id": run_id, "q": q, "ch": ch}


def _count(engine: Engine, run_id: int) -> int:
    with engine.connect() as conn:
        return conn.execute(
            select(func.count()).select_from(s.run_metric).where(s.run_metric.c.run_id == run_id)
        ).scalar_one()


def _agg(
    engine: Engine, run_id: int, policy: str, stage: str, metric: str, k: int | None
) -> dict[str, Any]:
    rows = [
        r
        for r in aggregate_rows(engine, run_id, policies=[policy])
        if (r["stage"], r["metric"], r["k"]) == (stage, metric, k)
    ]
    assert len(rows) == 1
    return rows[0]


def test_score_run_writes_per_query_and_aggregate_rows(
    engine: Engine, scored: dict[str, Any]
) -> None:
    run_id = scored["run_id"]
    n = score_run(engine, run_id, n_boot=100)
    assert n == _count(engine, run_id) > 0
    # q3 has no gold: excluded. q2 has gold but no results: scored 0. q1 is a hit.
    with engine.connect() as conn:
        per_query = conn.execute(
            select(s.run_metric).where(
                s.run_metric.c.run_id == run_id,
                s.run_metric.c.query_id.is_not(None),
                s.run_metric.c.relevance_policy == "page",
                s.run_metric.c.stage == "retrieve",
                s.run_metric.c.metric == "mrr",
            )
        ).all()
    by_q = {r.query_id: r.value for r in per_query}
    assert by_q == {scored["q"]["q1"]: 1.0, scored["q"]["q2"]: 0.0}

    mrr = _agg(engine, run_id, "page", "retrieve", "mrr", None)
    assert mrr["value"] == pytest.approx(0.5)
    assert mrr["ci_low"] is not None and mrr["ci_high"] is not None
    params = mrr["params"]
    assert params["tau"] == 0.5 and params["image_token_cost"] == 1000
    assert params["seed"] == 0 and params["n_boot"] == 100
    assert params["policy_version"] == "1" and params["n_excluded"] == 1
    assert params["budgets"] == [2000, 4000, 8000]

    # page policy, q1: A page 1 at rank 1 (grade 2) and doc-level B at rank 3 (grade 1).
    ndcg = _agg(engine, run_id, "page", "retrieve", "ndcg", 5)
    import math

    ideal = 2 + 1 / math.log2(3)
    assert ndcg["value"] == pytest.approx((2 + 1 / math.log2(4)) / ideal / 2)


def test_sampled_run_is_scored_on_its_sample_only(engine: Engine, scored: dict[str, Any]) -> None:
    run_id, q = scored["run_id"], scored["q"]
    seed = next(
        sd for sd in range(100) if sample_external_ids(["q1", "q2", "q3"], 2, sd) == {"q1", "q3"}
    )
    with engine.begin() as conn:
        conn.execute(
            s.run.update()
            .where(s.run.c.id == run_id)
            .values(metadata={"queries": {"sample": 2, "seed": seed}})
        )
    score_run(engine, run_id, n_boot=50)
    with engine.connect() as conn:
        per_query = conn.execute(
            select(s.run_metric.c.query_id).where(
                s.run_metric.c.run_id == run_id,
                s.run_metric.c.query_id.is_not(None),
                s.run_metric.c.relevance_policy == "page",
                s.run_metric.c.stage == "retrieve",
                s.run_metric.c.metric == "mrr",
            )
        ).scalars()
        assert set(per_query) == {q["q1"]}
    assert _agg(engine, run_id, "page", "retrieve", "mrr", None)["value"] == 1.0


def test_policies_differ_on_the_same_run(engine: Engine, scored: dict[str, Any]) -> None:
    run_id = scored["run_id"]
    score_run(engine, run_id, n_boot=50)
    # Region: gold A is boxed; the char-only chunk at rank 1 has no geometry, so A is first
    # covered by the page chunk at rank 2.
    region = _agg(engine, run_id, "region", "retrieve", "evidence_recall", 1)
    assert region["value"] == pytest.approx(0.0)  # q1: nothing at rank 1; q2: empty
    page = _agg(engine, run_id, "page", "retrieve", "evidence_recall", 1)
    assert page["value"] == pytest.approx(1 / 4)  # q1: 1 of 2 gold; q2: 0 -> mean(0.5, 0)
    # Rerank puts the page chunk first under every policy.
    for policy in ("page", "region", "span"):
        assert _agg(engine, run_id, policy, "rerank", "evidence_recall", 1)["value"] > 0.0


def test_budget_uses_token_count_and_image_cost(engine: Engine, scored: dict[str, Any]) -> None:
    run_id = scored["run_id"]
    score_run(engine, run_id, n_boot=50, budgets=(50, 1049, 1050, 2050))
    # Costs: a_text 50, a_page 1000 (mixed -> image cost), b_page 1000; cumulative 50/1050/2050.
    rec = lambda b: _agg(engine, run_id, "page", "retrieve", "recall_at_budget", b)["value"]  # noqa: E731
    assert rec(50) == pytest.approx(0.5 / 2)  # A covered at rank 1 (page policy) -> q1 1/2
    assert rec(1049) == pytest.approx(0.25)
    assert rec(1050) == pytest.approx(0.25)
    assert rec(2050) == pytest.approx(0.5)


def test_lift_rows_written(engine: Engine, scored: dict[str, Any]) -> None:
    run_id = scored["run_id"]
    score_run(engine, run_id, n_boot=50, policies=("page",))
    lift = _agg(engine, run_id, "page", "rerank", "lift_mrr", None)
    assert lift["value"] == pytest.approx(0.0)  # page policy: A is first in both stages
    assert "p_value" in lift["params"]


def test_tag_breakdown_rows(engine: Engine, scored: dict[str, Any]) -> None:
    run_id = scored["run_id"]
    score_run(engine, run_id, n_boot=50, policies=("page",), stages=("retrieve",))
    easy = [
        r
        for r in aggregate_rows(engine, run_id, tag="easy")
        if (r["metric"], r["k"]) == ("mrr", None)
    ]
    assert len(easy) == 1 and easy[0]["params"]["n"] == 2
    assert aggregate_rows(engine, run_id, tag="hard") == []  # its only query has no gold


def test_rescoring_is_idempotent_and_additive(engine: Engine, scored: dict[str, Any]) -> None:
    run_id = scored["run_id"]
    first = score_run(engine, run_id, n_boot=50)
    assert score_run(engine, run_id, n_boot=50) == first
    assert _count(engine, run_id) == first  # same params replace their own rows
    # A different seed is a different parameter set: rows are added.
    extra = score_run(engine, run_id, n_boot=50, seed=1)
    assert _count(engine, run_id) == first + extra
    # Re-scoring one policy only touches that policy's rows.
    only = score_run(engine, run_id, n_boot=50, policies=("page",))
    assert _count(engine, run_id) == first + extra
    assert only < first


def test_policy_version_gets_its_own_rows(engine: Engine, scored: dict[str, Any]) -> None:
    run_id = scored["run_id"]
    score_run(engine, run_id, n_boot=50, policies=("page",))
    before = _count(engine, run_id)
    with engine.begin() as conn:  # simulate rows written by an older policy version
        conn.execute(
            text("UPDATE run_metric SET policy_version = '0' WHERE run_id = :r"),
            {"r": run_id},
        )
    score_run(engine, run_id, n_boot=50, policies=("page",))
    assert _count(engine, run_id) == 2 * before


def test_unknown_run_and_policy(engine: Engine) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        score_run(engine, 987654321)
    with pytest.raises(ValueError, match="unknown relevance policy"):
        score_run(engine, 1, policies=("nope",))


def test_rescoring_makes_no_model_or_retrieval_calls(
    engine: Engine, scored: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("scoring must not call models or retrievers")

    targets = {
        "mmrag.embed": ["get_embedder", "build_embedding_set"],
        "mmrag.index": ["DenseRetriever", "BM25Retriever", "build_lexical_index"],
        "mmrag.rerank": ["get_reranker"],
        "mmrag.enrich": ["get_captioner", "caption_pages"],
        "mmrag.interfaces.fakes": [
            "FakeEmbedder.embed_query",
            "FakeEmbedder.embed_corpus",
            "FakeReranker.rerank",
            "FakeRetriever.search",
        ],
    }
    for module, names in targets.items():
        try:
            mod = importlib.import_module(module)
        except ImportError:
            continue
        for name in names:
            owner: Any = mod
            *path, attr = name.split(".")
            for part in path:
                owner = getattr(owner, part)
            monkeypatch.setattr(owner, attr, boom, raising=False)
    assert score_run(engine, scored["run_id"], n_boot=20) > 0
    assert score_run(engine, scored["run_id"], n_boot=20, policies=("region",), seed=3) > 0


def test_score_package_imports_no_model_code() -> None:
    root = Path(sys.modules["mmrag.score"].__file__ or "").parent
    banned = ("torch", "transformers", "sentence_transformers", "openai", "anthropic", "google")
    banned_internal = ("mmrag.embed", "mmrag.index", "mmrag.rerank", "mmrag.enrich", "mmrag.run")
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                assert name.split(".")[0] not in banned, f"{path.name} imports {name}"
                assert not name.startswith(banned_internal), f"{path.name} imports {name}"


def test_cli_run_and_show(
    engine: Engine,
    scored: dict[str, Any],
    migrated_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MMRAG_DATABASE_URL", migrated_db_url)
    run_id = scored["run_id"]
    empty = runner.invoke(app, ["score", "show", str(run_id)])
    assert empty.exit_code == 1 and "no aggregate metrics" in empty.output
    res = runner.invoke(
        app,
        [
            "score",
            "run",
            str(run_id),
            "--policy",
            "page",
            "--policy",
            "region",
            "--seed",
            "2",
            "--n-boot",
            "50",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "page, region" in res.output
    shown = runner.invoke(app, ["score", "show", str(run_id)])
    assert shown.exit_code == 0, shown.output
    assert "ndcg" in shown.output and "page@1" in shown.output and "region@1" in shown.output
    assert "span@1" not in shown.output
    bad = runner.invoke(app, ["score", "run", str(run_id), "--policy", "nope"])
    assert bad.exit_code != 0
    missing = runner.invoke(app, ["score", "run", "987654321"])
    assert missing.exit_code == 1
