"""Runner end to end on fakes: matrix run, dry-run, resumability, timings, skips."""

from __future__ import annotations

import time
import uuid
from dataclasses import replace
from typing import Any

import pytest
from sqlalchemy import Engine, func, select, text

from mmrag.core.blobstore import BlobStore
from mmrag.db import schema as s
from mmrag.interfaces.fakes import FakeDatasetAdapter
from mmrag.interfaces.protocols import Retriever
from mmrag.interfaces.types import QueryInput, ScoredChunk
from mmrag.run import (
    WarmupError,
    execute,
    load_experiment,
    parse_experiment,
)
from mmrag.run.fake_resolver import FakeResolver
from mmrag.run.inspect import format_run, format_runs, list_runs, show_run
from mmrag.run.plan import format_plan

pytestmark = pytest.mark.integration

N_QUERIES = 12


@pytest.fixture(scope="session")
def blobs(tmp_path_factory: pytest.TempPathFactory) -> BlobStore:
    # Session-wide like the database: tiny_mm is ingested once and its blobs live here
    # (test_run_cli.py uses the same directory). Other test files may have ingested tiny_mm into
    # the shared session DB with their own blob dirs, so pre-fill this store with the tiny_mm page
    # images (content-addressed, so the hashes match whichever ingest created the rows).
    store = BlobStore(tmp_path_factory.getbasetemp() / "run_blobs")
    for row in FakeDatasetAdapter().load("tiny_mm").corpus:
        if row.image is not None:
            store.put_bytes(row.image)
    return store


def db_round_trip_ms(engine: Engine, n: int = 20) -> float:
    with engine.connect() as conn:
        start = time.perf_counter()
        for _ in range(n):
            conn.execute(text("SELECT 1"))
    return (time.perf_counter() - start) / n * 1e3


def single(**over: Any) -> Any:
    """One dense config on a unique chunk set (so tests don't share cached artifacts)."""
    data: dict[str, Any] = {
        "name": "single",
        "datasets": ["tiny_mm"],
        "chunkers": [{"fake_page": {"salt": uuid.uuid4().hex}}],
        "embedders": [{"model": "fake-embedder", "modes": ["text"], "dims": [64]}],
        "retrievers": ["dense"],
        "rerankers": [{"fake-reranker": {}}],
        "latency": {"warmup": 1, "repetitions": 1, "concurrency": 1},
    }
    data.update(over)
    return parse_experiment(data)


def result_rows(engine: Engine, run_id: int) -> list[tuple[Any, ...]]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(
                s.run_result.c.query_id,
                s.run_result.c.stage,
                s.run_result.c.rank,
                s.run_result.c.chunk_id,
                s.run_result.c.score,
            )
            .where(s.run_result.c.run_id == run_id)
            .order_by(
                *[c for c in (s.run_result.c.query_id, s.run_result.c.stage, s.run_result.c.rank)]
            )
        ).all()
    return [tuple(r) for r in rows]


def test_2x2x2_matrix_runs_under_30s_and_records_everything(
    engine: Engine, blobs: BlobStore
) -> None:
    # The 30 s budget assumes a healthy local database (~1 ms per round trip); on a machine
    # under heavy load the wall-clock assertion is meaningless, so only the rest is checked.
    rtt = db_round_trip_ms(engine)
    exp = load_experiment("experiments/tiny_mm_fakes.yaml")
    exp = replace(exp, latency=replace(exp.latency, warmup=3, repetitions=2))
    resolver = FakeResolver()
    start = time.perf_counter()
    summary = execute(exp, engine=engine, blobs=blobs, resolver=resolver)
    elapsed = time.perf_counter() - start
    if rtt <= 5:
        assert elapsed < 30, f"2x2x2 fake matrix took {elapsed:.1f}s (db round trip {rtt:.1f} ms)"
    assert len(summary.plan.specs) == 8 and not summary.failed
    assert [o.status for o in summary.outcomes] == ["complete"] * 8

    # 2 chunkers + 2 native sets + 2 truncated children
    assert resolver.builds.count("chunk_set") <= 2
    assert resolver.score_calls and all(c[1] == (1, 5, 10, 20) for c in resolver.score_calls)

    reranked = [sp for sp in summary.plan.specs if sp.reranker_mode is not None]
    plain = [sp for sp in summary.plan.specs if sp.reranker_mode is None]
    by_hash = {o.run_hash: o for o in summary.outcomes}
    with engine.connect() as conn:
        for sp in reranked + plain:
            run_id = by_hash[sp.run_hash].run_id
            stages = dict(
                conn.execute(
                    select(s.run_timing.c.stage, func.count())
                    .where(s.run_timing.c.run_id == run_id)
                    .group_by(s.run_timing.c.stage)
                ).all()
            )
            expected = ["embed_query", "search", "total"] + (["rerank"] if sp.reranker_mode else [])
            # warm-up queries excluded: exactly queries x repetitions rows per stage
            assert {k: v for k, v in stages.items() if k != "model_load"} == {
                k: N_QUERIES * 2 for k in expected
            }
            assert stages["model_load"] == 1
            counts = dict(
                conn.execute(
                    select(s.run_result.c.stage, func.count())
                    .where(s.run_result.c.run_id == run_id)
                    .group_by(s.run_result.c.stage)
                ).all()
            )
            assert counts["retrieve"] == N_QUERIES * 20
            assert counts.get("rerank", 0) == (N_QUERIES * 20 if sp.reranker_mode else 0)
            run = conn.execute(select(s.run).where(s.run.c.id == run_id)).one()
            assert run.status == "complete" and run.finished_at is not None
            assert (run.warmup_n, run.repetitions, run.concurrency) == (3, 2, 1)
            assert run.code_version and run.hardware_id
            assert run.metadata["final_ks"] == [1, 5, 10, 20]
        n_trunc = conn.execute(
            select(func.count())
            .select_from(s.embedding_set)
            .where(s.embedding_set.c.derivation == "truncated", s.embedding_set.c.dim == 32)
        ).scalar_one()
        assert n_trunc >= 2
    # scoring is told to skip the rerank stage when there is no reranker
    stage_sets = {c[2] for c in resolver.score_calls}
    assert stage_sets == {("retrieve",), ("retrieve", "rerank")}


def test_rank_is_one_based_ids_are_chunk_ids_and_rerank_is_a_permutation(
    engine: Engine, blobs: BlobStore
) -> None:
    summary = execute(single(), engine=engine, blobs=blobs, resolver=FakeResolver())
    run_id = summary.outcomes[0].run_id
    assert run_id is not None
    rows = result_rows(engine, run_id)
    for qid in {r[0] for r in rows}:
        ret = [r for r in rows if r[0] == qid and r[1] == "retrieve"]
        rer = [r for r in rows if r[0] == qid and r[1] == "rerank"]
        assert [r[2] for r in ret] == list(range(1, 21))
        assert sorted(r[3] for r in ret) == sorted(r[3] for r in rer)
        scores = [r[4] for r in ret]
        assert scores == sorted(scores, reverse=True)


def test_dry_run_reports_cache_status_and_does_no_work(engine: Engine, blobs: BlobStore) -> None:
    exp = single(
        retrievers=["dense", "bm25"],
        embedders=[{"model": "fake-embedder", "modes": ["text"], "dims": [64, 32]}],
        rerankers=["none"],
    )
    resolver = FakeResolver()
    with engine.connect() as conn:
        before = conn.execute(select(func.count()).select_from(s.run)).scalar_one()
    summary = execute(exp, engine=engine, blobs=blobs, dry_run=True, resolver=resolver)
    plan = summary.plan
    assert summary.dry_run and not summary.outcomes and not resolver.builds
    assert len(plan.specs) == 3  # dense 64, dense 32 (truncated), bm25
    kinds = sorted(a.kind for a in plan.artifacts)
    assert kinds == ["chunk_set", "embedding_set", "embedding_set", "lexical_index"]
    assert not any(a.cached for a in plan.artifacts if a.kind != "chunk_set")
    assert set(plan.run_status.values()) == {"new"}
    text = format_plan(plan)
    assert "3 configs" in text and "to build" in text

    execute(exp, engine=engine, blobs=blobs, resolver=resolver)
    after = execute(exp, engine=engine, blobs=blobs, dry_run=True, resolver=FakeResolver()).plan
    assert all(a.cached for a in after.artifacts)
    assert set(after.run_status.values()) == {"complete"}
    with engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(s.run)).scalar_one() == before + 3


def test_dry_run_with_dataset_not_ingested_marks_everything_missing(
    engine: Engine, blobs: BlobStore
) -> None:
    exp = single(datasets=["not_ingested"], rerankers=["none"])
    resolver = FakeResolver()
    summary = execute(exp, engine=engine, blobs=blobs, dry_run=True, resolver=resolver)
    assert not any(a.cached for a in summary.plan.artifacts)
    assert not resolver.builds


def test_completed_runs_are_skipped_on_rerun(engine: Engine, blobs: BlobStore) -> None:
    exp = single()
    first = execute(exp, engine=engine, blobs=blobs, resolver=FakeResolver())
    resolver = FakeResolver()
    second = execute(exp, engine=engine, blobs=blobs, resolver=resolver)
    assert first.outcomes[0].status == "complete"
    assert second.outcomes[0].status == "already_complete"
    assert second.outcomes[0].run_id == first.outcomes[0].run_id
    assert not resolver.builds and not resolver.score_calls


def test_interrupted_run_resumes_and_matches_uninterrupted(
    engine: Engine, blobs: BlobStore
) -> None:
    salt = uuid.uuid4().hex
    chunkers = [{"fake_page": {"salt": salt}}]
    # Reference: same pipeline, different warm-up so it is a distinct run (identical results).
    ref = execute(
        single(chunkers=chunkers, latency={"warmup": 2, "repetitions": 1}),
        engine=engine,
        blobs=blobs,
        resolver=FakeResolver(),
    )
    ref_id = ref.outcomes[0].run_id
    assert ref_id is not None

    calls = 0

    def boom() -> None:
        nonlocal calls
        calls += 1
        if calls == 1 + 5 + 1:  # warm-up (1) + 5 queries done, the 6th query dies
            raise RuntimeError("injected failure")

    exp = single(chunkers=chunkers)
    failed = execute(exp, engine=engine, blobs=blobs, resolver=FakeResolver(on_rerank=boom))
    out = failed.outcomes[0]
    assert out.status == "failed" and "injected failure" in (out.reason or "")
    run_id = out.run_id
    assert run_id is not None
    with engine.connect() as conn:
        assert conn.execute(select(s.run.c.status).where(s.run.c.id == run_id)).scalar_one() == (
            "failed"
        )
        done = conn.execute(
            select(func.count(func.distinct(s.run_result.c.query_id))).where(
                s.run_result.c.run_id == run_id
            )
        ).scalar_one()
    assert done == 5

    resolver = FakeResolver()
    resumed = execute(exp, engine=engine, blobs=blobs, resolver=resolver)
    out2 = resumed.outcomes[0]
    assert out2.status == "complete" and out2.resumed and out2.run_id == run_id
    assert out2.queries_executed == N_QUERIES - 5
    assert result_rows(engine, run_id) == result_rows(engine, ref_id)
    with engine.connect() as conn:
        n_total = conn.execute(
            select(func.count())
            .select_from(s.run_timing)
            .where(s.run_timing.c.run_id == run_id, s.run_timing.c.stage == "total")
        ).scalar_one()
        n_load = conn.execute(
            select(func.count())
            .select_from(s.run_timing)
            .where(s.run_timing.c.run_id == run_id, s.run_timing.c.stage == "model_load")
        ).scalar_one()
    assert n_total == N_QUERIES and n_load == 1
    assert resolver.score_calls == [(run_id, (1, 5, 10, 20), ("retrieve", "rerank"))]


def test_keyboard_interrupt_marks_run_cancelled_then_resumes(
    engine: Engine, blobs: BlobStore
) -> None:
    exp = single()
    calls = 0

    def stop() -> None:
        nonlocal calls
        calls += 1
        if calls == 4:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        execute(exp, engine=engine, blobs=blobs, resolver=FakeResolver(on_rerank=stop))
    runs = [r for r in list_runs(engine) if r.status == "cancelled"]
    assert runs and runs[-1].n_queries == 2
    resumed = execute(exp, engine=engine, blobs=blobs, resolver=FakeResolver())
    assert resumed.outcomes[0].status == "complete" and resumed.outcomes[0].resumed


def test_warmup_must_cover_the_reranker_shape(engine: Engine, blobs: BlobStore) -> None:
    class ShortFirstCall(FakeResolver):
        def make_retriever(self, engine: Engine, **kw: Any) -> Retriever:
            inner = super().make_retriever(engine, **kw)
            calls: list[int] = []

            class Short:
                name, version, params = "short", "1", {}

                def search(self, query: QueryInput, k: int) -> list[ScoredChunk]:
                    calls.append(1)
                    return inner.search(query, k - 5 if len(calls) == 1 else k)

            return Short()

    out = execute(single(), engine=engine, blobs=blobs, resolver=ShortFirstCall()).outcomes[0]
    assert out.status == "failed" and "warm-up covered" in (out.reason or "")
    assert WarmupError.__name__ in (out.reason or "")


def test_zero_warmup_is_allowed_and_not_asserted(engine: Engine, blobs: BlobStore) -> None:
    out = execute(
        single(latency={"warmup": 0, "repetitions": 1}),
        engine=engine,
        blobs=blobs,
        resolver=FakeResolver(),
    ).outcomes[0]
    assert out.status == "complete"


def test_concurrency_matches_serial_results(engine: Engine, blobs: BlobStore) -> None:
    salt = uuid.uuid4().hex
    chunkers = [{"fake_page": {"salt": salt}}]
    serial = execute(
        single(chunkers=chunkers), engine=engine, blobs=blobs, resolver=FakeResolver()
    ).outcomes[0]
    par = execute(
        single(chunkers=chunkers, latency={"warmup": 1, "repetitions": 1, "concurrency": 3}),
        engine=engine,
        blobs=blobs,
        resolver=FakeResolver(),
    ).outcomes[0]
    assert serial.run_id and par.run_id and serial.run_id != par.run_id
    assert result_rows(engine, serial.run_id) == result_rows(engine, par.run_id)


def test_captions_and_bm25_configs(engine: Engine, blobs: BlobStore) -> None:
    exp = single(
        captions={"kind": "fake", "prompt_version": "v1"},
        embedders=[{"model": "fake-embedder", "modes": ["caption", "text+caption"]}],
        retrievers=["dense", {"bm25": {"modes": ["text", "text+caption"]}}],
        rerankers=[{"fake-reranker": {"input_modes": ["text+caption"]}}],
    )
    resolver = FakeResolver()
    summary = execute(exp, engine=engine, blobs=blobs, resolver=resolver)
    assert len(summary.outcomes) == 4 and not summary.failed
    assert "enrichment" in resolver.builds and "lexical_index" in resolver.builds
    again = execute(exp, engine=engine, blobs=blobs, dry_run=True, resolver=FakeResolver()).plan
    assert all(a.cached for a in again.artifacts)


def test_skipped_configs_are_reported_and_not_run(
    engine: Engine, blobs: BlobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    exp = single(
        embedders=[
            {"model": "fake-embedder", "modes": ["text", "image"]},
            {"model": "openai-te3-small", "modes": ["text"]},
        ],
        rerankers=["none"],
    )
    resolver = FakeResolver(unsupported={("fake-embedder", "image"): "image mode unsupported"})
    summary = execute(exp, engine=engine, blobs=blobs, resolver=resolver)
    reasons = sorted(sp.skip_reason or "" for sp in summary.plan.skipped)
    assert len(reasons) == 2
    assert "image mode unsupported" in reasons[0] + reasons[1]
    assert any("OPENAI_API_KEY" in r for r in reasons)
    assert len(summary.outcomes) == 1 and summary.outcomes[0].status == "complete"
    assert "skipped configs" in format_plan(summary.plan)


def test_runs_list_and_show(engine: Engine, blobs: BlobStore) -> None:
    out = execute(single(), engine=engine, blobs=blobs, resolver=FakeResolver()).outcomes[0]
    assert out.run_id is not None
    rows = {r.id: r for r in list_runs(engine)}
    row = rows[out.run_id]
    assert row.status == "complete" and row.n_queries == N_QUERIES
    assert "fake_page" in row.config and "fake-embedder" in row.config
    assert str(out.run_id) in format_runs([row])
    detail = show_run(engine, out.run_id)
    assert detail is not None
    assert [t.stage for t in detail.timings] == ["embed_query", "search", "rerank", "total"]
    assert detail.model_load_ms is not None and detail.n_results["retrieve"] == N_QUERIES * 20
    text = format_run(detail)
    assert "p95" in text and "model_load" in text
    assert show_run(engine, 10**9) is None


def test_sampled_run_evaluates_only_its_sample(engine: Engine, blobs: BlobStore) -> None:
    exp = single(queries={"sample": 4, "seed": 0})
    out = execute(exp, engine=engine, blobs=blobs, resolver=FakeResolver()).outcomes[0]
    assert out.status == "complete" and out.run_id is not None
    with engine.connect() as conn:
        meta = conn.execute(select(s.run.c.metadata).where(s.run.c.id == out.run_id)).scalar_one()
        ran = set(
            conn.execute(
                select(s.query.c.external_id)
                .join(s.run_result, s.run_result.c.query_id == s.query.c.id)
                .where(s.run_result.c.run_id == out.run_id)
            ).scalars()
        )
    assert meta["queries"] == {"sample": 4, "seed": 0}
    assert len(ran) == 4
    full = execute(single(), engine=engine, blobs=blobs, resolver=FakeResolver()).outcomes[0]
    assert full.run_id != out.run_id


def test_compare_runs_identical_and_sampled(engine: Engine, blobs: BlobStore) -> None:
    from mmrag.run.inspect import compare_runs, format_comparison

    salt = uuid.uuid4().hex
    chunkers = [{"fake_page": {"salt": salt}}]
    full = execute(single(chunkers=chunkers), engine=engine, blobs=blobs, resolver=FakeResolver())
    part = execute(
        single(chunkers=chunkers, queries={"sample": 4}),
        engine=engine,
        blobs=blobs,
        resolver=FakeResolver(),
    )
    a, b = full.outcomes[0].run_id, part.outcomes[0].run_id
    assert a is not None and b is not None
    same = compare_runs(engine, a, a)
    assert same.jaccard_min == 1.0 and same.max_metric_diff == 0.0 and same.n_queries == N_QUERIES
    sub = compare_runs(engine, a, b)
    assert sub.n_queries == 4 and sub.n_only_a == N_QUERIES - 4 and sub.n_only_b == 0
    assert sub.jaccard_min == 1.0  # deterministic fakes: shared queries rank identically
    assert "jaccard@10" in format_comparison(sub)


def test_models_are_released_when_the_next_config_does_not_use_them(
    engine: Engine, blobs: BlobStore
) -> None:
    salt = uuid.uuid4().hex
    exp = parse_experiment(
        {
            "name": "release",
            "datasets": ["tiny_mm"],
            "chunkers": [{"fake_page": {"salt": salt}}],
            "embedders": [{"model": "fake-embedder", "modes": ["text"], "dims": [64]}],
            "retrievers": ["dense", "bm25"],
            "rerankers": ["none", "fake-reranker"],
            "latency": {"warmup": 1, "repetitions": 1},
        }
    )
    resolver = FakeResolver()
    summary = execute(exp, engine=engine, blobs=blobs, resolver=resolver)
    assert not summary.failed
    # dense/none, dense/fake-reranker, bm25/none, bm25/fake-reranker: the embedder is freed once
    # the bm25 configs start and the reranker when a config without one follows it.
    assert True in resolver.releases and False in resolver.releases


def test_named_query_set_is_scored_instead_of_the_benchmark_set(
    engine: Engine, blobs: BlobStore
) -> None:
    from mmrag.annotate.store import Evidence, QueryIn, add_query, create_query_set, set_evidence

    execute(single(), engine=engine, blobs=blobs, resolver=FakeResolver())  # tiny_mm ingested
    with engine.connect() as conn:
        ds_id = (
            conn.execute(
                select(s.dataset.c.id).where(s.dataset.c.slug == "tiny_mm").order_by(s.dataset.c.id)
            )
            .scalars()
            .first()
        )
        page = conn.execute(
            select(s.document.c.external_id, s.page.c.page_no)
            .select_from(s.page.join(s.document))
            .where(s.document.c.dataset_id == ds_id)
            .order_by(s.page.c.id)
        ).first()
    assert ds_id is not None and page is not None
    slug = f"hand-{uuid.uuid4().hex[:6]}"
    qs_id = create_query_set(engine, "tiny_mm", slug)
    qids = [add_query(engine, qs_id, QueryIn(t)) for t in ("first hand query", "second one")]
    set_evidence(
        engine, qids[0], [Evidence(page.external_id, page.page_no, grade=2)], annotator="t"
    )

    out = execute(
        single(query_set=slug), engine=engine, blobs=blobs, resolver=FakeResolver()
    ).outcomes[0]
    assert out.status == "complete" and out.run_id is not None
    with engine.connect() as conn:
        run = conn.execute(select(s.run).where(s.run.c.id == out.run_id)).one()
        ran = set(
            conn.execute(
                select(s.run_result.c.query_id).where(s.run_result.c.run_id == out.run_id)
            ).scalars()
        )
    assert run.query_set_id == qs_id and ran == set(qids)
    assert run.metadata["query_set"] == slug and run.metadata["axes"]["query_set"] == slug

    with pytest.raises(LookupError, match="no query set 'nope'"):
        execute(single(query_set="nope"), engine=engine, blobs=blobs, dry_run=True,
                resolver=FakeResolver())  # fmt: skip
