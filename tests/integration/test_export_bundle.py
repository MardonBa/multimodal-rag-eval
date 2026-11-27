"""Run bundle round trip on tiny_mm with the fake pipeline: export, validate, tamper."""

from __future__ import annotations

import json
import shutil
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from mmrag.cli.main import app
from mmrag.export import export_bundle, validate_bundle
from mmrag.export.collect import ExportError
from mmrag.export.gold import gold_from_db, gold_from_source
from mmrag.export.reader import open_bundle
from mmrag.export.schema import MANIFEST, METRICS, PARQUET_FILES, RESULTS
from mmrag.export.writer import sha256_file
from mmrag.run import execute, parse_experiment
from mmrag.run.fake_resolver import FakeResolver
from mmrag.score import score_run
from tests.integration.test_export_env import EXPERIMENT, Env, build_env

pytestmark = pytest.mark.integration

runner = CliRunner()


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Env]:
    yield from build_env(tmp_path_factory)


@pytest.fixture(scope="module")
def bundle_dir(env: Env) -> Path:
    report = export_bundle(env.engine, env.out, experiment=EXPERIMENT)
    assert report.path == env.out and len(report.run_ids) == len(env.run_ids)
    return env.out


def copy_bundle(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def rewrite(path: Path, name: str, table: pa.Table, *, rehash: bool) -> None:
    """Replace a Parquet file; with `rehash` also fix its manifest hash."""
    pq.write_table(table, path / name)
    if rehash:
        manifest = json.loads((path / MANIFEST).read_text())
        manifest["files"][name] = sha256_file(path / name)
        (path / MANIFEST).write_text(json.dumps(manifest))


def set_cell(table: pa.Table, column: str, row: int, value: Any) -> pa.Table:
    values = table.column(column).to_pylist()
    values[row] = value
    index = table.schema.get_field_index(column)
    return table.set_column(
        index, table.schema.field(column), pa.array(values, table.schema.field(column).type)
    )


def test_bundle_has_every_file_and_a_complete_manifest(bundle_dir: Path, env: Env) -> None:
    for name in (MANIFEST, *PARQUET_FILES):
        assert (bundle_dir / name).is_file(), name
    manifest = json.loads((bundle_dir / MANIFEST).read_text())
    assert manifest["bundle_version"] == 1 and manifest["contract_version"] == 1
    assert manifest["code_version"]["string"] and manifest["created_at"]
    assert set(manifest["files"]) == set(PARQUET_FILES)
    assert all(manifest["files"][n] == sha256_file(bundle_dir / n) for n in PARQUET_FILES)
    [dataset] = manifest["datasets"]
    assert dataset["slug"] == "tiny_mm" and dataset["version"] and dataset["loader"] == "contract"
    assert dataset["query_sets"][0]["n_queries"] == 12
    assert {m["slug"] for m in manifest["models"]} == {"fake-embedder", "fake-reranker"}
    assert manifest["hardware"] and manifest["hardware"][0]["fingerprint_hash"]
    hashes = manifest["config_hashes"]
    assert len(hashes["run"]) == len(env.run_ids)
    assert len(hashes["chunk_set"]) == 2 and hashes["pipeline_config"] and hashes["embedding_set"]
    truncated = [e for e in hashes["embedding_set"] if e["derivation"] == "truncated"]
    assert truncated and all(e["parent_hash"] for e in truncated)


def test_results_are_self_sufficient_for_rescoring(bundle_dir: Path) -> None:
    results = pq.read_table(bundle_dir / RESULTS).to_pylist()
    assert results
    first = results[0]
    assert (
        first["query_external_id"]
        and first["chunk_key"]
        and first["stage"] in {"retrieve", "rerank"}
    )
    assert first["chunk_modality"] in {"text", "image", "mixed"}
    assert first["chunk_spans"], "locator spans must travel with the result"
    span = first["chunk_spans"][0]
    assert span["document"] and span["page_no"] >= 1
    assert {"retrieve", "rerank"} == {r["stage"] for r in results}
    assert any(r["chunk_token_count"] for r in results)
    pages = pq.read_table(bundle_dir / "pages.parquet").to_pylist()
    assert {"corpus_id", "document_external_id", "page_no", "width_px", "height_px"} <= set(
        pages[0]
    )


def test_valid_bundle_passes_with_gold_from_db(bundle_dir: Path, env: Env) -> None:
    report = validate_bundle(bundle_dir, gold="db", engine=env.engine)
    assert report.ok, report.format()
    assert report.n_metrics_checked > 1000
    assert "metric recompute (gold: db)" in report.checks[-1]


def test_valid_bundle_passes_with_gold_rebuilt_from_the_source_revision(
    bundle_dir: Path, env: Env
) -> None:
    report = validate_bundle(bundle_dir, gold="source")
    assert report.ok, report.format()
    assert report.n_metrics_checked > 1000


def test_source_gold_equals_database_gold(bundle_dir: Path, env: Env) -> None:
    with open_bundle(bundle_dir) as bundle:
        manifest = bundle.manifest()
        pages = bundle.table("pages.parquet").to_pylist()
    dataset = manifest["datasets"][0]
    query_set = dataset["query_sets"][0]
    from_db = gold_from_db(
        env.engine, dataset["slug"], dataset["version"], query_set["slug"], dataset["version"]
    )
    from_source = gold_from_source(dataset, query_set, pages)
    assert from_source.query_ids == from_db.query_ids
    assert {k: list(v) for k, v in from_source.items.items()} == {
        k: list(v) for k, v in from_db.items.items()
    }


def test_zip_bundle_validates(env: Env, tmp_path: Path) -> None:
    report = export_bundle(env.engine, tmp_path / "zipped", run_ids=env.run_ids[:2], as_zip=True)
    assert report.path == tmp_path / "zipped.zip"
    with zipfile.ZipFile(report.path) as zf:
        assert set(zf.namelist()) == {MANIFEST, *PARQUET_FILES}
    result = validate_bundle(report.path, gold="db", engine=env.engine)
    assert result.ok, result.format()


def test_tampered_result_row_is_reported_clearly(
    bundle_dir: Path, env: Env, tmp_path: Path
) -> None:
    # Move every span of one run to a page that does not exist. With the manifest hash fixed up
    # only the recompute can notice that the stored metrics no longer follow from the results.
    tampered = copy_bundle(bundle_dir, tmp_path / "tampered")
    table = pq.read_table(tampered / RESULTS)
    run_ids = table.column("run_id").to_pylist()
    spans = table.column("chunk_spans").to_pylist()
    victim = run_ids[0]
    moved = [
        [{**sp, "page_no": sp["page_no"] + 7} for sp in s] if rid == victim else s
        for rid, s in zip(run_ids, spans, strict=True)
    ]
    column = table.schema.field("chunk_spans")
    broken = table.set_column(
        table.schema.get_field_index("chunk_spans"), column, pa.array(moved, column.type)
    )
    rewrite(tampered, RESULTS, broken, rehash=False)
    plain = validate_bundle(tampered, gold="db", engine=env.engine)
    assert not plain.ok
    assert any("results.parquet was modified" in str(p) for p in plain.problems)

    rewrite(tampered, RESULTS, broken, rehash=True)
    deep = validate_bundle(tampered, gold="db", engine=env.engine)
    assert not deep.ok
    messages = [str(p) for p in deep.problems]
    assert any(f"run {victim}:" in m and "bundle has" in m and "recomputed" in m for m in messages)


def test_tampered_metric_is_reported_with_both_values(
    bundle_dir: Path, env: Env, tmp_path: Path
) -> None:
    tampered = copy_bundle(bundle_dir, tmp_path / "metric")
    table = pq.read_table(tampered / METRICS)
    rows = table.to_pylist()
    idx = next(
        i
        for i, r in enumerate(rows)
        if r["metric"] == "ndcg"
        and r["k"] == 10
        and r["query_external_id"] is None
        and r["tag"] is None
    )
    original = rows[idx]["value"]
    rewrite(tampered, METRICS, set_cell(table, "value", idx, original + 1e-12), rehash=True)
    report = validate_bundle(tampered, gold="db", engine=env.engine)
    assert not report.ok
    [problem] = [p for p in report.problems if "ndcg@10" in str(p)]
    assert repr(original + 1e-12) in str(problem) and repr(original) in str(problem)


def test_tampered_ci_is_reported(bundle_dir: Path, env: Env, tmp_path: Path) -> None:
    tampered = copy_bundle(bundle_dir, tmp_path / "ci")
    table = pq.read_table(tampered / METRICS)
    rows = table.to_pylist()
    idx = next(i for i, r in enumerate(rows) if r["ci_low"] is not None)
    rewrite(
        tampered, METRICS, set_cell(table, "ci_low", idx, rows[idx]["ci_low"] - 0.01), rehash=True
    )
    report = validate_bundle(tampered, gold="db", engine=env.engine)
    assert any("ci_low" in str(p) for p in report.problems)


def test_manifest_and_config_inconsistencies_are_reported(
    bundle_dir: Path, env: Env, tmp_path: Path
) -> None:
    broken = copy_bundle(bundle_dir, tmp_path / "manifest")
    manifest = json.loads((broken / MANIFEST).read_text())
    manifest["config_hashes"]["chunk_set"].pop()
    manifest["bundle_version"] = 2
    (broken / MANIFEST).write_text(json.dumps(manifest))
    report = validate_bundle(broken, gold="db", engine=env.engine)
    messages = " | ".join(str(p) for p in report.problems)
    assert "unsupported bundle_version" in messages
    assert "manifest chunk_set hashes differ" in messages


def test_missing_file_and_schema_drift_are_reported(
    bundle_dir: Path, env: Env, tmp_path: Path
) -> None:
    broken = copy_bundle(bundle_dir, tmp_path / "files")
    (broken / "timings.parquet").unlink()
    runs = pq.read_table(broken / "runs.parquet").drop_columns(["notes"])
    rewrite(broken, "runs.parquet", runs, rehash=True)
    report = validate_bundle(broken, gold="db", engine=env.engine)
    messages = " | ".join(str(p) for p in report.problems)
    assert "timings.parquet is missing" in messages
    assert "runs.parquet does not match" in messages and "notes" in messages


def test_wrong_gold_query_set_is_flagged(bundle_dir: Path, env: Env, tmp_path: Path) -> None:
    broken = copy_bundle(bundle_dir, tmp_path / "queries")
    queries = pq.read_table(broken / "queries.parquet")
    rewrite(broken, "queries.parquet", queries.slice(1), rehash=True)
    report = validate_bundle(broken, gold="db", engine=env.engine)
    assert any("gold query set differs" in str(p) for p in report.problems)


def test_not_a_bundle_fails_cleanly(tmp_path: Path, env: Env) -> None:
    (tmp_path / "empty").mkdir()
    assert not validate_bundle(tmp_path / "empty", gold="db", engine=env.engine).ok
    assert not validate_bundle(tmp_path / "missing", gold="db", engine=env.engine).ok


def test_export_rejects_unknown_runs_and_empty_experiments(env: Env, tmp_path: Path) -> None:
    with pytest.raises(ExportError, match="unknown run ids"):
        export_bundle(env.engine, tmp_path / "x", run_ids=[10**9])
    with pytest.raises(ExportError, match="no complete runs"):
        export_bundle(env.engine, tmp_path / "y", experiment="does-not-exist")
    with pytest.raises(ExportError, match="either run ids or an experiment"):
        export_bundle(env.engine, tmp_path / "z")


def test_cli_export_and_validate(env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MMRAG_DATABASE_URL", env.url)
    out = tmp_path / "cli_bundle"
    res = runner.invoke(app, ["export", "--run", str(env.run_ids[0]), "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert (out / MANIFEST).is_file() and "exported 1 run" in res.output
    ok = runner.invoke(app, ["bundle", "validate", str(out)])
    assert ok.exit_code == 0 and "bundle is valid" in ok.output, ok.output
    src = runner.invoke(app, ["bundle", "validate", str(out), "--gold", "source"])
    assert src.exit_code == 0, src.output

    table = pq.read_table(out / METRICS)
    rewrite(out, METRICS, set_cell(table, "value", 0, 0.123456789), rehash=True)
    bad = runner.invoke(app, ["bundle", "validate", str(out)])
    assert bad.exit_code == 1 and "INVALID" in bad.output

    by_name = runner.invoke(
        app, ["export", "--experiment", EXPERIMENT, "--out", str(tmp_path / "all"), "--zip"]
    )
    assert by_name.exit_code == 0 and (tmp_path / "all.zip").is_file(), by_name.output
    again = runner.invoke(
        app, ["export", "--experiment", EXPERIMENT, "--out", str(tmp_path / "all"), "--zip"]
    )
    assert again.exit_code == 1 and "already exists" in again.output


def test_sampled_run_bundle_rescores_on_the_sample_only(env: Env, tmp_path: Path) -> None:
    exp = parse_experiment(
        {
            "name": "export-sampled",
            "datasets": ["tiny_mm"],
            "chunkers": ["fake_page"],
            "embedders": [{"model": "fake-embedder", "modes": ["text"], "dims": [64]}],
            "retrievers": ["dense"],
            "rerankers": ["fake-reranker"],
            "latency": {"warmup": 1, "repetitions": 1},
            "queries": {"sample": 5, "seed": 1},
        }
    )
    summary = execute(exp, engine=env.engine, blobs=env.blobs, resolver=FakeResolver())
    run_ids = [o.run_id for o in summary.outcomes if o.run_id is not None]
    assert len(run_ids) == 1
    score_run(env.engine, run_ids[0], n_boot=100)
    out = tmp_path / "sampled"
    export_bundle(env.engine, out, run_ids=run_ids)
    report = validate_bundle(out, gold="db", engine=env.engine)
    assert report.ok, report.format()
    assert report.n_metrics_checked > 0


def test_last_place_float_differences_are_reported_not_failed(
    bundle_dir: Path, env: Env, tmp_path: Path
) -> None:
    # Bundles recomputed on another platform can differ in the last bit of a float sum.
    import math

    tampered = copy_bundle(bundle_dir, tmp_path / "ulp")
    table = pq.read_table(tampered / METRICS)
    rows = table.to_pylist()
    idx = next(i for i, r in enumerate(rows) if r["ci_high"] is not None and r["ci_high"] > 0)
    nudged = math.nextafter(rows[idx]["ci_high"], math.inf)
    rewrite(tampered, METRICS, set_cell(table, "ci_high", idx, nudged), rehash=True)
    report = validate_bundle(tampered, gold="db", engine=env.engine)
    assert report.ok, report.format()
    assert report.n_rounding == 1
    assert "1 equal only up to float rounding" in report.format()
    clean = validate_bundle(bundle_dir, gold="db", engine=env.engine)
    assert clean.n_rounding == 0 and "all bit-identical" in clean.format()
