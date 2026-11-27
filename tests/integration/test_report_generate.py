"""Results report on the fake tiny_mm runs: golden structure (headings, tables, charts)."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mmrag.cli.main import app
from mmrag.export import export_bundle, open_bundle
from mmrag.export.report import (
    ReportOptions,
    load_from_bundle,
    load_from_db,
    render_report,
    skipped_from_experiment,
)
from mmrag.run.fake_resolver import FakeResolver
from tests.integration.test_export_env import EXPERIMENT, Env, build_env

pytestmark = pytest.mark.integration

runner = CliRunner()
OPTIONS = ReportOptions(focus_embedder="fake-embedder")
HEADINGS = [
    "# Results report: export-roundtrip",
    "## Headline: nDCG@10 per dataset and pipeline",
    "## Native image vs OCR text vs caption (fake-embedder)",
    "## MRL dimension curve (fake-embedder)",
    "## Reranker lift",
    "## Latency",
    "## Breakdown by query type",
    "## Skipped configs",
    "## Provenance",
]


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Env]:
    yield from build_env(tmp_path_factory)


def sections(markdown: str) -> dict[str, str]:
    parts = re.split(r"^(?=## |# )", markdown, flags=re.M)
    return {p.splitlines()[0]: p for p in parts if p.strip()}


def table_rows(section: str) -> list[list[str]]:
    rows = [
        [c.strip() for c in line.strip().strip("|").split(" | ")]
        for line in section.splitlines()
        if line.startswith("|")
    ]
    return [r for r in rows if not set(r[0]) <= {"-", ":"}]


@pytest.fixture(scope="module")
def markdown(env: Env) -> str:
    return render_report(load_from_db(env.engine, experiment=EXPERIMENT), OPTIONS)


def test_sections_appear_in_order(markdown: str) -> None:
    positions = [markdown.index(h) for h in HEADINGS]
    assert positions == sorted(positions)


def test_headline_table_has_a_row_per_run_with_ci(markdown: str, env: Env) -> None:
    section = sections(markdown)[HEADINGS[1]]
    assert "### tiny_mm" in section
    rows = table_rows(section)
    header, body = rows[0], rows[1:]
    assert header[:2] == ["Pipeline", "nDCG@10 [95% CI]"]
    assert "Recall@Budget" in header and "MRR" in header and "Evidence Recall@10" in header
    assert header[-2:] == ["Queries", "Run"]
    assert all(r[-2].isdigit() and int(r[-2]) > 0 for r in body)
    assert len(body) == len(env.run_ids)
    assert all(re.search(r"\d\.\d{3} \[\d\.\d{3}, \d\.\d{3}\]", r[1]) for r in body)
    values = [float(r[1].split()[0]) for r in body]
    assert values == sorted(values, reverse=True)
    assert any("fake-reranker" in r[0] for r in body) and any("bm25" in r[0] for r in body)


def test_modality_comparison_marks_missing_caption_runs_pending(markdown: str) -> None:
    rows = table_rows(sections(markdown)[HEADINGS[2]])
    assert rows[0] == ["Dataset", "Chunker", "Dim", "Native image", "OCR text", "Caption"]
    body = rows[1:]
    assert {r[3] for r in body} == {"n/a"}  # no image-mode runs in this experiment
    assert all(r[5] == "pending" for r in body)
    assert all(re.match(r"\d\.\d{3} \[", r[4]) for r in body)
    assert {r[2] for r in body} == {"64", "32"}


def test_mrl_section_has_tables_and_mermaid_charts(markdown: str) -> None:
    section = sections(markdown)[HEADINGS[3]]
    assert "### tiny_mm / fake_page / text" in section
    assert section.count("```mermaid") == 4  # quality + latency for each of the 2 chunkers
    assert "xychart-beta" in section and "x-axis [32, 64]" in section
    rows = table_rows(section)
    dims = [r[0] for r in rows if r[0].isdigit()]
    assert dims == ["64", "32", "64", "32"]
    derivations = {r[1] for r in rows if r[0].isdigit()}
    assert derivations == {"inferred", "truncated"}
    assert all(r[3] != "n/a" for r in rows if r[0].isdigit())  # search p50 present


def test_reranker_lift_rows_have_ci_and_p_value(markdown: str) -> None:
    rows = table_rows(sections(markdown)[HEADINGS[4]])
    assert rows[0][:3] == ["Dataset", "Reranker", "First stage"]
    body = rows[1:]
    assert len(body) == 6  # every config with the fake reranker
    for r in body:
        assert r[1].startswith("fake-reranker")
        assert re.match(r"-?\d\.\d{3} \[-?\d\.\d{3}, -?\d\.\d{3}\]", r[5])
        assert re.match(r"\d\.\d{4}", r[6])
        assert r[8].isdigit()
    assert rows[0][-1] == "Queries"


def test_latency_tables_are_labelled_by_execution_and_hardware(markdown: str) -> None:
    section = sections(markdown)[HEADINGS[5]]
    assert re.search(r"### LOCAL on .+ \(`[0-9a-f]{12}`\)", section)
    header = table_rows(section)[0]
    for stage in ("embed_query", "search", "rerank", "total"):
        assert f"{stage} p50 / p95" in header
    assert "Model load (ms)" in header
    body = table_rows(section)[1:]
    assert all(
        re.match(r"\d+\.\d{2} / \d+\.\d{2}", r[header.index("total p50 / p95")]) for r in body
    )
    assert all(r[header.index("Model load (ms)")] != "-" for r in body)
    reranked = [r for r in body if "fake-reranker" in r[1]]
    assert all(r[header.index("rerank p50 / p95")] != "-" for r in reranked)


def test_query_type_breakdown_lists_tags_with_counts(markdown: str) -> None:
    rows = table_rows(sections(markdown)[HEADINGS[6]])
    assert rows[0] == ["Pipeline", "All", "extractive", "open-ended"]
    assert len(rows) == 1 + 5  # top five pipelines of the dataset
    assert all(re.search(r"\(n=\d+\)", r[2]) for r in rows[1:])


def test_skipped_and_provenance_sections(markdown: str, env: Env, tmp_path: Path) -> None:
    assert "--plan" in sections(markdown)[HEADINGS[7]]
    prov = sections(markdown)[HEADINGS[8]]
    assert "Code version" in prov and "bundle" not in prov.splitlines()[2]
    rows = table_rows(prov)
    assert any(r[0] == "tiny_mm" and r[1].strip("`") for r in rows)  # dataset revision
    assert any(r[0] == "fake-embedder" for r in rows)  # model
    assert any(r[0].startswith("`") and r[4].startswith(("cpu", "mps", "cuda")) for r in rows)

    plan = tmp_path / "plan.yaml"
    plan.write_text(
        "name: skip-demo\ndatasets: [tiny_mm]\nchunkers: [fake_page]\n"
        "embedders:\n  - {model: fake-embedder, modes: [text, image], dims: [64]}\n"
        "retrievers: [dense]\nrerankers: [none]\n"
    )
    skipped = skipped_from_experiment(
        plan,
        engine=env.engine,
        blobs=env.blobs,
        resolver=FakeResolver(unsupported={("fake-embedder", "image"): "image input unsupported"}),
    )
    assert [s.reason for s in skipped] == ["image input unsupported"]
    data = load_from_db(env.engine, experiment=EXPERIMENT)
    data.skipped, data.plan_given = skipped, True
    section = sections(render_report(data, OPTIONS))[HEADINGS[7]]
    assert "image input unsupported" in section and "fake_page" in section


def test_bundle_report_matches_database_report(env: Env, tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    export_bundle(env.engine, out, experiment=EXPERIMENT)
    with open_bundle(out) as bundle:
        from_bundle = render_report(load_from_bundle(bundle), OPTIONS)
    from_db = render_report(load_from_db(env.engine, experiment=EXPERIMENT), OPTIONS)
    a, b = sections(from_bundle), sections(from_db)
    for heading in HEADINGS[1:7]:
        assert a[heading] == b[heading], heading


def test_cli_report_from_database_and_bundle(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MMRAG_DATABASE_URL", env.url)
    out = tmp_path / "reports" / "x.md"
    res = runner.invoke(
        app,
        ["report", "--experiment", EXPERIMENT, "--out", str(out), "--embedder", "fake-embedder"],
    )
    assert res.exit_code == 0, res.output
    text = out.read_text()
    assert all(h in text for h in HEADINGS)

    bundle = tmp_path / "b"
    export_bundle(env.engine, bundle, experiment=EXPERIMENT)
    out2 = tmp_path / "from_bundle.md"
    res = runner.invoke(
        app,
        ["report", "--bundle", str(bundle), "--out", str(out2), "--embedder", "fake-embedder"],
    )
    assert res.exit_code == 0, res.output
    assert all(h in out2.read_text() for h in HEADINGS[1:])

    bad = runner.invoke(app, ["report", "--out", str(tmp_path / "n.md")])
    assert bad.exit_code != 0
    missing = runner.invoke(
        app, ["report", "--experiment", "no-such-experiment", "--out", str(tmp_path / "m.md")]
    )
    assert missing.exit_code == 1 and "no complete runs" in missing.output
