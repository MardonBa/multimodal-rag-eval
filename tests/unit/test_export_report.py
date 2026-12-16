"""Report rendering on hand-made inputs: edge cases the fake runs do not reach."""

from __future__ import annotations

import json
from typing import Any

from mmrag.export.report import ReportInput, ReportOptions, Skipped, render_report
from mmrag.export.report.render import _table  # pyright: ignore[reportPrivateUsage]

OPTIONS = ReportOptions(focus_embedder="embeddinggemma-2")


def run(run_id: int, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": run_id,
        "run_hash": "0" * 64,
        "label": f"run {run_id}",
        "experiment": "unit",
        "dataset_slug": "ds",
        "dataset_version": "v1",
        "query_set_slug": "ds",
        "query_set_version": "v1",
        "retriever": "dense",
        "chunker": "page_image",
        "embedder": "embeddinggemma-2",
        "mode": "image",
        "dim": 768,
        "derivation": "inferred",
        "reranker": None,
        "reranker_mode": None,
        "n_chunks": 100,
        "execution": "local",
        "hardware_fingerprint": "f" * 64,
        "code_version": "0.1+abc",
    }
    return row | over


def metric(run_id: int, name: str, k: int | None, value: float, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": run_id,
        "query_external_id": None,
        "stage": "retrieve",
        "relevance_policy": "page",
        "policy_version": "1",
        "metric": name,
        "k": k,
        "value": value,
        "ci_low": value - 0.05 if name == "ndcg" else None,
        "ci_high": value + 0.05 if name == "ndcg" else None,
        "tag": None,
        "params_json": json.dumps({"n": 10}),
    }
    return row | over


def timing(run_id: int, stage: str, ms: float, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": run_id,
        "query_external_id": None if stage == "model_load" else "q",
        "repetition": 0,
        "stage": stage,
        "ms": ms,
        "includes_network": False,
        "retries": 0,
    }
    return row | over


def report_input(
    runs: list[dict[str, Any]], metrics: list[dict[str, Any]], **kw: Any
) -> ReportInput:
    manifest = {
        "bundle_version": 1,
        "contract_version": 1,
        "code_version": {"string": "0.1+abc"},
        "hardware": [
            {
                "fingerprint_hash": "f" * 64,
                "os": "Darwin",
                "cpu": "M3",
                "ram_gb": 24.0,
                "accelerator": "Apple GPU",
                "device": "mps",
                "in_docker": False,
            }
        ],
        "datasets": [],
        "models": [],
    }
    return ReportInput(
        title="unit",
        manifest=manifest,
        runs=runs,
        metrics=metrics,
        timings=kw.pop("timings", []),
        configs=[],
        **kw,
    )


def test_empty_input_renders_every_section() -> None:
    text = render_report(report_input([], []), OPTIONS)
    for heading in ("## Headline", "## Native image", "## MRL", "## Reranker lift", "## Latency"):
        assert heading in text
    assert "## Breakdown by query type" in text and "## Skipped configs" in text
    assert "## Provenance" in text and "_No runs._" in text


def test_caption_column_is_pending_until_caption_runs_exist() -> None:
    runs = [run(1, mode="image"), run(2, mode="text"), run(3, mode="caption")]
    metrics = [metric(r, "ndcg", 10, 0.5 + r / 10) for r in (1, 2)]  # run 3 is not scored yet
    text = render_report(report_input(runs, metrics), OPTIONS)
    section = text.split("## Native image")[1].split("## MRL")[0]
    row = next(line for line in section.splitlines() if line.startswith("| ds "))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[3].startswith("0.600") and cells[4].startswith("0.700")
    assert cells[5] == "n/a"  # a caption run exists but has no metrics

    without = render_report(report_input(runs[:2], metrics), OPTIONS)
    row = next(line for line in without.splitlines() if line.startswith("| ds | page_image"))
    assert row.strip("|").split("|")[-1].strip() == "pending"


def test_single_dimension_gets_a_table_but_no_chart() -> None:
    runs = [run(1)]
    metrics = [metric(1, "ndcg", 10, 0.5)]
    text = render_report(report_input(runs, metrics), OPTIONS)
    assert "### ds / page_image / image" in text and "```mermaid" not in text


def test_two_dimensions_draw_charts_in_ascending_dimension_order() -> None:
    runs = [run(1, dim=768), run(2, dim=256, derivation="truncated")]
    metrics = [metric(1, "ndcg", 10, 0.8), metric(2, "ndcg", 10, 0.7)]
    timings = [timing(1, "search", 4.0), timing(2, "search", 2.0)]
    text = render_report(report_input(runs, metrics, timings=timings), OPTIONS)
    assert "x-axis [256, 768]" in text
    assert "line [0.7000, 0.8000]" in text and "line [2.0000, 4.0000]" in text
    assert text.count("```mermaid") == 2


def test_pipe_characters_are_escaped_in_tables() -> None:
    table = _table(["a", "b"], [["x | y", "z\nw"]])
    assert "x \\| y" in table and "z w" in table


def test_lift_row_reads_p_value_and_both_stages() -> None:
    runs = [run(1, reranker="jev", reranker_mode="text", mode="text")]
    metrics = [
        metric(1, "ndcg", 10, 0.5),
        metric(1, "ndcg", 10, 0.6, stage="rerank"),
        metric(
            1,
            "lift_ndcg",
            10,
            0.1,
            stage="rerank",
            ci_low=0.02,
            ci_high=0.18,
            params_json=json.dumps({"p_value": 0.0123, "n": 10}),
        ),
    ]
    text = render_report(report_input(runs, metrics), OPTIONS)
    section = text.split("## Reranker lift")[1].split("## Latency")[0]
    assert "jev (text input)" in section and "0.100 [0.020, 0.180]" in section
    assert "0.0123" in section and "0.500" in section and "0.600" in section


def test_latency_separates_api_from_local_and_flags_network() -> None:
    runs = [run(1), run(2, execution="api", embedder="openai-te3-large", mode="text")]
    timings = [
        timing(1, "total", 10.0),
        timing(1, "model_load", 900.0),
        timing(2, "total", 120.0, includes_network=True),
    ]
    text = render_report(report_input(runs, [], timings=timings), OPTIONS)
    section = text.split("## Latency")[1].split("## Breakdown")[0]
    assert "### API on" in section and "### LOCAL on" in section
    assert section.index("### API on") < section.index("### LOCAL on")
    api_row = next(line for line in section.splitlines() if "openai-te3-large" in line)
    assert api_row.rstrip().endswith("| yes |")
    local_row = next(line for line in section.splitlines() if line.startswith("| 1 |"))
    assert "900" in local_row and local_row.rstrip().endswith("| no |")


def test_skipped_section_lists_reasons_and_unfinished_runs() -> None:
    data = report_input(
        [],
        [],
        skipped=[Skipped("ds | page_image | jev", "missing API key TYPESAFE_API_KEY")],
        unfinished=[Skipped("run 7: x", "status failed: boom")],
        plan_given=True,
    )
    section = render_report(data, OPTIONS).split("## Skipped configs")[1].split("## Provenance")[0]
    assert "missing API key TYPESAFE_API_KEY" in section and "status failed: boom" in section
    assert "--plan" not in section


def test_headline_ranks_full_runs_first_and_lists_samples_apart() -> None:
    # Run 2 scores higher but on a 20-query sample; run 1 covers the full 300 queries.
    runs = [run(1), run(2, dim=256)]
    tag = "query_type:numerical"
    metrics = [
        metric(1, "ndcg", 10, 0.5, params_json=json.dumps({"n": 300})),
        metric(2, "ndcg", 10, 0.9, params_json=json.dumps({"n": 20})),
        metric(1, "ndcg", 10, 0.4, tag=tag, params_json=json.dumps({"n": 120})),
        metric(2, "ndcg", 10, 0.95, tag=tag, params_json=json.dumps({"n": 8})),
    ]
    text = render_report(report_input(runs, metrics), OPTIONS)
    headline = text.split("## Headline")[1].split("## Native image")[0]
    main, samples = headline.split("Runs on query samples (20 queries)")
    counts = [
        [r.strip("|").split("|")[-2].strip() for r in part.splitlines() if r.startswith("| page_")]
        for part in (main, samples)
    ]
    assert counts == [["300"], ["20"]]
    breakdown = text.split("## Breakdown by query type")[1].split("## Skipped")[0]
    assert "0.400 (n=120)" in breakdown and "(n=8)" not in breakdown
