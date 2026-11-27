"""`mmrag rerank` commands (owned by WS-E)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from mmrag.interfaces.types import INPUT_MODES, InputMode

app = typer.Typer(help="Inspect and smoke-test rerankers.", no_args_is_help=True)

DEFAULT_OUT = Path("data/scratch/rerank")


def _mode(value: str) -> InputMode:
    if value not in INPUT_MODES:
        raise typer.BadParameter(f"input mode must be one of {sorted(INPUT_MODES)}")
    return value  # pyright: ignore[reportReturnType]


def _params(items: list[str]) -> dict[str, Any]:
    """`--param key=value` pairs; values are parsed as JSON when possible."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep:
            raise typer.BadParameter(f"expected key=value, got {item!r}")
        try:
            out[key] = json.loads(raw)
        except ValueError:
            out[key] = raw
    return out


@app.command("list")
def list_rerankers() -> None:
    """List registered rerankers with their kind, runtime and pinned revision."""
    from mmrag.core.registry import REGISTRY
    from mmrag.rerank import SLUGS

    for slug in SLUGS:
        if slug in REGISTRY:
            spec = REGISTRY.get(slug)
            kind = spec.capabilities.get("kind", "-")
            typer.echo(
                f"{slug:20} {kind:14} {spec.execution:6} "
                f"{','.join(sorted(spec.modalities)):11} {spec.revision or 'UNPINNED'}"
            )
        else:
            typer.echo(f"{slug:20} {'-':14} {'-':6} {'-':11} (no model)")


@app.command()
def smoke(
    reranker: Annotated[
        str, typer.Option(help="Reranker slug (see `mmrag rerank list`).")
    ] = "d1-2b",
    mode: Annotated[str, typer.Option(help="Input mode.")] = "text",
    candidates: Annotated[int, typer.Option(help="Candidates per call (max 30).")] = 20,
    param: Annotated[
        list[str] | None, typer.Option(help="Extra key=value reranker params.")
    ] = None,
) -> None:
    """Rerank the bundled tiny_mm pages for its first query; print scores and latency."""
    from mmrag.rerank import get_reranker
    from mmrag.rerank.bench import smoke as run_smoke

    input_mode = _mode(mode)
    rr = get_reranker(reranker, input_mode=input_mode, **_params(param or []))
    result = run_smoke(rr, input_mode, candidates)
    typer.echo(f"query: {result['query']}")
    for rank, item in enumerate(result["ranked"], 1):
        typer.echo(f"{rank:3} {item.score:8.4f}  {item.chunk_key}")
    typer.echo(f"{reranker} [{input_mode}] {candidates} candidates: {result['ms']:.1f} ms")


@app.command()
def latency(
    reranker: Annotated[str, typer.Option(help="Reranker slug.")] = "d1-2b",
    modes: Annotated[str, typer.Option(help="Comma-separated input modes.")] = "text,image",
    candidates: Annotated[int, typer.Option(help="Candidates per call.")] = 20,
    repetitions: Annotated[int, typer.Option(help="Timed calls per mode.")] = 30,
    out: Annotated[Path, typer.Option(help="Output JSON.")] = DEFAULT_OUT / "latency.json",
) -> None:
    """Measure p50/p95 rerank latency after warm-up on tiny_mm pages; write JSON."""
    from mmrag.rerank import get_reranker
    from mmrag.rerank.bench import machine_info, measure_latency, write_json

    results: list[dict[str, Any]] = []
    mode_list: list[InputMode] = [_mode(m.strip()) for m in modes.split(",")]
    rr = get_reranker(reranker, input_mode=mode_list[0])  # one model load serves every mode
    for input_mode in mode_list:
        res = measure_latency(rr, input_mode, candidates, repetitions)
        results.append(res)
        typer.echo(
            f"{reranker} [{input_mode}] p50={res['p50_ms']:.0f} ms p95={res['p95_ms']:.0f} ms"
        )
    write_json(out, {"machine": machine_info(), "results": results})
    typer.echo(f"wrote {out}")


@app.command()
def sanity(
    dataset: Annotated[str, typer.Option(help="Ingested dataset slug.")] = "scifact",
    rerankers: Annotated[str, typer.Option(help="Comma-separated reranker slugs.")] = (
        "d1-2b,bge-reranker-v2-m3"
    ),
    k: Annotated[int, typer.Option(help="First-stage candidates per query.")] = 20,
    limit: Annotated[int | None, typer.Option(help="Only the first N queries.")] = None,
    out: Annotated[Path, typer.Option(help="Output JSON.")] = DEFAULT_OUT / "scifact_sanity.json",
) -> None:
    """BM25 top-k -> reranker nDCG@10 vs no reranking on an ingested BEIR-style dataset."""
    from mmrag.core.settings import load_settings
    from mmrag.db.engine import make_engine
    from mmrag.rerank import get_reranker
    from mmrag.rerank import sanity as san
    from mmrag.rerank.bench import write_json

    engine = make_engine(load_settings().database_url)
    data = san.load_scifact(engine, dataset)
    if limit is not None:
        keep = list(data.queries)[:limit]
        data = san.SciFactData(
            data.doc_ids,
            data.doc_texts,
            {q: data.queries[q] for q in keep},
            {q: data.qrels[q] for q in keep},
        )
    first_stage = san.bm25_top_k(data, k)
    reranked: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for slug in (s.strip() for s in rerankers.split(",")):
        rr = get_reranker(slug)
        cache = DEFAULT_OUT / f"{dataset}_{slug}_{k}_rankings.jsonl"
        try:
            reranked[slug] = san.rerank_all(
                rr,
                data,
                first_stage,
                cache,
                progress=lambda i, n, s=slug: typer.echo(f"{s}: {i}/{n}") if i % 25 == 0 else None,
            )
        except Exception as exc:  # e.g. a missing API key: record, keep the other rerankers
            skipped[slug] = f"{type(exc).__name__}: {exc}"
            typer.echo(f"{slug}: skipped ({skipped[slug]})")
    summary = san.summarize(data, first_stage, reranked)
    summary["skipped"] = skipped
    summary["first_stage"] = {"method": "bm25s lucene", "k1": 1.5, "b": 0.75, "k": k}
    write_json(out, summary)
    typer.echo(json.dumps(summary, indent=2))
