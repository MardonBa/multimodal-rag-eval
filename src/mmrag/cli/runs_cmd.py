"""`mmrag runs` commands (owned by WS-G)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from mmrag.core.settings import load_settings
from mmrag.db import engine as db
from mmrag.run.inspect import (
    compare_runs,
    format_comparison,
    format_run,
    format_runs,
    list_runs,
    show_run,
)

app = typer.Typer(help="List and inspect runs.", no_args_is_help=True)


@app.command("list")
def list_cmd() -> None:
    """List runs: id, config, status, number of queries, started/finished."""
    engine = db.make_engine(load_settings().database_url)
    typer.echo(format_runs(list_runs(engine)))


@app.command()
def show(run_id: int = typer.Argument(..., help="Run id.")) -> None:
    """Show one run: protocol, hardware, result counts and per-stage latency (p50/p95/mean)."""
    engine = db.make_engine(load_settings().database_url)
    detail = show_run(engine, run_id)
    if detail is None:
        typer.echo(f"error: no run with id {run_id}", err=True)
        raise typer.Exit(code=1)
    typer.echo(format_run(detail))


@app.command()
def compare(
    run_a: Annotated[int, typer.Argument(help="First run id.")],
    run_b: Annotated[int, typer.Argument(help="Second run id.")],
    k: Annotated[int, typer.Option("--k", help="Top-k for the per-query Jaccard overlap.")] = 10,
    out: Annotated[
        Path | None, typer.Option("--out", help="Also write the comparison as JSON.")
    ] = None,
) -> None:
    """Compare two runs: Jaccard@k of the final-stage top-k per query and the metric drift."""
    engine = db.make_engine(load_settings().database_url)
    try:
        comparison = compare_runs(engine, run_a, run_b, k=k)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(format_comparison(comparison))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(comparison.to_json(), indent=2) + "\n")
