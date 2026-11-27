"""`mmrag export` commands (owned by M2)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from sqlalchemy.exc import OperationalError

from mmrag.core.settings import load_settings
from mmrag.db import engine as db

app = typer.Typer(help="Export run bundles.", no_args_is_help=True)


@app.callback(invoke_without_command=True)
def export(
    out: Annotated[Path, typer.Option("--out", help="Bundle directory to create.")],
    run: Annotated[
        list[int] | None, typer.Option("--run", help="Run id to export (repeatable).")
    ] = None,
    experiment: Annotated[
        str | None,
        typer.Option("--experiment", help="Export the latest complete run of every config."),
    ] = None,
    zip_: Annotated[
        bool, typer.Option("--zip", help="Write OUT.zip instead of the directory OUT.")
    ] = False,
) -> None:
    """Export runs (--run ID ... or --experiment NAME) to a portable bundle for rescoring."""
    from mmrag.export import ExportError, export_bundle

    if bool(run) == bool(experiment):
        raise typer.BadParameter("give --run (one or more) or --experiment, not both")
    engine = db.make_engine(load_settings().database_url)
    try:
        report = export_bundle(engine, out, run_ids=run, experiment=experiment, as_zip=zip_)
    except ExportError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except OperationalError as exc:
        typer.echo(f"error: cannot reach the database ({exc.__class__.__name__})", err=True)
        raise typer.Exit(code=1) from exc
    for warning in report.warnings:
        typer.echo(f"warning: {warning}", err=True)
    typer.echo(
        f"exported {len(report.run_ids)} run(s) to {report.path}: "
        f"{report.n_results} result rows, {report.n_metrics} metric rows"
    )
