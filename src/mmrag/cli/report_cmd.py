"""`mmrag report` commands (owned by M2)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from sqlalchemy.exc import OperationalError

from mmrag.core.blobstore import BlobStore
from mmrag.core.settings import load_settings
from mmrag.db import engine as db

app = typer.Typer(help="Generate results reports.", no_args_is_help=True)


@app.callback(invoke_without_command=True)
def report(
    out: Annotated[Path, typer.Option("--out", help="Markdown file to write.")],
    experiment: Annotated[
        str | None, typer.Option("--experiment", help="Report the runs of this experiment.")
    ] = None,
    runs: Annotated[
        str | None,
        typer.Option("--runs", help="Comma-separated run ids (instead of --experiment)."),
    ] = None,
    bundle: Annotated[
        Path | None,
        typer.Option(
            "--bundle", help="Build the report from a bundle directory or zip, not the DB."
        ),
    ] = None,
    plan: Annotated[
        Path | None,
        typer.Option("--plan", help="Experiment YAML: list its skipped configs with reasons."),
    ] = None,
    policy: Annotated[str, typer.Option("--policy", help="Relevance policy to report.")] = "page",
    k: Annotated[int, typer.Option("--k", help="Cut-off for nDCG / recall.")] = 10,
    budget: Annotated[int, typer.Option("--budget", help="Token budget for Recall@Budget.")] = 4000,
    embedder: Annotated[
        str,
        typer.Option("--embedder", help="Embedder for the modality and MRL sections."),
    ] = "embeddinggemma-2",
) -> None:
    """Write a Markdown results report from the database (--experiment / --runs) or a bundle."""
    from mmrag.export import BundleError, ExportError, open_bundle
    from mmrag.export.report import (
        ReportOptions,
        load_from_bundle,
        load_from_db,
        render_report,
        skipped_from_experiment,
    )
    from mmrag.run import ExperimentError

    sources = [x for x in (experiment, runs, bundle) if x]
    if len(sources) != 1:
        raise typer.BadParameter("give exactly one of --experiment, --runs or --bundle")
    options = ReportOptions(policy=policy, k=k, budget=budget, focus_embedder=embedder)
    engine = None
    try:
        if bundle is not None:
            with open_bundle(bundle) as opened:
                data = load_from_bundle(opened)
        else:
            settings = load_settings()
            engine = db.make_engine(settings.database_url)
            ids = _parse_ids(runs) if runs else None
            data = load_from_db(engine, experiment=experiment, run_ids=ids)
        if plan is not None:
            blobs = BlobStore(load_settings().blob_dir) if engine is not None else None
            data.skipped = skipped_from_experiment(plan, engine=engine, blobs=blobs)
            data.plan_given = True
    except (ExportError, BundleError, ExperimentError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except OperationalError as exc:
        typer.echo(f"error: cannot reach the database ({exc.__class__.__name__})", err=True)
        raise typer.Exit(code=1) from exc
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(data, options))
    typer.echo(f"wrote {out} ({len(data.runs)} run(s))")


def _parse_ids(raw: str) -> list[int]:
    try:
        return [int(x) for x in raw.split(",") if x.strip()]
    except ValueError as exc:
        raise typer.BadParameter(f"--runs expects comma-separated integers, got {raw!r}") from exc
