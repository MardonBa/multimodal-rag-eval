"""`mmrag annotate ...`: hand-labeled query sets (labeling itself happens in the web UI)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from mmrag.core.settings import load_settings
from mmrag.db import engine as db

app = typer.Typer(
    help="Hand-labeled query sets (label them in `mmrag serve`).", no_args_is_help=True
)


@app.command("list")
def list_sets() -> None:
    """List query sets per dataset, with how many queries are labeled."""
    from mmrag.api.annotation import list_datasets

    engine = db.make_engine(load_settings().database_url)
    for ds in list_datasets(engine):
        for qs in ds.query_sets:
            typer.echo(
                f"{qs.id:>4}  {ds.slug:<28} {qs.slug:<28} {qs.source:<13} "
                f"{qs.labeled}/{qs.queries} labeled"
            )


@app.command()
def export(
    query_set_id: Annotated[int, typer.Argument(help="Query set id (see `mmrag annotate list`).")],
    out: Annotated[Path, typer.Option("--out", help="Output directory.")],
    gold_pages_only: Annotated[
        bool, typer.Option("--gold-pages-only", help="Write only labeled pages to the corpus.")
    ] = False,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Replace OUT if it exists.")
    ] = False,
) -> None:
    """Export a hand-labeled query set as a contract-v1 dataset, then validate it."""
    from mmrag.annotate.export import export_query_set
    from mmrag.annotate.store import NotFoundError
    from mmrag.core.blobstore import BlobStore
    from mmrag.datasets import get_adapter, validate_stream

    settings = load_settings()
    engine = db.make_engine(settings.database_url)
    try:
        summary = export_query_set(
            engine,
            BlobStore(settings.blob_dir),
            query_set_id,
            out,
            gold_pages_only=gold_pages_only,
            overwrite=overwrite,
        )
    except (NotFoundError, FileExistsError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(
        f"wrote {summary.out}: {summary.pages} pages, {summary.queries} queries, "
        f"{summary.qrels} qrels"
    )
    report = validate_stream(get_adapter(None, str(out)).stream(str(out), None))
    for issue in [*report.errors, *report.warnings]:
        typer.echo(f"  {issue.severity}: {issue.code}: {issue.message}")
    typer.echo("valid" if report.ok else "INVALID")
    raise typer.Exit(0 if report.ok else 1)
