"""`mmrag bundle` commands (owned by M2)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from sqlalchemy.exc import OperationalError

from mmrag.core.settings import load_settings
from mmrag.db import engine as db

app = typer.Typer(help="Validate run bundles.", no_args_is_help=True)


@app.command()
def validate(
    path: Annotated[Path, typer.Argument(help="Bundle directory or .zip.")],
    gold: Annotated[
        str,
        typer.Option(
            "--gold",
            help="Where gold labels come from: `db` (local database, default) or `source` "
            "(rebuilt from the dataset's pinned revision; downloads queries/qrels only).",
        ),
    ] = "db",
    source: Annotated[
        list[str] | None,
        typer.Option(
            "--source",
            help="With --gold source: SLUG=PATH_OR_URI for datasets ingested from a local path.",
        ),
    ] = None,
) -> None:
    """Check schema, file and config hashes, and that metrics recompute exactly from results."""
    from mmrag.export import validate_bundle

    if gold not in ("db", "source"):
        raise typer.BadParameter("--gold must be `db` or `source`")
    sources: dict[str, str] = {}
    for item in source or []:
        slug, sep, uri = item.partition("=")
        if not sep or not slug or not uri:
            raise typer.BadParameter(f"--source expects SLUG=PATH_OR_URI, got {item!r}")
        sources[slug] = uri
    engine = db.make_engine(load_settings().database_url) if gold == "db" else None
    try:
        report = validate_bundle(
            path, gold="db" if gold == "db" else "source", engine=engine, sources=sources
        )
    except OperationalError as exc:
        typer.echo(f"error: cannot reach the database ({exc.__class__.__name__})", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(report.format())
    if not report.ok:
        raise typer.Exit(code=1)
