"""`mmrag db ...`: schema migrations."""

from __future__ import annotations

import typer

from mmrag.core.settings import load_settings
from mmrag.db import engine as db

app = typer.Typer(help="Database schema management.", no_args_is_help=True)


@app.command()
def migrate(revision: str = typer.Argument("head", help="Target revision.")) -> None:
    """Apply migrations up to REVISION (default: head)."""
    url = load_settings().database_url
    db.upgrade(url, revision)
    typer.echo(f"database at revision {db.current_revision(db.make_engine(url))}")


@app.command()
def downgrade(
    revision: str = typer.Argument(..., help="Target revision, e.g. 'base' to drop everything."),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
) -> None:
    """Roll migrations back to REVISION. Destructive: drops tables and their data."""
    if not yes:
        typer.confirm(f"Downgrade to {revision!r}? This deletes data.", abort=True)
    url = load_settings().database_url
    db.downgrade(url, revision)
    typer.echo(f"database at revision {db.current_revision(db.make_engine(url))}")


@app.command()
def current() -> None:
    """Show the current and head revisions."""
    url = load_settings().database_url
    typer.echo(f"current: {db.current_revision(db.make_engine(url))}")
    typer.echo(f"head:    {db.head_revision(url)}")
