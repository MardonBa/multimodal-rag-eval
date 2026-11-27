"""`mmrag chunk` commands (owned by WS-B)."""

from __future__ import annotations

import json
from typing import Annotated, Any

import typer
from sqlalchemy import select

from mmrag.core.settings import load_settings
from mmrag.db import engine as db
from mmrag.db import schema as s

app = typer.Typer(help="Build chunk sets.", no_args_is_help=True)


def _parse_params(items: list[str]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise typer.BadParameter(f"expected key=value, got {item!r}", param_hint="--param")
        try:
            params[key] = json.loads(raw)
        except json.JSONDecodeError:
            params[key] = raw
    return params


@app.command("build")
def build(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset slug (latest version).")],
    chunker: Annotated[
        str, typer.Option("--chunker", help="Chunker name: page_image or fixed_tokens.")
    ],
    param: Annotated[
        list[str] | None,
        typer.Option("--param", help="Chunker parameter key=value, repeatable (size, overlap)."),
    ] = None,
) -> None:
    """Build a chunk set for a dataset (no-op if the same configuration is already complete)."""
    from mmrag.chunking import build_chunk_set, get_chunker

    try:
        instance = get_chunker(chunker, _parse_params(param or []))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    engine = db.make_engine(load_settings().database_url)
    with engine.connect() as conn:
        dataset_id = conn.execute(
            select(s.dataset.c.id)
            .where(s.dataset.c.slug == dataset)
            .order_by(s.dataset.c.id.desc())
            .limit(1)
        ).scalar_one_or_none()
    if dataset_id is None:
        typer.echo(f"No dataset with slug {dataset!r}.", err=True)
        raise typer.Exit(1)
    chunk_set_id = build_chunk_set(engine, dataset_id, instance)
    with engine.connect() as conn:
        stats = conn.execute(
            select(s.chunk_set.c.stats).where(s.chunk_set.c.id == chunk_set_id)
        ).scalar_one()
    typer.echo(f"chunk_set {chunk_set_id}: {json.dumps(stats, sort_keys=True)}")


@app.command("list")
def list_sets() -> None:
    """List chunk sets with their dataset, chunker, status and size."""
    engine = db.make_engine(load_settings().database_url)
    stmt = (
        select(
            s.chunk_set.c.id,
            s.dataset.c.slug,
            s.chunk_set.c.chunker,
            s.chunk_set.c.params,
            s.chunk_set.c.status,
            s.chunk_set.c.stats,
        )
        .join(s.dataset, s.dataset.c.id == s.chunk_set.c.dataset_id)
        .order_by(s.chunk_set.c.id)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).all()
    if not rows:
        typer.echo("No chunk sets.")
    for r in rows:
        params = ",".join(f"{k}={v}" for k, v in sorted(r.params.items())) or "-"
        typer.echo(
            f"{r.id}\t{r.slug}\t{r.chunker}\t{params}\t{r.status}\t"
            f"n_chunks={r.stats.get('n_chunks', '-')}"
        )
