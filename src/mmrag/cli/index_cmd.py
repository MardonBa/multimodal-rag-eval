"""`mmrag index` commands (owned by WS-C)."""

from __future__ import annotations

import json
from typing import Annotated, Any

import typer
from sqlalchemy import select

from mmrag.core.settings import load_settings
from mmrag.db import engine as db
from mmrag.db import schema as s

app = typer.Typer(help="Build lexical (BM25) indexes.", no_args_is_help=True)


@app.command("build")
def build(
    chunk_set: Annotated[int, typer.Option("--chunk-set", help="chunk_set id to index.")],
    mode: Annotated[str, typer.Option("--mode", help="text, caption or text+caption.")] = "text",
    caption_hash: Annotated[
        str | None,
        typer.Option("--caption-hash", help="Enrichment config hash (caption modes)."),
    ] = None,
    param: Annotated[
        list[str] | None,
        typer.Option("--param", help="BM25 parameter key=value, repeatable (k1, b)."),
    ] = None,
) -> None:
    """Build (or reuse) the BM25 index for a chunk set."""
    from mmrag.index import build_lexical_index

    params: dict[str, Any] = {}
    for item in param or []:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise typer.BadParameter(f"expected key=value, got {item!r}", param_hint="--param")
        try:
            params[key] = json.loads(raw)
        except json.JSONDecodeError:
            params[key] = raw
    engine = db.make_engine(load_settings().database_url)
    try:
        li = build_lexical_index(
            engine,
            chunk_set,
            mode,  # type: ignore[arg-type]
            params,
            enrichment_config_hash=caption_hash,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"lexical_index {li} ({mode})")


@app.command("list")
def list_indexes() -> None:
    """List lexical indexes."""
    engine = db.make_engine(load_settings().database_url)
    li = s.lexical_index
    with engine.connect() as conn:
        rows = conn.execute(select(li).order_by(li.c.id)).all()
    if not rows:
        typer.echo("no lexical indexes")
        return
    typer.echo("id  chunk_set  method  mode  status  n  total_s  artifact")
    for r in rows:
        stats = r.build_stats or {}
        typer.echo(
            f"{r.id}  {r.chunk_set_id}  {r.method}  {r.input_mode}  {r.status}  "
            f"{stats.get('n', '-')}  {stats.get('total_s', '-')}  {r.artifact_uri}"
        )
