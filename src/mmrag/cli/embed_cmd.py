"""`mmrag embed` commands (owned by WS-C)."""

from __future__ import annotations

import json
from typing import Annotated, Any

import typer
from sqlalchemy import select

from mmrag.core.blobstore import BlobStore
from mmrag.core.settings import load_settings
from mmrag.db import engine as db
from mmrag.db import schema as s

app = typer.Typer(help="Build embedding sets (incl. MRL derivations).", no_args_is_help=True)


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
    chunk_set: Annotated[int, typer.Option("--chunk-set", help="chunk_set id to embed.")],
    model: Annotated[
        str, typer.Option("--model", help="embeddinggemma-2, openai-te3-large, openai-te3-small")
    ],
    mode: Annotated[
        str, typer.Option("--mode", help="text, image, caption, text+caption or text+image.")
    ],
    dim: Annotated[
        list[int] | None,
        typer.Option(
            "--dim",
            help="Extra dimension, repeatable (e.g. 512 256 128). Local MRL models derive "
            "truncated child sets; OpenAI models use the `dimensions` API parameter.",
        ),
    ] = None,
    caption_hash: Annotated[
        str | None,
        typer.Option("--caption-hash", help="Enrichment config hash (caption modes)."),
    ] = None,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Items per batch.")] = 16,
    param: Annotated[
        list[str] | None,
        typer.Option("--param", help="Embedder parameter key=value, repeatable."),
    ] = None,
) -> None:
    """Embed a chunk set (resumable) and optionally derive other dimensions."""
    from mmrag.embed import build_embedding_set, derive_truncated, get_embedder
    from mmrag.embed.openai_embedder import MissingApiKeyError

    params = _parse_params(param or [])
    settings = load_settings()
    engine = db.make_engine(settings.database_url)
    blobs = BlobStore(settings.blob_dir)
    try:
        embedder = get_embedder(model, **params)
    except MissingApiKeyError as exc:
        typer.echo(f"skipped: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    except KeyError as exc:
        raise typer.BadParameter(str(exc), param_hint="--model") from exc
    native = int(getattr(embedder, "native_dim", embedder.dim))
    try:
        parent = build_embedding_set(
            engine,
            blobs,
            chunk_set,
            embedder,
            mode,  # type: ignore[arg-type]
            enrichment_config_hash=caption_hash,
            batch_size=batch_size,
        )
        typer.echo(f"embedding_set {parent} (dim {embedder.dim}, {model}, {mode})")
        for d in sorted(set(dim or []), reverse=True):
            if d == embedder.dim:
                continue
            if model.startswith("openai-"):
                child_embedder = get_embedder(model, **{**params, "dimensions": d})
                child = build_embedding_set(
                    engine,
                    blobs,
                    chunk_set,
                    child_embedder,
                    mode,  # type: ignore[arg-type]
                    enrichment_config_hash=caption_hash,
                    batch_size=batch_size,
                )
            else:
                if d >= native:
                    raise typer.BadParameter(f"--dim {d} must be below {native}")
                child = derive_truncated(engine, parent, d)
            typer.echo(f"embedding_set {child} (dim {d})")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("derive")
def derive(
    parent: Annotated[int, typer.Option("--parent", help="Parent embedding_set id.")],
    dim: Annotated[int, typer.Option("--dim", help="Target dimension (truncated).")],
) -> None:
    """Derive an MRL child set: first DIM dimensions, re-normalized (no model calls)."""
    from mmrag.embed import derive_truncated

    engine = db.make_engine(load_settings().database_url)
    try:
        child = derive_truncated(engine, parent, dim)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"embedding_set {child} (dim {dim}, parent {parent})")


@app.command("list")
def list_sets() -> None:
    """List embedding sets."""
    engine = db.make_engine(load_settings().database_url)
    es = s.embedding_set
    stmt = select(es, s.model.c.slug).join(s.model, s.model.c.id == es.c.model_id).order_by(es.c.id)
    with engine.connect() as conn:
        rows = conn.execute(stmt).all()
    if not rows:
        typer.echo("no embedding sets")
        return
    typer.echo("id  chunk_set  model  mode  dim  derivation  parent  status  n  total_s")
    for r in rows:
        stats = r.build_stats or {}
        typer.echo(
            f"{r.id}  {r.chunk_set_id}  {r.slug}  {r.input_mode}  {r.dim}  {r.derivation}  "
            f"{r.parent_id or '-'}  {r.status}  {stats.get('n', '-')}  {stats.get('total_s', '-')}"
        )
