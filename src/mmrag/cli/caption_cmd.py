"""`mmrag caption` commands (owned by WS-D)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Annotated, Any

import typer
from sqlalchemy import Engine, text

from mmrag.core.blobstore import BlobStore
from mmrag.core.settings import load_settings
from mmrag.db import engine as db

app = typer.Typer(
    help="Caption pages with a captioner (api / local / cli / precomputed).", no_args_is_help=True
)


def _engine() -> Engine:
    return db.make_engine(load_settings().database_url)


def _dataset_id(engine: Engine, slug: str, version: str | None) -> int:
    sql = "SELECT id FROM dataset WHERE slug = :s"
    params: dict[str, Any] = {"s": slug}
    if version:
        sql += " AND version = :v"
        params["v"] = version
    with engine.connect() as conn:
        row = conn.execute(text(sql + " ORDER BY id DESC LIMIT 1"), params).first()
    if row is None:
        typer.echo(f"error: dataset {slug!r} not found", err=True)
        raise typer.Exit(2)
    return int(row[0])


def _parse_params(model: str | None, param: list[str]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if model:
        params["model"] = model
    for item in param:
        key, sep, value = item.partition("=")
        if not sep:
            raise typer.BadParameter(f"--param expects key=value, got {item!r}")
        try:
            params[key] = json.loads(value)
        except json.JSONDecodeError:
            params[key] = value
    return params


def _captioner(kind: str, model: str | None, param: list[str]) -> Any:
    from mmrag.enrich import get_captioner

    try:
        return get_captioner(kind, **_parse_params(model, param))
    except Exception as exc:
        typer.echo(f"error: cannot build captioner {kind!r}: {exc}", err=True)
        raise typer.Exit(2) from exc


@app.command()
def run(
    dataset: str = typer.Option(..., "--dataset", help="Dataset slug."),
    captioner: str = typer.Option(..., "--captioner", help="Kind, e.g. cli:muse, api:openai."),
    prompt: str = typer.Option("dense_v1", "--prompt", help="Prompt version (brief_v1, dense_v1)."),
    model: str | None = typer.Option(None, "--model", help="Model id passed to the captioner."),
    param: Annotated[
        list[str], typer.Option("--param", help="Captioner param key=value (repeatable).")
    ] = [],  # noqa: B006 - typer copies the default
    concurrency: int = typer.Option(4, "--concurrency", min=1),
    limit: int | None = typer.Option(None, "--limit", help="Caption at most N new pages."),
    pause_threshold: float = typer.Option(
        90.0, "--pause-threshold", help="Pause all workers at this used_percent (window/weekly)."
    ),
    version: str | None = typer.Option(None, "--version", help="Dataset version (default latest)."),
) -> None:
    """Caption a dataset's pages; resumable (existing captions are never redone)."""
    from mmrag.enrich import caption_config_hash, caption_pages

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    engine = _engine()
    ds = _dataset_id(engine, dataset, version)
    cap = _captioner(captioner, model, param)
    blobs = BlobStore(load_settings().blob_dir)
    typer.echo(
        f"dataset={dataset} id={ds} captioner={captioner} prompt={prompt} "
        f"config_hash={caption_config_hash(cap, prompt)[:12]} concurrency={concurrency}"
    )

    def progress(r: Any) -> None:
        done = r.cached + r.captioned
        if r.captioned % 10 == 0:
            typer.echo(
                f"{time.strftime('%H:%M:%S')} {done}/{r.total} captioned={r.captioned} "
                f"failed={r.failed} paused_s={r.paused_s:.0f}"
            )

    report = caption_pages(
        engine,
        blobs,
        ds,
        cap,
        prompt,
        concurrency=concurrency,
        limit=limit,
        pause_threshold=pause_threshold,
        progress=progress,
    )
    typer.echo(
        f"done: total={report.total} cached={report.cached} captioned={report.captioned} "
        f"failed={report.failed} elapsed={report.elapsed_s:.0f}s pauses={report.pauses} "
        f"tokens_in={report.input_tokens} tokens_out={report.output_tokens} "
        f"cost_usd={report.cost_usd:.4f}"
    )
    if report.failed:
        raise typer.Exit(1)


@app.command()
def status(
    dataset: str = typer.Option(..., "--dataset"),
    prompt: str = typer.Option("dense_v1", "--prompt"),
    version: str | None = typer.Option(None, "--version"),
    window_min: float = typer.Option(30.0, "--window-min", help="Rate window for the ETA."),
) -> None:
    """Show done/total, ETA, and last allowance % per captioner config for a prompt."""
    engine = _engine()
    ds = _dataset_id(engine, dataset, version)
    with engine.connect() as conn:
        total = int(
            conn.execute(
                text(
                    "SELECT count(*) FROM page p JOIN document d ON d.id = p.document_id"
                    " WHERE d.dataset_id = :d AND p.image_blob_hash IS NOT NULL"
                ),
                {"d": ds},
            ).scalar_one()
        )
        configs = conn.execute(
            text(
                "SELECT e.config_hash, count(*), max(m.slug) FROM enrichment e"
                " JOIN page p ON p.id = e.target_id JOIN document d ON d.id = p.document_id"
                " LEFT JOIN model m ON m.id = e.model_id"
                " WHERE e.target_type = 'page' AND e.kind = 'caption' AND d.dataset_id = :d"
                " AND e.prompt_version = :p GROUP BY e.config_hash"
            ),
            {"d": ds, "p": prompt},
        ).all()
        if not configs:
            typer.echo(f"{dataset} / {prompt}: 0/{total} captioned (no captions yet)")
            return
        for config_hash, done, slug in configs:
            recent = conn.execute(
                text(
                    "SELECT count(*) FROM enrichment e JOIN page p ON p.id = e.target_id"
                    " JOIN document d ON d.id = p.document_id"
                    " WHERE e.config_hash = :h AND d.dataset_id = :d"
                    " AND e.created_at > now() - :w * interval '1 minute'"
                ),
                {"h": config_hash, "d": ds, "w": window_min},
            ).scalar_one()
            last = conn.execute(
                text(
                    "SELECT e.metadata -> 'allowance', e.created_at FROM enrichment e"
                    " JOIN page p ON p.id = e.target_id JOIN document d ON d.id = p.document_id"
                    " WHERE e.config_hash = :h AND d.dataset_id = :d"
                    " ORDER BY e.created_at DESC LIMIT 1"
                ),
                {"h": config_hash, "d": ds},
            ).one()
            rate_per_h = recent / (window_min / 60.0)
            remaining = total - done
            eta = f"{remaining / rate_per_h:.1f} h" if rate_per_h > 0 else "n/a"
            allowance = last[0]
            allowance_txt = "n/a"
            if allowance:
                parts = [
                    f"{k} {v.get('used_percent')}%" for k, v in allowance.items() if v is not None
                ]
                allowance_txt = ", ".join(parts)
            typer.echo(
                f"{dataset} / {prompt} [{slug or '?'} {config_hash[:12]}]: {done}/{total} "
                f"({100.0 * done / max(total, 1):.1f}%), rate {rate_per_h:.0f}/h, ETA {eta}, "
                f"last allowance: {allowance_txt}, last caption {last[1]:%Y-%m-%d %H:%M:%S}"
            )


@app.command()
def export(
    out: Annotated[
        Path, typer.Option("--out", help="A .parquet file, or a directory (HF layout).")
    ],
    dataset: str = typer.Option(..., "--dataset"),
    prompt: str = typer.Option("dense_v1", "--prompt"),
    captioner: str | None = typer.Option(None, "--captioner", help="Kind, to derive the hash."),
    model: str | None = typer.Option(None, "--model"),
    param: Annotated[list[str], typer.Option("--param")] = [],  # noqa: B006
    config_hash: str | None = typer.Option(None, "--config-hash"),
    version: str | None = typer.Option(None, "--version"),
    drop_metadata: Annotated[
        list[str],
        typer.Option("--drop-metadata", help="Per-caption metadata key to omit (repeatable)."),
    ] = [],  # noqa: B006
) -> None:
    """Export a caption set (Parquet / HF-dataset layout) for later `caption import`."""
    from mmrag.enrich import caption_config_hash, export_captions

    engine = _engine()
    ds = _dataset_id(engine, dataset, version)
    cap = None
    if captioner:
        cap = _captioner(captioner, model, param)
        config_hash = caption_config_hash(cap, prompt)
    if config_hash is None:
        with engine.connect() as conn:
            hashes = [
                r[0]
                for r in conn.execute(
                    text(
                        "SELECT DISTINCT e.config_hash FROM enrichment e JOIN page p"
                        " ON p.id = e.target_id JOIN document d ON d.id = p.document_id"
                        " WHERE d.dataset_id = :d AND e.prompt_version = :p"
                    ),
                    {"d": ds, "p": prompt},
                )
            ]
        if len(hashes) != 1:
            typer.echo(
                f"error: {len(hashes)} caption configs for prompt {prompt!r}; "
                "pass --captioner or --config-hash",
                err=True,
            )
            raise typer.Exit(2)
        config_hash = hashes[0]
    assert config_hash is not None
    rep = export_captions(
        engine, ds, config_hash, out, captioner=cap, drop_metadata=tuple(drop_metadata)
    )
    typer.echo(f"exported {rep.rows} captions (config_hash {rep.config_hash[:12]}) to {rep.path}")


@app.command("import")
def import_(
    path: Annotated[Path, typer.Option("--path", help="Caption set file or directory.")],
    dataset: str = typer.Option(..., "--dataset"),
    version: str | None = typer.Option(None, "--version"),
) -> None:
    """Import a caption set into the database (no captioner calls)."""
    from mmrag.enrich import import_captions

    engine = _engine()
    rep = import_captions(engine, _dataset_id(engine, dataset, version), path)
    typer.echo(
        f"imported {rep.imported} (skipped existing {rep.skipped_existing}, "
        f"pages missing {rep.missing_pages}) config_hash {rep.config_hash}"
    )
