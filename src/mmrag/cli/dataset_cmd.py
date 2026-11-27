"""`mmrag dataset` commands (owned by WS-A)."""

from __future__ import annotations

import json
import logging
from typing import Annotated

import typer

from mmrag.core.blobstore import BlobStore
from mmrag.core.settings import load_settings
from mmrag.datasets import (
    ADAPTERS,
    DatasetLoadError,
    IngestValidationError,
    get_adapter,
    ingest_dataset,
    list_datasets,
    validate_stream,
)
from mmrag.datasets.validate import ValidationReport, load_error_report
from mmrag.db.engine import make_engine

app = typer.Typer(help="Validate and ingest datasets.", no_args_is_help=True)

SOURCE_HELP = "hf://<org>/<name>[@revision] or a local directory of Parquet files."
ADAPTER_HELP = f"Format adapter ({', '.join(ADAPTERS)}); auto-detected from the source."
MAP_HELP = "Column mapping `[table.]contract_col=source_col` (repeatable), e.g. corpus_id=_id."


def _parse_map(entries: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for entry in entries or []:
        key, sep, value = entry.partition("=")
        if not sep or not key or not value:
            raise typer.BadParameter(f"expected KEY=VALUE, got {entry!r}", param_hint="--map")
        out[key] = value
    return out


def _print_report(report: ValidationReport) -> None:
    for issue in report.errors:
        typer.echo(f"ERROR   {issue.code}: {issue.message}")
    for issue in report.warnings:
        typer.echo(f"WARNING {issue.code}: {issue.message}")
    typer.echo("summary: " + json.dumps(report.summary, indent=2, default=str))
    typer.echo("valid" if report.ok else f"INVALID ({sum(report.counts.values())} issues)")


@app.command()
def validate(
    source: str = typer.Argument(..., help=SOURCE_HELP),
    adapter: str | None = typer.Option(None, "--adapter", help=ADAPTER_HELP),
    revision: str | None = typer.Option(None, "--revision", help="Hub revision (branch/tag/SHA)."),
    query_language: str | None = typer.Option(
        None, "--query-language", "--query-lang", help="Keep queries in this language (or 'all')."
    ),
    map_: Annotated[list[str] | None, typer.Option("--map", help=MAP_HELP)] = None,
) -> None:
    """Check SOURCE against dataset contract v1 (exit code 1 if it has errors)."""
    try:
        loader = get_adapter(
            adapter, source, query_language=query_language, column_map=_parse_map(map_)
        )
        report = validate_stream(loader.stream(source, revision))
    except DatasetLoadError as exc:
        report = load_error_report(exc)
    _print_report(report)
    raise typer.Exit(0 if report.ok else 1)


@app.command()
def ingest(
    source: str = typer.Argument(..., help=SOURCE_HELP),
    adapter: str | None = typer.Option(None, "--adapter", help=ADAPTER_HELP),
    slug: str | None = typer.Option(None, "--slug", help="Dataset slug (default: source name)."),
    revision: str | None = typer.Option(None, "--revision", help="Hub revision (branch/tag/SHA)."),
    query_language: str | None = typer.Option(
        None, "--query-language", "--query-lang", help="Keep queries in this language (or 'all')."
    ),
    map_: Annotated[list[str] | None, typer.Option("--map", help=MAP_HELP)] = None,
) -> None:
    """Ingest SOURCE into the database (idempotent; re-running adds no rows)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    settings = load_settings()
    engine = make_engine(settings.database_url)
    try:
        report = ingest_dataset(
            engine,
            BlobStore(settings.blob_dir),
            source,
            adapter=adapter,
            revision=revision,
            slug=slug,
            query_language=query_language,
            column_map=_parse_map(map_) or None,
        )
    except IngestValidationError as exc:
        _print_report(exc.report)
        raise typer.Exit(1) from exc
    except DatasetLoadError as exc:
        typer.echo(f"ERROR {exc.code}: {exc}")
        raise typer.Exit(1) from exc
    typer.echo(f"dataset {report.slug} version {report.version} (id {report.dataset_id})")
    typer.echo(f"query set id {report.query_set_id}")
    typer.echo("counts: " + json.dumps(report.counts, indent=2, default=str))
    for warning in report.warnings:
        typer.echo(f"WARNING {warning}")


@app.command("list")
def list_() -> None:
    """List ingested datasets."""
    engine = make_engine(load_settings().database_url)
    rows = list_datasets(engine)
    if not rows:
        typer.echo("no datasets ingested")
    for r in rows:
        typer.echo(
            f"{r['id']:>4}  {r['slug']:<28} {r['version'][:14]:<14} "
            f"pages={r['pages']:<6} queries={r['queries']:<5} loader={r['loader']}"
        )
