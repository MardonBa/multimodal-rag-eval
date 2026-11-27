"""`mmrag` command-line entry point. Workstreams add sub-apps (dataset, chunk, embed, ...)."""

from __future__ import annotations

import typer

import mmrag
from mmrag.cli import (
    annotate_cmd,
    bundle_cmd,
    caption_cmd,
    chunk_cmd,
    dataset_cmd,
    embed_cmd,
    export_cmd,
    index_cmd,
    report_cmd,
    rerank_cmd,
    run_cmd,
    runs_cmd,
    score_cmd,
    serve_cmd,
)
from mmrag.cli import db as db_cli
from mmrag.cli.doctor import doctor

app = typer.Typer(
    name="mmrag",
    help="Local, reproducible benchmark for multimodal RAG retrieval quality and latency.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(db_cli.app, name="db")
app.add_typer(dataset_cmd.app, name="dataset")
app.add_typer(chunk_cmd.app, name="chunk")
app.add_typer(embed_cmd.app, name="embed")
app.add_typer(index_cmd.app, name="index")
app.add_typer(caption_cmd.app, name="caption")
app.add_typer(rerank_cmd.app, name="rerank")
app.add_typer(score_cmd.app, name="score")
app.command("run")(run_cmd.run)
app.add_typer(runs_cmd.app, name="runs")
app.add_typer(export_cmd.app, name="export")
app.add_typer(bundle_cmd.app, name="bundle")
app.add_typer(report_cmd.app, name="report")
app.add_typer(annotate_cmd.app, name="annotate")
app.command()(doctor)
app.command("serve")(serve_cmd.serve)
app.command("api-schema")(serve_cmd.api_schema)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"mmrag {mmrag.__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show the version and exit."
    ),
) -> None:
    """mmrag: see `docs/DESIGN.md` and `docs/IMPLEMENTATION.md`."""


if __name__ == "__main__":  # pragma: no cover
    app()
