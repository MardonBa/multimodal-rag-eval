"""`mmrag run <experiment.yaml>` (owned by WS-G). Registered as a single command in main.py.

A *suite* file (`suite: [a.yaml, b.yaml, ...]`, paths relative to the suite file) runs its
experiments in order, each in its own subprocess so every model is freed between experiments.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from sqlalchemy.exc import OperationalError

from mmrag.core.blobstore import BlobStore
from mmrag.core.settings import load_settings
from mmrag.db import engine as db
from mmrag.run import ExperimentError, execute, format_plan, format_summary, load_experiment


def run(
    experiment: Annotated[
        Path, typer.Argument(help="Experiment YAML (see docs/IMPLEMENTATION.md WS-G).")
    ],
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the plan without running.")
    ] = False,
) -> None:
    """Run an experiment matrix, or a suite of them (resumable)."""
    members = suite_members(experiment)
    if members is not None:
        _run_suite(members, dry_run)
        return
    try:
        exp = load_experiment(experiment)
    except ExperimentError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    settings = load_settings()
    engine = db.make_engine(settings.database_url)
    try:
        summary = execute(
            exp,
            engine=engine,
            blobs=BlobStore(settings.blob_dir),
            dry_run=dry_run,
            on_plan=lambda plan: typer.echo(format_plan(plan)),
        )
    except OperationalError as exc:
        typer.echo(f"error: cannot reach the database ({exc.__class__.__name__})", err=True)
        raise typer.Exit(code=1) from exc
    except LookupError as exc:  # e.g. the experiment's `query_set` isn't in a dataset
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if dry_run:
        return
    typer.echo(format_summary(summary))
    if summary.failed:
        raise typer.Exit(code=1)


def suite_members(path: Path) -> list[Path] | None:
    """The experiment files of a suite YAML (`suite: [...]`), or None for a plain experiment."""
    try:
        doc: Any = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        return None  # let load_experiment report it
    if not isinstance(doc, dict) or "suite" not in doc:
        return None
    entries: Any = doc["suite"]  # pyright: ignore[reportUnknownVariableType]
    if not isinstance(entries, list) or not entries:
        typer.echo(f"error: {path}: `suite` must be a non-empty list of experiment files", err=True)
        raise typer.Exit(code=2)
    members = [path.parent / str(e) for e in entries]  # pyright: ignore[reportUnknownVariableType]
    for m in members:
        if not m.is_file():
            typer.echo(f"error: {path}: suite member {m} not found", err=True)
            raise typer.Exit(code=2)
        if suite_members(m) is not None:
            typer.echo(f"error: {path}: suite member {m} is itself a suite", err=True)
            raise typer.Exit(code=2)
    return members


def _run_suite(members: list[Path], dry_run: bool) -> None:
    failed: list[str] = []
    for i, member in enumerate(members, 1):
        typer.echo(f"== [{i}/{len(members)}] {member}")
        argv = [sys.executable, "-m", "mmrag.cli.main", "run", str(member)]
        if dry_run:
            argv.append("--dry-run")
        if subprocess.run(argv, check=False).returncode != 0:
            failed.append(str(member))
    if failed:
        typer.echo(f"suite finished with failures: {', '.join(failed)}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"suite finished: {len(members)} experiment(s)")
