"""`mmrag doctor`: check that the local environment can run benchmarks."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from typing import Literal

import typer
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

import mmrag
from mmrag.core.blobstore import BlobStore
from mmrag.core.codeversion import code_version
from mmrag.core.hardware import detect_hardware
from mmrag.core.settings import OPTIONAL_API_KEYS, Settings, load_settings
from mmrag.db import engine as db

Status = Literal["ok", "warn", "fail", "info"]
_ICON = {"ok": "✓", "warn": "!", "fail": "✗", "info": "·"}
_COLOR = {"ok": "green", "warn": "yellow", "fail": "red", "info": "white"}

CAPTION_CLIS = ("muse", "claude", "gemini", "codex")


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str


def _docker() -> Check:
    if shutil.which("docker") is None:
        return Check("docker", "warn", "docker not found (fine if Postgres runs elsewhere)")
    try:
        subprocess.run(["docker", "info"], capture_output=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return Check("docker", "warn", "docker installed but the daemon isn't reachable")
    return Check("docker", "ok", "daemon reachable")


def _database(settings: Settings) -> list[Check]:
    safe_url = settings.database_url.split("@")[-1]
    try:
        eng = db.make_engine(settings.database_url)
        with eng.connect() as conn:
            version = conn.execute(text("SHOW server_version")).scalar_one()
            available = conn.execute(
                text("SELECT default_version FROM pg_available_extensions WHERE name = 'vector'")
            ).scalar_one_or_none()
            installed = conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).scalar_one_or_none()
        current = db.current_revision(eng)
    except SQLAlchemyError as exc:
        reason = str(exc.__cause__ or exc).splitlines()[0]
        return [
            Check(
                "database",
                "fail",
                f"cannot connect to {safe_url}: {reason}. Run `docker compose up -d`.",
            )
        ]
    checks = [Check("database", "ok", f"Postgres {version} at {safe_url}")]
    if installed:
        checks.append(Check("pgvector", "ok", f"vector {installed} installed"))
    elif available:
        checks.append(Check("pgvector", "warn", f"vector {available} available; run migrations"))
    else:
        checks.append(Check("pgvector", "fail", "pgvector extension not available on server"))
    head = db.head_revision(settings.database_url)
    if current == head:
        checks.append(Check("migrations", "ok", f"at head ({head})"))
    else:
        checks.append(
            Check("migrations", "fail", f"at {current}, head is {head}: run `mmrag db migrate`")
        )
    return checks


def run_checks(settings: Settings) -> list[Check]:
    checks: list[Check] = [
        Check("mmrag", "info", f"{mmrag.__version__} ({code_version()})"),
        _docker(),
        *_database(settings),
    ]
    store = BlobStore(settings.blob_dir)
    if store.is_writable():
        checks.append(Check("blob store", "ok", str(settings.blob_dir)))
    else:
        checks.append(Check("blob store", "fail", f"{settings.blob_dir} is not writable"))

    hw = detect_hardware()
    accel = f", {hw.accelerator}" if hw.accelerator else ""
    checks.append(
        Check(
            "device",
            "info",
            f"{hw.device} ({hw.device_source}{accel}); {hw.cpu}, {hw.ram_gb} GB RAM"
            + (", in Docker" if hw.in_docker else ""),
        )
    )
    if hw.in_docker and hw.device == "cpu":
        checks.append(Check("device", "warn", "running in Docker: no GPU, latency will be CPU"))

    for key, purpose in OPTIONAL_API_KEYS.items():
        present = settings.api_key(key) is not None
        checks.append(
            Check(key, "info", f"{'set' if present else 'not set'} ({purpose}; optional)")
        )
    found = [c for c in CAPTION_CLIS if shutil.which(c)]
    checks.append(
        Check("caption CLIs", "info", ", ".join(found) if found else "none found (optional)")
    )
    return checks


def doctor() -> None:
    """Check Docker, database, migrations, blob store, device, and optional keys."""
    checks = run_checks(load_settings())
    width = max(len(c.name) for c in checks)
    for c in checks:
        icon = typer.style(_ICON[c.status], fg=_COLOR[c.status], bold=True)
        typer.echo(f" {icon} {c.name.ljust(width)}  {c.detail}")
    failed = [c for c in checks if c.status == "fail"]
    if failed:
        typer.secho(f"\n{len(failed)} check(s) failed.", fg="red", bold=True)
        raise typer.Exit(code=1)
    typer.secho("\nAll required checks passed.", fg="green", bold=True)
