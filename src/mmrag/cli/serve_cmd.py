"""`mmrag serve` (the API + web UI) and `mmrag api-schema` (the frozen OpenAPI document)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

SCHEMA_PATH = Path("web/openapi.json")


def serve(
    host: Annotated[str, typer.Option("--host", help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Port to listen on.")] = 8765,
    reload: Annotated[bool, typer.Option("--reload", help="Restart on code changes.")] = False,
) -> None:
    """Serve the API and the built web UI (local, single user, no auth)."""
    import uvicorn

    if host not in ("127.0.0.1", "localhost", "::1"):
        typer.echo(f"warning: binding {host}: the API has no authentication", err=True)
    typer.echo(f"mmrag UI: http://{'localhost' if host == '127.0.0.1' else host}:{port}/")
    uvicorn.run("mmrag.api.app:create_app", factory=True, host=host, port=port, reload=reload)


def api_schema(
    out: Annotated[
        Path, typer.Option("--out", help="Where to write the OpenAPI document.")
    ] = SCHEMA_PATH,
) -> None:
    """Write the API's OpenAPI document (checked in at web/openapi.json)."""
    from mmrag.api.app import openapi_schema

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(openapi_schema(), indent=2, sort_keys=True) + "\n")
    typer.echo(f"wrote {out}")
