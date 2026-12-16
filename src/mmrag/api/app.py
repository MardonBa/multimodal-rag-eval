"""FastAPI application: the read-only API (IMPLEMENTATION.md §6.2) and the built web UI.

Run it with `mmrag serve`. The built frontend lives in `mmrag/api/static/` (written by
`npm run build` in `web/`); when it is missing, `/` explains how to build it.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import Engine

import mmrag
from mmrag.api import models as m
from mmrag.api import queries
from mmrag.core.blobstore import BlobNotFoundError, BlobStore
from mmrag.core.settings import OPTIONAL_API_KEYS, Settings, load_settings
from mmrag.db import engine as db
from mmrag.interfaces.contract_v1 import CONTRACT_VERSION

if TYPE_CHECKING:
    from mmrag.run.resolver import Resolver

STATIC_DIR = Path(__file__).parent / "static"
API_TITLE = "mmrag"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ERRORS: dict[int | str, dict[str, Any]] = {
    400: {"model": m.ErrorEnvelope, "description": "Rejected request"},
    404: {"model": m.ErrorEnvelope, "description": "Not found"},
    422: {"model": m.ErrorEnvelope, "description": "Invalid request"},
}


def _error(status: int, code: str, message: str, detail: Any = None) -> JSONResponse:
    body = m.ErrorEnvelope(error=m.ErrorBody(code=code, message=message, detail=detail))
    return JSONResponse(status_code=status, content=body.model_dump())


def _media_type(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "application/octet-stream"


def _thumbnail(data: bytes, width: int) -> bytes:
    """Downscale (never upscale) to `width` pixels wide, as JPEG."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("RGB")
        if img.width > width:
            img = img.resize(
                (width, round(img.height * width / img.width)), Image.Resampling.LANCZOS
            )
        out = io.BytesIO()
        img.save(out, "JPEG", quality=82, optimize=True)
        return out.getvalue()


def _not_found(what: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"{what} not found")


@lru_cache(maxsize=1)
def _hardware() -> tuple[str, str]:
    from mmrag.core.hardware import detect_hardware

    hw = detect_hardware()
    return hw.device, f"{hw.cpu}, {hw.accelerator or 'no accelerator'}, {hw.ram_gb:.0f} GB"


def create_app(
    settings: Settings | None = None,
    engine: Engine | None = None,
    static_dir: Path | None = STATIC_DIR,
    blobs: BlobStore | None = None,
    resolver: Resolver | None = None,
) -> FastAPI:
    """The app. `resolver` builds the playground's models and retrievers (default: the real
    `DefaultResolver`; tests pass a `FakeResolver`). The session is at `app.state.playground`."""
    settings = settings or load_settings()
    eng = engine or db.make_engine(settings.database_url)
    blobs = blobs or BlobStore(settings.blob_dir)
    app = FastAPI(
        title=API_TITLE,
        version=mmrag.__version__,
        description="Read-only API over mmrag runs, results and ground truth.",
        responses=_ERRORS,
    )

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        code = {400: "bad_request", 404: "not_found"}.get(
            exc.status_code, f"http_{exc.status_code}"
        )
        return _error(exc.status_code, code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        return _error(422, "invalid_request", "request failed validation", exc.errors())

    @app.get("/api/meta", response_model=m.Meta, tags=["meta"])
    def meta() -> m.Meta:  # pyright: ignore[reportUnusedFunction]
        device, hardware = _hardware()
        return m.Meta(
            version=mmrag.__version__,
            contract_version=CONTRACT_VERSION,
            device=device,
            hardware=hardware,
            api_keys_present=[k for k in OPTIONAL_API_KEYS if settings.api_key(k)],
        )

    @app.get("/api/experiments", response_model=list[m.Experiment], tags=["runs"])
    def experiments() -> list[m.Experiment]:  # pyright: ignore[reportUnusedFunction]
        return queries.list_experiments(eng)

    @app.get("/api/runs", response_model=m.RunList, tags=["runs"])
    def runs(  # pyright: ignore[reportUnusedFunction]
        experiment: str | None = None,
        dataset: str | None = None,
        status: str | None = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=1000)] = 500,
    ) -> m.RunList:
        return queries.list_runs(
            eng, experiment=experiment, dataset=dataset, status=status, offset=offset, limit=limit
        )

    @app.get("/api/runs/{run_id}", response_model=m.RunDetail, tags=["runs"])
    def run(run_id: int) -> m.RunDetail:  # pyright: ignore[reportUnusedFunction]
        found = queries.get_run(eng, run_id)
        if found is None:
            raise _not_found(f"run {run_id}")
        return found

    @app.get("/api/runs/{run_id}/queries", response_model=m.QueryScoreList, tags=["runs"])
    def run_queries(  # pyright: ignore[reportUnusedFunction]
        run_id: int,
        sort: Annotated[str, Query(pattern="^(ndcg|id)$")] = "ndcg",
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=2000)] = 500,
    ) -> m.QueryScoreList:
        found = queries.list_run_queries(eng, run_id, offset=offset, limit=limit, sort=sort)
        if found is None:
            raise _not_found(f"run {run_id}")
        return found

    @app.get("/api/runs/{run_id}/queries/{query_id}", response_model=m.QueryResults, tags=["runs"])
    def run_query(run_id: int, query_id: int) -> m.QueryResults:  # pyright: ignore[reportUnusedFunction]
        found = queries.get_run_query(eng, run_id, query_id)
        if found is None:
            raise _not_found(f"results for query {query_id} in run {run_id}")
        return found

    @app.get(
        "/api/blobs/{digest}",
        tags=["blobs"],
        response_class=Response,
        responses={200: {"content": {"image/png": {}, "image/jpeg": {}, "image/webp": {}}}},
    )
    def blob(  # pyright: ignore[reportUnusedFunction]
        digest: str,
        w: Annotated[
            int | None,
            Query(ge=32, le=2048, description="Downscale an image to this width (JPEG)."),
        ] = None,
    ) -> Response:
        if not _SHA256.match(digest):
            raise _not_found(f"blob {digest}")
        try:
            data = blobs.get_bytes(digest)
        except BlobNotFoundError as exc:
            raise _not_found(f"blob {digest}") from exc
        media = _media_type(data)
        if w is not None and media.startswith("image/"):
            data, media = _thumbnail(data, w), "image/jpeg"
        return Response(
            data,
            media_type=media,
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    @app.get("/api/report.md", tags=["report"], response_class=PlainTextResponse)
    def report_markdown(  # pyright: ignore[reportUnusedFunction]
        experiment: str | None = None,
        runs: Annotated[str | None, Query(pattern=r"^\d+(,\d+)*$")] = None,
    ) -> PlainTextResponse:
        from mmrag.export import ExportError
        from mmrag.export.report import ReportOptions, load_from_db, render_report

        if bool(experiment) == bool(runs):
            raise HTTPException(status_code=422, detail="give exactly one of experiment or runs")
        ids = [int(x) for x in runs.split(",")] if runs else None
        try:
            data = load_from_db(eng, experiment=experiment, run_ids=ids)
        except ExportError as exc:
            raise _not_found(str(exc)) from exc
        return PlainTextResponse(render_report(data, ReportOptions()), media_type="text/markdown")

    from mmrag.api.annotation import router as annotation_router

    app.include_router(annotation_router(eng, blobs, settings.data_dir))

    from mmrag.api.playground import router as playground_router
    from mmrag.playground import PlaygroundSession

    if resolver is None:
        from mmrag.run.resolver import DefaultResolver

        resolver = DefaultResolver()
    app.state.playground = PlaygroundSession(eng, blobs, resolver)
    app.include_router(playground_router(app.state.playground))
    _mount_ui(app, static_dir)
    return app


class _ImmutableStatic(StaticFiles):
    """Vite names every built asset by its content hash, so it can be cached forever."""

    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


def _mount_ui(app: FastAPI, static_dir: Path | None) -> None:
    index = static_dir / "index.html" if static_dir else None
    if static_dir is None or index is None or not index.exists():

        @app.get("/", include_in_schema=False)
        def no_ui() -> HTMLResponse:  # pyright: ignore[reportUnusedFunction]
            return HTMLResponse(
                "<h1>mmrag API</h1><p>The web UI isn't built. Run <code>npm install && npm run "
                "build</code> in <code>web/</code>, or use the API at <a href='/docs'>/docs</a>."
                "</p>"
            )

        return
    assets = static_dir / "assets"
    if assets.exists():
        app.mount("/assets", _ImmutableStatic(directory=assets), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> Response:  # pyright: ignore[reportUnusedFunction]
        if path.startswith("api/"):
            return _error(404, "not_found", f"/{path} not found")
        candidate = (static_dir / path).resolve()
        if path and candidate.is_file() and static_dir.resolve() in candidate.parents:
            return FileResponse(candidate)
        # client-side routes: always revalidate, so a rebuilt UI shows up on the next load
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


def openapi_schema(app: FastAPI | None = None) -> dict[str, Any]:
    """The OpenAPI document, as checked in at `web/openapi.json`."""
    from fastapi.openapi.utils import get_openapi

    target = app or create_app(
        Settings(database_url="postgresql+psycopg://unused@localhost/unused", data_dir=Path(".")),
        static_dir=None,
    )
    return get_openapi(
        title=target.title,
        version="contract",  # stable: don't churn the file on every package version bump
        description=target.description,
        routes=target.routes,
    )
