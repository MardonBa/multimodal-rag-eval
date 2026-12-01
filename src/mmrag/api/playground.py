"""Playground routes: list runnable pipelines, find dataset queries, run an ad hoc query.

Thin wrappers over `mmrag.playground.PlaygroundSession` (read-only: nothing is written).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from mmrag.api import models as m
from mmrag.playground import PlaygroundError, PlaygroundSession


def router(session: PlaygroundSession) -> APIRouter:
    r = APIRouter(tags=["playground"])

    @r.get("/api/playground/pipelines", response_model=list[m.PlaygroundPipeline])
    def pipelines(dataset: str | None = None) -> list[m.PlaygroundPipeline]:  # pyright: ignore[reportUnusedFunction]
        return session.pipelines(dataset)

    @r.get("/api/playground/queries", response_model=list[m.PlaygroundQueryOption])
    def dataset_queries(  # pyright: ignore[reportUnusedFunction]
        dataset: str,
        q: Annotated[str, Query(max_length=500)] = "",
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> list[m.PlaygroundQueryOption]:
        return session.dataset_queries(dataset, q, limit)

    @r.post("/api/playground/query", response_model=m.PlaygroundResults)
    def run_query(body: m.PlaygroundQueryIn) -> m.PlaygroundResults:  # pyright: ignore[reportUnusedFunction]
        if body.query_id is not None and body.query:
            raise HTTPException(status_code=400, detail="give query or query_id, not both")
        try:
            return session.query(
                body.pipeline,
                body.query,
                query_id=body.query_id,
                k=body.k,
                candidate_k=body.candidate_k,
            )
        except PlaygroundError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    return r
