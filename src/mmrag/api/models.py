"""Response models for the HTTP API. They define the frozen contract (`web/openapi.json`)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    code: str
    message: str
    detail: Any | None = None


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class Meta(BaseModel):
    version: str
    contract_version: int
    device: str
    hardware: str
    api_keys_present: list[str] = Field(description="Names of optional API keys that are set.")


class Locator(BaseModel):
    """A region of source content (DESIGN.md §5). Boxes are normalized [x0, y0, x1, y1] on 0-1."""

    document: str
    page_no: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    bboxes: list[list[float]] | None = None


class MetricValue(BaseModel):
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    n: int | None = Field(None, description="Queries the metric was computed over.")


class Experiment(BaseModel):
    name: str
    runs: int
    complete: int
    datasets: list[str]


class StageTiming(BaseModel):
    stage: str
    n: int
    p50_ms: float
    p95_ms: float
    mean_ms: float


class RunSummary(BaseModel):
    id: int
    label: str
    experiment: str | None
    dataset: str | None
    query_set: str | None  # set when the run scored a named (e.g. hand-labeled) query set
    status: str
    chunker: str | None
    retriever: str
    embedder: str | None
    mode: str | None
    dim: int | None
    reranker: str | None
    reranker_mode: str | None
    final_stage: Literal["retrieve", "rerank"]
    device: str
    ndcg10: MetricValue | None
    lift_ndcg10: MetricValue | None
    total_p50_ms: float | None
    started_at: datetime
    finished_at: datetime | None


class RunList(BaseModel):
    total: int
    items: list[RunSummary]


class RunDetail(BaseModel):
    summary: RunSummary
    hardware: str
    code_version: str
    protocol: dict[str, int]
    candidate_k: int | None
    final_ks: list[int]
    notes: str | None
    model_load_ms: float | None
    n_queries: int
    timings: list[StageTiming]
    metrics: dict[str, MetricValue] = Field(
        description="Final-stage page-policy metrics, keyed like `ndcg@10`, `recall@10`, `mrr`."
    )


class QueryScore(BaseModel):
    query_id: int
    external_id: str
    text: str | None
    tags: list[str]
    ndcg10: float | None


class QueryScoreList(BaseModel):
    total: int
    items: list[QueryScore]


class ResultChunk(BaseModel):
    rank: int
    score: float | None
    chunk_id: int
    modality: str
    text: str | None = Field(None, description="Chunk text, cut to 2,000 characters.")
    image_blob: str | None
    spans: list[Locator]
    page_image_blob: str | None = Field(None, description="Image of the first span's page.")
    relevant: bool = Field(description="Covers a gold item under the page policy.")


class GoldItem(BaseModel):
    locator: Locator
    grade: int
    page_image_blob: str | None


class QueryResults(BaseModel):
    run_id: int
    query: QueryScore
    gold: list[GoldItem]
    retrieve: list[ResultChunk]
    rerank: list[ResultChunk] | None
    timings_ms: dict[str, float] = Field(description="Per-stage time for this query (rep 0).")


# --------------------------------------------------------------------------- playground


class PlaygroundPipeline(BaseModel):
    """A pipeline the playground can run: the config and indexes of a completed run."""

    id: int = Field(description="The run whose config and indexes this pipeline uses.")
    run_ids: list[int] = Field(description="Every completed run with this same pipeline.")
    dataset: str
    label: str
    chunker: str | None
    retriever: str
    embedder: str | None
    mode: str | None
    dim: int | None
    reranker: str | None
    reranker_mode: str | None
    candidate_k: int
    ndcg10: float | None = Field(description="nDCG@10 of the run `id` on its query set.")
    supported: bool = Field(description="False when the playground can't build this retriever.")
    reason: str | None = None
    warm: bool = Field(description="Its models and index are loaded in this server process.")


class PlaygroundQueryIn(BaseModel):
    pipeline: int = Field(description="A pipeline id (any completed run id works).")
    query: str | None = Field(None, description="Free query text.")
    query_id: int | None = Field(
        None, description="A benchmark query to run instead of `query` (its gold is shown)."
    )
    k: int = Field(10, ge=1, le=100, description="Results to return per stage.")
    candidate_k: int | None = Field(
        None, ge=1, le=1000, description="First-stage depth; defaults to the run's."
    )


class PlaygroundChunk(ResultChunk):
    first_stage_rank: int | None = Field(
        None, description="For reranked results: the chunk's rank after the first stage."
    )


class PlaygroundQueryOption(BaseModel):
    query_id: int
    external_id: str
    text: str | None
    query_set: str
    n_gold: int


class PlaygroundResults(BaseModel):
    pipeline: PlaygroundPipeline
    query_text: str
    query: QueryScore | None = Field(
        description="The dataset query this text matched exactly (or `query_id`), if any."
    )
    gold: list[GoldItem]
    k: int
    candidate_k: int
    retrieve: list[PlaygroundChunk]
    rerank: list[PlaygroundChunk] | None
    timings_ms: dict[str, float] = Field(
        description="Per-stage time: embed_query (dense), search, rerank, total."
    )
    model_load_ms: float = Field(description="Time spent loading models/indexes for this call.")
    loaded: list[str] = Field(description="Components loaded by this call (empty when warm).")
