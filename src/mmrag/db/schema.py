"""Database schema (DESIGN.md §6). Source of truth for Alembic migrations.

Conventions:
- `id` columns are bigint identities.
- Enumerations are TEXT + CHECK constraints (easier to evolve than Postgres enums).
- Locator columns (DESIGN.md §5) are shared by `chunk_span` and `gold_evidence`:
  document_id, page_no (1-based), char_start/char_end, bboxes (n x 4, normalized 0-1),
  t_start_ms/t_end_ms.
- Phase 3 graph tables are intentionally not created yet.

Schema changes after M0 need review: they affect every workstream.
"""

from __future__ import annotations

from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Computed,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    Numeric,
    PrimaryKeyConstraint,
    SmallInteger,
    Table,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

metadata = MetaData(naming_convention=NAMING_CONVENTION)


def _id() -> Column[Any]:
    return Column("id", BigInteger, Identity(always=False), primary_key=True)


def _fk(name: str, target: str, *, nullable: bool = False, cascade: bool = True) -> Column[Any]:
    return Column(
        name,
        BigInteger,
        ForeignKey(target, ondelete="CASCADE" if cascade else "RESTRICT"),
        nullable=nullable,
        index=True,
    )


def _created_at() -> Column[Any]:
    return Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now())


def _jsonb(name: str) -> Column[Any]:
    return Column(name, JSONB, nullable=False, server_default=text("'{}'::jsonb"))


def _in(column: str, values: list[str], *, nullable: bool = False) -> str:
    quoted = ", ".join(f"'{v}'" for v in values)
    expr = f"{column} IN ({quoted})"
    return f"({column} IS NULL OR {expr})" if nullable else expr


def _locator_columns() -> list[Column[Any]]:
    return [
        _fk("document_id", "document.id"),
        Column("page_no", Integer, nullable=True),
        Column("char_start", Integer, nullable=True),
        Column("char_end", Integer, nullable=True),
        Column("bboxes", ARRAY(Double, dimensions=2), nullable=True),
        Column("t_start_ms", BigInteger, nullable=True),
        Column("t_end_ms", BigInteger, nullable=True),
    ]


def _locator_checks() -> list[CheckConstraint]:
    return [
        CheckConstraint("page_no IS NULL OR page_no >= 1", name="page_no_1_based"),
        CheckConstraint(
            "(char_start IS NULL) = (char_end IS NULL)", name="char_span_both_or_neither"
        ),
        CheckConstraint(
            "char_start IS NULL OR (char_start >= 0 AND char_end >= char_start)",
            name="char_span_order",
        ),
        CheckConstraint(
            "(char_start IS NULL AND bboxes IS NULL) OR page_no IS NOT NULL",
            name="sub_page_needs_page",
        ),
        CheckConstraint(
            "bboxes IS NULL OR (array_ndims(bboxes) = 2 AND array_length(bboxes, 2) = 4)",
            name="bboxes_shape",
        ),
        CheckConstraint("(t_start_ms IS NULL) = (t_end_ms IS NULL)", name="time_both_or_neither"),
    ]


# --------------------------------------------------------------------------- 6.1 Corpus

dataset = Table(
    "dataset",
    metadata,
    _id(),
    Column("slug", Text, nullable=False),
    Column("name", Text, nullable=False),
    Column("version", Text, nullable=False),
    Column("work_type", Text, nullable=True),
    Column("modalities", ARRAY(Text), nullable=False, server_default=text("'{}'")),
    Column("source_url", Text, nullable=True),
    Column("license", Text, nullable=True),
    Column("loader", Text, nullable=False),
    Column("loader_version", Text, nullable=False),
    Column("contract_version", Integer, nullable=False, server_default=text("1")),
    _jsonb("metadata"),
    _created_at(),
    UniqueConstraint("slug", "version"),
)

document = Table(
    "document",
    metadata,
    _id(),
    _fk("dataset_id", "dataset.id"),
    Column("external_id", Text, nullable=False),
    Column("title", Text, nullable=True),
    Column("mime_type", Text, nullable=True),
    Column("source_blob_hash", Text, nullable=True),
    Column("page_count", Integer, nullable=True),
    _jsonb("metadata"),
    UniqueConstraint("dataset_id", "external_id"),
)

page = Table(
    "page",
    metadata,
    _id(),
    _fk("document_id", "document.id"),
    Column("page_no", Integer, nullable=False),
    # Contract `corpus_id` of this page; unique within a dataset (enforced at ingest).
    Column("external_id", Text, nullable=False, index=True),
    Column("image_blob_hash", Text, nullable=True),
    Column("width_px", Integer, nullable=True),
    Column("height_px", Integer, nullable=True),
    Column("dpi", Integer, nullable=True),
    Column("canonical_text", Text, nullable=True),
    Column("text_source", Text, nullable=True),
    Column("text_extractor", Text, nullable=True),
    Column("text_extractor_version", Text, nullable=True),
    # Parsed canonical text for page lookup in the annotation UI (migration 0002); not used by
    # any benchmark retriever (BM25 is bm25s, DESIGN.md §4).
    Column(
        "text_tsv",
        TSVECTOR,
        Computed("to_tsvector('english', coalesce(canonical_text, ''))", persisted=True),
    ),
    _jsonb("metadata"),
    UniqueConstraint("document_id", "page_no"),
    CheckConstraint("page_no >= 1", name="page_no_1_based"),
    CheckConstraint(_in("text_source", ["native", "ocr"], nullable=True), name="text_source"),
    CheckConstraint(
        "canonical_text IS NOT NULL OR image_blob_hash IS NOT NULL", name="has_content"
    ),
    Index("ix_page_text_tsv", "text_tsv", postgresql_using="gin"),
)

element = Table(
    "element",
    metadata,
    _id(),
    _fk("page_id", "page.id"),
    Column("parse_config_hash", Text, nullable=False),
    Column("type", Text, nullable=False),
    Column("bbox", ARRAY(Double), nullable=True),
    Column("char_start", Integer, nullable=True),
    Column("char_end", Integer, nullable=True),
    Column("reading_order", Integer, nullable=True),
    Column("text", Text, nullable=True),
    Column("crop_blob_hash", Text, nullable=True),
    CheckConstraint(
        _in("type", ["text", "title", "table", "figure", "caption", "list"]), name="type"
    ),
    CheckConstraint("bbox IS NULL OR array_length(bbox, 1) = 4", name="bbox_shape"),
)

# --------------------------------------------------------------------------- 6.3 Models

model = Table(
    "model",
    metadata,
    _id(),
    Column("slug", Text, nullable=False, unique=True),
    Column("role", Text, nullable=False),
    Column("provider", Text, nullable=False),
    Column("model_id", Text, nullable=False),
    Column("revision", Text, nullable=True),
    Column("execution", Text, nullable=False),
    Column("modalities", ARRAY(Text), nullable=False, server_default=text("'{}'")),
    _jsonb("capabilities"),
    Column("license", Text, nullable=True),
    _created_at(),
    CheckConstraint(
        _in("role", ["embedder", "reranker", "captioner", "generator", "judge"]), name="role"
    ),
    CheckConstraint(_in("execution", ["local", "api"]), name="execution"),
)

enrichment = Table(
    "enrichment",
    metadata,
    _id(),
    Column("target_type", Text, nullable=False),
    Column("target_id", BigInteger, nullable=False),
    Column("kind", Text, nullable=False),
    _fk("model_id", "model.id", nullable=True, cascade=False),
    Column("prompt_version", Text, nullable=True),
    Column("config_hash", Text, nullable=False, index=True),
    Column("text", Text, nullable=False),
    Column("latency_ms", Double, nullable=True),
    Column("input_tokens", Integer, nullable=True),
    Column("output_tokens", Integer, nullable=True),
    Column("cost_usd", Numeric(12, 6), nullable=True),
    _jsonb("metadata"),
    _created_at(),
    UniqueConstraint("target_type", "target_id", "config_hash"),
    CheckConstraint(_in("target_type", ["page", "element", "chunk"]), name="target_type"),
    CheckConstraint(_in("kind", ["caption", "ocr", "summary"]), name="kind"),
)

# --------------------------------------------------------------------------- 6.2 Chunks

chunk_set = Table(
    "chunk_set",
    metadata,
    _id(),
    _fk("dataset_id", "dataset.id"),
    Column("chunker", Text, nullable=False),
    Column("chunker_version", Text, nullable=False),
    _jsonb("params"),
    Column("config_hash", Text, nullable=False, unique=True),
    _jsonb("stats"),
    Column("status", Text, nullable=False, server_default=text("'pending'")),
    _created_at(),
    CheckConstraint(_in("status", ["pending", "building", "complete", "failed"]), name="status"),
)

chunk = Table(
    "chunk",
    metadata,
    _id(),
    _fk("chunk_set_id", "chunk_set.id"),
    _fk("document_id", "document.id"),
    Column("ordinal", Integer, nullable=False),
    Column("modality", Text, nullable=False),
    Column("text", Text, nullable=True),
    Column("image_blob_hash", Text, nullable=True),
    Column("token_count", Integer, nullable=True),
    _jsonb("metadata"),
    UniqueConstraint("chunk_set_id", "document_id", "ordinal"),
    CheckConstraint(_in("modality", ["text", "image", "mixed"]), name="modality"),
    CheckConstraint("text IS NOT NULL OR image_blob_hash IS NOT NULL", name="has_content"),
)

chunk_span = Table(
    "chunk_span",
    metadata,
    _id(),
    _fk("chunk_id", "chunk.id"),
    *_locator_columns(),
    *_locator_checks(),
)

# --------------------------------------------------------------------------- 6.5 Hardware

hardware = Table(
    "hardware",
    metadata,
    _id(),
    Column("fingerprint_hash", Text, nullable=False, unique=True),
    Column("os", Text, nullable=False),
    Column("cpu", Text, nullable=False),
    Column("ram_gb", Double, nullable=False),
    Column("accelerator", Text, nullable=True),
    Column("device", Text, nullable=False),
    Column("in_docker", Boolean, nullable=False),
    _jsonb("details"),
    _created_at(),
    CheckConstraint(_in("device", ["mps", "cuda", "cpu"]), name="device"),
)

# --------------------------------------------------------------------------- 6.3 Indexes

embedding_set = Table(
    "embedding_set",
    metadata,
    _id(),
    _fk("chunk_set_id", "chunk_set.id"),
    _fk("model_id", "model.id", cascade=False),
    Column("input_mode", Text, nullable=False),
    Column("enrichment_config_hash", Text, nullable=True),
    Column("dim", Integer, nullable=False),
    Column("normalized", Boolean, nullable=False),
    Column("kind", Text, nullable=False, server_default=text("'single'")),
    _fk("parent_id", "embedding_set.id", nullable=True),
    Column("derivation", Text, nullable=False, server_default=text("'inferred'")),
    Column("config_hash", Text, nullable=False, unique=True),
    _jsonb("build_stats"),
    _fk("hardware_id", "hardware.id", nullable=True, cascade=False),
    Column("status", Text, nullable=False, server_default=text("'pending'")),
    _created_at(),
    CheckConstraint(
        _in("input_mode", ["text", "image", "caption", "text+caption", "text+image"]),
        name="input_mode",
    ),
    CheckConstraint("dim > 0", name="dim_positive"),
    CheckConstraint(_in("kind", ["single", "multi"]), name="kind"),
    CheckConstraint(
        _in("derivation", ["inferred", "truncated", "api_dimensions"]), name="derivation"
    ),
    CheckConstraint(
        "(derivation = 'truncated') = (parent_id IS NOT NULL)", name="truncated_has_parent"
    ),
    CheckConstraint(_in("status", ["pending", "building", "complete", "failed"]), name="status"),
)

embedding = Table(
    "embedding",
    metadata,
    _fk("embedding_set_id", "embedding_set.id"),
    _fk("chunk_id", "chunk.id"),
    # No fixed dimension: every dim shares one table. Exact search needs no ANN index.
    Column("vector", Vector(), nullable=False),
    PrimaryKeyConstraint("embedding_set_id", "chunk_id"),
)

embedding_multi = Table(
    "embedding_multi",
    metadata,
    _fk("embedding_set_id", "embedding_set.id"),
    _fk("chunk_id", "chunk.id"),
    Column("idx", Integer, nullable=False),
    Column("vector", Vector(), nullable=False),
    PrimaryKeyConstraint("embedding_set_id", "chunk_id", "idx"),
)

lexical_index = Table(
    "lexical_index",
    metadata,
    _id(),
    _fk("chunk_set_id", "chunk_set.id"),
    Column("method", Text, nullable=False),
    _jsonb("params"),
    Column("input_mode", Text, nullable=False),
    Column("artifact_uri", Text, nullable=True),
    Column("config_hash", Text, nullable=False, unique=True),
    _jsonb("build_stats"),
    Column("status", Text, nullable=False, server_default=text("'pending'")),
    _created_at(),
    CheckConstraint(_in("status", ["pending", "building", "complete", "failed"]), name="status"),
)

# --------------------------------------------------------------------------- 6.4 Ground truth

query_set = Table(
    "query_set",
    metadata,
    _id(),
    _fk("dataset_id", "dataset.id"),
    Column("slug", Text, nullable=False),
    Column("source", Text, nullable=False),
    Column("version", Text, nullable=False),
    Column("annotation_guidelines_uri", Text, nullable=True),
    Column("license", Text, nullable=True),
    _jsonb("metadata"),
    _created_at(),
    UniqueConstraint("dataset_id", "slug", "version"),
    CheckConstraint(_in("source", ["benchmark", "hand_labeled", "synthetic"]), name="source"),
)

query = Table(
    "query",
    metadata,
    _id(),
    _fk("query_set_id", "query_set.id"),
    Column("external_id", Text, nullable=False),
    Column("text", Text, nullable=True),
    Column("image_blob_hash", Text, nullable=True),
    Column("reference_answer", Text, nullable=True),
    Column("tags", ARRAY(Text), nullable=False, server_default=text("'{}'")),
    Column("language", Text, nullable=True),
    _jsonb("metadata"),
    UniqueConstraint("query_set_id", "external_id"),
    CheckConstraint("text IS NOT NULL OR image_blob_hash IS NOT NULL", name="has_content"),
)

gold_evidence = Table(
    "gold_evidence",
    metadata,
    _id(),
    _fk("query_id", "query.id"),
    *_locator_columns(),
    Column("grade", SmallInteger, nullable=False),
    Column("annotator", Text, nullable=True),
    Column("note", Text, nullable=True),
    _jsonb("metadata"),
    CheckConstraint("grade BETWEEN 1 AND 3", name="grade_range"),
    *_locator_checks(),
)

# --------------------------------------------------------------------------- 6.5 Runs

pipeline_config = Table(
    "pipeline_config",
    metadata,
    _id(),
    Column("retriever", Text, nullable=False),
    _jsonb("retriever_params"),
    _fk("reranker_model_id", "model.id", nullable=True, cascade=False),
    _jsonb("reranker_params"),
    Column("final_k", Integer, nullable=False),
    Column("config_hash", Text, nullable=False, unique=True),
    _created_at(),
    CheckConstraint(
        _in("retriever", ["bm25", "dense", "hybrid", "late_interaction", "graph"]),
        name="retriever",
    ),
    CheckConstraint("final_k > 0", name="final_k_positive"),
)

run = Table(
    "run",
    metadata,
    _id(),
    _fk("query_set_id", "query_set.id", cascade=False),
    _fk("pipeline_config_id", "pipeline_config.id", cascade=False),
    _fk("embedding_set_id", "embedding_set.id", nullable=True, cascade=False),
    _fk("lexical_index_id", "lexical_index.id", nullable=True, cascade=False),
    _fk("hardware_id", "hardware.id", cascade=False),
    # Identity of (query set, pipeline, indexes); not unique, so re-runs are allowed.
    Column("config_hash", Text, nullable=False, index=True),
    Column("code_version", Text, nullable=False),
    Column("warmup_n", Integer, nullable=False, server_default=text("0")),
    Column("repetitions", Integer, nullable=False, server_default=text("1")),
    Column("concurrency", Integer, nullable=False, server_default=text("1")),
    Column("started_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("finished_at", DateTime(timezone=True), nullable=True),
    Column("status", Text, nullable=False, server_default=text("'running'")),
    Column("notes", Text, nullable=True),
    _jsonb("metadata"),
    CheckConstraint(
        _in("status", ["pending", "running", "complete", "failed", "cancelled"]), name="status"
    ),
    CheckConstraint(
        "warmup_n >= 0 AND repetitions >= 1 AND concurrency >= 1", name="protocol_values"
    ),
)

run_result = Table(
    "run_result",
    metadata,
    _fk("run_id", "run.id"),
    _fk("query_id", "query.id"),
    Column("stage", Text, nullable=False),
    Column("rank", Integer, nullable=False),
    _fk("chunk_id", "chunk.id"),
    Column("score", Double, nullable=True),
    PrimaryKeyConstraint("run_id", "query_id", "stage", "rank"),
    UniqueConstraint("run_id", "query_id", "stage", "chunk_id"),
    CheckConstraint(_in("stage", ["retrieve", "rerank"]), name="stage"),
    CheckConstraint("rank >= 1", name="rank_1_based"),
)

run_timing = Table(
    "run_timing",
    metadata,
    _id(),
    _fk("run_id", "run.id"),
    # NULL query_id = run-level timing (e.g. model_load cold start).
    _fk("query_id", "query.id", nullable=True),
    Column("repetition", Integer, nullable=False, server_default=text("0")),
    Column("stage", Text, nullable=False),
    Column("ms", Double, nullable=False),
    Column("includes_network", Boolean, nullable=False, server_default=text("false")),
    Column("retries", Integer, nullable=False, server_default=text("0")),
    CheckConstraint(
        _in("stage", ["model_load", "embed_query", "search", "rerank", "total"]), name="stage"
    ),
    CheckConstraint("ms >= 0", name="ms_nonnegative"),
    CheckConstraint("(query_id IS NULL) = (stage = 'model_load')", name="query_scope"),
    Index(
        "uq_run_timing_query_stage",
        "run_id",
        "query_id",
        "repetition",
        "stage",
        unique=True,
        postgresql_where=text("query_id IS NOT NULL"),
    ),
)

run_metric = Table(
    "run_metric",
    metadata,
    _id(),
    _fk("run_id", "run.id"),
    # NULL query_id = aggregate over the query set.
    _fk("query_id", "query.id", nullable=True),
    Column("stage", Text, nullable=False),
    Column("relevance_policy", Text, nullable=False),
    Column("policy_version", Text, nullable=False),
    Column("metric", Text, nullable=False),
    Column("k", Integer, nullable=True),
    Column("value", Double, nullable=False),
    Column("ci_low", Double, nullable=True),
    Column("ci_high", Double, nullable=True),
    # e.g. tau, budget, image_token_cost, bootstrap seed/resamples.
    _jsonb("params"),
    _created_at(),
    CheckConstraint(_in("stage", ["retrieve", "rerank"]), name="stage"),
    Index("ix_run_metric_lookup", "run_id", "stage", "relevance_policy", "metric", "k"),
    # Run-level rows only (query_id NULL): the UI's run list reads these for every run.
    Index(
        "ix_run_metric_aggregate",
        "run_id",
        "metric",
        postgresql_where=text("query_id IS NULL"),
    ),
)

ALL_TABLES: tuple[str, ...] = tuple(metadata.tables)
