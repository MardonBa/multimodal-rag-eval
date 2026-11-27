"""initial schema

Revision ID: 0001
Revises:
Create Date: 2026-11-19 20:21:54.000476
"""

from __future__ import annotations

from collections.abc import Sequence

import pgvector.sqlalchemy
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # pgvector is required for embedding / embedding_multi. Left installed on downgrade
    # because extensions are database-wide and may be shared.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "dataset",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("slug", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("work_type", sa.Text(), nullable=True),
        sa.Column(
            "modalities",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("license", sa.Text(), nullable=True),
        sa.Column("loader", sa.Text(), nullable=False),
        sa.Column("loader_version", sa.Text(), nullable=False),
        sa.Column("contract_version", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_dataset")),
        sa.UniqueConstraint("slug", "version", name=op.f("uq_dataset_slug_version")),
    )
    op.create_table(
        "hardware",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("fingerprint_hash", sa.Text(), nullable=False),
        sa.Column("os", sa.Text(), nullable=False),
        sa.Column("cpu", sa.Text(), nullable=False),
        sa.Column("ram_gb", sa.Double(), nullable=False),
        sa.Column("accelerator", sa.Text(), nullable=True),
        sa.Column("device", sa.Text(), nullable=False),
        sa.Column("in_docker", sa.Boolean(), nullable=False),
        sa.Column(
            "details",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("device IN ('mps', 'cuda', 'cpu')", name=op.f("ck_hardware_device")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_hardware")),
        sa.UniqueConstraint("fingerprint_hash", name=op.f("uq_hardware_fingerprint_hash")),
    )
    op.create_table(
        "model",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("slug", sa.Text(), nullable=False),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("model_id", sa.Text(), nullable=False),
        sa.Column("revision", sa.Text(), nullable=True),
        sa.Column("execution", sa.Text(), nullable=False),
        sa.Column(
            "modalities",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column(
            "capabilities",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("license", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("execution IN ('local', 'api')", name=op.f("ck_model_execution")),
        sa.CheckConstraint(
            "role IN ('embedder', 'reranker', 'captioner', 'generator', 'judge')",
            name=op.f("ck_model_role"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_model")),
        sa.UniqueConstraint("slug", name=op.f("uq_model_slug")),
    )
    op.create_table(
        "chunk_set",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("dataset_id", sa.BigInteger(), nullable=False),
        sa.Column("chunker", sa.Text(), nullable=False),
        sa.Column("chunker_version", sa.Text(), nullable=False),
        sa.Column(
            "params",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("config_hash", sa.Text(), nullable=False),
        sa.Column(
            "stats",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("status", sa.Text(), server_default=sa.text("'pending'"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'building', 'complete', 'failed')",
            name=op.f("ck_chunk_set_status"),
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["dataset.id"],
            name=op.f("fk_chunk_set_dataset_id_dataset"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_chunk_set")),
        sa.UniqueConstraint("config_hash", name=op.f("uq_chunk_set_config_hash")),
    )
    op.create_index(op.f("ix_chunk_set_dataset_id"), "chunk_set", ["dataset_id"], unique=False)
    op.create_table(
        "document",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("dataset_id", sa.BigInteger(), nullable=False),
        sa.Column("external_id", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("mime_type", sa.Text(), nullable=True),
        sa.Column("source_blob_hash", sa.Text(), nullable=True),
        sa.Column("page_count", sa.Integer(), nullable=True),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["dataset.id"],
            name=op.f("fk_document_dataset_id_dataset"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_document")),
        sa.UniqueConstraint(
            "dataset_id", "external_id", name=op.f("uq_document_dataset_id_external_id")
        ),
    )
    op.create_index(op.f("ix_document_dataset_id"), "document", ["dataset_id"], unique=False)
    op.create_table(
        "enrichment",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("target_type", sa.Text(), nullable=False),
        sa.Column("target_id", sa.BigInteger(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("model_id", sa.BigInteger(), nullable=True),
        sa.Column("prompt_version", sa.Text(), nullable=True),
        sa.Column("config_hash", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("latency_ms", sa.Double(), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("cost_usd", sa.Numeric(precision=12, scale=6), nullable=True),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "kind IN ('caption', 'ocr', 'summary')", name=op.f("ck_enrichment_kind")
        ),
        sa.CheckConstraint(
            "target_type IN ('page', 'element', 'chunk')", name=op.f("ck_enrichment_target_type")
        ),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["model.id"],
            name=op.f("fk_enrichment_model_id_model"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_enrichment")),
        sa.UniqueConstraint(
            "target_type",
            "target_id",
            "config_hash",
            name=op.f("uq_enrichment_target_type_target_id_config_hash"),
        ),
    )
    op.create_index(op.f("ix_enrichment_config_hash"), "enrichment", ["config_hash"], unique=False)
    op.create_index(op.f("ix_enrichment_model_id"), "enrichment", ["model_id"], unique=False)
    op.create_table(
        "pipeline_config",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("retriever", sa.Text(), nullable=False),
        sa.Column(
            "retriever_params",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("reranker_model_id", sa.BigInteger(), nullable=True),
        sa.Column(
            "reranker_params",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("final_k", sa.Integer(), nullable=False),
        sa.Column("config_hash", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "retriever IN ('bm25', 'dense', 'hybrid', 'late_interaction', 'graph')",
            name=op.f("ck_pipeline_config_retriever"),
        ),
        sa.CheckConstraint("final_k > 0", name=op.f("ck_pipeline_config_final_k_positive")),
        sa.ForeignKeyConstraint(
            ["reranker_model_id"],
            ["model.id"],
            name=op.f("fk_pipeline_config_reranker_model_id_model"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_pipeline_config")),
        sa.UniqueConstraint("config_hash", name=op.f("uq_pipeline_config_config_hash")),
    )
    op.create_index(
        op.f("ix_pipeline_config_reranker_model_id"),
        "pipeline_config",
        ["reranker_model_id"],
        unique=False,
    )
    op.create_table(
        "query_set",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("dataset_id", sa.BigInteger(), nullable=False),
        sa.Column("slug", sa.Text(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("annotation_guidelines_uri", sa.Text(), nullable=True),
        sa.Column("license", sa.Text(), nullable=True),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "source IN ('benchmark', 'hand_labeled', 'synthetic')", name=op.f("ck_query_set_source")
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["dataset.id"],
            name=op.f("fk_query_set_dataset_id_dataset"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_query_set")),
        sa.UniqueConstraint(
            "dataset_id", "slug", "version", name=op.f("uq_query_set_dataset_id_slug_version")
        ),
    )
    op.create_index(op.f("ix_query_set_dataset_id"), "query_set", ["dataset_id"], unique=False)
    op.create_table(
        "chunk",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("chunk_set_id", sa.BigInteger(), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("modality", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=True),
        sa.Column("image_blob_hash", sa.Text(), nullable=True),
        sa.Column("token_count", sa.Integer(), nullable=True),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "modality IN ('text', 'image', 'mixed')", name=op.f("ck_chunk_modality")
        ),
        sa.CheckConstraint(
            "text IS NOT NULL OR image_blob_hash IS NOT NULL", name=op.f("ck_chunk_has_content")
        ),
        sa.ForeignKeyConstraint(
            ["chunk_set_id"],
            ["chunk_set.id"],
            name=op.f("fk_chunk_chunk_set_id_chunk_set"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["document.id"],
            name=op.f("fk_chunk_document_id_document"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_chunk")),
        sa.UniqueConstraint(
            "chunk_set_id",
            "document_id",
            "ordinal",
            name=op.f("uq_chunk_chunk_set_id_document_id_ordinal"),
        ),
    )
    op.create_index(op.f("ix_chunk_chunk_set_id"), "chunk", ["chunk_set_id"], unique=False)
    op.create_index(op.f("ix_chunk_document_id"), "chunk", ["document_id"], unique=False)
    op.create_table(
        "embedding_set",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("chunk_set_id", sa.BigInteger(), nullable=False),
        sa.Column("model_id", sa.BigInteger(), nullable=False),
        sa.Column("input_mode", sa.Text(), nullable=False),
        sa.Column("enrichment_config_hash", sa.Text(), nullable=True),
        sa.Column("dim", sa.Integer(), nullable=False),
        sa.Column("normalized", sa.Boolean(), nullable=False),
        sa.Column("kind", sa.Text(), server_default=sa.text("'single'"), nullable=False),
        sa.Column("parent_id", sa.BigInteger(), nullable=True),
        sa.Column("derivation", sa.Text(), server_default=sa.text("'inferred'"), nullable=False),
        sa.Column("config_hash", sa.Text(), nullable=False),
        sa.Column(
            "build_stats",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("hardware_id", sa.BigInteger(), nullable=True),
        sa.Column("status", sa.Text(), server_default=sa.text("'pending'"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(derivation = 'truncated') = (parent_id IS NOT NULL)",
            name=op.f("ck_embedding_set_truncated_has_parent"),
        ),
        sa.CheckConstraint(
            "derivation IN ('inferred', 'truncated', 'api_dimensions')",
            name=op.f("ck_embedding_set_derivation"),
        ),
        sa.CheckConstraint(
            "input_mode IN ('text', 'image', 'caption', 'text+caption', 'text+image')",
            name=op.f("ck_embedding_set_input_mode"),
        ),
        sa.CheckConstraint("kind IN ('single', 'multi')", name=op.f("ck_embedding_set_kind")),
        sa.CheckConstraint(
            "status IN ('pending', 'building', 'complete', 'failed')",
            name=op.f("ck_embedding_set_status"),
        ),
        sa.CheckConstraint("dim > 0", name=op.f("ck_embedding_set_dim_positive")),
        sa.ForeignKeyConstraint(
            ["chunk_set_id"],
            ["chunk_set.id"],
            name=op.f("fk_embedding_set_chunk_set_id_chunk_set"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["hardware_id"],
            ["hardware.id"],
            name=op.f("fk_embedding_set_hardware_id_hardware"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["model.id"],
            name=op.f("fk_embedding_set_model_id_model"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["parent_id"],
            ["embedding_set.id"],
            name=op.f("fk_embedding_set_parent_id_embedding_set"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_embedding_set")),
        sa.UniqueConstraint("config_hash", name=op.f("uq_embedding_set_config_hash")),
    )
    op.create_index(
        op.f("ix_embedding_set_chunk_set_id"), "embedding_set", ["chunk_set_id"], unique=False
    )
    op.create_index(
        op.f("ix_embedding_set_hardware_id"), "embedding_set", ["hardware_id"], unique=False
    )
    op.create_index(op.f("ix_embedding_set_model_id"), "embedding_set", ["model_id"], unique=False)
    op.create_index(
        op.f("ix_embedding_set_parent_id"), "embedding_set", ["parent_id"], unique=False
    )
    op.create_table(
        "lexical_index",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("chunk_set_id", sa.BigInteger(), nullable=False),
        sa.Column("method", sa.Text(), nullable=False),
        sa.Column(
            "params",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("input_mode", sa.Text(), nullable=False),
        sa.Column("artifact_uri", sa.Text(), nullable=True),
        sa.Column("config_hash", sa.Text(), nullable=False),
        sa.Column(
            "build_stats",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("status", sa.Text(), server_default=sa.text("'pending'"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'building', 'complete', 'failed')",
            name=op.f("ck_lexical_index_status"),
        ),
        sa.ForeignKeyConstraint(
            ["chunk_set_id"],
            ["chunk_set.id"],
            name=op.f("fk_lexical_index_chunk_set_id_chunk_set"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_lexical_index")),
        sa.UniqueConstraint("config_hash", name=op.f("uq_lexical_index_config_hash")),
    )
    op.create_index(
        op.f("ix_lexical_index_chunk_set_id"), "lexical_index", ["chunk_set_id"], unique=False
    )
    op.create_table(
        "page",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("page_no", sa.Integer(), nullable=False),
        sa.Column("external_id", sa.Text(), nullable=False),
        sa.Column("image_blob_hash", sa.Text(), nullable=True),
        sa.Column("width_px", sa.Integer(), nullable=True),
        sa.Column("height_px", sa.Integer(), nullable=True),
        sa.Column("dpi", sa.Integer(), nullable=True),
        sa.Column("canonical_text", sa.Text(), nullable=True),
        sa.Column("text_source", sa.Text(), nullable=True),
        sa.Column("text_extractor", sa.Text(), nullable=True),
        sa.Column("text_extractor_version", sa.Text(), nullable=True),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(text_source IS NULL OR text_source IN ('native', 'ocr'))",
            name=op.f("ck_page_text_source"),
        ),
        sa.CheckConstraint(
            "canonical_text IS NOT NULL OR image_blob_hash IS NOT NULL",
            name=op.f("ck_page_has_content"),
        ),
        sa.CheckConstraint("page_no >= 1", name=op.f("ck_page_page_no_1_based")),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["document.id"],
            name=op.f("fk_page_document_id_document"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_page")),
        sa.UniqueConstraint("document_id", "page_no", name=op.f("uq_page_document_id_page_no")),
    )
    op.create_index(op.f("ix_page_document_id"), "page", ["document_id"], unique=False)
    op.create_index(op.f("ix_page_external_id"), "page", ["external_id"], unique=False)
    op.create_table(
        "query",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("query_set_id", sa.BigInteger(), nullable=False),
        sa.Column("external_id", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=True),
        sa.Column("image_blob_hash", sa.Text(), nullable=True),
        sa.Column("reference_answer", sa.Text(), nullable=True),
        sa.Column(
            "tags", postgresql.ARRAY(sa.Text()), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column("language", sa.Text(), nullable=True),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "text IS NOT NULL OR image_blob_hash IS NOT NULL", name=op.f("ck_query_has_content")
        ),
        sa.ForeignKeyConstraint(
            ["query_set_id"],
            ["query_set.id"],
            name=op.f("fk_query_query_set_id_query_set"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_query")),
        sa.UniqueConstraint(
            "query_set_id", "external_id", name=op.f("uq_query_query_set_id_external_id")
        ),
    )
    op.create_index(op.f("ix_query_query_set_id"), "query", ["query_set_id"], unique=False)
    op.create_table(
        "chunk_span",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("chunk_id", sa.BigInteger(), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("page_no", sa.Integer(), nullable=True),
        sa.Column("char_start", sa.Integer(), nullable=True),
        sa.Column("char_end", sa.Integer(), nullable=True),
        sa.Column("bboxes", postgresql.ARRAY(sa.Double(), dimensions=2), nullable=True),
        sa.Column("t_start_ms", sa.BigInteger(), nullable=True),
        sa.Column("t_end_ms", sa.BigInteger(), nullable=True),
        sa.CheckConstraint(
            "(char_start IS NULL AND bboxes IS NULL) OR page_no IS NOT NULL",
            name=op.f("ck_chunk_span_sub_page_needs_page"),
        ),
        sa.CheckConstraint(
            "(char_start IS NULL) = (char_end IS NULL)",
            name=op.f("ck_chunk_span_char_span_both_or_neither"),
        ),
        sa.CheckConstraint(
            "(t_start_ms IS NULL) = (t_end_ms IS NULL)",
            name=op.f("ck_chunk_span_time_both_or_neither"),
        ),
        sa.CheckConstraint(
            "bboxes IS NULL OR (array_ndims(bboxes) = 2 AND array_length(bboxes, 2) = 4)",
            name=op.f("ck_chunk_span_bboxes_shape"),
        ),
        sa.CheckConstraint(
            "char_start IS NULL OR (char_start >= 0 AND char_end >= char_start)",
            name=op.f("ck_chunk_span_char_span_order"),
        ),
        sa.CheckConstraint(
            "page_no IS NULL OR page_no >= 1", name=op.f("ck_chunk_span_page_no_1_based")
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["chunk.id"],
            name=op.f("fk_chunk_span_chunk_id_chunk"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["document.id"],
            name=op.f("fk_chunk_span_document_id_document"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_chunk_span")),
    )
    op.create_index(op.f("ix_chunk_span_chunk_id"), "chunk_span", ["chunk_id"], unique=False)
    op.create_index(op.f("ix_chunk_span_document_id"), "chunk_span", ["document_id"], unique=False)
    op.create_table(
        "element",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("page_id", sa.BigInteger(), nullable=False),
        sa.Column("parse_config_hash", sa.Text(), nullable=False),
        sa.Column("type", sa.Text(), nullable=False),
        sa.Column("bbox", postgresql.ARRAY(sa.Double()), nullable=True),
        sa.Column("char_start", sa.Integer(), nullable=True),
        sa.Column("char_end", sa.Integer(), nullable=True),
        sa.Column("reading_order", sa.Integer(), nullable=True),
        sa.Column("text", sa.Text(), nullable=True),
        sa.Column("crop_blob_hash", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "type IN ('text', 'title', 'table', 'figure', 'caption', 'list')",
            name=op.f("ck_element_type"),
        ),
        sa.CheckConstraint(
            "bbox IS NULL OR array_length(bbox, 1) = 4", name=op.f("ck_element_bbox_shape")
        ),
        sa.ForeignKeyConstraint(
            ["page_id"], ["page.id"], name=op.f("fk_element_page_id_page"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_element")),
    )
    op.create_index(op.f("ix_element_page_id"), "element", ["page_id"], unique=False)
    op.create_table(
        "embedding",
        sa.Column("embedding_set_id", sa.BigInteger(), nullable=False),
        sa.Column("chunk_id", sa.BigInteger(), nullable=False),
        sa.Column("vector", pgvector.sqlalchemy.vector.VECTOR(), nullable=False),
        sa.ForeignKeyConstraint(
            ["chunk_id"], ["chunk.id"], name=op.f("fk_embedding_chunk_id_chunk"), ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["embedding_set_id"],
            ["embedding_set.id"],
            name=op.f("fk_embedding_embedding_set_id_embedding_set"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("embedding_set_id", "chunk_id", name=op.f("pk_embedding")),
    )
    op.create_index(op.f("ix_embedding_chunk_id"), "embedding", ["chunk_id"], unique=False)
    op.create_index(
        op.f("ix_embedding_embedding_set_id"), "embedding", ["embedding_set_id"], unique=False
    )
    op.create_table(
        "embedding_multi",
        sa.Column("embedding_set_id", sa.BigInteger(), nullable=False),
        sa.Column("chunk_id", sa.BigInteger(), nullable=False),
        sa.Column("idx", sa.Integer(), nullable=False),
        sa.Column("vector", pgvector.sqlalchemy.vector.VECTOR(), nullable=False),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["chunk.id"],
            name=op.f("fk_embedding_multi_chunk_id_chunk"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["embedding_set_id"],
            ["embedding_set.id"],
            name=op.f("fk_embedding_multi_embedding_set_id_embedding_set"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "embedding_set_id", "chunk_id", "idx", name=op.f("pk_embedding_multi")
        ),
    )
    op.create_index(
        op.f("ix_embedding_multi_chunk_id"), "embedding_multi", ["chunk_id"], unique=False
    )
    op.create_index(
        op.f("ix_embedding_multi_embedding_set_id"),
        "embedding_multi",
        ["embedding_set_id"],
        unique=False,
    )
    op.create_table(
        "gold_evidence",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("query_id", sa.BigInteger(), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("page_no", sa.Integer(), nullable=True),
        sa.Column("char_start", sa.Integer(), nullable=True),
        sa.Column("char_end", sa.Integer(), nullable=True),
        sa.Column("bboxes", postgresql.ARRAY(sa.Double(), dimensions=2), nullable=True),
        sa.Column("t_start_ms", sa.BigInteger(), nullable=True),
        sa.Column("t_end_ms", sa.BigInteger(), nullable=True),
        sa.Column("grade", sa.SmallInteger(), nullable=False),
        sa.Column("annotator", sa.Text(), nullable=True),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(char_start IS NULL AND bboxes IS NULL) OR page_no IS NOT NULL",
            name=op.f("ck_gold_evidence_sub_page_needs_page"),
        ),
        sa.CheckConstraint(
            "(char_start IS NULL) = (char_end IS NULL)",
            name=op.f("ck_gold_evidence_char_span_both_or_neither"),
        ),
        sa.CheckConstraint(
            "(t_start_ms IS NULL) = (t_end_ms IS NULL)",
            name=op.f("ck_gold_evidence_time_both_or_neither"),
        ),
        sa.CheckConstraint(
            "bboxes IS NULL OR (array_ndims(bboxes) = 2 AND array_length(bboxes, 2) = 4)",
            name=op.f("ck_gold_evidence_bboxes_shape"),
        ),
        sa.CheckConstraint(
            "char_start IS NULL OR (char_start >= 0 AND char_end >= char_start)",
            name=op.f("ck_gold_evidence_char_span_order"),
        ),
        sa.CheckConstraint("grade BETWEEN 1 AND 3", name=op.f("ck_gold_evidence_grade_range")),
        sa.CheckConstraint(
            "page_no IS NULL OR page_no >= 1", name=op.f("ck_gold_evidence_page_no_1_based")
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["document.id"],
            name=op.f("fk_gold_evidence_document_id_document"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["query_id"],
            ["query.id"],
            name=op.f("fk_gold_evidence_query_id_query"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_gold_evidence")),
    )
    op.create_index(
        op.f("ix_gold_evidence_document_id"), "gold_evidence", ["document_id"], unique=False
    )
    op.create_index(op.f("ix_gold_evidence_query_id"), "gold_evidence", ["query_id"], unique=False)
    op.create_table(
        "run",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("query_set_id", sa.BigInteger(), nullable=False),
        sa.Column("pipeline_config_id", sa.BigInteger(), nullable=False),
        sa.Column("embedding_set_id", sa.BigInteger(), nullable=True),
        sa.Column("lexical_index_id", sa.BigInteger(), nullable=True),
        sa.Column("hardware_id", sa.BigInteger(), nullable=False),
        sa.Column("config_hash", sa.Text(), nullable=False),
        sa.Column("code_version", sa.Text(), nullable=False),
        sa.Column("warmup_n", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("repetitions", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.Column("concurrency", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.Text(), server_default=sa.text("'running'"), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'complete', 'failed', 'cancelled')",
            name=op.f("ck_run_status"),
        ),
        sa.CheckConstraint(
            "warmup_n >= 0 AND repetitions >= 1 AND concurrency >= 1",
            name=op.f("ck_run_protocol_values"),
        ),
        sa.ForeignKeyConstraint(
            ["embedding_set_id"],
            ["embedding_set.id"],
            name=op.f("fk_run_embedding_set_id_embedding_set"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["hardware_id"],
            ["hardware.id"],
            name=op.f("fk_run_hardware_id_hardware"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["lexical_index_id"],
            ["lexical_index.id"],
            name=op.f("fk_run_lexical_index_id_lexical_index"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["pipeline_config_id"],
            ["pipeline_config.id"],
            name=op.f("fk_run_pipeline_config_id_pipeline_config"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["query_set_id"],
            ["query_set.id"],
            name=op.f("fk_run_query_set_id_query_set"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_run")),
    )
    op.create_index(op.f("ix_run_config_hash"), "run", ["config_hash"], unique=False)
    op.create_index(op.f("ix_run_embedding_set_id"), "run", ["embedding_set_id"], unique=False)
    op.create_index(op.f("ix_run_hardware_id"), "run", ["hardware_id"], unique=False)
    op.create_index(op.f("ix_run_lexical_index_id"), "run", ["lexical_index_id"], unique=False)
    op.create_index(op.f("ix_run_pipeline_config_id"), "run", ["pipeline_config_id"], unique=False)
    op.create_index(op.f("ix_run_query_set_id"), "run", ["query_set_id"], unique=False)
    op.create_table(
        "run_metric",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("run_id", sa.BigInteger(), nullable=False),
        sa.Column("query_id", sa.BigInteger(), nullable=True),
        sa.Column("stage", sa.Text(), nullable=False),
        sa.Column("relevance_policy", sa.Text(), nullable=False),
        sa.Column("policy_version", sa.Text(), nullable=False),
        sa.Column("metric", sa.Text(), nullable=False),
        sa.Column("k", sa.Integer(), nullable=True),
        sa.Column("value", sa.Double(), nullable=False),
        sa.Column("ci_low", sa.Double(), nullable=True),
        sa.Column("ci_high", sa.Double(), nullable=True),
        sa.Column(
            "params",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("stage IN ('retrieve', 'rerank')", name=op.f("ck_run_metric_stage")),
        sa.ForeignKeyConstraint(
            ["query_id"],
            ["query.id"],
            name=op.f("fk_run_metric_query_id_query"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["run.id"], name=op.f("fk_run_metric_run_id_run"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_run_metric")),
    )
    op.create_index(
        "ix_run_metric_lookup",
        "run_metric",
        ["run_id", "stage", "relevance_policy", "metric", "k"],
        unique=False,
    )
    op.create_index(op.f("ix_run_metric_query_id"), "run_metric", ["query_id"], unique=False)
    op.create_index(op.f("ix_run_metric_run_id"), "run_metric", ["run_id"], unique=False)
    op.create_table(
        "run_result",
        sa.Column("run_id", sa.BigInteger(), nullable=False),
        sa.Column("query_id", sa.BigInteger(), nullable=False),
        sa.Column("stage", sa.Text(), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("chunk_id", sa.BigInteger(), nullable=False),
        sa.Column("score", sa.Double(), nullable=True),
        sa.CheckConstraint("stage IN ('retrieve', 'rerank')", name=op.f("ck_run_result_stage")),
        sa.CheckConstraint("rank >= 1", name=op.f("ck_run_result_rank_1_based")),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["chunk.id"],
            name=op.f("fk_run_result_chunk_id_chunk"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["query_id"],
            ["query.id"],
            name=op.f("fk_run_result_query_id_query"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["run.id"], name=op.f("fk_run_result_run_id_run"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("run_id", "query_id", "stage", "rank", name=op.f("pk_run_result")),
        sa.UniqueConstraint(
            "run_id",
            "query_id",
            "stage",
            "chunk_id",
            name=op.f("uq_run_result_run_id_query_id_stage_chunk_id"),
        ),
    )
    op.create_index(op.f("ix_run_result_chunk_id"), "run_result", ["chunk_id"], unique=False)
    op.create_index(op.f("ix_run_result_query_id"), "run_result", ["query_id"], unique=False)
    op.create_index(op.f("ix_run_result_run_id"), "run_result", ["run_id"], unique=False)
    op.create_table(
        "run_timing",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("run_id", sa.BigInteger(), nullable=False),
        sa.Column("query_id", sa.BigInteger(), nullable=True),
        sa.Column("repetition", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("stage", sa.Text(), nullable=False),
        sa.Column("ms", sa.Double(), nullable=False),
        sa.Column(
            "includes_network", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column("retries", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.CheckConstraint(
            "(query_id IS NULL) = (stage = 'model_load')", name=op.f("ck_run_timing_query_scope")
        ),
        sa.CheckConstraint(
            "stage IN ('model_load', 'embed_query', 'search', 'rerank', 'total')",
            name=op.f("ck_run_timing_stage"),
        ),
        sa.CheckConstraint("ms >= 0", name=op.f("ck_run_timing_ms_nonnegative")),
        sa.ForeignKeyConstraint(
            ["query_id"],
            ["query.id"],
            name=op.f("fk_run_timing_query_id_query"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["run.id"], name=op.f("fk_run_timing_run_id_run"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_run_timing")),
    )
    op.create_index(op.f("ix_run_timing_query_id"), "run_timing", ["query_id"], unique=False)
    op.create_index(op.f("ix_run_timing_run_id"), "run_timing", ["run_id"], unique=False)
    op.create_index(
        "uq_run_timing_query_stage",
        "run_timing",
        ["run_id", "query_id", "repetition", "stage"],
        unique=True,
        postgresql_where=sa.text("query_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_run_timing_query_stage",
        table_name="run_timing",
        postgresql_where=sa.text("query_id IS NOT NULL"),
    )
    op.drop_index(op.f("ix_run_timing_run_id"), table_name="run_timing")
    op.drop_index(op.f("ix_run_timing_query_id"), table_name="run_timing")
    op.drop_table("run_timing")
    op.drop_index(op.f("ix_run_result_run_id"), table_name="run_result")
    op.drop_index(op.f("ix_run_result_query_id"), table_name="run_result")
    op.drop_index(op.f("ix_run_result_chunk_id"), table_name="run_result")
    op.drop_table("run_result")
    op.drop_index(op.f("ix_run_metric_run_id"), table_name="run_metric")
    op.drop_index(op.f("ix_run_metric_query_id"), table_name="run_metric")
    op.drop_index("ix_run_metric_lookup", table_name="run_metric")
    op.drop_table("run_metric")
    op.drop_index(op.f("ix_run_query_set_id"), table_name="run")
    op.drop_index(op.f("ix_run_pipeline_config_id"), table_name="run")
    op.drop_index(op.f("ix_run_lexical_index_id"), table_name="run")
    op.drop_index(op.f("ix_run_hardware_id"), table_name="run")
    op.drop_index(op.f("ix_run_embedding_set_id"), table_name="run")
    op.drop_index(op.f("ix_run_config_hash"), table_name="run")
    op.drop_table("run")
    op.drop_index(op.f("ix_gold_evidence_query_id"), table_name="gold_evidence")
    op.drop_index(op.f("ix_gold_evidence_document_id"), table_name="gold_evidence")
    op.drop_table("gold_evidence")
    op.drop_index(op.f("ix_embedding_multi_embedding_set_id"), table_name="embedding_multi")
    op.drop_index(op.f("ix_embedding_multi_chunk_id"), table_name="embedding_multi")
    op.drop_table("embedding_multi")
    op.drop_index(op.f("ix_embedding_embedding_set_id"), table_name="embedding")
    op.drop_index(op.f("ix_embedding_chunk_id"), table_name="embedding")
    op.drop_table("embedding")
    op.drop_index(op.f("ix_element_page_id"), table_name="element")
    op.drop_table("element")
    op.drop_index(op.f("ix_chunk_span_document_id"), table_name="chunk_span")
    op.drop_index(op.f("ix_chunk_span_chunk_id"), table_name="chunk_span")
    op.drop_table("chunk_span")
    op.drop_index(op.f("ix_query_query_set_id"), table_name="query")
    op.drop_table("query")
    op.drop_index(op.f("ix_page_external_id"), table_name="page")
    op.drop_index(op.f("ix_page_document_id"), table_name="page")
    op.drop_table("page")
    op.drop_index(op.f("ix_lexical_index_chunk_set_id"), table_name="lexical_index")
    op.drop_table("lexical_index")
    op.drop_index(op.f("ix_embedding_set_parent_id"), table_name="embedding_set")
    op.drop_index(op.f("ix_embedding_set_model_id"), table_name="embedding_set")
    op.drop_index(op.f("ix_embedding_set_hardware_id"), table_name="embedding_set")
    op.drop_index(op.f("ix_embedding_set_chunk_set_id"), table_name="embedding_set")
    op.drop_table("embedding_set")
    op.drop_index(op.f("ix_chunk_document_id"), table_name="chunk")
    op.drop_index(op.f("ix_chunk_chunk_set_id"), table_name="chunk")
    op.drop_table("chunk")
    op.drop_index(op.f("ix_query_set_dataset_id"), table_name="query_set")
    op.drop_table("query_set")
    op.drop_index(op.f("ix_pipeline_config_reranker_model_id"), table_name="pipeline_config")
    op.drop_table("pipeline_config")
    op.drop_index(op.f("ix_enrichment_model_id"), table_name="enrichment")
    op.drop_index(op.f("ix_enrichment_config_hash"), table_name="enrichment")
    op.drop_table("enrichment")
    op.drop_index(op.f("ix_document_dataset_id"), table_name="document")
    op.drop_table("document")
    op.drop_index(op.f("ix_chunk_set_dataset_id"), table_name="chunk_set")
    op.drop_table("chunk_set")
    op.drop_table("model")
    op.drop_table("hardware")
    op.drop_table("dataset")
