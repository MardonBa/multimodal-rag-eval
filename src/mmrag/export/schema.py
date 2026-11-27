"""Run bundle layout: file names, Arrow schemas and format constants (DESIGN.md §13).

Bundle layout (a directory, or a `.zip` with the same files at its root)::

    manifest.json     bundle_version, contract_version, code version, hardware, created_at,
                      datasets, models, every config hash, sha256 of every Parquet file
    configs.parquet   one row per chunk_set / enrichment / embedding_set / lexical_index /
                      pipeline_config referenced by the runs
    runs.parquet      one row per run (axes, hashes, protocol, hardware, status)
    results.parquet   full ranked lists per (run, query, stage, rank) with the chunk's locator
                      spans, modality and token count: enough to rescore without the database
    timings.parquet   run_timing rows
    metrics.parquet   run_metric rows as computed by the exporter (policy + version per row)
    queries.parquet   the run query sets: external id, tags, language, in scoring order
    pages.parquet     corpus_id -> (document external id, page_no, size in px) for every page
                      referenced by gold or by results

`queries.parquet` and `pages.parquet` are additions to the DESIGN.md §13 layout. Gold labels are
never copied into a bundle: datasets are referenced by revision, and `pages.parquet` holds only
the page identity and pixel size that gold rebuilt from the source revision needs (bbox
normalization), so that validation never has to download corpus images.
"""

from __future__ import annotations

import pyarrow as pa

BUNDLE_VERSION = 1
MANIFEST = "manifest.json"

CONFIGS = "configs.parquet"
RUNS = "runs.parquet"
RESULTS = "results.parquet"
TIMINGS = "timings.parquet"
METRICS = "metrics.parquet"
QUERIES = "queries.parquet"
PAGES = "pages.parquet"

PARQUET_FILES: tuple[str, ...] = (CONFIGS, RUNS, RESULTS, TIMINGS, METRICS, QUERIES, PAGES)

CONFIG_KINDS: tuple[str, ...] = (
    "chunk_set",
    "enrichment",
    "embedding_set",
    "lexical_index",
    "pipeline_config",
)
MANIFEST_HASH_KINDS: tuple[str, ...] = (*CONFIG_KINDS, "run")

SPAN = pa.struct(
    [
        ("document", pa.string()),
        ("page_no", pa.int32()),
        ("char_start", pa.int32()),
        ("char_end", pa.int32()),
        ("bboxes", pa.list_(pa.list_(pa.float64()))),
    ]
)

SCHEMAS: dict[str, pa.Schema] = {
    CONFIGS: pa.schema(
        [
            ("kind", pa.string()),
            ("config_hash", pa.string()),
            ("label", pa.string()),
            ("dataset_slug", pa.string()),
            ("dataset_version", pa.string()),
            ("parent_hash", pa.string()),
            ("upstream_json", pa.string()),
            ("params_json", pa.string()),
        ]
    ),
    RUNS: pa.schema(
        [
            ("run_id", pa.int64()),
            ("run_hash", pa.string()),
            ("label", pa.string()),
            ("experiment", pa.string()),
            ("dataset_slug", pa.string()),
            ("dataset_version", pa.string()),
            ("query_set_slug", pa.string()),
            ("query_set_version", pa.string()),
            ("chunk_set_hash", pa.string()),
            ("enrichment_hash", pa.string()),
            ("embedding_set_hash", pa.string()),
            ("lexical_index_hash", pa.string()),
            ("pipeline_hash", pa.string()),
            ("retriever", pa.string()),
            ("chunker", pa.string()),
            ("embedder", pa.string()),
            ("mode", pa.string()),
            ("dim", pa.int32()),
            ("derivation", pa.string()),
            ("reranker", pa.string()),
            ("reranker_mode", pa.string()),
            ("candidate_k", pa.int32()),
            ("final_k", pa.int32()),
            ("n_chunks", pa.int64()),
            ("execution", pa.string()),
            ("hardware_fingerprint", pa.string()),
            ("code_version", pa.string()),
            ("warmup_n", pa.int32()),
            ("repetitions", pa.int32()),
            ("concurrency", pa.int32()),
            ("started_at", pa.string()),
            ("finished_at", pa.string()),
            ("status", pa.string()),
            ("notes", pa.string()),
            ("metadata_json", pa.string()),
        ]
    ),
    RESULTS: pa.schema(
        [
            ("run_id", pa.int64()),
            ("query_external_id", pa.string()),
            ("query_tags", pa.list_(pa.string())),
            ("stage", pa.string()),
            ("rank", pa.int32()),
            ("chunk_key", pa.string()),
            ("score", pa.float64()),
            ("chunk_modality", pa.string()),
            ("chunk_token_count", pa.int64()),
            ("chunk_spans", pa.list_(SPAN)),
        ]
    ),
    TIMINGS: pa.schema(
        [
            ("run_id", pa.int64()),
            ("query_external_id", pa.string()),
            ("repetition", pa.int32()),
            ("stage", pa.string()),
            ("ms", pa.float64()),
            ("includes_network", pa.bool_()),
            ("retries", pa.int32()),
        ]
    ),
    METRICS: pa.schema(
        [
            ("run_id", pa.int64()),
            ("query_external_id", pa.string()),
            ("stage", pa.string()),
            ("relevance_policy", pa.string()),
            ("policy_version", pa.string()),
            ("metric", pa.string()),
            ("k", pa.int32()),
            ("value", pa.float64()),
            ("ci_low", pa.float64()),
            ("ci_high", pa.float64()),
            ("tag", pa.string()),
            ("params_json", pa.string()),
        ]
    ),
    QUERIES: pa.schema(
        [
            ("dataset_slug", pa.string()),
            ("dataset_version", pa.string()),
            ("query_set_slug", pa.string()),
            ("query_set_version", pa.string()),
            ("ordinal", pa.int32()),
            ("external_id", pa.string()),
            ("tags", pa.list_(pa.string())),
            ("language", pa.string()),
        ]
    ),
    PAGES: pa.schema(
        [
            ("dataset_slug", pa.string()),
            ("dataset_version", pa.string()),
            ("corpus_id", pa.string()),
            ("document_external_id", pa.string()),
            ("page_no", pa.int32()),
            ("width_px", pa.int32()),
            ("height_px", pa.int32()),
        ]
    ),
}
