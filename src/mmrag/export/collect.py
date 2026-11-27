"""Read runs, their configs, labels-free results and metrics from the database into Arrow tables.

The tables follow `mmrag.export.schema`. `collect_tables` gathers everything except the ranked
results (which can be large; `iter_result_tables` streams one table per run). Both the bundle
writer and the report generator consume `BundleTables`, so a report built from the database and
one built from a bundle go through the same code.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa
from sqlalchemy import Engine, func, select, union

import mmrag
from mmrag.core.codeversion import code_version
from mmrag.db import schema as s
from mmrag.export.schema import (
    BUNDLE_VERSION,
    CONFIGS,
    MANIFEST_HASH_KINDS,
    METRICS,
    PAGES,
    QUERIES,
    RESULTS,
    RUNS,
    SCHEMAS,
    TIMINGS,
)
from mmrag.interfaces.contract_v1 import CONTRACT_VERSION
from mmrag.score.metrics import count_tokens

Row = dict[str, Any]


class ExportError(ValueError):
    """The requested runs cannot be exported (unknown id, unfinished run, nothing selected)."""


@dataclass
class BundleTables:
    manifest: dict[str, Any]
    configs: pa.Table
    runs: pa.Table
    timings: pa.Table
    metrics: pa.Table
    queries: pa.Table
    pages: pa.Table

    def named(self) -> dict[str, pa.Table]:
        return {
            CONFIGS: self.configs,
            RUNS: self.runs,
            TIMINGS: self.timings,
            METRICS: self.metrics,
            QUERIES: self.queries,
            PAGES: self.pages,
        }


def dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.astimezone(UTC).isoformat()


def _table(name: str, rows: Sequence[Row]) -> pa.Table:
    return pa.Table.from_pylist(list(rows), schema=SCHEMAS[name])


# --------------------------------------------------------------------------- run selection


def select_run_ids(
    engine: Engine, *, run_ids: Sequence[int] | None = None, experiment: str | None = None
) -> list[int]:
    """Run ids to export: explicit ids, or the latest complete run per config of an experiment."""
    if bool(run_ids) == bool(experiment):
        raise ExportError("give either run ids or an experiment name")
    if run_ids:
        return sorted(set(run_ids))
    with engine.connect() as conn:
        rows = conn.execute(
            select(s.run.c.id, s.run.c.config_hash)
            .where(
                s.run.c["metadata"]["experiment"].as_string() == experiment,
                s.run.c.status == "complete",
            )
            .order_by(s.run.c.id)
        ).all()
    latest = {r.config_hash: int(r.id) for r in rows}
    if not latest:
        raise ExportError(f"no complete runs for experiment {experiment!r}")
    return sorted(latest.values())


# --------------------------------------------------------------------------- collection


def collect_tables(
    engine: Engine, run_ids: Sequence[int], *, allow_incomplete: bool = False
) -> BundleTables:
    ids = sorted(set(run_ids))
    if not ids:
        raise ExportError("no runs selected")
    with engine.connect() as conn:
        runs = conn.execute(select(s.run).where(s.run.c.id.in_(ids)).order_by(s.run.c.id)).all()
        missing = sorted(set(ids) - {int(r.id) for r in runs})
        if missing:
            raise ExportError(f"unknown run ids: {missing}")
        unfinished = [f"{r.id} ({r.status})" for r in runs if r.status != "complete"]
        if unfinished and not allow_incomplete:
            raise ExportError(f"runs are not complete: {', '.join(unfinished)}")

        def fetch(table: Any, column: Any, values: Sequence[Any]) -> dict[Any, Any]:
            if not values:
                return {}
            rows = conn.execute(select(table).where(column.in_(sorted(set(values))))).all()
            return {r.id: r for r in rows}

        query_sets = fetch(s.query_set, s.query_set.c.id, [r.query_set_id for r in runs])
        datasets = fetch(s.dataset, s.dataset.c.id, [q.dataset_id for q in query_sets.values()])
        pipelines = fetch(
            s.pipeline_config, s.pipeline_config.c.id, [r.pipeline_config_id for r in runs]
        )
        hardware = fetch(s.hardware, s.hardware.c.id, [r.hardware_id for r in runs])
        lexicals = fetch(
            s.lexical_index,
            s.lexical_index.c.id,
            [r.lexical_index_id for r in runs if r.lexical_index_id is not None],
        )
        embeddings = fetch(
            s.embedding_set,
            s.embedding_set.c.id,
            [r.embedding_set_id for r in runs if r.embedding_set_id is not None],
        )
        while True:  # include parents of truncated sets
            parents = [
                e.parent_id
                for e in embeddings.values()
                if e.parent_id is not None and e.parent_id not in embeddings
            ]
            if not parents:
                break
            embeddings |= fetch(s.embedding_set, s.embedding_set.c.id, parents)

        meta_chunk_sets = [
            int(r.metadata["chunk_set_id"]) for r in runs if r.metadata.get("chunk_set_id")
        ]
        chunk_set_ids = (
            [e.chunk_set_id for e in embeddings.values()]
            + [x.chunk_set_id for x in lexicals.values()]
            + meta_chunk_sets
        )
        chunk_sets = fetch(s.chunk_set, s.chunk_set.c.id, chunk_set_ids)
        model_ids = [e.model_id for e in embeddings.values()] + [
            p.reranker_model_id for p in pipelines.values() if p.reranker_model_id is not None
        ]
        models = fetch(s.model, s.model.c.id, model_ids)
        n_chunks = {
            int(cid): int(n)
            for cid, n in conn.execute(
                select(s.chunk.c.chunk_set_id, func.count())
                .where(s.chunk.c.chunk_set_id.in_(sorted(set(chunk_set_ids))))
                .group_by(s.chunk.c.chunk_set_id)
            )
        }
        chunk_set_of_run = {r.id: _run_chunk_set(r, embeddings, lexicals) for r in runs}
        enrichment_hashes = sorted(
            {h for r in runs if (h := _run_enrichment_hash(r, embeddings)) is not None}
            | {e.enrichment_config_hash for e in embeddings.values() if e.enrichment_config_hash}
        )
        enrichments = _enrichment_summaries(conn, enrichment_hashes)

        queries = _queries_table(conn, query_sets, datasets)
        pages = _pages_table(conn, ids, list(query_sets))
        timings = _timings_table(conn, ids)
        metrics = _metrics_table(conn, ids)

    configs = _config_rows(
        chunk_sets, enrichments, embeddings, lexicals, pipelines, models, datasets, chunk_set_ids
    )
    run_rows = [
        _run_row(
            r,
            query_sets[r.query_set_id],
            datasets,
            pipelines[r.pipeline_config_id],
            hardware[r.hardware_id],
            embeddings.get(r.embedding_set_id),
            lexicals.get(r.lexical_index_id),
            chunk_sets.get(chunk_set_of_run[r.id]),
            models,
            n_chunks,
            enrichment_hash=_run_enrichment_hash(r, embeddings),
        )
        for r in runs
    ]
    manifest = _manifest(run_rows, configs, datasets, query_sets, hardware, models, queries)
    return BundleTables(
        manifest=manifest,
        configs=_table(CONFIGS, configs),
        runs=_table(RUNS, run_rows),
        timings=timings,
        metrics=metrics,
        queries=queries,
        pages=pages,
    )


def _run_chunk_set(run: Any, embeddings: dict[Any, Any], lexicals: dict[Any, Any]) -> int | None:
    if run.embedding_set_id is not None:
        return int(embeddings[run.embedding_set_id].chunk_set_id)
    if run.lexical_index_id is not None:
        return int(lexicals[run.lexical_index_id].chunk_set_id)
    cs = run.metadata.get("chunk_set_id")
    return int(cs) if cs else None


def _run_enrichment_hash(run: Any, embeddings: dict[Any, Any]) -> str | None:
    if run.embedding_set_id is not None:
        found = embeddings[run.embedding_set_id].enrichment_config_hash
        if found:
            return str(found)
    found = run.metadata.get("enrichment_config_hash")
    return str(found) if found else None


def _enrichment_summaries(conn: Any, hashes: Sequence[str]) -> dict[str, Row]:
    out: dict[str, Row] = {h: {"n_enrichments": 0} for h in hashes}
    if not hashes:
        return out
    rows = conn.execute(
        select(
            s.enrichment.c.config_hash,
            s.enrichment.c.kind,
            s.enrichment.c.prompt_version,
            s.model.c.slug,
            s.model.c.revision,
            func.count().label("n"),
        )
        .select_from(s.enrichment.outerjoin(s.model, s.enrichment.c.model_id == s.model.c.id))
        .where(s.enrichment.c.config_hash.in_(list(hashes)))
        .group_by(
            s.enrichment.c.config_hash,
            s.enrichment.c.kind,
            s.enrichment.c.prompt_version,
            s.model.c.slug,
            s.model.c.revision,
        )
    )
    for r in rows:
        out[r.config_hash] = {
            "kind": r.kind,
            "prompt_version": r.prompt_version,
            "model": r.slug,
            "model_revision": r.revision,
            "n_enrichments": int(r.n),
        }
    return out


def _config_rows(
    chunk_sets: dict[Any, Any],
    enrichments: dict[str, Row],
    embeddings: dict[Any, Any],
    lexicals: dict[Any, Any],
    pipelines: dict[Any, Any],
    models: dict[Any, Any],
    datasets: dict[Any, Any],
    chunk_set_ids: Sequence[int],
) -> list[Row]:
    rows: dict[tuple[str, str], Row] = {}

    def add(kind: str, hash_: str, label: str, params: Row, **extra: Any) -> None:
        rows.setdefault(
            (kind, hash_),
            {
                "kind": kind,
                "config_hash": hash_,
                "label": label,
                "dataset_slug": extra.get("dataset_slug"),
                "dataset_version": extra.get("dataset_version"),
                "parent_hash": extra.get("parent_hash"),
                "upstream_json": dumps(extra.get("upstream", {})),
                "params_json": dumps(params),
            },
        )

    cs_hash = {k: v.config_hash for k, v in chunk_sets.items()}
    for cs in chunk_sets.values():
        ds = datasets.get(cs.dataset_id)
        slug, version = (ds.slug, ds.version) if ds else (None, None)
        add(
            "chunk_set",
            cs.config_hash,
            cs.chunker,
            {
                "chunker": cs.chunker,
                "chunker_version": cs.chunker_version,
                "params": cs.params,
                "stats": cs.stats,
            },
            dataset_slug=slug,
            dataset_version=version,
            upstream={"dataset": f"{slug}@{version}"},
        )
    for hash_, info in enrichments.items():
        label = ":".join(str(info[k]) for k in ("kind", "model", "prompt_version") if info.get(k))
        add("enrichment", hash_, label or "enrichment", {"id": hash_, **info})
    by_id = {k: v.config_hash for k, v in embeddings.items()}
    for e in embeddings.values():
        model = models.get(e.model_id)
        upstream: Row = {"chunk_set": cs_hash.get(e.chunk_set_id)}
        if e.enrichment_config_hash:
            upstream["enrichment"] = e.enrichment_config_hash
        if e.parent_id is not None:
            upstream["parent"] = by_id[e.parent_id]
        add(
            "embedding_set",
            e.config_hash,
            f"{model.slug if model else e.model_id}/{e.input_mode}/d{e.dim}",
            {
                "model": model.slug if model else None,
                "model_revision": model.revision if model else None,
                "input_mode": e.input_mode,
                "dim": e.dim,
                "normalized": e.normalized,
                "kind": e.kind,
                "derivation": e.derivation,
            },
            parent_hash=by_id.get(e.parent_id),
            upstream=upstream,
        )
    for lx in lexicals.values():
        add(
            "lexical_index",
            lx.config_hash,
            f"{lx.method}/{lx.input_mode}",
            {"method": lx.method, "params": lx.params, "input_mode": lx.input_mode},
            upstream={"chunk_set": cs_hash.get(lx.chunk_set_id)},
        )
    for p in pipelines.values():
        model = models.get(p.reranker_model_id)
        add(
            "pipeline_config",
            p.config_hash,
            f"{p.retriever}+{model.slug if model else 'none'}",
            {
                "retriever": p.retriever,
                "retriever_params": p.retriever_params,
                "reranker": model.slug if model else None,
                "reranker_revision": model.revision if model else None,
                "reranker_params": p.reranker_params,
                "final_k": p.final_k,
            },
        )
    return sorted(rows.values(), key=lambda r: (r["kind"], r["config_hash"]))


def _run_row(
    run: Any,
    query_set: Any,
    datasets: dict[Any, Any],
    pipeline: Any,
    hardware: Any,
    embedding: Any,
    lexical: Any,
    chunk_set: Any,
    models: dict[Any, Any],
    n_chunks: dict[int, int],
    *,
    enrichment_hash: str | None,
) -> Row:
    ds = datasets[query_set.dataset_id]
    embedder = models.get(embedding.model_id) if embedding is not None else None
    reranker = models.get(pipeline.reranker_model_id)
    api = any(m is not None and m.execution == "api" for m in (embedder, reranker))
    rr_params = pipeline.reranker_params or {}
    candidate_k = rr_params.get("candidate_k") or (pipeline.retriever_params or {}).get("first_k")
    meta = run.metadata or {}
    mode = (
        embedding.input_mode if embedding is not None else (lexical.input_mode if lexical else None)
    )
    dim = embedding.dim if embedding is not None else None
    label = meta.get("label") or (
        f"{ds.slug} | {chunk_set.chunker if chunk_set else '?'} | {pipeline.retriever}"
        f"/{embedder.slug if embedder else 'bm25'}/{mode}/d{dim or '-'}"
        f" | {reranker.slug if reranker else 'none'}"
    )
    return {
        "run_id": int(run.id),
        "run_hash": run.config_hash,
        "label": label,
        "experiment": meta.get("experiment"),
        "dataset_slug": ds.slug,
        "dataset_version": ds.version,
        "query_set_slug": query_set.slug,
        "query_set_version": query_set.version,
        "chunk_set_hash": chunk_set.config_hash if chunk_set else None,
        "enrichment_hash": enrichment_hash,
        "embedding_set_hash": embedding.config_hash if embedding is not None else None,
        "lexical_index_hash": lexical.config_hash if lexical is not None else None,
        "pipeline_hash": pipeline.config_hash,
        "retriever": pipeline.retriever,
        "chunker": chunk_set.chunker if chunk_set else None,
        "embedder": embedder.slug if embedder else None,
        "mode": mode,
        "dim": dim,
        "derivation": embedding.derivation if embedding is not None else None,
        "reranker": reranker.slug if reranker else None,
        "reranker_mode": rr_params.get("input_mode") if reranker else None,
        "candidate_k": candidate_k,
        "final_k": pipeline.final_k,
        "n_chunks": n_chunks.get(int(chunk_set.id)) if chunk_set else None,
        "execution": "api" if api else "local",
        "hardware_fingerprint": hardware.fingerprint_hash,
        "code_version": run.code_version,
        "warmup_n": run.warmup_n,
        "repetitions": run.repetitions,
        "concurrency": run.concurrency,
        "started_at": _iso(run.started_at),
        "finished_at": _iso(run.finished_at),
        "status": run.status,
        "notes": run.notes,
        "metadata_json": dumps(meta),
    }


# --------------------------------------------------------------------------- queries, pages


def _queries_table(conn: Any, query_sets: dict[Any, Any], datasets: dict[Any, Any]) -> pa.Table:
    rows: list[Row] = []
    for qs in query_sets.values():
        ds = datasets[qs.dataset_id]
        found = conn.execute(
            select(s.query.c.external_id, s.query.c.tags, s.query.c.language)
            .where(s.query.c.query_set_id == qs.id)
            .order_by(s.query.c.id)
        )
        for i, q in enumerate(found):
            rows.append(
                {
                    "dataset_slug": ds.slug,
                    "dataset_version": ds.version,
                    "query_set_slug": qs.slug,
                    "query_set_version": qs.version,
                    "ordinal": i,
                    "external_id": q.external_id,
                    "tags": list(q.tags),
                    "language": q.language,
                }
            )
    return _table(QUERIES, rows)


def _pages_table(conn: Any, run_ids: Sequence[int], query_set_ids: Sequence[int]) -> pa.Table:
    gold = (
        select(s.gold_evidence.c.document_id, s.gold_evidence.c.page_no)
        .select_from(s.gold_evidence.join(s.query, s.gold_evidence.c.query_id == s.query.c.id))
        .where(
            s.query.c.query_set_id.in_(list(query_set_ids)), s.gold_evidence.c.page_no.is_not(None)
        )
    )
    spans = select(s.chunk_span.c.document_id, s.chunk_span.c.page_no).where(
        s.chunk_span.c.page_no.is_not(None),
        s.chunk_span.c.chunk_id.in_(
            select(s.run_result.c.chunk_id).where(s.run_result.c.run_id.in_(list(run_ids)))
        ),
    )
    wanted = union(gold, spans).subquery()
    found = conn.execute(
        select(
            s.dataset.c.slug,
            s.dataset.c.version,
            s.page.c.external_id,
            s.document.c.external_id.label("document"),
            s.page.c.page_no,
            s.page.c.width_px,
            s.page.c.height_px,
        )
        .select_from(
            s.page.join(s.document, s.page.c.document_id == s.document.c.id)
            .join(s.dataset, s.document.c.dataset_id == s.dataset.c.id)
            .join(
                wanted,
                (wanted.c.document_id == s.page.c.document_id)
                & (wanted.c.page_no == s.page.c.page_no),
            )
        )
        .order_by(s.dataset.c.id, s.page.c.id)
    )
    return _table(
        PAGES,
        [
            {
                "dataset_slug": r.slug,
                "dataset_version": r.version,
                "corpus_id": r.external_id,
                "document_external_id": r.document,
                "page_no": r.page_no,
                "width_px": r.width_px,
                "height_px": r.height_px,
            }
            for r in found
        ],
    )


# --------------------------------------------------------------------------- timings, metrics


def _timings_table(conn: Any, run_ids: Sequence[int]) -> pa.Table:
    found = conn.execute(
        select(
            s.run_timing.c.run_id,
            s.query.c.external_id,
            s.run_timing.c.repetition,
            s.run_timing.c.stage,
            s.run_timing.c.ms,
            s.run_timing.c.includes_network,
            s.run_timing.c.retries,
        )
        .select_from(s.run_timing.outerjoin(s.query, s.run_timing.c.query_id == s.query.c.id))
        .where(s.run_timing.c.run_id.in_(list(run_ids)))
        .order_by(s.run_timing.c.id)
    )
    return _table(
        TIMINGS,
        [
            {
                "run_id": r.run_id,
                "query_external_id": r.external_id,
                "repetition": r.repetition,
                "stage": r.stage,
                "ms": r.ms,
                "includes_network": r.includes_network,
                "retries": r.retries,
            }
            for r in found
        ],
    )


def _metrics_table(conn: Any, run_ids: Sequence[int]) -> pa.Table:
    found = conn.execute(
        select(s.run_metric, s.query.c.external_id)
        .select_from(s.run_metric.outerjoin(s.query, s.run_metric.c.query_id == s.query.c.id))
        .where(s.run_metric.c.run_id.in_(list(run_ids)))
        .order_by(s.run_metric.c.id)
    )
    return _table(
        METRICS,
        [
            {
                "run_id": r.run_id,
                "query_external_id": r.external_id,
                "stage": r.stage,
                "relevance_policy": r.relevance_policy,
                "policy_version": r.policy_version,
                "metric": r.metric,
                "k": r.k,
                "value": r.value,
                "ci_low": r.ci_low,
                "ci_high": r.ci_high,
                "tag": (r.params or {}).get("tag"),
                "params_json": dumps(r.params or {}),
            }
            for r in found
        ],
    )


# --------------------------------------------------------------------------- results


def iter_result_tables(engine: Engine, run_ids: Sequence[int]) -> Iterator[pa.Table]:
    """One `results.parquet`-shaped table per run: ranked lists with locator spans."""
    for run_id in sorted(set(run_ids)):
        yield _results_table(engine, run_id)


def _bboxes(raw: Any) -> list[list[float]] | None:
    if not raw:
        return None
    return [[float(v) for v in box] for box in raw]


def _results_table(engine: Engine, run_id: int) -> pa.Table:
    with engine.connect() as conn:
        rows = conn.execute(
            select(
                s.query.c.external_id,
                s.query.c.tags,
                s.run_result.c.stage,
                s.run_result.c.rank,
                s.run_result.c.chunk_id,
                s.run_result.c.score,
                s.chunk.c.modality,
                s.chunk.c.token_count,
                s.chunk.c.text,
            )
            .select_from(
                s.run_result.join(s.query, s.run_result.c.query_id == s.query.c.id).join(
                    s.chunk, s.run_result.c.chunk_id == s.chunk.c.id
                )
            )
            .where(s.run_result.c.run_id == run_id)
            .order_by(s.query.c.id, s.run_result.c.stage, s.run_result.c.rank)
        ).all()
        spans: dict[int, list[Row]] = defaultdict(list)
        used = select(s.run_result.c.chunk_id).where(s.run_result.c.run_id == run_id).distinct()
        for sp in conn.execute(
            select(s.chunk_span, s.document.c.external_id.label("document"))
            .select_from(
                s.chunk_span.join(s.document, s.chunk_span.c.document_id == s.document.c.id)
            )
            .where(s.chunk_span.c.chunk_id.in_(used))
            .order_by(s.chunk_span.c.id)
        ):
            spans[sp.chunk_id].append(
                {
                    "document": sp.document,
                    "page_no": sp.page_no,
                    "char_start": sp.char_start,
                    "char_end": sp.char_end,
                    "bboxes": _bboxes(sp.bboxes),
                }
            )
    return _table(
        RESULTS,
        [
            {
                "run_id": run_id,
                "query_external_id": r.external_id,
                "query_tags": list(r.tags),
                "stage": r.stage,
                "rank": r.rank,
                "chunk_key": str(r.chunk_id),
                "score": r.score,
                "chunk_modality": r.modality,
                "chunk_token_count": _token_count(r.modality, r.token_count, r.text),
                "chunk_spans": spans.get(r.chunk_id, []),
            }
            for r in rows
        ],
    )


def _token_count(modality: str, token_count: int | None, text: str | None) -> int | None:
    """Stored count; text chunks without one are counted now so the bundle needs no text."""
    if token_count is None and modality == "text" and text:
        return count_tokens(text)
    return token_count


# --------------------------------------------------------------------------- manifest


def _manifest(
    run_rows: Sequence[Row],
    configs: Sequence[Row],
    datasets: dict[Any, Any],
    query_sets: dict[Any, Any],
    hardware: dict[Any, Any],
    models: dict[Any, Any],
    queries: pa.Table,
) -> dict[str, Any]:
    cv = code_version()
    config_hashes: dict[str, list[dict[str, Any]]] = {k: [] for k in MANIFEST_HASH_KINDS}
    for c in configs:
        entry: dict[str, Any] = {"hash": c["config_hash"], "label": c["label"]}
        if c["kind"] == "enrichment":
            entry["id"] = c["config_hash"]
        if c["kind"] == "embedding_set":
            params = json.loads(c["params_json"])
            entry |= {
                "derivation": params["derivation"],
                "parent_hash": c["parent_hash"],
                "dim": params["dim"],
            }
        config_hashes[c["kind"]].append(entry)
    config_hashes["run"] = [
        {"hash": r["run_hash"], "run_id": r["run_id"], "label": r["label"]} for r in run_rows
    ]
    n_queries: dict[tuple[str, str, str], int] = defaultdict(int)
    for row in queries.to_pylist():
        n_queries[(row["dataset_slug"], row["dataset_version"], row["query_set_slug"])] += 1
    return {
        "bundle_version": BUNDLE_VERSION,
        "contract_version": max(
            [d.contract_version for d in datasets.values()] or [CONTRACT_VERSION]
        ),
        "code_version": {
            "string": str(cv),
            "package_version": mmrag.__version__,
            "git_sha": cv.git_sha,
            "dirty": cv.dirty,
        },
        "created_at": datetime.now(UTC).isoformat(),
        "hardware": [
            {
                "fingerprint_hash": h.fingerprint_hash,
                "os": h.os,
                "cpu": h.cpu,
                "ram_gb": h.ram_gb,
                "accelerator": h.accelerator,
                "device": h.device,
                "in_docker": h.in_docker,
                "details": h.details,
            }
            for h in sorted(hardware.values(), key=lambda h: h.id)
        ],
        "datasets": [
            _dataset_entry(d, query_sets, n_queries)
            for d in sorted(datasets.values(), key=lambda d: d.id)
        ],
        "models": [
            {
                "slug": m.slug,
                "role": m.role,
                "provider": m.provider,
                "model_id": m.model_id,
                "revision": m.revision,
                "execution": m.execution,
                "modalities": list(m.modalities),
                "license": m.license,
                "capabilities": m.capabilities,
            }
            for m in sorted(models.values(), key=lambda m: m.slug)
        ],
        "config_hashes": config_hashes,
    }


def _dataset_entry(
    ds: Any, query_sets: dict[Any, Any], n_queries: dict[tuple[str, str, str], int]
) -> dict[str, Any]:
    meta = ds.metadata or {}
    return {
        "id": int(ds.id),
        "slug": ds.slug,
        "version": ds.version,
        "source_uri": ds.source_url,
        "loader": ds.loader,
        "loader_version": ds.loader_version,
        "license": ds.license,
        "work_type": ds.work_type,
        "corpus_language": meta.get("corpus_language"),
        "split": meta.get("split"),
        "query_sets": [
            {
                "id": int(qs.id),
                "slug": qs.slug,
                "version": qs.version,
                "query_language": (qs.metadata or {}).get("ingest", {}).get("query_language"),
                "n_queries": n_queries[(ds.slug, ds.version, qs.slug)],
            }
            for qs in sorted(query_sets.values(), key=lambda q: q.id)
            if qs.dataset_id == ds.id
        ],
    }
