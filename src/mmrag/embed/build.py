"""Resumable `embedding_set` builds and MRL (truncation) derivation (DESIGN.md §6.3, §9)."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import Any

import numpy as np
from sqlalchemy import Connection, Engine, func, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from mmrag.core.blobstore import BlobStore
from mmrag.core.hardware import detect_hardware
from mmrag.core.hashing import config_hash
from mmrag.core.registry import REGISTRY
from mmrag.db import schema as s
from mmrag.embed.inputs import CAPTION_MODES, chunk_inputs
from mmrag.embed.specs import register_specs
from mmrag.interfaces.protocols import Embedder
from mmrag.interfaces.types import InputMode

log = logging.getLogger(__name__)

EMBEDDING_SET_VERSION = "1"


def hardware_id(conn: Connection) -> int:
    hw = detect_hardware()
    stmt = (
        pg_insert(s.hardware)
        .values(
            fingerprint_hash=hw.fingerprint_hash,
            os=hw.os,
            cpu=hw.cpu,
            ram_gb=hw.ram_gb,
            accelerator=hw.accelerator,
            device=hw.device,
            in_docker=hw.in_docker,
            details={"device_source": hw.device_source},
        )
        .on_conflict_do_update(
            index_elements=[s.hardware.c.fingerprint_hash],
            set_={"device": hw.device},
        )
        .returning(s.hardware.c.id)
    )
    return int(conn.execute(stmt).scalar_one())


def model_row_id(conn: Connection, slug: str) -> int:
    register_specs()
    spec = REGISTRY.get(slug)
    values = spec.to_row()
    stmt = (
        pg_insert(s.model)
        .values(**values)
        .on_conflict_do_update(
            index_elements=[s.model.c.slug],
            set_={k: v for k, v in values.items() if k != "slug"},
        )
        .returning(s.model.c.id)
    )
    return int(conn.execute(stmt).scalar_one())


def _usage(embedder: Embedder) -> dict[str, float]:
    return dict(getattr(embedder, "usage", {}) or {})


def _percentile(batches: list[list[float]], q: float) -> float:
    """Per-item latency percentile (ms), each item taking its batch's mean time."""
    if not batches:
        return 0.0
    per_item = np.repeat([ms / n for n, ms in batches], [int(n) for n, _ in batches])
    return float(np.percentile(per_item, q))


def _summarize(stats: dict[str, Any], n_items: int) -> dict[str, Any]:
    batches: list[list[float]] = stats["batches"]
    total_ms = float(sum(ms for _, ms in batches))
    out = dict(stats)
    out.update(
        n=n_items,
        total_s=round(total_ms / 1e3, 3),
        per_item_ms_p50=round(_percentile(batches, 50), 3),
        per_item_ms_p95=round(_percentile(batches, 95), 3),
        items_per_s=round(n_items / (total_ms / 1e3), 3) if total_ms > 0 else None,
    )
    return out


def embedding_set_config_hash(
    embedder: Embedder,
    input_mode: InputMode,
    chunk_set_hash: str,
    enrichment_config_hash: str | None = None,
) -> str:
    """The `embedding_set.config_hash` of a native set built with `embedder` (pure)."""
    native_dim = int(getattr(embedder, "native_dim", embedder.dim))
    derivation = "api_dimensions" if embedder.dim < native_dim else "inferred"
    enrichment = enrichment_config_hash if input_mode in CAPTION_MODES else None
    return config_hash(
        "embedding_set",
        EMBEDDING_SET_VERSION,
        {
            "model": embedder.name,
            "model_version": embedder.version,
            "revision": REGISTRY.get(embedder.name).revision,
            "embedder_params": dict(embedder.params),
            "input_mode": input_mode,
            "dim": embedder.dim,
            "derivation": derivation,
        },
        {"chunk_set": chunk_set_hash, **({"enrichment": enrichment} if enrichment else {})},
    )


def truncated_config_hash(parent_hash: str, input_mode: InputMode, dim: int) -> str:
    """The `config_hash` of the MRL child of the set `parent_hash` at `dim` (pure)."""
    return config_hash(
        "embedding_set",
        EMBEDDING_SET_VERSION,
        {"input_mode": input_mode, "dim": dim, "derivation": "truncated"},
        {"parent": parent_hash},
    )


def build_embedding_set(
    engine: Engine,
    blobs: BlobStore,
    chunk_set_id: int,
    embedder: Embedder,
    input_mode: InputMode,
    *,
    enrichment_config_hash: str | None = None,
    batch_size: int = 16,
) -> int:
    """Embed every chunk of `chunk_set_id`; idempotent and resumable.

    The set is identified by its config hash. Each batch commits on its own, so a crash leaves a
    `building`/`failed` set that the next call continues from (chunks without a vector only).
    """
    if input_mode not in embedder.supported_modes:
        raise ValueError(f"{embedder.name} does not support input mode {input_mode!r}")
    if input_mode in CAPTION_MODES and not enrichment_config_hash:
        raise ValueError(f"input mode {input_mode!r} needs an enrichment_config_hash")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    native_dim = int(getattr(embedder, "native_dim", embedder.dim))
    derivation = "api_dimensions" if embedder.dim < native_dim else "inferred"
    enrichment = enrichment_config_hash if input_mode in CAPTION_MODES else None

    with engine.begin() as conn:
        cs_hash = conn.execute(
            select(s.chunk_set.c.config_hash).where(s.chunk_set.c.id == chunk_set_id)
        ).scalar_one_or_none()
        if cs_hash is None:
            raise ValueError(f"unknown chunk_set {chunk_set_id}")
        model_id = model_row_id(conn, embedder.name)
        es_hash = embedding_set_config_hash(embedder, input_mode, cs_hash, enrichment)
        conn.execute(
            pg_insert(s.embedding_set)
            .values(
                chunk_set_id=chunk_set_id,
                model_id=model_id,
                input_mode=input_mode,
                enrichment_config_hash=enrichment,
                dim=embedder.dim,
                normalized=embedder.normalized,
                derivation=derivation,
                config_hash=es_hash,
                hardware_id=hardware_id(conn),
                status="pending",
            )
            .on_conflict_do_nothing(index_elements=[s.embedding_set.c.config_hash])
        )
        row = conn.execute(
            select(s.embedding_set.c.id, s.embedding_set.c.status, s.embedding_set.c.build_stats)
            .where(s.embedding_set.c.config_hash == es_hash)
            .with_for_update()
        ).one()
        set_id = int(row.id)
        if row.status == "complete":
            return set_id
        conn.execute(
            update(s.embedding_set).where(s.embedding_set.c.id == set_id).values(status="building")
        )
        stats: dict[str, Any] = dict(row.build_stats or {})
        pending = [
            int(r)
            for r in conn.execute(
                text(
                    "SELECT c.id FROM chunk c WHERE c.chunk_set_id = :cs AND NOT EXISTS "
                    "(SELECT 1 FROM embedding e WHERE e.embedding_set_id = :es "
                    "AND e.chunk_id = c.id) ORDER BY c.id"
                ),
                {"cs": chunk_set_id, "es": set_id},
            ).scalars()
        ]
        n_total = int(
            conn.execute(
                select(func.count())
                .select_from(s.chunk)
                .where(s.chunk.c.chunk_set_id == chunk_set_id)
            ).scalar_one()
        )

    stats.setdefault("batches", [])
    for key in ("tokens", "cost_usd", "n_truncated", "retries"):
        stats.setdefault(key, 0)
    stats.update(
        batch_size=batch_size,
        device=getattr(embedder, "device", None),
        dtype=getattr(embedder, "dtype", None) or dict(embedder.params).get("dtype"),
        embedder_params=dict(embedder.params),
        hardware_fingerprint=detect_hardware().fingerprint_hash,
        resumed=bool(stats["batches"]),
    )
    try:
        for start in range(0, len(pending), batch_size):
            ids = pending[start : start + batch_size]
            items = chunk_inputs(engine, blobs, ids, input_mode, enrichment_config_hash=enrichment)
            before = _usage(embedder)
            t0 = time.perf_counter()
            vectors = embedder.embed_corpus(items, input_mode)
            ms = (time.perf_counter() - t0) * 1e3
            if vectors.shape != (len(ids), embedder.dim) or not np.isfinite(vectors).all():
                raise RuntimeError(
                    f"embedder returned bad vectors: shape {vectors.shape}, expected "
                    f"{(len(ids), embedder.dim)} (or non-finite values)"
                )
            after = _usage(embedder)
            for key in ("tokens", "cost_usd", "n_truncated", "retries"):
                stats[key] += after.get(key, 0) - before.get(key, 0)
            stats["batches"].append([len(ids), round(ms, 3)])
            with engine.begin() as conn:
                conn.execute(
                    insert(s.embedding),
                    [
                        {"embedding_set_id": set_id, "chunk_id": cid, "vector": v}
                        for cid, v in zip(ids, vectors, strict=True)
                    ],
                )
                conn.execute(
                    update(s.embedding_set)
                    .where(s.embedding_set.c.id == set_id)
                    .values(
                        build_stats=_summarize(stats, n_total - len(pending) + start + len(ids))
                    )
                )
    except Exception:
        with engine.begin() as conn:
            conn.execute(
                update(s.embedding_set)
                .where(s.embedding_set.c.id == set_id)
                .values(status="failed", build_stats=_summarize(stats, n_total - len(pending)))
            )
        raise
    load_s = getattr(embedder, "load_s", None)
    if load_s is not None:
        stats["model_load_s"] = round(load_s, 3)
    stats["cost_usd"] = round(float(stats["cost_usd"]), 6)
    with engine.begin() as conn:
        n_done = int(
            conn.execute(
                select(func.count())
                .select_from(s.embedding)
                .where(s.embedding.c.embedding_set_id == set_id)
            ).scalar_one()
        )
        conn.execute(
            update(s.embedding_set)
            .where(s.embedding_set.c.id == set_id)
            .values(build_stats=_summarize(stats, n_done), status="complete")
        )
    log.info("embedding_set %s complete: %s items", set_id, n_done)
    return set_id


def derive_truncated(engine: Engine, parent_embedding_set_id: int, dim: int) -> int:
    """MRL child set: the parent's first `dim` dimensions, re-normalized. No model calls."""
    with engine.begin() as conn:
        parent = conn.execute(
            select(s.embedding_set).where(s.embedding_set.c.id == parent_embedding_set_id)
        ).one_or_none()
        if parent is None:
            raise ValueError(f"unknown embedding_set {parent_embedding_set_id}")
        if parent.status != "complete":
            raise ValueError(f"parent embedding_set {parent.id} is {parent.status}, not complete")
        if not 0 < dim < parent.dim:
            raise ValueError(f"dim must be in 1..{parent.dim - 1} (parent dim {parent.dim})")
        child_hash = truncated_config_hash(parent.config_hash, parent.input_mode, dim)
        existing = conn.execute(
            select(s.embedding_set.c.id).where(s.embedding_set.c.config_hash == child_hash)
        ).scalar_one_or_none()
        if existing is not None:
            return int(existing)
        t0 = time.perf_counter()
        child_id = int(
            conn.execute(
                insert(s.embedding_set)
                .values(
                    chunk_set_id=parent.chunk_set_id,
                    model_id=parent.model_id,
                    input_mode=parent.input_mode,
                    enrichment_config_hash=parent.enrichment_config_hash,
                    dim=dim,
                    normalized=True,
                    parent_id=parent.id,
                    derivation="truncated",
                    config_hash=child_hash,
                    hardware_id=hardware_id(conn),
                    status="building",
                )
                .returning(s.embedding_set.c.id)
            ).scalar_one()
        )
        conn.execute(
            text(
                "INSERT INTO embedding (embedding_set_id, chunk_id, vector) "
                "SELECT :child, chunk_id, l2_normalize(subvector(vector, 1, :d)) "
                "FROM embedding WHERE embedding_set_id = :parent"
            ),
            {"child": child_id, "parent": parent.id, "d": dim},
        )
        n = int(
            conn.execute(
                select(func.count())
                .select_from(s.embedding)
                .where(s.embedding.c.embedding_set_id == child_id)
            ).scalar_one()
        )
        degenerate = conn.execute(
            text(
                "SELECT count(*) FROM embedding WHERE embedding_set_id = :child "
                "AND vector_norm(vector) < 0.5"
            ),
            {"child": child_id},
        ).scalar_one()
        if degenerate:
            raise ValueError(
                f"{degenerate} parent vectors have an all-zero first {dim} dimensions; "
                "cannot truncate"
            )
        stats: Mapping[str, Any] = {
            "n": n,
            "derived_from": parent.id,
            "model_calls": 0,
            "total_s": round(time.perf_counter() - t0, 3),
            "cost_usd": 0.0,
        }
        conn.execute(
            update(s.embedding_set)
            .where(s.embedding_set.c.id == child_id)
            .values(build_stats=dict(stats), status="complete")
        )
        return child_id
