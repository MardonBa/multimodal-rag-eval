"""Shared setup for the export and report tests (no tests here).

Builds a private database holding tiny_mm (with gold; half of the queries tagged with a
`query_type:*` tag), runs a fake 2 chunkers x (dense 2 dims + bm25) x (no reranker + reranker)
matrix through the runner, and scores every run.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine, make_url, text

from mmrag.core.blobstore import BlobStore
from mmrag.core.settings import load_settings
from mmrag.datasets import ingest_dataset
from mmrag.db import engine as db
from mmrag.run import execute, parse_experiment
from mmrag.run.fake_resolver import FakeResolver
from mmrag.score import score_run

EXPERIMENT = "export-roundtrip"


@dataclass
class Env:
    engine: Engine
    url: str
    blobs: BlobStore
    run_ids: list[int]
    out: Path


def build_env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Env]:
    base = load_settings().database_url
    name = f"mmrag_test_export_{uuid.uuid4().hex[:10]}"
    admin = create_engine(make_url(base).set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    url = make_url(base).set(database=name).render_as_string(hide_password=False)
    try:
        db.upgrade(url)
        engine = db.make_engine(url)
        blobs = BlobStore(tmp_path_factory.mktemp("export_blobs"))
        ingest_dataset(engine, blobs, "tiny_mm")
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE query SET tags = array_append(tags, "
                    "CASE WHEN id % 2 = 0 THEN 'query_type:extractive' "
                    "ELSE 'query_type:open-ended' END)"
                )
            )
        exp = parse_experiment(
            {
                "name": EXPERIMENT,
                "datasets": ["tiny_mm"],
                "chunkers": ["fake_page", "fake_half"],
                "embedders": [{"model": "fake-embedder", "modes": ["text"], "dims": [64, 32]}],
                "retrievers": ["dense", "bm25"],
                "rerankers": ["none", "fake-reranker"],
                "latency": {"warmup": 1, "repetitions": 2},
            }
        )
        summary = execute(exp, engine=engine, blobs=blobs, resolver=FakeResolver())
        assert not summary.failed
        run_ids = [o.run_id for o in summary.outcomes if o.run_id is not None]
        for run_id in run_ids:
            score_run(engine, run_id, n_boot=100)
        yield Env(engine, url, blobs, run_ids, tmp_path_factory.mktemp("bundles") / "bundle")
        engine.dispose()
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()
