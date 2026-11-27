from __future__ import annotations

import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import IntegrityError

from mmrag.db import engine as db
from mmrag.db.schema import ALL_TABLES, metadata

pytestmark = pytest.mark.integration

PHASE1_TABLES = {
    "dataset",
    "document",
    "page",
    "element",
    "enrichment",
    "chunk_set",
    "chunk",
    "chunk_span",
    "model",
    "embedding_set",
    "embedding",
    "embedding_multi",
    "lexical_index",
    "query_set",
    "query",
    "gold_evidence",
    "hardware",
    "pipeline_config",
    "run",
    "run_result",
    "run_timing",
    "run_metric",
}


def _tables(eng: Engine) -> set[str]:
    return set(inspect(eng).get_table_names()) - {"alembic_version"}


def test_every_design_table_exists(engine: Engine) -> None:
    assert set(ALL_TABLES) == PHASE1_TABLES
    assert _tables(engine) == PHASE1_TABLES


def test_migration_matches_schema_module(engine: Engine) -> None:
    """No drift between schema.py and the migrations (a missing migration fails here)."""
    with engine.connect() as conn:
        diff = compare_metadata(
            MigrationContext.configure(conn, opts={"compare_type": True}), metadata
        )
    assert diff == []


def test_check_constraints_present(engine: Engine) -> None:
    expected = sum(
        1
        for t in metadata.tables.values()
        for c in t.constraints
        if c.__class__.__name__ == "CheckConstraint"
    )
    with engine.connect() as conn:
        actual = conn.execute(
            text(
                "SELECT count(*) FROM pg_constraint c "
                "JOIN pg_namespace n ON n.oid = c.connamespace "
                "WHERE c.contype = 'c' AND n.nspname = 'public'"
            )
        ).scalar_one()
    assert actual == expected


@pytest.mark.parametrize(
    "sql",
    [
        # page_no must be 1-based
        "INSERT INTO page (document_id, page_no, external_id, canonical_text) "
        "VALUES (:doc, 0, 'x', 't')",
        # bboxes must be n x 4
        "INSERT INTO gold_evidence (query_id, document_id, page_no, bboxes, grade) "
        "VALUES (:q, :doc, 1, ARRAY[[0.1,0.2,0.3]]::float8[][], 1)",
        # sub-page locator needs a page
        "INSERT INTO gold_evidence (query_id, document_id, char_start, char_end, grade) "
        "VALUES (:q, :doc, 0, 5, 1)",
        # grade range
        "INSERT INTO gold_evidence (query_id, document_id, page_no, grade) VALUES (:q, :doc, 1, 4)",
        # char span must be ordered
        "INSERT INTO gold_evidence (query_id, document_id, page_no, char_start, char_end, grade) "
        "VALUES (:q, :doc, 1, 9, 3, 1)",
    ],
)
def test_constraints_reject_bad_rows(engine: Engine, sql: str) -> None:
    with engine.begin() as conn:
        ds = conn.execute(
            text(
                "INSERT INTO dataset (slug, name, version, loader, loader_version) "
                "VALUES ('c', 'c', gen_random_uuid()::text, 'l', '1') RETURNING id"
            )
        ).scalar_one()
        doc = conn.execute(
            text("INSERT INTO document (dataset_id, external_id) VALUES (:ds, 'd') RETURNING id"),
            {"ds": ds},
        ).scalar_one()
        qs = conn.execute(
            text(
                "INSERT INTO query_set (dataset_id, slug, source, version) "
                "VALUES (:ds, 'q', 'benchmark', '1') RETURNING id"
            ),
            {"ds": ds},
        ).scalar_one()
        q = conn.execute(
            text(
                "INSERT INTO query (query_set_id, external_id, text) VALUES (:qs, 'q1', 'hi') "
                "RETURNING id"
            ),
            {"qs": qs},
        ).scalar_one()
    with pytest.raises(IntegrityError), engine.begin() as conn:
        conn.execute(text(sql), {"doc": doc, "q": q})


def test_downgrade_and_reupgrade(empty_db_url: str, migrated_db_url: str) -> None:
    eng = db.make_engine(migrated_db_url)
    try:
        db.downgrade(migrated_db_url, "base")
        assert _tables(eng) == set()
        assert db.current_revision(eng) is None
        db.upgrade(migrated_db_url)
        assert _tables(eng) == PHASE1_TABLES
        assert db.current_revision(eng) == db.head_revision(migrated_db_url)
    finally:
        eng.dispose()
