"""Gold rebuilt from the pinned Hub revision equals the ingested gold (needs network + dev DB)."""

from __future__ import annotations

import pytest
from sqlalchemy import select, text

from mmrag.core.settings import load_settings
from mmrag.db import engine as db
from mmrag.db import schema as s
from mmrag.export.gold import gold_from_db, gold_from_source

pytestmark = [pytest.mark.integration, pytest.mark.model]

GOLD_PAGES = (
    "SELECT p.external_id, doc.external_id AS doc, p.page_no, p.width_px, p.height_px "
    "FROM page p JOIN document doc ON doc.id = p.document_id "
    "WHERE doc.dataset_id = :d AND (doc.id, p.page_no) IN ("
    "SELECT g.document_id, g.page_no FROM gold_evidence g JOIN query q ON q.id = g.query_id "
    "WHERE q.query_set_id = :q)"
)


@pytest.mark.parametrize("slug", ["scifact", "vidore_v3_finance_en"])
def test_source_gold_matches_ingested_gold(slug: str) -> None:
    engine = db.make_engine(load_settings().database_url)
    with engine.connect() as conn:
        dataset = conn.execute(
            select(s.dataset).where(s.dataset.c.slug == slug).order_by(s.dataset.c.id.desc())
        ).first()
        if dataset is None:
            pytest.skip(f"{slug} is not ingested in the dev database")
        qs = conn.execute(select(s.query_set).where(s.query_set.c.dataset_id == dataset.id)).first()
        assert qs is not None
        pages = [
            {
                "dataset_slug": slug,
                "dataset_version": dataset.version,
                "corpus_id": r.external_id,
                "document_external_id": r.doc,
                "page_no": r.page_no,
                "width_px": r.width_px,
                "height_px": r.height_px,
            }
            for r in conn.execute(text(GOLD_PAGES), {"d": dataset.id, "q": qs.id})
        ]
    entry = {
        "slug": slug,
        "version": dataset.version,
        "loader": dataset.loader,
        "source_uri": dataset.source_url,
        "corpus_language": dataset.metadata.get("corpus_language"),
        "split": dataset.metadata.get("split"),
    }
    query_set = {
        "slug": qs.slug,
        "query_language": qs.metadata.get("ingest", {}).get("query_language"),
    }
    from_db = gold_from_db(engine, slug, dataset.version, qs.slug, qs.version)
    from_source = gold_from_source(entry, query_set, pages)
    assert from_source.query_ids == from_db.query_ids
    assert {k: list(v) for k, v in from_source.items.items()} == {
        k: list(v) for k, v in from_db.items.items()
    }
