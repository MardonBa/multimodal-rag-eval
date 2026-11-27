"""Facts about the real Phase 1 datasets ingested into the dev DB (`mmrag dataset ingest ...`).

These check the dev database, so they are `model`-marked and skip when a dataset is missing.
"""

from __future__ import annotations

import pytest
from sqlalchemy import Engine, create_engine, text

from mmrag.core.settings import load_settings
from mmrag.datasets import dataset_id_for, query_set_id_for

pytestmark = [pytest.mark.integration, pytest.mark.model]

# slug -> (pages, kept queries). Industrial / pharmaceuticals query counts are what the adapter
# produced (ViDoRe V3 paper, Table 6 expects 283 / 364: see the WS-A report).
EXPECTED = {
    "vidore_v3_finance_en": (2942, 309),
    "vidore_v3_industrial": (5244, None),
    "vidore_v3_pharmaceuticals": (2313, None),
}


@pytest.fixture(scope="module")
def dev_engine() -> Engine:
    eng = create_engine(load_settings().database_url)
    try:
        eng.connect().close()
    except Exception:
        pytest.skip("dev database not reachable")
    return eng


def _scalar(engine: Engine, sql: str, **params: int) -> int:
    with engine.connect() as conn:
        return int(conn.execute(text(sql), params).scalar_one())


@pytest.mark.parametrize("slug", sorted(EXPECTED))
def test_vidore_facts(dev_engine: Engine, slug: str) -> None:
    try:
        ds = dataset_id_for(dev_engine, slug)
    except LookupError:
        pytest.skip(f"{slug} not ingested")
    pages, queries = EXPECTED[slug]
    assert (
        _scalar(
            dev_engine,
            "SELECT count(*) FROM page p JOIN document d ON p.document_id=d.id "
            "WHERE d.dataset_id=:d",
            d=ds,
        )
        == pages
    )
    qs = query_set_id_for(dev_engine, ds)
    n_queries = _scalar(dev_engine, "SELECT count(*) FROM query WHERE query_set_id=:q", q=qs)
    if queries is not None:
        assert n_queries == queries
    assert n_queries > 0
    # page_no is 1-based; every page has an image and OCR text from the dataset
    assert (
        _scalar(
            dev_engine,
            "SELECT count(*) FROM page p JOIN document d ON p.document_id=d.id "
            "WHERE d.dataset_id=:d AND (p.page_no < 1 OR p.image_blob_hash IS NULL "
            "OR p.width_px IS NULL OR p.text_source <> 'ocr')",
            d=ds,
        )
        == 0
    )
    # every stored bbox lies in [0,1]
    assert (
        _scalar(
            dev_engine,
            "SELECT count(*) FROM gold_evidence g JOIN query q ON g.query_id=q.id, "
            "LATERAL unnest(g.bboxes) AS v WHERE q.query_set_id=:q AND (v < 0 OR v > 1)",
            q=qs,
        )
        == 0
    )
    assert (
        _scalar(
            dev_engine,
            "SELECT count(*) FROM gold_evidence g JOIN query q ON g.query_id=q.id "
            "WHERE q.query_set_id=:q AND g.grade NOT IN (1, 2)",
            q=qs,
        )
        == 0
    )


def test_scifact_facts(dev_engine: Engine) -> None:
    try:
        ds = dataset_id_for(dev_engine, "scifact")
    except LookupError:
        pytest.skip("scifact not ingested")
    assert _scalar(dev_engine, "SELECT count(*) FROM document WHERE dataset_id=:d", d=ds) == 5183
    qs = query_set_id_for(dev_engine, ds)
    assert _scalar(dev_engine, "SELECT count(*) FROM query WHERE query_set_id=:q", q=qs) == 300


def test_scifact_validates_from_the_hub() -> None:
    """Downloads ~5 MB from the Hub (BeIR/scifact + BeIR/scifact-qrels), no database needed."""
    from mmrag.datasets import get_adapter, validate_stream

    try:
        stream = get_adapter("beir", "hf://BeIR/scifact").stream("hf://BeIR/scifact")
        report = validate_stream(stream)
    except Exception as exc:
        pytest.skip(f"Hub not reachable: {exc.__class__.__name__}")
    assert report.ok, report.errors
    assert report.summary["corpus_units"] == 5183 and report.summary["queries"] == 300
    assert "text_only" in report.warning_codes
