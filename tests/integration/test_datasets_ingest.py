"""Ingest into Postgres: idempotency, mappings, bring-your-own dataset, document iteration."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select, text

from mmrag.core.blobstore import BlobStore
from mmrag.datasets import (
    IngestValidationError,
    dataset_id_for,
    ingest_dataset,
    load_documents,
    query_set_id_for,
)
from mmrag.datasets.testing import BYO_MAP, write_beir_repo, write_byo_repo, write_vidore_repo
from mmrag.db import schema as s
from mmrag.fixtures import tiny_mm_defect_path, tiny_mm_path

pytestmark = pytest.mark.integration

GOLD_JOIN = s.gold_evidence.join(s.query, s.gold_evidence.c.query_id == s.query.c.id).join(
    s.query_set, s.query.c.query_set_id == s.query_set.c.id
)
PAGE_JOIN = s.page.join(s.document, s.page.c.document_id == s.document.c.id)

TABLES = ("dataset", "document", "page", "query_set", "query", "gold_evidence")


def _counts(engine: Engine) -> dict[str, int]:
    with engine.connect() as conn:
        return {
            t: int(conn.execute(text(f"SELECT count(*) FROM {t}")).scalar_one()) for t in TABLES
        }


@pytest.fixture()
def blobs(tmp_path: Path) -> BlobStore:
    return BlobStore(tmp_path / "blobs")


def test_tiny_mm_ingest_and_idempotent(engine: Engine, blobs: BlobStore, tmp_path: Path) -> None:
    before = _counts(engine)
    report = ingest_dataset(engine, blobs, str(tiny_mm_path()), slug="t_tiny")
    after = _counts(engine)
    delta = {t: after[t] - before[t] for t in TABLES}
    assert delta == {
        "dataset": 1,
        "document": 3,
        "page": 30,
        "query_set": 1,
        "query": 12,
        "gold_evidence": 13,
    }
    assert report.counts["rows_added"] == sum(delta.values())
    assert report.counts["pages"] == 30 and report.counts["gold_region"] == 11
    assert report.counts["gold_span"] == 1 and report.counts["gold_page_level"] == 1

    again = ingest_dataset(engine, blobs, str(tiny_mm_path()), slug="t_tiny")
    assert _counts(engine) == after
    assert again.counts["rows_added"] == 0
    assert (again.dataset_id, again.query_set_id, again.version) == (
        report.dataset_id,
        report.query_set_id,
        report.version,
    )
    assert dataset_id_for(engine, "t_tiny") == report.dataset_id
    assert dataset_id_for(engine, "t_tiny", report.version) == report.dataset_id
    assert query_set_id_for(engine, report.dataset_id) == report.query_set_id
    with pytest.raises(LookupError):
        dataset_id_for(engine, "does_not_exist")

    with engine.connect() as conn:
        page = conn.execute(
            select(s.page)
            .select_from(PAGE_JOIN)
            .where(s.document.c.dataset_id == report.dataset_id)
        ).first()
        assert page is not None
        assert (page.width_px, page.height_px) == (850, 1100)
        assert blobs.exists(page.image_blob_hash)
        assert page.text_source == "native"
        grades = {
            r[0]
            for r in conn.execute(
                select(s.gold_evidence.c.grade)
                .select_from(GOLD_JOIN)
                .where(s.query_set.c.dataset_id == report.dataset_id)
            )
        }
    assert grades == {1, 2}


def test_load_documents_reads_the_database(engine: Engine, blobs: BlobStore) -> None:
    report = ingest_dataset(engine, blobs, str(tiny_mm_path()), slug="t_tiny_docs")
    docs = list(load_documents(engine, report.dataset_id))
    assert len(docs) == 3 and sum(len(d.pages) for d in docs) == 30
    for doc in docs:
        assert [p.page_no for p in doc.pages] == sorted(p.page_no for p in doc.pages)
        assert all(p.image_blob_hash and p.canonical_text for p in doc.pages)
        assert all(p.width_px == 850 for p in doc.pages)
        assert all(blobs.exists(p.image_blob_hash or "") for p in doc.pages)


def test_vidore_ingest_numbers_and_gold(engine: Engine, blobs: BlobStore, tmp_path: Path) -> None:
    root = write_vidore_repo(tmp_path / "vidore_v3_synth")
    before = _counts(engine)
    report = ingest_dataset(engine, blobs, str(root), adapter="vidore_v3", slug="t_vidore")
    c = report.counts
    assert (c["pages"], c["documents"], c["queries"], c["gold_evidence"]) == (4, 2, 2, 4)
    assert c["boxes_zero_area_dropped"] == 2 and c["qrels_page_level"] == 2
    assert c["queries_dropped_by_language"] == {"fr": 2}
    assert report.counts["rows_added"] == sum(v - before[t] for t, v in _counts(engine).items())

    with engine.connect() as conn:
        rows = conn.execute(
            select(
                s.query.c.external_id,
                s.page.c.external_id.label("corpus_id"),
                s.page.c.page_no,
                s.page.c.width_px,
                s.page.c.height_px,
                s.gold_evidence.c.grade,
                s.gold_evidence.c.bboxes,
                s.gold_evidence.c.note,
            )
            .select_from(
                GOLD_JOIN.join(s.document, s.document.c.id == s.gold_evidence.c.document_id).join(
                    s.page,
                    (s.page.c.document_id == s.document.c.id)
                    & (s.page.c.page_no == s.gold_evidence.c.page_no),
                )
            )
            .where(s.query_set.c.dataset_id == report.dataset_id)
        ).all()
        tags = conn.execute(
            select(s.query.c.tags, s.query.c.language).where(s.query.c.external_id == "0")
        ).first()
    gold = {(r.external_id, r.corpus_id): r for r in rows}
    assert gold[("0", "10")].grade == 2 and gold[("0", "10")].bboxes == [[0.1, 0.1, 0.5, 0.5]]
    assert gold[("0", "10")].note == "annotators: 1,2"
    assert gold[("0", "11")].grade == 1 and gold[("0", "11")].page_no == 2
    assert (gold[("0", "11")].width_px, gold[("0", "11")].height_px) == (400, 200)
    assert gold[("1", "12")].bboxes is None and gold[("1", "13")].bboxes is None
    assert tags is not None and "query_type:numerical" in tags.tags and tags.language == "en"

    with engine.connect() as conn:
        doc = conn.execute(
            select(s.document).where(
                s.document.c.dataset_id == report.dataset_id, s.document.c.external_id == "doc_a"
            )
        ).one()
        page = conn.execute(select(s.page).where(s.page.c.external_id == "10")).first()
    assert doc.page_count == 2 and doc.metadata["license"] == "Public Domain"
    assert page is not None and page.text_source == "ocr" and page.canonical_text == "page 10 text"
    assert page.text_extractor == "vidore_v3.markdown"

    after = _counts(engine)
    again = ingest_dataset(engine, blobs, str(root), adapter="vidore_v3", slug="t_vidore")
    assert _counts(engine) == after and again.counts["rows_added"] == 0


def test_second_query_language_adds_only_a_query_set(
    engine: Engine, blobs: BlobStore, tmp_path: Path
) -> None:
    root = write_vidore_repo(tmp_path / "vidore_v3_synth")
    first = ingest_dataset(engine, blobs, str(root), slug="t_vidore_lang", adapter="vidore_v3")
    before = _counts(engine)
    fr = ingest_dataset(
        engine, blobs, str(root), slug="t_vidore_lang", adapter="vidore_v3", query_language="fr"
    )
    after = _counts(engine)
    assert fr.dataset_id == first.dataset_id and fr.query_set_id != first.query_set_id
    assert after["page"] == before["page"] and after["query"] == before["query"] + 2
    assert query_set_id_for(engine, first.dataset_id) == first.query_set_id


def test_beir_ingest(engine: Engine, blobs: BlobStore, tmp_path: Path) -> None:
    root = write_beir_repo(tmp_path / "scifact_synth")
    report = ingest_dataset(engine, blobs, str(root), adapter="beir", slug="t_beir")
    assert (report.counts["pages"], report.counts["queries"]) == (4, 2)
    assert report.counts["queries_dropped_no_qrels"] == 1
    with engine.connect() as conn:
        d1 = conn.execute(
            select(s.document.c.title, s.page.c.canonical_text, s.page.c.page_no)
            .select_from(PAGE_JOIN)
            .where(s.document.c.dataset_id == report.dataset_id, s.document.c.external_id == "d1")
        ).one()
        meta = conn.execute(
            select(s.dataset.c["metadata"]).where(s.dataset.c.id == report.dataset_id)
        ).scalar_one()
        grade = conn.execute(
            select(func.max(s.gold_evidence.c.page_no))
            .select_from(GOLD_JOIN)
            .where(s.query_set.c.dataset_id == report.dataset_id)
        ).scalar_one()
    assert d1.title == "Alpha" and d1.canonical_text == "Alpha\n\nalpha body" and d1.page_no == 1
    assert "title" in meta["canonical_text_convention"]
    assert grade == 1  # doc-level gold = page 1


def test_bring_your_own_dataset_with_map(engine: Engine, blobs: BlobStore, tmp_path: Path) -> None:
    root = write_byo_repo(tmp_path / "byo")
    with pytest.raises(Exception, match="corpus_id"):
        ingest_dataset(engine, blobs, str(root), slug="t_byo")
    report = ingest_dataset(engine, blobs, str(root), slug="t_byo", column_map=BYO_MAP)
    assert (report.counts["pages"], report.counts["queries"], report.counts["gold_evidence"]) == (
        3,
        2,
        2,
    )
    again = ingest_dataset(engine, blobs, str(root), slug="t_byo", column_map=BYO_MAP)
    assert again.counts["rows_added"] == 0


def test_invalid_dataset_is_rejected_without_writing(engine: Engine, blobs: BlobStore) -> None:
    before = _counts(engine)
    with pytest.raises(IngestValidationError) as exc:
        ingest_dataset(engine, blobs, str(tiny_mm_defect_path("dangling_qrel")), slug="t_bad")
    assert "dangling_qrel_corpus" in exc.value.report.error_codes
    assert _counts(engine) == before


def test_reingest_with_known_version_never_touches_the_source(
    engine: Engine, blobs: BlobStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mmrag.datasets.adapters import ContractAdapter

    root = write_byo_repo(tmp_path / "byo")
    first = ingest_dataset(engine, blobs, str(root), slug="t_hint", column_map=BYO_MAP)

    def no_stream(self: object, source: str, revision: str | None = None) -> None:
        raise AssertionError("source must not be read")

    monkeypatch.setattr(
        ContractAdapter, "version_hint", lambda self, source, revision=None: first.version
    )
    monkeypatch.setattr(ContractAdapter, "stream", no_stream)
    again = ingest_dataset(engine, blobs, str(root), slug="t_hint", column_map=BYO_MAP)
    assert again.counts["rows_added"] == 0 and again.dataset_id == first.dataset_id
