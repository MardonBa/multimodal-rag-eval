"""Validator error codes and warnings, plus the adapter contract kit for the local adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from mmrag.datasets import validate_stream, validate_tables
from mmrag.datasets.adapters import ContractAdapter
from mmrag.datasets.model import DatasetLoadError, MissingColumnError
from mmrag.datasets.testing import write_card
from mmrag.datasets.validate import load_error_report
from mmrag.fixtures import load_contract_dir, load_tiny_mm, tiny_mm_defect_path, tiny_mm_path
from mmrag.interfaces.contract_v1 import minimal_validate
from mmrag.interfaces.contracts.kits import AdapterContract
from mmrag.interfaces.types import ContractTables, CorpusRow, QrelRow, QueryRow


class TestContractAdapter(AdapterContract):
    def make(self) -> ContractAdapter:
        return ContractAdapter()

    def source(self) -> str:
        return str(tiny_mm_path())


def test_tiny_mm_valid_with_expected_warnings() -> None:
    report = validate_tables(load_tiny_mm())
    assert report.ok, report.errors
    assert {"small_corpus"} <= report.warning_codes
    assert report.summary["label_granularity"] == {"region": 11, "span": 1, "page": 1}
    assert report.summary["modalities"] == ["text", "image"]
    assert report.summary["tags"]["table"] == 8


@pytest.mark.parametrize(
    ("defect", "code"),
    [
        ("duplicate_corpus_id", "duplicate_corpus_id"),
        ("dangling_qrel", "dangling_qrel_corpus"),
        ("bbox_out_of_range", "bbox_out_of_range"),
        ("undecodable_image", "undecodable_image"),
        ("missing_license", "missing_license"),
    ],
)
def test_seeded_defects_have_specific_codes(defect: str, code: str) -> None:
    tables = load_contract_dir(tiny_mm_defect_path(defect))
    assert code in validate_tables(tables).error_codes


def test_missing_required_column_has_code() -> None:
    adapter = ContractAdapter()
    with pytest.raises(MissingColumnError, match="score") as exc:
        adapter.stream(str(tiny_mm_defect_path("missing_column")))
    report = load_error_report(exc.value)
    assert report.error_codes == {"missing_column"}


def test_valid_subset_passes() -> None:
    assert validate_tables(load_contract_dir(tiny_mm_defect_path("valid_subset"))).ok


def test_minimal_validate_delegates_and_skips_image_decoding() -> None:
    tables = load_contract_dir(tiny_mm_defect_path("undecodable_image"))
    assert minimal_validate(tables) == []
    assert minimal_validate(load_tiny_mm()) == []


def _tables(**kw: object) -> ContractTables:
    base = load_tiny_mm()
    return ContractTables(
        card=kw.get("card", base.card),  # type: ignore[arg-type]
        corpus=kw.get("corpus", base.corpus),  # type: ignore[arg-type]
        queries=kw.get("queries", base.queries),  # type: ignore[arg-type]
        qrels=kw.get("qrels", base.qrels),  # type: ignore[arg-type]
    )


def test_text_only_and_no_qrels_warnings() -> None:
    corpus = [CorpusRow(corpus_id=f"c{i}", text=f"t{i}") for i in range(3)]
    queries = [QueryRow("q1", text="a"), QueryRow("q2", text="b")]
    qrels = [QrelRow("q1", "c0", 1), QrelRow("q1", "c1", 1)]
    report = validate_tables(_tables(corpus=corpus, queries=queries, qrels=qrels))
    assert report.ok
    assert {"text_only", "queries_without_qrels", "small_corpus", "few_distractors"} <= (
        report.warning_codes
    )


def test_few_distractors_not_raised_for_large_sparse_corpus() -> None:
    corpus = [CorpusRow(corpus_id=f"c{i}", text=f"t{i}") for i in range(600)]
    report = validate_tables(
        _tables(corpus=corpus, queries=[QueryRow("q", text="x")], qrels=[QrelRow("q", "c1", 1)])
    )
    assert "few_distractors" not in report.warning_codes
    assert "small_corpus" not in report.warning_codes


def test_other_error_codes() -> None:
    corpus = [
        CorpusRow(corpus_id="a", text="abc", doc_id="d", page_no=None),
        CorpusRow(corpus_id="b", text="abc", doc_id="d", page_no=0),
        CorpusRow(corpus_id="c"),
    ]
    queries = [QueryRow("q", text="x"), QueryRow("q", text="y"), QueryRow("e")]
    qrels = [
        QrelRow("q", "a", 5),
        QrelRow("q", "b", 1, char_start=0, char_end=99),
        QrelRow("q", "b", 1, char_start=1),
        QrelRow("q", "c", 1, bboxes=((0.5, 0.5, 0.4, 0.9),)),
        QrelRow("zz", "a", 1),
    ]
    codes = validate_tables(_tables(corpus=corpus, queries=queries, qrels=qrels)).error_codes
    assert {
        "missing_page_no",
        "page_no_not_1_based",
        "empty_corpus_row",
        "duplicate_query_id",
        "empty_query",
        "grade_out_of_range",
        "char_span_out_of_range",
        "char_span_partial",
        "bbox_degenerate",
        "dangling_qrel_query",
    } <= codes


def test_error_details_are_capped_but_counted() -> None:
    corpus = [CorpusRow(corpus_id="same", text="x") for _ in range(100)]
    report = validate_tables(_tables(corpus=corpus, queries=[], qrels=[]))
    assert report.counts["duplicate_corpus_id"] == 99
    assert len([i for i in report.errors if i.code == "duplicate_corpus_id"]) == 21


def test_load_error_report_for_missing_card(tmp_path: Path) -> None:
    (tmp_path / "corpus.parquet").write_bytes(b"")
    with pytest.raises(DatasetLoadError) as exc:
        ContractAdapter().stream(str(tmp_path))
    assert exc.value.code in {"missing_table", "missing_card"}


def test_stream_validation_without_images_skips_decoding() -> None:
    stream = ContractAdapter().stream(str(tiny_mm_defect_path("undecodable_image")))
    assert validate_stream(stream, decode_images=False).ok
    assert "undecodable_image" in validate_stream(stream, decode_images=True).error_codes


def test_missing_license_card(tmp_path: Path) -> None:
    write_card(tmp_path, license_=None)
    assert (tmp_path / "README.md").exists()
