"""Bundle schema, reader and gold-from-source on the bundled tiny_mm (no database)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from mmrag.datasets.adapters import get_adapter
from mmrag.export import BundleError, open_bundle, validate_bundle
from mmrag.export.gold import GoldError, _hf_repo, gold_from_source  # pyright: ignore[reportPrivateUsage]
from mmrag.export.rescore import _same  # pyright: ignore[reportPrivateUsage]
from mmrag.export.schema import MANIFEST, PARQUET_FILES, SCHEMAS


def test_every_bundle_file_has_a_schema_with_unique_columns() -> None:
    assert set(SCHEMAS) == set(PARQUET_FILES)
    for name, schema in SCHEMAS.items():
        assert len(set(schema.names)) == len(schema.names), name


def test_results_schema_carries_what_rescoring_needs() -> None:
    names = set(SCHEMAS["results.parquet"].names)
    assert {"query_external_id", "query_tags", "stage", "rank", "chunk_key"} <= names
    assert {"chunk_modality", "chunk_token_count", "chunk_spans"} <= names
    span = SCHEMAS["results.parquet"].field("chunk_spans").type.value_type
    assert [f.name for f in span] == ["document", "page_no", "char_start", "char_end", "bboxes"]


def test_nan_and_none_compare_like_the_recompute_needs() -> None:
    assert _same(None, None) and not _same(None, 0.0)
    assert _same(float("nan"), float("nan")) and not _same(0.1, 0.1 + 1e-16 * 3)
    assert _same(0.1 + 0.2, 0.1 + 0.2) and not _same(0.1 + 0.2, 0.3)


def test_hf_repo_accepts_scheme_and_web_urls() -> None:
    assert _hf_repo("hf://org/name@abc") == "org/name"
    assert _hf_repo("https://huggingface.co/datasets/org/name") == "org/name"
    assert _hf_repo("tiny_mm") is None and _hf_repo("/some/dir") is None


def test_open_bundle_reads_zip_with_one_top_level_directory(tmp_path: Path) -> None:
    archive = tmp_path / "b.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(f"bundle/{MANIFEST}", '{"bundle_version": 1}')
    with open_bundle(archive) as bundle:
        assert bundle.manifest() == {"bundle_version": 1}


def test_open_bundle_rejects_other_files(tmp_path: Path) -> None:
    plain = tmp_path / "x.txt"
    plain.write_text("nope")
    with (
        pytest.raises(BundleError, match="neither a bundle directory nor a zip"),
        open_bundle(plain),
    ):
        pass
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(BundleError, match=r"manifest\.json not found"), open_bundle(empty):
        pass


def test_validate_reports_broken_manifest_without_raising(tmp_path: Path) -> None:
    (tmp_path / MANIFEST).write_text("{not json")
    report = validate_bundle(tmp_path, gold="source")
    assert not report.ok and "not valid JSON" in report.format()


@pytest.fixture(scope="module")
def tiny() -> tuple[dict[str, object], list[dict[str, object]], int]:
    tables = get_adapter("contract", "tiny_mm").load("tiny_mm")
    version = get_adapter("contract", "tiny_mm").stream("tiny_mm").version
    pages = [
        {
            "dataset_slug": "tiny_mm",
            "dataset_version": version,
            "corpus_id": c.corpus_id,
            "document_external_id": c.doc_id or c.corpus_id,
            "page_no": c.page_no or 1,
            "width_px": 100,
            "height_px": 100,
        }
        for c in tables.corpus
    ]
    dataset = {"slug": "tiny_mm", "version": version, "loader": "contract", "source_uri": None}
    return dataset, pages, len([q for q in tables.qrels if q.score > 0])


def test_gold_from_source_rebuilds_tiny_mm_gold_from_the_fixture(
    tiny: tuple[dict[str, object], list[dict[str, object]], int],
) -> None:
    dataset, pages, n_gold = tiny
    gold = gold_from_source(dataset, {"slug": "tiny_mm"}, pages)
    assert len(gold.query_ids) == 12
    assert sum(len(v) for v in gold.items.values()) == n_gold
    first = next(iter(gold.items.values()))[0]
    assert first.locator.page_no is not None and first.grade >= 1


def test_gold_from_source_refuses_a_different_revision(
    tiny: tuple[dict[str, object], list[dict[str, object]], int],
) -> None:
    dataset, pages, _ = tiny
    with pytest.raises(GoldError, match="bundle used tiny_mm@other"):
        gold_from_source({**dataset, "version": "other"}, {"slug": "tiny_mm"}, pages)


def test_gold_from_source_needs_a_source_and_all_gold_pages(
    tiny: tuple[dict[str, object], list[dict[str, object]], int],
) -> None:
    dataset, pages, _ = tiny
    with pytest.raises(GoldError, match=r"--source mine=<path>"):
        gold_from_source({**dataset, "slug": "mine"}, {"slug": "mine"}, pages)
    with pytest.raises(GoldError, match=r"not in the bundle's pages\.parquet"):
        gold_from_source(dataset, {"slug": "tiny_mm"}, pages[:1])
