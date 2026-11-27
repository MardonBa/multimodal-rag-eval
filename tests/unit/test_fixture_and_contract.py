import io

import pytest
from PIL import Image

from mmrag.fixtures import (
    ContractLoadError,
    load_contract_dir,
    load_tiny_mm,
    tiny_mm_defect_path,
)
from mmrag.fixtures.generate_tiny_mm import build
from mmrag.interfaces.contract_v1 import minimal_validate


def test_tiny_mm_shape() -> None:
    t = load_tiny_mm()
    assert len(t.corpus) == 30 and len(t.queries) == 12 and len(t.qrels) == 13
    assert t.card.license == "CC0-1.0" and t.card.contract_version == 1
    assert minimal_validate(t) == []
    granularities = {
        "span" if q.char_start is not None else "region" if q.bboxes else "page" for q in t.qrels
    }
    assert granularities == {"span", "region", "page"}
    assert {q.score for q in t.qrels} == {1, 2}
    tags = {tag for q in t.queries for tag in q.tags}
    assert {"table", "chart", "diagram", "visual", "multi_hop", "text"} <= tags


def test_tiny_mm_images_decode() -> None:
    for row in load_tiny_mm().corpus:
        assert row.image is not None
        assert Image.open(io.BytesIO(row.image)).size == (850, 1100)


def test_char_span_resolves_to_sentence() -> None:
    t = load_tiny_mm()
    q = next(q for q in t.qrels if q.char_start is not None)
    text = next(r.text for r in t.corpus if r.corpus_id == q.corpus_id)
    assert text is not None and q.char_end is not None
    span = text[q.char_start : q.char_end]
    assert span.startswith("The Board declared a quarterly dividend of $")


def test_committed_fixture_matches_generator() -> None:
    """Text, queries, and qrels must be reproducible from the generator (pixels may differ)."""
    pages, queries, qrels = build()
    t = load_tiny_mm()
    assert [p.text for p in pages] == [r.text for r in t.corpus]
    assert [q["query_id"] for q in queries] == [q.query_id for q in t.queries]
    assert [(r["query_id"], r["corpus_id"], r["score"], r["char_start"]) for r in qrels] == [
        (r.query_id, r.corpus_id, r.score, r.char_start) for r in t.qrels
    ]


@pytest.mark.parametrize(
    ("defect", "code"),
    [
        ("duplicate_corpus_id", "duplicate_corpus_id"),
        ("dangling_qrel", "dangling_qrel_corpus"),
        ("bbox_out_of_range", "bbox_out_of_range"),
        ("missing_license", "missing_license"),
    ],
)
def test_stub_validator_catches_defects(defect: str, code: str) -> None:
    issues = minimal_validate(load_contract_dir(tiny_mm_defect_path(defect)))
    assert code in {i.code for i in issues}


def test_valid_subset_and_loader_errors() -> None:
    assert minimal_validate(load_contract_dir(tiny_mm_defect_path("valid_subset"))) == []
    with pytest.raises(ContractLoadError, match="score"):
        load_contract_dir(tiny_mm_defect_path("missing_column"))


def test_undecodable_image_is_left_to_full_validator() -> None:
    """The stub doesn't decode images; WS-A's validator must flag this fixture."""
    tables = load_contract_dir(tiny_mm_defect_path("undecodable_image"))
    assert minimal_validate(tables) == []
