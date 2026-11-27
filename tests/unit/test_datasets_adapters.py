"""ViDoRe V3 / BEIR / BYO-mapping adapters on tiny synthetic repos, plus the source security."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from mmrag.datasets import source as source_mod
from mmrag.datasets import validate_stream
from mmrag.datasets.adapters import (
    BeirAdapter,
    ContractAdapter,
    VidoreV3Adapter,
    detect_adapter,
    get_adapter,
)
from mmrag.datasets.adapters.contract import parse_column_map
from mmrag.datasets.model import DatasetLoadError, MissingColumnError
from mmrag.datasets.source import content_hash, parse_hf, wanted_file
from mmrag.datasets.testing import BYO_MAP, write_beir_repo, write_byo_repo, write_vidore_repo
from mmrag.interfaces.contracts.kits import AdapterContract


class TestVidoreAdapterContract(AdapterContract):
    _root: Path

    @pytest.fixture(autouse=True)
    def _repo(self, tmp_path: Path) -> None:
        self._root = write_vidore_repo(tmp_path / "vidore_v3_synth")

    def make(self) -> VidoreV3Adapter:
        return VidoreV3Adapter()

    def source(self) -> str:
        return str(self._root)


class TestBeirAdapterContract(AdapterContract):
    _root: Path

    @pytest.fixture(autouse=True)
    def _repo(self, tmp_path: Path) -> None:
        self._root = write_beir_repo(tmp_path / "scifact_synth")

    def make(self) -> BeirAdapter:
        return BeirAdapter()

    def source(self) -> str:
        return str(self._root)


@pytest.fixture()
def vidore(tmp_path: Path) -> Path:
    return write_vidore_repo(tmp_path / "vidore_v3_synth")


def test_vidore_pages_and_text(vidore: Path) -> None:
    tables = VidoreV3Adapter().load(str(vidore))
    assert len(tables.corpus) == 4
    by_id = {r.corpus_id: r for r in tables.corpus}
    assert by_id["10"].page_no == 1 and by_id["11"].page_no == 2  # 0-based source -> 1-based
    assert by_id["10"].doc_id == "doc_a"
    assert by_id["10"].text == "page 10 text" and by_id["10"].image
    assert tables.card.license == "cc-by-4.0"


def test_vidore_language_filter_default_keeps_corpus_language(vidore: Path) -> None:
    stream = VidoreV3Adapter().stream(str(vidore))
    labels = stream.labels
    assert [q.query_id for q in labels.queries] == ["0", "1"]
    assert labels.stats["queries_dropped_by_language"] == {"fr": 2}
    assert labels.stats["qrels_dropped_by_language"] == 2
    assert {q.language for q in labels.queries} == {"en"}
    assert "query_type:numerical" in labels.queries[0].tags
    assert "content_type:table" in labels.queries[0].tags
    assert "query_format:question" in labels.queries[0].tags


def test_vidore_query_language_override(vidore: Path) -> None:
    fr = VidoreV3Adapter(query_language="fr").stream(str(vidore)).labels
    assert [q.query_id for q in fr.queries] == ["100", "101"]
    both = VidoreV3Adapter(query_language="all").stream(str(vidore)).labels
    assert len(both.queries) == 4 and len(both.qrels) == 6


def test_vidore_grades_inverted_and_boxes_normalised_per_page(vidore: Path) -> None:
    labels = VidoreV3Adapter().stream(str(vidore)).labels
    q = {(r.query_id, r.corpus_id): r for r in labels.qrels}
    assert q[("0", "10")].score == 2  # source 1 -> 2
    assert q[("0", "11")].score == 1  # source 2 -> 1
    # page 10 is 200 x 400 (portrait); duplicate annotator boxes collapse to one
    assert q[("0", "10")].bboxes == ((0.1, 0.1, 0.5, 0.5),)
    assert labels.qrel_meta[("0", "10")] == {"annotators": [1, 2]}
    # page 11 is 400 x 200 (landscape): its OWN size is used
    assert q[("0", "11")].bboxes == ((0.1, 0.1, 0.5, 0.5),)
    for qr in labels.qrels:
        for box in qr.bboxes or ():
            assert all(0.0 <= v <= 1.0 for v in box)


def test_vidore_zero_area_boxes_and_page_level_fallback(vidore: Path) -> None:
    labels = VidoreV3Adapter().stream(str(vidore)).labels
    q = {(r.query_id, r.corpus_id): r for r in labels.qrels}
    assert q[("1", "12")].bboxes is None  # only a zero-area box -> page-level
    assert q[("1", "13")].bboxes is None  # no boxes in source
    s = labels.stats
    assert s["boxes_zero_area_dropped"] == 2
    assert s["qrels_page_level_after_zero_area_drop"] == 1
    assert s["qrels_without_boxes_in_source"] == 1
    assert s["qrels_page_level"] == 2
    assert s["queries_kept"] == 2 and s["qrels_kept"] == 4


def test_vidore_validates(vidore: Path) -> None:
    report = validate_stream(VidoreV3Adapter().stream(str(vidore)))
    assert report.ok, report.errors


def test_vidore_documents_metadata_and_provenance(vidore: Path) -> None:
    stream = VidoreV3Adapter().stream(str(vidore))
    assert stream.document_metadata["doc_a"]["license"] == "Public Domain"
    assert stream.text_source == "ocr" and stream.text_extractor == "vidore_v3.markdown"
    assert stream.default_slug == "vidore_v3_synth"


def test_vidore_streams_without_images(vidore: Path) -> None:
    rows = list(VidoreV3Adapter().stream(str(vidore)).corpus(with_images=False))
    assert len(rows) == 4 and all(r.image is None for r in rows)


def test_beir_convention_and_filtering(tmp_path: Path) -> None:
    root = write_beir_repo(tmp_path / "scifact_synth")
    tables = BeirAdapter().load(str(root))
    assert len(tables.corpus) == 4
    by_id = {r.corpus_id: r for r in tables.corpus}
    assert by_id["d1"].text == "Alpha\n\nalpha body" and by_id["d1"].title == "Alpha"
    assert by_id["d3"].text == "untitled body" and by_id["d3"].title is None
    assert [q.query_id for q in tables.queries] == ["1", "2"]  # query 3 has no test qrels
    assert {(r.query_id, r.corpus_id) for r in tables.qrels} == {
        ("1", "d1"),
        ("2", "d2"),
        ("2", "d3"),
    }  # the score-0 row is ignored
    stream = BeirAdapter().stream(str(root))
    assert "title" in stream.metadata["canonical_text_convention"]
    assert stream.card.license == "cc-by-sa-4.0"
    assert validate_stream(stream).ok


def test_beir_missing_qrels(tmp_path: Path) -> None:
    root = write_beir_repo(tmp_path / "b")
    (root / "qrels" / "test.tsv").unlink()
    with pytest.raises(DatasetLoadError):
        BeirAdapter().stream(str(root))


def test_byo_requires_map_then_works(tmp_path: Path) -> None:
    root = write_byo_repo(tmp_path / "byo")
    with pytest.raises(MissingColumnError, match="corpus_id"):
        ContractAdapter().stream(str(root))
    tables = ContractAdapter(column_map=BYO_MAP).load(str(root))
    assert [r.corpus_id for r in tables.corpus] == ["p0", "p1", "p2"]
    assert tables.corpus[1].text == "content of page 1"
    assert (tables.queries[0].query_id, tables.queries[0].text) == ("q1", "what is page one")
    assert {(r.corpus_id, r.score) for r in tables.qrels} == {("p1", 2), ("p2", 1)}
    assert validate_stream(ContractAdapter(column_map=BYO_MAP).stream(str(root))).ok


def test_byo_unprefixed_and_reversed_map_forms(tmp_path: Path) -> None:
    root = write_byo_repo(tmp_path / "byo")
    short = {"corpus.id": "corpus_id", "corpus.content": "text"}  # reversed form accepted
    parsed = parse_column_map(short)
    assert parsed.per_table["corpus"] == {"corpus_id": "id", "text": "content"}
    unprefixed = {"qid": "query_id", "doc": "corpus_id", "rel": "score"}
    parsed = parse_column_map(unprefixed)
    assert parsed.anywhere["query_id"] == ["qid"]
    full = {
        "corpus_id": "id",
        "text": "content",
        "query_id": "qid",
        "question": "text",
        "doc": "corpus_id",
        "rel": "score",
    }
    tables = ContractAdapter(column_map=full).load(str(root))
    assert len(tables.qrels) == 2 and tables.queries[0].text == "what is page one"


def test_byo_mapping_yaml(tmp_path: Path) -> None:
    root = write_byo_repo(tmp_path / "byo")
    mapping: dict[str, Any] = {
        "corpus": {"corpus_id": "id", "text": "content"},
        "queries": {"query_id": "qid", "text": "question"},
        "qrels": {"query_id": "qid", "corpus_id": "doc", "score": "rel"},
    }
    (root / "mapping.yaml").write_text(yaml.safe_dump(mapping))
    assert len(ContractAdapter().load(str(root)).qrels) == 2


def test_map_pointing_at_missing_column_fails(tmp_path: Path) -> None:
    root = write_byo_repo(tmp_path / "byo")
    with pytest.raises(MissingColumnError, match="nope"):
        ContractAdapter(column_map={"corpus.corpus_id": "nope"}).stream(str(root))


def test_adapter_detection_and_errors() -> None:
    assert detect_adapter("hf://vidore/vidore_v3_finance_en") == "vidore_v3"
    assert detect_adapter("hf://BeIR/scifact") == "beir"
    assert detect_adapter("/some/dir") == "contract"
    with pytest.raises(DatasetLoadError):
        get_adapter("nope", "x")
    with pytest.raises(DatasetLoadError):
        parse_hf("hf://justaname")
    assert parse_hf("hf://org/name@abc") == ("org/name", "abc")
    assert parse_hf("hf://org/name", "def") == ("org/name", "def")


def test_content_hash_is_stable_and_sensitive(tmp_path: Path) -> None:
    root = write_byo_repo(tmp_path / "byo")
    h1 = content_hash(root)
    assert h1 == content_hash(root) and len(h1) == 40
    assert content_hash(root, {"a": "b"}) != h1
    (root / "queries.parquet").write_bytes(b"changed")
    assert content_hash(root) != h1


# ------------------------------------------------------------------ security: no remote code


def test_loading_script_is_never_executed(tmp_path: Path) -> None:
    root = write_byo_repo(tmp_path / "byo")
    sentinel = tmp_path / "SCRIPT_RAN"
    for name in ("byo.py", "dataset.py", "__init__.py", "conftest.py"):
        (root / name).write_text(f"from pathlib import Path\nPath({str(sentinel)!r}).touch()\n")
    tables = ContractAdapter(column_map=BYO_MAP).load(str(root))
    assert len(tables.corpus) == 3
    assert not sentinel.exists()


@pytest.mark.parametrize(
    ("path", "wanted"),
    [
        ("corpus/test-00000-of-00003.parquet", True),
        ("test.tsv", True),
        ("README.md", True),
        ("mapping.yaml", True),
        ("vidore_v3.py", False),
        ("dataset.py", False),
        ("pdfs/report.pdf", False),
        ("pdfs/nested/x.parquet", False),
        (".gitattributes", False),
    ],
)
def test_wanted_files(path: str, wanted: bool) -> None:
    assert wanted_file(path) is wanted


def test_hub_download_only_fetches_wanted_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_files = [
        "README.md",
        "loader.py",
        "corpus/test-00000-of-00001.parquet",
        "pdfs/a.pdf",
        "queries/test-00000-of-00001.parquet",
    ]
    fetched: list[tuple[str, str | None]] = []

    class FakeApi:
        def dataset_info(self, repo: str, revision: str | None = None) -> Any:
            return type("Info", (), {"sha": "a" * 40})()

        def list_repo_files(self, repo: str, repo_type: str, revision: str) -> list[str]:
            assert repo_type == "dataset" and revision == "a" * 40
            return repo_files

    def fake_download(repo: str, filename: str, **kw: Any) -> str:
        fetched.append((filename, kw.get("revision")))
        path = tmp_path / "snap" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return str(path)

    monkeypatch.setattr(source_mod, "HfApi", FakeApi)
    monkeypatch.setattr(source_mod, "hf_hub_download", fake_download)
    resolved = source_mod.resolve_hf("org/name", "main")
    assert resolved.version == "a" * 40  # resolved commit SHA
    assert resolved.root == tmp_path / "snap"
    assert sorted(f for f, _ in fetched) == [
        "README.md",
        "corpus/test-00000-of-00001.parquet",
        "queries/test-00000-of-00001.parquet",
    ]
    assert {rev for _, rev in fetched} == {"a" * 40}


def test_version_hints_come_from_the_hub_without_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mmrag.datasets.adapters import beir as beir_mod

    shas = {"org/small": "a" * 40, "org/small-qrels": "b" * 40, "org/inrepo": "c" * 40}
    files = {"org/small": ["corpus/c.parquet"], "org/inrepo": ["qrels/test.tsv"]}

    class FakeApi:
        def dataset_info(self, repo: str, revision: str | None = None) -> Any:
            return type("Info", (), {"sha": shas[repo]})()

        def list_repo_files(self, repo: str, repo_type: str, revision: str) -> list[str]:
            return files[repo]

    monkeypatch.setattr(source_mod, "HfApi", FakeApi)
    monkeypatch.setattr(beir_mod, "HfApi", FakeApi)
    assert VidoreV3Adapter().version_hint("hf://org/small") == "a" * 40
    assert ContractAdapter().version_hint("hf://org/small") == "a" * 40
    assert BeirAdapter().version_hint("hf://org/small") == "a" * 40 + "+" + "b" * 12
    assert BeirAdapter().version_hint("hf://org/inrepo") == "c" * 40
    assert BeirAdapter().version_hint(str(tmp_path)) is None
    assert source_mod.default_slug("hf://org/small@main") == "small"
    assert source_mod.default_slug("tiny_mm") == "tiny_mm"
