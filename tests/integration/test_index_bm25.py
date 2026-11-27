"""BM25 lexical index: contract, idempotence, caption modes, artifact layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import Engine, select

from mmrag.core.blobstore import BlobStore
from mmrag.db import schema as s
from mmrag.index import BM25Retriever, build_lexical_index
from mmrag.index.bm25 import DEFAULT_PARAMS
from mmrag.interfaces.contracts.kits import RetrieverContract
from mmrag.interfaces.contracts.samples import samples
from mmrag.interfaces.types import QueryInput
from tests.integration.test_embed_fixtures import TinyMM, add_captions, make_tiny_mm_chunk_set

pytestmark = pytest.mark.integration


class TestBM25RetrieverContract(RetrieverContract):
    @pytest.fixture(autouse=True)
    def _setup(self, engine: Engine, tmp_path: Path) -> None:
        self.engine = engine
        self.index_dir = tmp_path / "indexes"
        self.blobs = BlobStore(tmp_path / "blobs")
        self.tiny = make_tiny_mm_chunk_set(engine, self.blobs)

    def make(self) -> BM25Retriever:
        li = build_lexical_index(
            self.engine, self.tiny.chunk_set_id, index_dir=self.index_dir, blobs=self.blobs
        )
        return BM25Retriever(self.engine, li, index_dir=self.index_dir)


@pytest.fixture()
def tiny(engine: Engine, tmp_path: Path) -> TinyMM:
    return make_tiny_mm_chunk_set(engine, BlobStore(tmp_path / "blobs"))


def test_build_records_params_stats_and_artifact(
    engine: Engine, tmp_path: Path, tiny: TinyMM
) -> None:
    idx_dir = tmp_path / "idx"
    li = build_lexical_index(
        engine, tiny.chunk_set_id, index_dir=idx_dir, blobs=BlobStore(tmp_path / "blobs")
    )
    with engine.connect() as conn:
        row = conn.execute(select(s.lexical_index).where(s.lexical_index.c.id == li)).one()
    assert row.method == "bm25s" and row.status == "complete" and row.input_mode == "text"
    assert row.params["k1"] == 1.5 and row.params["b"] == 0.75
    assert row.params["method"] == "lucene" and row.params["stemmer"] == "english"
    assert row.build_stats["n"] == len(tiny.chunk_ids)
    artifact = Path(row.artifact_uri)
    assert artifact.parent == idx_dir and artifact.name == row.config_hash
    assert (artifact / "chunk_ids.json").is_file()
    # Idempotent: same hash, same row, no rebuild.
    again = build_lexical_index(
        engine, tiny.chunk_set_id, index_dir=idx_dir, blobs=BlobStore(tmp_path / "blobs")
    )
    assert again == li
    other = build_lexical_index(
        engine,
        tiny.chunk_set_id,
        params={"k1": 1.2},
        index_dir=idx_dir,
        blobs=BlobStore(tmp_path / "blobs"),
    )
    assert other != li


def test_ranks_the_matching_page_first(engine: Engine, tmp_path: Path, tiny: TinyMM) -> None:
    blobs = BlobStore(tmp_path / "blobs")
    li = build_lexical_index(engine, tiny.chunk_set_id, index_dir=tmp_path / "i", blobs=blobs)
    r = BM25Retriever(engine, li, index_dir=tmp_path / "i")
    corpus = {x.corpus_id: x.text for x in samples().tables.corpus if x.text}
    cid, page_text = next(iter(corpus.items()))
    res = r.search(QueryInput("q", text=page_text), 5)
    assert res and res[0].chunk_key == str(tiny.chunk_ids[cid])
    assert r.search(QueryInput("q", text="the of and"), 5) == []  # stopwords only
    assert r.search(QueryInput("q", text="zzzzqqqq"), 5) == []
    assert r.search(QueryInput("q", text=None), 5) == []
    scores = [x.score for x in r.search(QueryInput("q", text=page_text), 100)]
    assert scores == sorted(scores, reverse=True) and np.all(np.array(scores) > 0)


def test_caption_modes_index_captions(engine: Engine, tmp_path: Path, tiny: TinyMM) -> None:
    blobs = BlobStore(tmp_path / "blobs")
    add_captions(engine, tiny, "bm25-enr")
    li = build_lexical_index(
        engine,
        tiny.chunk_set_id,
        "caption",
        enrichment_config_hash="bm25-enr",
        index_dir=tmp_path / "i",
        blobs=blobs,
    )
    r = BM25Retriever(engine, li, index_dir=tmp_path / "i")
    some = next(iter(tiny.chunk_ids))
    res = r.search(QueryInput("q", text=f"caption of page {some}"), 3)
    assert res and res[0].chunk_key == str(tiny.chunk_ids[some])
    with pytest.raises(ValueError, match="enrichment_config_hash"):
        build_lexical_index(engine, tiny.chunk_set_id, "caption", index_dir=tmp_path / "i")


def test_rejects_non_text_modes(engine: Engine, tiny: TinyMM, tmp_path: Path) -> None:
    for mode in ("image", "text+image"):
        with pytest.raises(ValueError, match="text input mode"):
            build_lexical_index(engine, tiny.chunk_set_id, mode, index_dir=tmp_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown chunk_set"):
        build_lexical_index(engine, 10**9, index_dir=tmp_path)


def test_default_params_match_published_baseline() -> None:
    assert DEFAULT_PARAMS["k1"] == 1.5 and DEFAULT_PARAMS["b"] == 0.75
    assert DEFAULT_PARAMS["method"] == "lucene" and DEFAULT_PARAMS["stopwords"] == "en"
