"""`hybrid` retriever: experiment parsing, matrix expansion, hashing, exclude rules (no DB)."""

from __future__ import annotations

from typing import Any

import pytest

from mmrag.core.hashing import config_hash
from mmrag.run import ExperimentError, expand, load_experiment, parse_experiment
from mmrag.run.plan import HASH_VERSION

VERSIONS = {"tiny_mm": "v1"}


def exp(**over: Any) -> Any:
    data: dict[str, Any] = {
        "name": "t",
        "datasets": ["tiny_mm"],
        "chunkers": ["page_image", {"fixed_tokens": {"size": 512, "overlap": 64}}],
        "embedders": [{"model": "fake-embedder", "modes": ["text", "image"], "dims": [64, 32]}],
        "retrievers": ["bm25", "dense"],
        "rerankers": ["none", {"fake-reranker": {"input_modes": ["text", "image"]}}],
    }
    data.update(over)
    return parse_experiment(data)


# Computed with the code *before* hybrid existed (commit ebf32d1); Phase 1 runs are keyed by
# these, so adding `hybrid` must not move them.
PRE_HYBRID_RUN_HASHES = {
    "tiny_mm | page_image | bm25/text | none": (
        "f633b645d83845e05ca75b8c7b8ed7beb58c133fb73d36a14c54fa3a4fed7169"
    ),
    "tiny_mm | page_image | bm25/text | fake-reranker/text": (
        "4860fab02e59b036eb8a017801ac1e28e60e2ec6cdfc1e791d676a3019f15918"
    ),
    "tiny_mm | page_image | fake-embedder/text/d64 | none": (
        "089c4288c8607cedcf9296c7d0438095c0ebf7e37631a0c1d163522cf3effd21"
    ),
    "tiny_mm | page_image | fake-embedder/text/d64 | fake-reranker/image": (
        "dc3b6f8b248b973698f401154e770f6f05b553fbf67e98857bf468014f431d4d"
    ),
}
PRE_HYBRID_PIPELINE_HASHES = {
    "tiny_mm | page_image | bm25/text | none": (
        "33b257364fce35518bfd71deb6e5e0e6599f74947444e495faf5077c993e2e8c"
    ),
    "tiny_mm | page_image | fake-embedder/text/d64 | none": (
        "ae3dd5c4eec46d6c78189fd2f0d4c9ffdc68d8a588e97f95e76466ec54dda676"
    ),
}


def test_existing_bm25_and_dense_hashes_are_unchanged() -> None:
    for retrievers in (["bm25", "dense"], ["bm25", "dense", {"hybrid": {}}]):
        by_label = {
            s.label: s for s in expand(exp(retrievers=retrievers), dataset_versions=VERSIONS)
        }
        for label, run_hash in PRE_HYBRID_RUN_HASHES.items():
            assert by_label[label].run_hash == run_hash, label
        for label, pipeline_hash in PRE_HYBRID_PIPELINE_HASHES.items():
            assert by_label[label].pipeline_hash == pipeline_hash, label
        assert all("bm25_mode" not in s.axes for s in by_label.values() if s.retriever != "hybrid")


def test_parse_defaults_and_params() -> None:
    (h,) = exp(retrievers=["hybrid"]).retrievers
    assert (h.name, h.modes, dict(h.params)) == ("hybrid", ("text",), {})
    assert h.fusion == {"k": 60, "depth": None, "weights": {"dense": 1.0, "bm25": 1.0}}
    (h,) = exp(
        retrievers=[
            {
                "hybrid": {
                    "k": 30,
                    "depth": 50,
                    "bm25_mode": ["text", "caption"],
                    "bm25_params": {"k1": 1.2},
                    "weights": {"bm25": 0.5},
                }
            }
        ],
        captions={"kind": "fake", "prompt_version": "v1"},
    ).retrievers
    assert h.modes == ("text", "caption") and dict(h.params) == {"k1": 1.2}
    assert h.fusion == {"k": 30, "depth": 50, "weights": {"dense": 1.0, "bm25": 0.5}}


@pytest.mark.parametrize(
    ("hybrid", "match"),
    [
        ({"bogus": 1}, "unknown key"),
        ({"k": -1}, r"hybrid\.k"),
        ({"depth": 0}, r"hybrid\.depth"),
        ({"depth": 10}, "below candidate_k 20"),
        ({"bm25_mode": "pixels"}, "unknown input mode"),
        ({"bm25_mode": ["text", "text"]}, "duplicate"),
        ({"weights": {"dense": -1}}, r"weights\.dense"),
        ({"weights": {"dense": 0, "bm25": 0}}, "at least one weight"),
        ({"weights": {"colbert": 1}}, "unknown key"),
        ({"bm25_mode": "caption"}, "captions: required"),
    ],
)
def test_parse_errors(hybrid: dict[str, Any], match: str) -> None:
    with pytest.raises(ExperimentError, match=match):
        exp(retrievers=[{"hybrid": hybrid}])


def test_hybrid_needs_embedders() -> None:
    with pytest.raises(ExperimentError, match="embedders: required"):
        exp(retrievers=["hybrid"], embedders=[])


def test_expansion_pairs_every_dense_config_with_each_bm25_mode() -> None:
    e = exp(
        retrievers=["bm25", "dense", {"hybrid": {"bm25_mode": ["text", "caption"]}}],
        captions={"kind": "fake", "prompt_version": "v1"},
        rerankers=["none"],
    )
    specs = expand(e, dataset_versions=VERSIONS)
    hybrid = [s for s in specs if s.retriever == "hybrid"]
    dense = [s for s in specs if s.retriever == "dense"]
    bm25 = [s for s in specs if s.retriever == "bm25"]
    assert len(hybrid) == len(dense) * 2  # x bm25 modes
    assert len({s.run_hash for s in specs}) == len(specs)
    dense_by_key = {(s.chunker.name, s.mode, s.dim): s for s in dense}
    lex_by_chunker = {s.chunker.name: s for s in bm25}  # bm25 default mode text
    for h in hybrid:
        d = dense_by_key[(h.chunker.name, h.mode, h.dim)]
        assert h.embedder == d.embedder and h.truncated == d.truncated
        assert h.chunk_set_hash == d.chunk_set_hash
        # the same artifacts as the plain dense / bm25 configs: nothing is rebuilt
        assert (h.embedding_hash, h.parent_embedding_hash) == (
            d.embedding_hash,
            d.parent_embedding_hash,
        )
        assert h.lexical_hash
        if h.lexical_mode == "text":
            assert h.lexical_hash == lex_by_chunker[h.chunker.name].lexical_hash
            assert h.enrichment_hash is None
        else:
            assert h.lexical_mode == "caption" and h.enrichment_hash
        assert h.axes["retriever"] == "hybrid" and h.axes["bm25_mode"] == h.lexical_mode
        assert h.axes["mode"] == h.mode and h.axes["embedder"] == "fake-embedder"
        assert h.fusion == {"k": 60, "depth": 20, "weights": {"dense": 1.0, "bm25": 1.0}}
        assert h.run_hash not in {d.run_hash, lex_by_chunker[h.chunker.name].run_hash}
        assert h.pipeline_hash != d.pipeline_hash
    sample = next(
        h for h in hybrid if h.chunker.name == "page_image" and h.mode == "text" and h.dim == 32
    )
    assert (
        sample.label == "tiny_mm | page_image | hybrid(fake-embedder/text/d32 + bm25/text) | none"
    )


def test_hybrid_hash_composition() -> None:
    specs = expand(exp(retrievers=["hybrid"], rerankers=["none"]), dataset_versions=VERSIONS)
    h = specs[0]
    assert h.embedding_hash and h.lexical_hash
    fusion = {"fusion": "rrf", "k": 60, "depth": 20, "weights": {"dense": 1.0, "bm25": 1.0}}
    index = config_hash(
        "hybrid_index",
        HASH_VERSION,
        fusion,
        {"embedding_set": h.embedding_hash, "lexical_index": h.lexical_hash},
    )
    protocol = {"warmup": 10, "repetitions": 3, "concurrency": 1}
    upstream = {"pipeline": h.pipeline_hash, "index": index, "dataset": "v1"}
    assert h.run_hash == config_hash("run", HASH_VERSION, protocol, upstream)


def test_fusion_params_change_run_and_pipeline_hashes_only() -> None:
    def first(hybrid: dict[str, Any], candidate_k: int = 20) -> Any:
        e = exp(retrievers=[{"hybrid": hybrid}], rerankers=["none"], candidate_k=candidate_k)
        return expand(e, dataset_versions=VERSIONS)[0]

    base = first({})
    assert first({"k": 60, "depth": 20, "weights": {"dense": 1, "bm25": 1}}).run_hash == (
        base.run_hash
    )  # explicit defaults == implicit defaults
    for variant in ({"k": 10}, {"depth": 50}, {"weights": {"bm25": 2}}):
        other = first(variant)
        assert other.run_hash != base.run_hash, variant
        assert other.pipeline_hash != base.pipeline_hash, variant
        assert (other.embedding_hash, other.lexical_hash) == (
            base.embedding_hash,
            base.lexical_hash,
        )
    assert first({"k": 10}).label.endswith(
        "hybrid[k=10](fake-embedder/text/d64 + bm25/text) | none"
    )
    assert "depth=50" in first({"depth": 50}).label
    assert "w=1/2" in first({"weights": {"bm25": 2}}).label
    # default depth follows candidate_k
    assert first({}, candidate_k=10).fusion["depth"] == 10


def test_exclude_rules_on_hybrid() -> None:
    retrievers = ["bm25", "dense", {"hybrid": {"bm25_mode": ["text", "caption"]}}]
    caps = {"kind": "fake", "prompt_version": "v1"}

    def run(rules: list[dict[str, Any]]) -> list[Any]:
        return expand(exp(retrievers=retrievers, captions=caps, exclude=rules))

    full = run([])
    no_hybrid = run([{"retriever": "hybrid"}])
    assert not any(s.retriever == "hybrid" for s in no_hybrid)
    assert len(no_hybrid) == sum(s.retriever != "hybrid" for s in full)
    only_dense_image = run([{"retriever": "hybrid", "mode": "image"}])
    assert not any(s.retriever == "hybrid" and s.mode == "image" for s in only_dense_image)
    assert any(s.retriever == "dense" and s.mode == "image" for s in only_dense_image)
    no_caption_lex = run([{"bm25_mode": "caption"}])
    assert not any(s.lexical_mode == "caption" for s in no_caption_lex)
    assert any(s.retriever == "hybrid" for s in no_caption_lex)
    native_only = run([{"retriever": "hybrid", "truncated": True}])
    assert all(s.dim == 64 for s in native_only if s.retriever == "hybrid")
    not_hybrid = run([{"retriever": "!hybrid"}])
    assert {s.retriever for s in not_hybrid} == {"hybrid"}


def test_phase2_hybrid_experiment_loads() -> None:
    e = load_experiment("experiments/phase2-hybrid.yaml")
    specs = expand(e)
    assert specs and all(s.retriever == "hybrid" for s in specs)
    assert all(s.embedding_hash and s.lexical_hash for s in specs)
