"""Reciprocal Rank Fusion (WS-L: "Hybrid's RRF output matches a hand-computed case")."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from mmrag.index.hybrid import HybridRetriever, rrf_fuse
from mmrag.interfaces.contracts import RetrieverContract, samples
from mmrag.interfaces.fakes import FakeEmbedder, FakeRetriever
from mmrag.interfaces.types import QueryInput, ScoredChunk


def ranked(*keys: str) -> list[ScoredChunk]:
    """A ranking with arbitrary (decreasing) raw scores: RRF must ignore them."""
    return [ScoredChunk(k, 100.0 - i) for i, k in enumerate(keys)]


def order(fused: Sequence[ScoredChunk]) -> list[str]:
    return [c.chunk_key for c in fused]


def test_rrf_matches_a_hand_computed_case() -> None:
    # dense: 1, 2, 3        bm25: 2, 4          k = 60
    #   chunk 2: 1/(60+2) + 1/(60+1) = 0.016129032 + 0.016393443 = 0.032522475
    #   chunk 1: 1/(60+1)                                       = 0.016393443
    #   chunk 4: 1/(60+2)                                       = 0.016129032
    #   chunk 3: 1/(60+3)                                       = 0.015873016
    fused = rrf_fuse([ranked("1", "2", "3"), ranked("2", "4")])
    assert order(fused) == ["2", "1", "4", "3"]
    expected = [1 / 62 + 1 / 61, 1 / 61, 1 / 62, 1 / 63]
    assert [c.score for c in fused] == pytest.approx(expected, abs=1e-15)
    assert fused[0].score == pytest.approx(0.032522475, abs=1e-9)
    assert fused[3].score == pytest.approx(0.015873016, abs=1e-9)


def test_ties_are_broken_by_chunk_id_numerically() -> None:
    # dense: 10, 20, 30, 40      bm25: 30, 50, 10
    #   10 = 1/61 + 1/63 = 30 (exact tie) -> 10 first
    #   20 = 1/62 = 50                    -> 20 first
    #   40 = 1/64
    fused = rrf_fuse([ranked("10", "20", "30", "40"), ranked("30", "50", "10")])
    assert order(fused) == ["10", "30", "20", "50", "40"]
    assert fused[0].score == fused[1].score
    # numeric, not lexicographic ("9" < "10"), and independent of the list order
    a = rrf_fuse([ranked("10"), ranked("9")])
    b = rrf_fuse([ranked("9"), ranked("10")])
    assert order(a) == order(b) == ["9", "10"]
    # non-numeric ids tie-break lexicographically, after numeric ones
    assert order(rrf_fuse([ranked("b", "7"), ranked("a", "7")])) == ["7", "a", "b"]
    assert order(rrf_fuse([ranked("a"), ranked("7")])) == ["7", "a"]


def test_k_parameter_is_respected() -> None:
    # dense: 1, 2    bm25: 3, 4, 2
    #   k=0:  1 = 1/1 = 1.0, 3 = 1.0, 2 = 1/2 + 1/3 = 0.8333, 4 = 1/2
    #   k=60: 2 = 1/62 + 1/63 = 0.03200, 1 = 3 = 1/61 = 0.01639, 4 = 1/62 = 0.01613
    lists = [ranked("1", "2"), ranked("3", "4", "2")]
    k0 = rrf_fuse(lists, k=0)
    assert order(k0) == ["1", "3", "2", "4"]
    assert [c.score for c in k0] == pytest.approx([1.0, 1.0, 1 / 2 + 1 / 3, 0.5])
    k60 = rrf_fuse(lists, k=60)
    assert order(k60) == ["2", "1", "3", "4"]
    assert k60[0].score == pytest.approx(1 / 62 + 1 / 63)
    assert order(rrf_fuse(lists)) == order(k60)  # default k = 60


def test_one_side_empty_keeps_the_other_ranking() -> None:
    fused = rrf_fuse([[], ranked("5", "3", "8")])
    assert order(fused) == ["5", "3", "8"]
    assert [c.score for c in fused] == pytest.approx([1 / 61, 1 / 62, 1 / 63])
    assert order(rrf_fuse([ranked("5", "3"), []])) == ["5", "3"]
    assert rrf_fuse([[], []]) == []


def test_weights_limit_and_duplicates() -> None:
    lists = [ranked("1", "2"), ranked("2", "1")]
    assert order(rrf_fuse(lists)) == ["1", "2"]  # tie -> id
    assert order(rrf_fuse(lists, weights=[1.0, 2.0])) == ["2", "1"]
    assert order(rrf_fuse(lists, weights=[0.0, 1.0])) == ["2", "1"]
    assert order(rrf_fuse(lists, limit=1)) == ["1"]
    assert rrf_fuse(lists, limit=0) == []
    # a chunk repeated within one list counts once, at its best rank
    dup = rrf_fuse([[ScoredChunk("1", 1.0), ScoredChunk("1", 0.5)]])
    assert [(c.chunk_key, c.score) for c in dup] == [("1", pytest.approx(1 / 61))]
    with pytest.raises(ValueError, match="weights"):
        rrf_fuse(lists, weights=[1.0])
    with pytest.raises(ValueError, match="k must be"):
        rrf_fuse(lists, k=-1)


class _Stub:
    name, version = "stub", "1"

    def __init__(self, keys: Sequence[str]) -> None:
        self.keys = list(keys)
        self.calls: list[int] = []

    @property
    def params(self) -> Mapping[str, Any]:
        return {"n": len(self.keys)}

    def search(self, query: QueryInput, k: int) -> list[ScoredChunk]:
        self.calls.append(k)
        return ranked(*self.keys[:k])


def test_hybrid_retriever_searches_each_side_to_depth_and_fuses() -> None:
    dense, bm25 = _Stub(["1", "2", "3", "4"]), _Stub(["4", "3", "9"])
    q = QueryInput("q", text="x")
    hybrid = HybridRetriever(dense, bm25)
    out = hybrid.search(q, 2)
    assert dense.calls == bm25.calls == [2]  # default depth = k
    assert out == rrf_fuse([ranked("1", "2"), ranked("4", "3")], limit=2)

    deep = HybridRetriever(dense, bm25, depth=4, rrf_k=10, weights={"bm25": 0.5})
    out = deep.search(q, 2)
    assert dense.calls[-1] == bm25.calls[-1] == 4
    expected = rrf_fuse(
        [ranked("1", "2", "3", "4"), ranked("4", "3", "9")], k=10, weights=[1.0, 0.5], limit=2
    )
    assert out == expected and len(out) == 2
    assert deep.params["k"] == 10 and deep.params["weights"] == {"dense": 1.0, "bm25": 0.5}
    assert deep.search(q, 0) == []
    with pytest.raises(ValueError):
        HybridRetriever(dense, bm25, depth=0)


class TestHybridRetrieverContract(RetrieverContract):
    def make(self) -> HybridRetriever:
        items = samples().text_items
        keys = [i.key for i in items]
        e64, e32 = FakeEmbedder(dim=64), FakeEmbedder(dim=32)
        return HybridRetriever(
            FakeRetriever(e64, keys, e64.embed_corpus(items, "text"), "text"),
            FakeRetriever(e32, keys, e32.embed_corpus(items, "text"), "text"),
        )
