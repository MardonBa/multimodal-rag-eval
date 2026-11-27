from __future__ import annotations

import math

import pytest

from mmrag.core.registry import REGISTRY
from mmrag.interfaces.protocols import Reranker
from mmrag.interfaces.types import QueryInput, RerankCandidate
from mmrag.rerank import SLUGS, assert_warm, get_reranker, is_warm, templates, warmup
from mmrag.rerank.base import RerankError, order_by_score
from mmrag.rerank.warmup import Shape
from tests.unit.test_rerank_support import FakePredictModel, SpyD1Model


def test_registry_specs() -> None:
    for slug in ("d1-2b", "d1-2b-llamacpp", "jev", "bge-reranker-v2-m3"):
        assert REGISTRY.get(slug).role == "reranker"
    d1 = REGISTRY.get("d1-2b")
    assert d1.require_pinned() == "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e"
    assert d1.license == "lfm1.0"
    assert REGISTRY.get("bge-reranker-v2-m3").require_pinned().startswith("953dc6f6")
    assert REGISTRY.get("jev").execution == "api"


def test_every_slug_builds_and_exposes_params() -> None:
    for slug in SLUGS:
        r = get_reranker(slug)
        assert isinstance(r, Reranker)
        assert r.params["batch_mode"] in {"packed", "concurrent", "sequential"}
        assert isinstance(r.params["includes_network"], bool)
        assert r.params["input_mode"] == "text"


def test_unknown_slug() -> None:
    with pytest.raises(KeyError, match="unknown reranker"):
        get_reranker("nope")


def test_unsupported_input_mode() -> None:
    with pytest.raises(ValueError, match="does not support"):
        get_reranker("bge-reranker-v2-m3", input_mode="image")
    with pytest.raises(ValueError, match="does not support"):
        get_reranker("jev", input_mode="image")
    with pytest.raises(ValueError, match="unknown input_mode"):
        get_reranker("d1-2b", input_mode="bogus")


def test_order_by_score_ties_and_validation() -> None:
    cands = [RerankCandidate(k, r, 0.0, text="x") for k, r in (("c", 3), ("a", 1), ("b", 2))]
    out = order_by_score(cands, [0.5, 0.5, 0.9])
    assert [x.chunk_key for x in out] == ["b", "a", "c"]
    with pytest.raises(RerankError):
        order_by_score(cands, [0.5, math.nan, 0.1])
    with pytest.raises(RerankError):
        order_by_score(cands, [0.5])


def test_none_keeps_retrieval_order_and_scores() -> None:
    cands = [RerankCandidate(k, r, s, text="x") for k, r, s in (("b", 2, 0.4), ("a", 1, 0.9))]
    out = get_reranker("none").rerank(QueryInput("q", text="x"), cands, "text")
    assert [(x.chunk_key, x.score) for x in out] == [("a", 0.9), ("b", 0.4)]


def test_templates() -> None:
    q = templates.questions("relevance_v1")["relevant"]
    assert q["type"] == "noul" and set(q["criteria"]) == {"true", "false"}
    g = templates.questions("relevance_graded_v1")["relevant"]
    assert g["type"] == "score" and len(g["criteria"]) == 4
    templates.questions("relevance_v1")["relevant"]["type"] = "mutated"
    assert templates.questions("relevance_v1")["relevant"]["type"] == "noul"
    assert templates.build_state("q", "d", False) == {"query": "q"}
    assert templates.build_state("q", "d", True) == {"query": "q", "document": "d"}
    assert templates.answer_score({"noul": 0.25}, "relevance_v1") == 0.25
    probs = {"0": 0.0, "1": 0.0, "2": 0.5, "3": 0.5}
    assert templates.answer_score({"probabilities": probs}, "relevance_graded_v1") == pytest.approx(
        2.5 / 3
    )


def test_warmup_coverage() -> None:
    spy = SpyD1Model()
    r = get_reranker("d1-2b", model=spy)
    shapes: list[Shape] = [("text", 20), ("image", 20)]
    with pytest.raises(AssertionError, match="not warmed"):
        assert_warm(r, shapes)
    report = warmup(r, shapes)
    assert report.shapes == tuple(shapes)
    assert len(spy.batch_calls) == 2
    assert is_warm(r, "text", 20) and not is_warm(r, "text", 5)
    assert_warm(r, shapes)


def test_bge_scores_are_logits_in_rank_order() -> None:
    model = FakePredictModel()
    r = get_reranker("bge-reranker-v2-m3", model=model)
    cands = [
        RerankCandidate("a", 1, 0.9, text="unrelated words"),
        RerankCandidate("b", 2, 0.8, text="quarterly revenue report"),
    ]
    out = r.rerank(QueryInput("q", text="quarterly revenue"), cands, "text")
    assert [x.chunk_key for x in out] == ["b", "a"]
    assert model.calls == 1
