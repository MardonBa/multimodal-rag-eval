"""Real-model / real-service rerank checks on the bundled tiny_mm pages.

Marked `model` (downloads/weights, MPS) or `api` (keys); excluded from the default run.
"""

from __future__ import annotations

import pytest

from mmrag.interfaces.contracts import samples
from mmrag.interfaces.protocols import Reranker
from mmrag.interfaces.types import InputMode, QueryInput
from mmrag.rerank import assert_warm, get_reranker, warmup
from mmrag.rerank.bench import tiny_mm_problem
from mmrag.rerank.d1_llamacpp import DEFAULT_URL, server_reachable
from mmrag.rerank.jev import jev_key_available


def _gold_rank(reranker: Reranker, mode: InputMode, n: int = 20) -> tuple[list[float], int]:
    """Scores for the first query's candidates and the best rank of its gold page."""
    queries, candidates = tiny_mm_problem(n)
    gold = {qr.corpus_id for qr in samples().tables.qrels if qr.query_id == queries[0].query_id}
    out = reranker.rerank(queries[0], candidates, mode)
    best = min(i for i, x in enumerate(out, 1) if x.chunk_key in gold)
    return [x.score for x in out], best


@pytest.mark.model
@pytest.mark.parametrize("mode", ["text", "image", "text+image"])
def test_d1_real_model(mode: InputMode) -> None:
    rr = get_reranker("d1-2b", input_mode=mode)
    n = 20 if mode == "text" else 6
    warmup(rr, [(mode, n)])
    assert_warm(rr, [(mode, n)])
    scores, best = _gold_rank(rr, mode, n)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert best <= 3


@pytest.mark.model
def test_bge_real_model() -> None:
    rr = get_reranker("bge-reranker-v2-m3")
    scores, best = _gold_rank(rr, "text")
    assert len(scores) == 20 and scores == sorted(scores, reverse=True)
    assert best <= 3


@pytest.mark.model
def test_llamacpp_server() -> None:
    if not server_reachable(DEFAULT_URL):
        pytest.skip(f"no llama-server at {DEFAULT_URL}")
    rr = get_reranker("d1-2b-llamacpp")
    scores, best = _gold_rank(rr, "text")
    assert all(0.0 <= s <= 1.0 for s in scores) and best <= 3


@pytest.mark.api
def test_jev_api() -> None:
    if not jev_key_available():
        pytest.skip("TYPESAFE_API_KEY not set")
    rr = get_reranker("jev")
    out = rr.rerank(QueryInput("q", text="Marine segment revenue"), tiny_mm_problem(5)[1], "text")
    assert len(out) == 5 and all(0.0 <= x.score <= 1.0 for x in out)
