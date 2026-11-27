"""Cross-check against ranx: whole-page chunks + the `page` policy reproduce standard qrels
metrics exactly (linear gain = ranx `ndcg`, Jarvelin et al.)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from mmrag.interfaces.types import GoldItem, Locator
from mmrag.score import PagePolicy, QueryRanking, RankedChunk, score_rankings

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from ranx import Qrels, Run
    from ranx import evaluate as _evaluate

KS = (1, 5, 10, 20)


def evaluate(*args: Any, **kwargs: Any) -> Any:
    return _evaluate(*args, **kwargs)


def _compare(
    queries: list[QueryRanking], qrels: dict[str, dict[str, int]], run: dict[str, dict[str, float]]
) -> None:
    scores = score_rankings(queries, PagePolicy(), ks=KS, budgets=())
    metrics = [f"ndcg@{k}" for k in KS] + [f"recall@{k}" for k in KS] + ["mrr"]
    ranx = evaluate(Qrels(qrels), Run(run), metrics, return_mean=False)
    order = {q: i for i, q in enumerate(sorted(qrels))}
    perm = [order[q] for q in scores.query_ids]
    for k in KS:
        np.testing.assert_allclose(
            scores.values[("ndcg", k)], np.asarray(ranx[f"ndcg@{k}"])[perm], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            scores.values[("evidence_recall", k)],
            np.asarray(ranx[f"recall@{k}"])[perm],
            atol=1e-12,
            rtol=0,
        )
    np.testing.assert_allclose(
        scores.values[("mrr", None)], np.asarray(ranx["mrr"])[perm], atol=1e-12, rtol=0
    )


def test_scifact_shaped_binary_doc_level() -> None:
    rng = np.random.default_rng(0)
    docs = [f"doc{i}" for i in range(400)]
    queries: list[QueryRanking] = []
    qrels: dict[str, dict[str, int]] = {}
    run: dict[str, dict[str, float]] = {}
    for qi in range(120):
        qid = f"q{qi}"
        rel = list(rng.choice(docs, size=int(rng.integers(1, 4)), replace=False))
        qrels[qid] = {d: 1 for d in rel}
        pool = [d for d in docs if d not in rel]
        retrieved = list(rng.choice(pool, size=30, replace=False))
        for d in rel:  # relevant docs land at random depths, some outside the top 20
            if rng.random() < 0.8:
                retrieved.insert(int(rng.integers(0, 30)), d)
        retrieved = retrieved[:30]
        run[qid] = {d: float(100 - i) for i, d in enumerate(retrieved)}
        queries.append(
            QueryRanking(
                qid,
                [GoldItem(Locator(d, None), 1) for d in rel],
                [RankedChunk((Locator(d, 1),)) for d in retrieved],
            )
        )
    _compare(queries, qrels, run)


def test_vidore_shaped_graded_multi_page() -> None:
    rng = np.random.default_rng(1)
    pages = [(f"doc{d}", p) for d in range(30) for p in range(1, 9)]
    ids = {pg: f"{pg[0]}#p{pg[1]}" for pg in pages}
    queries: list[QueryRanking] = []
    qrels: dict[str, dict[str, int]] = {}
    run: dict[str, dict[str, float]] = {}
    for qi in range(100):
        qid = f"q{qi}"
        picks = rng.choice(len(pages), size=int(rng.integers(2, 7)), replace=False)
        rel = {pages[i]: int(rng.integers(1, 3)) for i in picks}
        qrels[qid] = {ids[pg]: gr for pg, gr in rel.items()}
        others = [pg for pg in pages if pg not in rel]
        retrieved = [others[i] for i in rng.choice(len(others), size=20, replace=False)]
        for pg in rel:
            if rng.random() < 0.7:
                retrieved.insert(int(rng.integers(0, 20)), pg)
        retrieved = retrieved[:20]
        run[qid] = {ids[pg]: 50.0 - i for i, pg in enumerate(retrieved)}
        queries.append(
            QueryRanking(
                qid,
                [GoldItem(Locator(d, p), gr) for (d, p), gr in rel.items()],
                [RankedChunk((Locator(d, p),)) for d, p in retrieved],
            )
        )
    _compare(queries, qrels, run)


def test_ranx_burges_matches_exponential_gain() -> None:
    qrels = {"q": {"a": 2, "b": 1}}
    run = {"q": {"b": 2.0, "a": 1.0}}
    q = QueryRanking(
        "q",
        [GoldItem(Locator("a", 1), 2), GoldItem(Locator("b", 1), 1)],
        [RankedChunk((Locator("b", 1),)), RankedChunk((Locator("a", 1),))],
    )
    ours = score_rankings([q], PagePolicy(), ks=(10,), budgets=(), gain="exponential")
    theirs = evaluate(Qrels(qrels), Run(run), "ndcg_burges@10")
    assert float(ours.values[("ndcg", 10)][0]) == pytest.approx(float(theirs), abs=1e-12)
