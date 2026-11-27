"""Hand-computed golden cases for every metric (docs/DESIGN.md §7.3) and the edge cases."""

from __future__ import annotations

import math

import pytest

from mmrag.interfaces.types import GoldItem, Locator
from mmrag.score import (
    PagePolicy,
    QueryRanking,
    RankedChunk,
    aggregate,
    chunk_cost,
    reranker_lift,
    score_rankings,
)

PAGE = PagePolicy()


def g(doc: str, grade: int, page: int | None = 1) -> GoldItem:
    return GoldItem(Locator(doc, page), grade)


def c(doc: str, cost: int = 0, page: int = 1) -> RankedChunk:
    return RankedChunk((Locator(doc, page),), cost)


def one(q: QueryRanking, **kw: object) -> dict[tuple[str, int | None], float]:
    scores = score_rankings([q], PAGE, ks=(1, 5, 10), budgets=(1000, 2000), **kw)  # type: ignore[arg-type]
    return {key: float(v[0]) for key, v in scores.values.items()}


def disc(i: int) -> float:
    return 1 / math.log2(i + 1)


# Gold: A (grade 2), B (grade 1), C (grade 1, never retrieved).
# Ranked: x, A, A (duplicate coverage), B -> A credited at rank 2 once, B at rank 4.
GOLD = [g("A", 2), g("B", 1), g("C", 1)]
RANKED = [c("x", 100), c("A", 400), c("A", 500), c("B", 1000)]
Q = QueryRanking("q", GOLD, RANKED)


def test_recall_and_hit() -> None:
    m = one(Q)
    assert m[("evidence_recall", 1)] == 0.0
    assert m[("evidence_recall", 5)] == pytest.approx(2 / 3)  # A once, B once; C missing
    assert m[("hit", 1)] == 0.0
    assert m[("hit", 5)] == 1.0


def test_duplicate_coverage_credited_once() -> None:
    # Without crediting-once, the duplicate A chunk at rank 3 would raise recall/nDCG.
    m = one(Q)
    dcg = 2 * disc(2) + 1 * disc(4)
    idcg = 2 * disc(1) + 1 * disc(2) + 1 * disc(3)
    assert m[("ndcg", 5)] == pytest.approx(dcg / idcg)
    assert m[("ndcg", 5)] == pytest.approx(0.5406, abs=1e-4)
    assert m[("evidence_recall", 10)] == pytest.approx(2 / 3)


def test_ndcg_cutoff_and_mrr() -> None:
    m = one(Q)
    assert m[("ndcg", 1)] == 0.0
    assert m[("mrr", None)] == 0.5


def test_ndcg_perfect_ranking_is_one() -> None:
    q = QueryRanking("q", GOLD, [c("A"), c("B"), c("C")])
    assert one(q)[("ndcg", 10)] == pytest.approx(1.0)


def test_ndcg_graded_order_matters() -> None:
    low_first = QueryRanking("q", [g("A", 2), g("B", 1)], [c("B"), c("A")])
    expected = (1 * disc(1) + 2 * disc(2)) / (2 * disc(1) + 1 * disc(2))
    assert one(low_first)[("ndcg", 10)] == pytest.approx(expected)


def test_exponential_gain() -> None:
    q = QueryRanking("q", [g("A", 2), g("B", 1)], [c("B"), c("A")])
    expected = ((2**1 - 1) * disc(1) + (2**2 - 1) * disc(2)) / (
        (2**2 - 1) * disc(1) + (2**1 - 1) * disc(2)
    )
    assert one(q, gain="exponential")[("ndcg", 10)] == pytest.approx(expected)


def test_budget_boundary_exactly_hit() -> None:
    # Cumulative costs: 100, 500, 1000, 2000.
    m = one(Q)
    assert m[("recall_at_budget", 1000)] == pytest.approx(1 / 3)  # 1000 exactly fits: A only
    assert m[("recall_at_budget", 2000)] == pytest.approx(2 / 3)  # 2000 exactly fits: + B
    just_under = score_rankings([Q], PAGE, ks=(1,), budgets=(1999, 999))
    assert float(just_under.values[("recall_at_budget", 1999)][0]) == pytest.approx(1 / 3)
    assert float(just_under.values[("recall_at_budget", 999)][0]) == pytest.approx(1 / 3)
    tiny = score_rankings([Q], PAGE, ks=(1,), budgets=(99,))
    assert float(tiny.values[("recall_at_budget", 99)][0]) == 0.0


def test_budget_stops_at_first_chunk_that_does_not_fit() -> None:
    # The 5000-token chunk does not fit, and later cheap chunks are not skipped into.
    q = QueryRanking("q", [g("B", 1)], [c("x", 5000), c("B", 10)])
    assert (
        float(score_rankings([q], PAGE, budgets=(2000,)).values[("recall_at_budget", 2000)][0]) == 0
    )


def test_chunk_cost() -> None:
    assert chunk_cost("image", None, 1000) == 1000
    assert chunk_cost("mixed", 350, 1000) == 1000  # image dominates; text is not added
    assert chunk_cost("text", 350, 1000) == 350
    assert chunk_cost("text", None, 1000) == 0
    assert chunk_cost("text", None, 1000, "hello world") == 2  # o200k_base


def test_empty_result_list_scores_zero() -> None:
    m = one(QueryRanking("q", GOLD, []))
    assert set(m.values()) == {0.0}


def test_query_without_gold_is_excluded_and_counted() -> None:
    qs = [
        QueryRanking("with", [g("A", 1)], [c("A")], ("t1",)),
        QueryRanking("none", [], [c("A")], ("t1",)),
    ]
    scores = score_rankings(qs, PAGE, ks=(1,), budgets=())
    assert scores.query_ids == ["with"]
    assert scores.excluded == ["none"]
    agg = {(a.metric, a.k): a for a in aggregate(scores, n_boot=50) if a.tag is None}
    assert agg[("ndcg", 1)].value == 1.0 and agg[("ndcg", 1)].n == 1


def test_all_queries_excluded() -> None:
    scores = score_rankings([QueryRanking("none", [], [])], PAGE)
    assert scores.query_ids == [] and scores.excluded == ["none"]
    assert aggregate(scores) == []


def test_no_box_gold_falls_back_to_page_in_metrics() -> None:
    from mmrag.score import RegionPolicy

    gold = [GoldItem(Locator("A", 1), 1)]  # page-level gold under the region policy
    chunk = RankedChunk((Locator("A", 1, bboxes=((0.0, 0.0, 0.1, 0.1),)),), 0)
    scores = score_rankings([QueryRanking("q", gold, [chunk])], RegionPolicy(), ks=(1,))
    assert float(scores.values[("evidence_recall", 1)][0]) == 1.0


def test_aggregate_mean_and_tag_breakdown() -> None:
    qs = [
        QueryRanking("a", [g("A", 1)], [c("A")], ("easy",)),
        QueryRanking("b", [g("B", 1)], [c("x"), c("B")], ("hard",)),
        QueryRanking("c", [g("C", 1)], [c("x")], ("hard",)),
    ]
    scores = score_rankings(qs, PAGE, ks=(1,), budgets=())
    rows = {(a.tag, a.metric, a.k): a for a in aggregate(scores, n_boot=100)}
    assert rows[(None, "mrr", None)].value == pytest.approx((1 + 0.5 + 0) / 3)
    assert rows[("hard", "mrr", None)].value == pytest.approx(0.25)
    assert rows[("hard", "mrr", None)].n == 2
    assert rows[("easy", "hit", 1)].value == 1.0
    for a in rows.values():
        assert a.ci_low <= a.value <= a.ci_high


def test_reranker_lift() -> None:
    gold = [g("A", 1)]
    before = score_rankings(
        [QueryRanking(f"q{i}", gold, [c("x"), c("A")]) for i in range(20)],
        PAGE,
        ks=(1,),
        budgets=(),
    )
    after = score_rankings(
        [QueryRanking(f"q{i}", gold, [c("A"), c("x")]) for i in range(20)],
        PAGE,
        ks=(1,),
        budgets=(),
    )
    lift = {(m.metric, m.k): m for m in reranker_lift(before, after, n_boot=200)}
    assert lift[("hit", 1)].value == 1.0
    assert lift[("mrr", None)].value == pytest.approx(0.5)
    assert lift[("hit", 1)].p_value < 0.01
    same = {(m.metric, m.k): m for m in reranker_lift(before, before, n_boot=200)}
    assert same[("hit", 1)].value == 0.0 and same[("hit", 1)].p_value == 1.0
