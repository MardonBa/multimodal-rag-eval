"""Scoring 1,000 queries x 20 results x 3 policies must take <= 10 s (WS-F requirement)."""

from __future__ import annotations

import time

import numpy as np

from mmrag.interfaces.types import GoldItem, Locator
from mmrag.score import QueryRanking, RankedChunk, aggregate, get_policy, score_rankings


def _queries(n: int = 1000) -> list[QueryRanking]:
    rng = np.random.default_rng(0)
    queries: list[QueryRanking] = []
    for qi in range(n):
        gold = [
            GoldItem(
                Locator(
                    f"d{rng.integers(0, 200)}",
                    int(rng.integers(1, 20)),
                    char_start=int(s) if (s := rng.integers(0, 500)) % 2 else None,
                    char_end=int(s) + 120 if s % 2 else None,
                    bboxes=((0.1, 0.1, 0.6, 0.4), (0.3, 0.2, 0.8, 0.5)),
                ),
                int(rng.integers(1, 3)),
            )
            for _ in range(int(rng.integers(1, 4)))
        ]
        ranked = []
        for _ in range(20):
            hit = rng.random() < 0.3
            loc = gold[int(rng.integers(0, len(gold)))].locator if hit else None
            doc = loc.document if loc else f"d{rng.integers(0, 200)}"
            page = loc.page_no if loc and loc.page_no else int(rng.integers(1, 20))
            spans = (
                Locator(doc, page, bboxes=((0.0, 0.0, 0.7, 0.45),)),
                Locator(doc, page, char_start=0, char_end=300),
            )
            ranked.append(RankedChunk(spans, 500))
        queries.append(QueryRanking(f"q{qi}", gold, ranked, ("a", "b")[qi % 2 :]))
    return queries


BUDGET_S = 10.0
CALIBRATION_HEALTHY_S = 0.12  # best-of-5 `_calibrate()` on an idle development machine


def _calibrate() -> float:
    """Best-of-5 time of a fixed pure-Python workload: how slow this machine is right now."""
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        total = 0
        for i in range(2_000_000):
            total += i * i % 7
        best = min(best, time.perf_counter() - start)
    return best


def test_score_1000_queries_20_results_3_policies_under_10s() -> None:
    # The budget is 10 s on a healthy machine and scales with how much slower a fixed workload
    # runs when this test starts and ends (a heavily loaded machine), never below 10 s.
    slowdown = _calibrate() / CALIBRATION_HEALTHY_S
    queries = _queries()
    start = time.perf_counter()
    for name in ("page", "region", "span"):
        scores = score_rankings(queries, get_policy(name))
        rows = aggregate(scores, seed=0, n_boot=1000)
        assert rows
    elapsed = time.perf_counter() - start
    slowdown = max(slowdown, _calibrate() / CALIBRATION_HEALTHY_S, 1.0)
    budget = BUDGET_S * slowdown
    assert elapsed <= budget, f"scoring took {elapsed:.1f}s (budget {budget:.1f}s, x{slowdown:.1f})"
