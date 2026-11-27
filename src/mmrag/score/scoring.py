"""Pure scoring of ranked lists on in-memory data: no database, no models.

`score_rankings` computes per-query metric arrays under one relevance policy; `aggregate`
turns them into means with bootstrap CIs (overall and per query tag); `reranker_lift` compares
two stages of the same run on the same queries.

Conventions
-----------
* Queries with no gold items are excluded from every average and reported in
  `RankingScores.excluded` (callers record the count as `n_excluded`).
* A query with gold but an empty result list scores 0 for every metric.
* Metric names and their definitions: see `mmrag.score.metrics`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from mmrag.interfaces.protocols import RelevancePolicy
from mmrag.interfaces.types import GoldItem, Locator
from mmrag.score.metrics import (
    DEFAULT_BUDGETS,
    DEFAULT_KS,
    Gain,
    MetricKey,
    first_cover_ranks,
    query_metrics,
)
from mmrag.score.stats import bootstrap_ci_matrix, bootstrap_indices, paired_compare

_Floats = NDArray[np.float64]


@dataclass(frozen=True)
class RankedChunk:
    """A returned chunk: its spans and its budget cost (see `metrics.chunk_cost`)."""

    spans: tuple[Locator, ...]
    cost: int = 0


@dataclass(frozen=True)
class QueryRanking:
    query_id: str
    gold: Sequence[GoldItem]
    ranked: Sequence[RankedChunk]  # best first
    tags: tuple[str, ...] = ()


@dataclass
class RankingScores:
    policy: str
    policy_version: str
    query_ids: list[str]
    tags: list[tuple[str, ...]]
    values: dict[MetricKey, _Floats]  # one entry per scored query, aligned with query_ids
    excluded: list[str] = field(default_factory=lambda: [])


def score_rankings(
    queries: Sequence[QueryRanking],
    policy: RelevancePolicy,
    *,
    ks: Sequence[int] = DEFAULT_KS,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    gain: Gain = "linear",
) -> RankingScores:
    ids: list[str] = []
    tags: list[tuple[str, ...]] = []
    excluded: list[str] = []
    rows: list[dict[MetricKey, float]] = []
    for q in queries:
        if not q.gold:
            excluded.append(q.query_id)
            continue
        ranks = first_cover_ranks([c.spans for c in q.ranked], q.gold, policy)
        grades = np.array([g.grade for g in q.gold], dtype=np.float64)
        costs = np.array([c.cost for c in q.ranked], dtype=np.int64)
        rows.append(query_metrics(ranks, grades, costs, ks, budgets, gain))
        ids.append(q.query_id)
        tags.append(q.tags)
    keys = list(rows[0]) if rows else []
    values = {key: np.array([r[key] for r in rows], dtype=np.float64) for key in keys}
    return RankingScores(policy.name, policy.version, ids, tags, values, excluded)


@dataclass(frozen=True)
class AggregateMetric:
    metric: str
    k: int | None
    value: float
    ci_low: float
    ci_high: float
    n: int
    tag: str | None = None  # None = all scored queries


def aggregate(
    scores: RankingScores, *, seed: int = 0, n_boot: int = 1000, by_tag: bool = True
) -> list[AggregateMetric]:
    """Mean and percentile bootstrap CI per metric, overall and (optionally) per query tag."""
    groups: list[tuple[str | None, NDArray[np.intp]]] = [
        (None, np.arange(len(scores.query_ids), dtype=np.intp))
    ]
    if by_tag:
        for tag in sorted({t for ts in scores.tags for t in ts}):
            groups.append((tag, np.array([i for i, ts in enumerate(scores.tags) if tag in ts])))
    out: list[AggregateMetric] = []
    for tag, members in groups:
        if members.size == 0:
            continue
        keys = list(scores.values)
        matrix = np.stack([scores.values[key][members] for key in keys], axis=1)
        lows, highs = bootstrap_ci_matrix(matrix, seed=seed, n_boot=n_boot)
        means = matrix.mean(axis=0)
        for j, (metric, k) in enumerate(keys):
            out.append(
                AggregateMetric(
                    metric, k, float(means[j]), float(lows[j]), float(highs[j]), members.size, tag
                )
            )
    return out


@dataclass(frozen=True)
class LiftMetric:
    metric: str
    k: int | None
    value: float  # mean(after) - mean(before)
    ci_low: float
    ci_high: float
    p_value: float
    n: int


def reranker_lift(
    before: RankingScores, after: RankingScores, *, seed: int = 0, n_boot: int = 1000
) -> list[LiftMetric]:
    """metric(after) - metric(before) on queries scored in both, with paired CI and p-value."""
    pos = {q: i for i, q in enumerate(after.query_ids)}
    common = [(i, pos[q]) for i, q in enumerate(before.query_ids) if q in pos]
    if not common:
        return []
    bi = np.array([c[0] for c in common], dtype=np.intp)
    ai = np.array([c[1] for c in common], dtype=np.intp)
    indices = bootstrap_indices(len(common), n_boot, seed)
    out: list[LiftMetric] = []
    for key, arr in before.values.items():
        res = paired_compare(
            after.values[key][ai],
            arr[bi],
            seed=seed,
            n_boot=n_boot,
            n_resamples=n_boot,
            indices=indices,
        )
        out.append(
            LiftMetric(key[0], key[1], res.mean_diff, res.ci_low, res.ci_high, res.p_value, res.n)
        )
    return out
