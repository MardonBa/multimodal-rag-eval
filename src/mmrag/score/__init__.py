"""Relevance policies, metrics and statistics (WS-F). Pure and model-free; see docs/DESIGN.md §7."""

from mmrag.score.metrics import chunk_cost
from mmrag.score.policies import (
    POLICY_NAMES,
    PagePolicy,
    RegionPolicy,
    SpanPolicy,
    get_policy,
)
from mmrag.score.runs import aggregate_rows, score_run, score_run_rows
from mmrag.score.scoring import (
    AggregateMetric,
    LiftMetric,
    QueryRanking,
    RankedChunk,
    RankingScores,
    aggregate,
    reranker_lift,
    score_rankings,
)
from mmrag.score.stats import (
    bootstrap_ci,
    paired_bootstrap_ci,
    paired_compare,
    paired_randomization_test,
)

__all__ = [
    "POLICY_NAMES",
    "AggregateMetric",
    "LiftMetric",
    "PagePolicy",
    "QueryRanking",
    "RankedChunk",
    "RankingScores",
    "RegionPolicy",
    "SpanPolicy",
    "aggregate",
    "aggregate_rows",
    "bootstrap_ci",
    "chunk_cost",
    "get_policy",
    "paired_bootstrap_ci",
    "paired_compare",
    "paired_randomization_test",
    "reranker_lift",
    "score_rankings",
    "score_run",
    "score_run_rows",
]
