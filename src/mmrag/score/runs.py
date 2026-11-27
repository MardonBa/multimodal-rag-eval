"""Score a stored run from the database and write `run_metric` rows (DESIGN.md §6.5).

Reads `run_result` (both stages), `chunk` / `chunk_span`, `gold_evidence` and `query.tags`; it
never loads or calls any model or retriever, so a run can be re-scored under another policy,
policy version, tau or seed at any time.

Rows written per (policy, stage): one per-query row (`query_id` set) for each metric, and one
aggregate row (`query_id` NULL) with `ci_low` / `ci_high`; aggregates are also written per query
tag (`params.tag`). When a run has both stages, `lift_<metric>` aggregate rows are written under
stage `rerank` (rerank minus retrieve, paired CI, `params.p_value`). For `recall_at_budget` the
`k` column holds the token budget B.

Every row's `params` carries tau, budgets, image_token_cost, seed, n_boot, policy_version,
n_excluded (queries without gold) and `scoring_hash`, a hash of the scoring parameters. Re-scoring
with the same (run, policy, policy_version, scoring_hash) replaces its own rows; any other
parameter combination adds new rows.

Queries of the run's query set with gold but no `run_result` rows in a stage are scored as empty
result lists (all metrics 0) and counted in `params.n_empty`. A run that evaluated a sample of its
query set (`run.metadata["queries"]`, see `mmrag.core.sampling`) is scored on exactly those
queries: the others are neither scored nor counted as empty.

`score_run_rows` is the pure core (queries, gold and rankings in, metric rows out); `score_run`
feeds it from the database and `mmrag.export.rescore` feeds it from a bundle.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import Engine, case, delete, insert, select

from mmrag.core.hashing import config_hash
from mmrag.core.sampling import sampled_ids_from_metadata
from mmrag.db import schema as s
from mmrag.interfaces.types import BBox, GoldItem, Locator
from mmrag.score.metrics import (
    DEFAULT_BUDGETS,
    DEFAULT_IMAGE_TOKEN_COST,
    DEFAULT_KS,
    Gain,
    chunk_cost,
)
from mmrag.score.policies import get_policy
from mmrag.score.scoring import (
    QueryRanking,
    RankedChunk,
    RankingScores,
    aggregate,
    reranker_lift,
    score_rankings,
)

SCORER_VERSION = "1"


def _bboxes(raw: Any) -> tuple[BBox, ...] | None:
    if not raw:
        return None
    return tuple((float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in raw)


def _locator(row: Any) -> Locator:
    return Locator(
        document=str(row.document_id),
        page_no=row.page_no,
        char_start=row.char_start,
        char_end=row.char_end,
        bboxes=_bboxes(row.bboxes),
    )


def scoring_params(
    *,
    tau: float,
    ks: Sequence[int],
    budgets: Sequence[int],
    image_token_cost: int,
    seed: int,
    n_boot: int,
    gain: Gain,
) -> dict[str, Any]:
    return {
        "tau": tau,
        "ks": list(ks),
        "budgets": list(budgets),
        "image_token_cost": image_token_cost,
        "seed": seed,
        "n_boot": n_boot,
        "gain": gain,
    }


def score_run_rows(
    queries: Sequence[tuple[str, tuple[str, ...]]],
    gold: Mapping[str, Sequence[GoldItem]],
    ranked: Mapping[str, Mapping[str, Sequence[RankedChunk]]],
    *,
    policies: Sequence[str] = ("page", "region", "span"),
    ks: Sequence[int] = DEFAULT_KS,
    stages: Sequence[str] = ("retrieve", "rerank"),
    seed: int = 0,
    n_boot: int = 1000,
    tau: float = 0.5,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    image_token_cost: int = DEFAULT_IMAGE_TOKEN_COST,
    gain: Gain = "linear",
) -> list[dict[str, Any]]:
    """Metric rows for one run: pure, no database.

    `queries` are `(key, tags)` in scoring order (bootstrap CIs depend on it) and are exactly the
    queries the run evaluated; `gold` and each stage's `ranked` map a query key to its gold items
    and ranked chunks. Stages without any ranking produce no rows. Every row is a dict with
    `stage`, `relevance_policy`, `policy_version`, `query` (the key; None for aggregates and
    lifts), `metric`, `k`, `value`, `ci_low`, `ci_high` and `params`.
    """
    policy_objs = [get_policy(p, tau) for p in policies]  # validates names first
    params = scoring_params(
        tau=tau,
        ks=ks,
        budgets=budgets,
        image_token_cost=image_token_cost,
        seed=seed,
        n_boot=n_boot,
        gain=gain,
    )
    scoring_hash = config_hash("score", SCORER_VERSION, params)
    active = [st for st in stages if ranked.get(st)]

    rows: list[dict[str, Any]] = []
    for policy in policy_objs:
        by_stage: dict[str, RankingScores] = {}
        for stage in active:
            stage_ranked = ranked[stage]
            runs = [
                QueryRanking(key, gold.get(key, []), stage_ranked.get(key, []), tuple(tags))
                for key, tags in queries
            ]
            scores = score_rankings(runs, policy, ks=ks, budgets=budgets, gain=gain)
            by_stage[stage] = scores
            base: dict[str, Any] = {
                **params,
                "policy_version": policy.version,
                "n_excluded": len(scores.excluded),
                "n_empty": sum(
                    1 for key, _ in queries if gold.get(key) and key not in stage_ranked
                ),
                "scoring_hash": scoring_hash,
            }
            common = {
                "stage": stage,
                "relevance_policy": policy.name,
                "policy_version": policy.version,
            }
            for (metric, k), arr in scores.values.items():
                for qid, value in zip(scores.query_ids, arr, strict=True):
                    rows.append(
                        {
                            **common,
                            "query": qid,
                            "metric": metric,
                            "k": k,
                            "value": float(value),
                            "ci_low": None,
                            "ci_high": None,
                            "params": {**base, **_budget(metric, k)},
                        }
                    )
            for agg in aggregate(scores, seed=seed, n_boot=n_boot):
                extra: dict[str, Any] = {"n": agg.n, **_budget(agg.metric, agg.k)}
                if agg.tag is not None:
                    extra["tag"] = agg.tag
                rows.append(
                    {
                        **common,
                        "query": None,
                        "metric": agg.metric,
                        "k": agg.k,
                        "value": agg.value,
                        "ci_low": agg.ci_low,
                        "ci_high": agg.ci_high,
                        "params": {**base, **extra},
                    }
                )
        if "retrieve" in by_stage and "rerank" in by_stage:
            base = {
                **params,
                "policy_version": policy.version,
                "n_excluded": len(by_stage["rerank"].excluded),
                "scoring_hash": scoring_hash,
            }
            for lift in reranker_lift(
                by_stage["retrieve"], by_stage["rerank"], seed=seed, n_boot=n_boot
            ):
                rows.append(
                    {
                        "stage": "rerank",
                        "relevance_policy": policy.name,
                        "policy_version": policy.version,
                        "query": None,
                        "metric": f"lift_{lift.metric}",
                        "k": lift.k,
                        "value": lift.value,
                        "ci_low": lift.ci_low,
                        "ci_high": lift.ci_high,
                        "params": {
                            **base,
                            "n": lift.n,
                            "p_value": lift.p_value,
                            **_budget(lift.metric, lift.k),
                        },
                    }
                )
    return rows


def score_run(
    engine: Engine,
    run_id: int,
    *,
    policies: Sequence[str] = ("page", "region", "span"),
    ks: Sequence[int] = DEFAULT_KS,
    stages: Sequence[str] = ("retrieve", "rerank"),
    seed: int = 0,
    n_boot: int = 1000,
    tau: float = 0.5,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    image_token_cost: int = DEFAULT_IMAGE_TOKEN_COST,
    gain: Gain = "linear",
) -> int:
    """Score `run_id` under each policy and write run_metric rows; returns the row count."""
    for p in policies:
        get_policy(p, tau)  # validate before touching the database
    with engine.connect() as conn:
        run_row = conn.execute(
            select(s.run.c.query_set_id, s.run.c.metadata).where(s.run.c.id == run_id)
        ).one_or_none()
        if run_row is None:
            raise ValueError(f"run {run_id} does not exist")
        query_set_id = run_row.query_set_id
        queries = conn.execute(
            select(s.query.c.id, s.query.c.external_id, s.query.c.tags)
            .where(s.query.c.query_set_id == query_set_id)
            .order_by(s.query.c.id)  # bootstrap CIs depend on query order; keep it explicit
        ).all()
        sampled = sampled_ids_from_metadata(run_row.metadata, (q.external_id for q in queries))
        if sampled is not None:
            queries = [q for q in queries if q.external_id in sampled]
        gold: dict[str, list[GoldItem]] = defaultdict(list)
        for row in conn.execute(
            select(s.gold_evidence).where(s.gold_evidence.c.query_id.in_([q.id for q in queries]))
        ):
            gold[str(row.query_id)].append(GoldItem(_locator(row), int(row.grade)))
        results = conn.execute(
            select(s.run_result.c.query_id, s.run_result.c.stage, s.run_result.c.chunk_id)
            .where(s.run_result.c.run_id == run_id, s.run_result.c.stage.in_(list(stages)))
            .order_by(s.run_result.c.query_id, s.run_result.c.stage, s.run_result.c.rank)
        ).all()
        used = select(s.run_result.c.chunk_id).where(s.run_result.c.run_id == run_id).distinct()
        spans: dict[int, list[Locator]] = defaultdict(list)
        for row in conn.execute(
            select(s.chunk_span)
            .where(s.chunk_span.c.chunk_id.in_(used))
            .order_by(s.chunk_span.c.id)
        ):
            spans[row.chunk_id].append(_locator(row))
        costs: dict[int, int] = {}
        for row in conn.execute(
            select(
                s.chunk.c.id,
                s.chunk.c.modality,
                s.chunk.c.token_count,
                case((s.chunk.c.token_count.is_(None), s.chunk.c.text)).label("text"),
            ).where(s.chunk.c.id.in_(used))
        ):
            costs[row.id] = chunk_cost(row.modality, row.token_count, image_token_cost, row.text)

    in_run = {q.id for q in queries}
    ranked: dict[str, dict[str, list[RankedChunk]]] = {st: defaultdict(list) for st in stages}
    for row in results:
        if row.query_id in in_run:
            ranked[row.stage][str(row.query_id)].append(
                RankedChunk(tuple(spans.get(row.chunk_id, ())), costs.get(row.chunk_id, 0))
            )
    scored = score_run_rows(
        [(str(q.id), tuple(q.tags)) for q in queries],
        gold,
        ranked,
        policies=policies,
        ks=ks,
        stages=stages,
        seed=seed,
        n_boot=n_boot,
        tau=tau,
        budgets=budgets,
        image_token_cost=image_token_cost,
        gain=gain,
    )
    scoring_hash = config_hash(
        "score",
        SCORER_VERSION,
        scoring_params(
            tau=tau,
            ks=ks,
            budgets=budgets,
            image_token_cost=image_token_cost,
            seed=seed,
            n_boot=n_boot,
            gain=gain,
        ),
    )
    rows = [
        {
            **{k: v for k, v in row.items() if k != "query"},
            "run_id": run_id,
            "query_id": None if row["query"] is None else int(row["query"]),
        }
        for row in scored
    ]

    with engine.begin() as conn:
        for policy in (get_policy(p, tau) for p in policies):
            conn.execute(
                delete(s.run_metric).where(
                    s.run_metric.c.run_id == run_id,
                    s.run_metric.c.relevance_policy == policy.name,
                    s.run_metric.c.policy_version == policy.version,
                    s.run_metric.c.stage.in_(list(stages)),
                    s.run_metric.c.params["scoring_hash"].as_string() == scoring_hash,
                )
            )
        for start in range(0, len(rows), 5000):
            conn.execute(insert(s.run_metric), rows[start : start + 5000])
    return len(rows)


def _budget(metric: str, k: int | None) -> dict[str, Any]:
    return {"budget": k} if metric == "recall_at_budget" else {}


def aggregate_rows(
    engine: Engine,
    run_id: int,
    *,
    policies: Sequence[str] | None = None,
    tag: str | None = None,
) -> list[dict[str, Any]]:
    """Latest aggregate metric rows of a run (one per stage/policy/version/metric/k)."""
    stmt = (
        select(s.run_metric)
        .where(s.run_metric.c.run_id == run_id, s.run_metric.c.query_id.is_(None))
        .order_by(s.run_metric.c.id)
    )
    if policies:
        stmt = stmt.where(s.run_metric.c.relevance_policy.in_(list(policies)))
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    with engine.connect() as conn:
        for row in conn.execute(stmt):
            if row.params.get("tag") != tag:
                continue
            key = (row.stage, row.relevance_policy, row.policy_version, row.metric, row.k)
            latest[key] = {
                "stage": row.stage,
                "policy": row.relevance_policy,
                "policy_version": row.policy_version,
                "metric": row.metric,
                "k": row.k,
                "value": row.value,
                "ci_low": row.ci_low,
                "ci_high": row.ci_high,
                "params": row.params,
            }
    return list(latest.values())
