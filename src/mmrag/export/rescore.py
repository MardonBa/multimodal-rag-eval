"""Recompute a bundle's metrics from `results.parquet` + gold and compare them exactly.

This is a thin adapter around `mmrag.score.score_run_rows`, the pure function `score_run` itself
uses: it builds the queries, gold and rankings from bundle rows instead of database rows, so the
numbers come from the same code path. Query order is the bundle's `queries.parquet` order (the
database `query.id` order `score_run` iterates), because bootstrap resamples and float sums depend
on it. A run that evaluated a sample of its queries (`metadata_json["queries"]`) is rescored on
that sample only.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from mmrag.core.sampling import sampled_ids_from_metadata
from mmrag.export.gold import Gold
from mmrag.export.reader import Bundle
from mmrag.export.schema import METRICS, QUERIES, RESULTS, RUNS
from mmrag.interfaces.types import Locator
from mmrag.score import RankedChunk, chunk_cost, get_policy, score_run_rows

GoldFor = Callable[[Mapping[str, Any]], Gold]
QuerySetKey = tuple[str, str, str, str]


@dataclass(frozen=True)
class Mismatch:
    run_id: int
    where: str
    stored: str
    recomputed: str

    def __str__(self) -> str:
        return (
            f"run {self.run_id}: {self.where}: bundle has {self.stored}, "
            f"recomputed {self.recomputed}"
        )


@dataclass
class RescoreResult:
    n_checked: int = 0
    n_rounding: int = 0  # values equal only up to float rounding (REL_TOL), e.g. across platforms
    max_rounding_diff: float = 0.0
    mismatches: list[Mismatch] = field(default_factory=lambda: [])
    problems: list[str] = field(default_factory=lambda: [])


# Recomputed metrics are compared bit for bit; a value that differs only by float rounding (sums
# reduced in another order, e.g. numpy on Linux vs macOS) is counted and reported, not failed. A
# scoring bug moves a metric by many orders of magnitude more than this.
REL_TOL = 1e-13  # observed cross-platform differences are ~1e-16 (a unit in the last place)
ABS_TOL = 1e-15


def _same(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a == b or (math.isnan(a) and math.isnan(b))


def _rounding_only(a: float | None, b: float | None) -> bool:
    if a is None or b is None or isinstance(a, int) or isinstance(b, int):
        return False
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def _locator(span: Mapping[str, Any]) -> Locator:
    boxes = span["bboxes"]
    return Locator(
        document=span["document"],
        page_no=span["page_no"],
        char_start=span["char_start"],
        char_end=span["char_end"],
        bboxes=tuple((b[0], b[1], b[2], b[3]) for b in boxes) if boxes else None,
    )


def _query_set_key(run: Mapping[str, Any]) -> QuerySetKey:
    return (
        run["dataset_slug"],
        run["dataset_version"],
        run["query_set_slug"],
        run["query_set_version"],
    )


@dataclass(frozen=True)
class _Chunk:
    modality: str
    token_count: int | None
    spans: tuple[Locator, ...]


def _rankings(bundle: Bundle) -> dict[tuple[int, str, str], list[tuple[int, _Chunk]]]:
    """(run, stage, query) -> [(rank, chunk)] from results.parquet."""
    table = bundle.table(RESULTS)
    out: dict[tuple[int, str, str], list[tuple[int, _Chunk]]] = defaultdict(list)
    cache: dict[tuple[int, str], _Chunk] = {}
    cols = {n: table.column(n).to_pylist() for n in table.column_names}
    for i in range(table.num_rows):
        run_id = cols["run_id"][i]
        key = (run_id, cols["chunk_key"][i])
        chunk = cache.get(key)
        if chunk is None:
            spans = tuple(_locator(sp) for sp in cols["chunk_spans"][i] or ())
            chunk = _Chunk(cols["chunk_modality"][i], cols["chunk_token_count"][i], spans)
            cache[key] = chunk
        out[(run_id, cols["stage"][i], cols["query_external_id"][i])].append(
            (cols["rank"][i], chunk)
        )
    return out


def _expected(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[Any, ...], tuple[Any, ...]]:
    """Every row a scoring pass produces, keyed like a stored metrics row."""
    out: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    for row in rows:
        params, metric, stage = row["params"], row["metric"], row["stage"]
        if row["query"] is not None:
            key = ("query", stage, row["query"], metric, row["k"])
            out[key] = (row["value"], None, None, None, None)
        elif metric.startswith("lift_") and stage == "rerank" and "tag" not in params:
            key = ("lift", "rerank", None, metric, row["k"])
            out[key] = (row["value"], row["ci_low"], row["ci_high"], params["n"], params["p_value"])
        else:
            key = ("agg", stage, params.get("tag"), metric, row["k"])
            out[key] = (row["value"], row["ci_low"], row["ci_high"], params["n"], None)
    return out


def _row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    metric = row["metric"]
    if row["query_external_id"] is not None:
        return ("query", row["stage"], row["query_external_id"], metric, row["k"])
    if metric.startswith("lift_") and row["stage"] == "rerank" and row["tag"] is None:
        return ("lift", "rerank", None, metric, row["k"])
    return ("agg", row["stage"], row["tag"], metric, row["k"])


def _describe(key: tuple[Any, ...]) -> str:
    kind, stage, who, metric, k = key
    scope = {"query": f"query {who!r}", "agg": f"aggregate tag={who!r}", "lift": "lift"}[kind]
    return f"{stage} {metric}@{k} ({scope})"


def recompute_metrics(bundle: Bundle, gold_for: GoldFor) -> RescoreResult:
    """Recompute every stored metric row and compare it exactly (same seed, same code path)."""
    result = RescoreResult()
    runs = {r["run_id"]: r for r in bundle.table(RUNS).to_pylist()}
    queries: dict[QuerySetKey, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
    for q in sorted(bundle.table(QUERIES).to_pylist(), key=lambda r: r["ordinal"]):
        key = (q["dataset_slug"], q["dataset_version"], q["query_set_slug"], q["query_set_version"])
        queries[key].append((q["external_id"], tuple(q["tags"])))
    rankings = _rankings(bundle)
    gold_cache: dict[QuerySetKey, Gold] = {}

    groups: dict[tuple[int, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    parsed: dict[str, dict[str, Any]] = {}  # identical params strings repeat on most rows
    for row in bundle.table(METRICS).to_pylist():
        params = parsed.get(row["params_json"])
        if params is None:
            params = parsed[row["params_json"]] = json.loads(row["params_json"])
        groups[
            (
                row["run_id"],
                row["relevance_policy"],
                row["policy_version"],
                params.get("scoring_hash", ""),
            )
        ].append({**row, "params": params})

    for (run_id, policy_name, policy_version, _), rows in sorted(groups.items()):
        run = runs.get(run_id)
        label = f"run {run_id} {policy_name}@{policy_version}"
        if run is None:
            result.problems.append(f"{label}: metrics reference a run that is not in runs.parquet")
            continue
        params = rows[0]["params"]
        try:
            policy = get_policy(policy_name, float(params["tau"]))
            ks, budgets = tuple(params["ks"]), tuple(params["budgets"])
            image_cost, seed, n_boot = (
                int(params["image_token_cost"]),
                int(params["seed"]),
                int(params["n_boot"]),
            )
            gain = params["gain"]
        except (KeyError, ValueError, TypeError) as exc:
            result.problems.append(f"{label}: cannot read scoring parameters ({exc!r})")
            continue
        if policy.version != policy_version:
            result.problems.append(
                f"{label}: the bundle was scored with policy version {policy_version}, this "
                f"code has {policy.version}; metrics cannot be recomputed"
            )
            continue
        qkey = _query_set_key(run)
        if qkey not in gold_cache:
            gold_cache[qkey] = gold_for(
                {
                    "dataset_slug": qkey[0],
                    "dataset_version": qkey[1],
                    "query_set_slug": qkey[2],
                    "query_set_version": qkey[3],
                }
            )
        gold = gold_cache[qkey]
        members = queries.get(qkey, [])
        if {q for q, _ in members} != set(gold.query_ids):
            only_bundle = sorted({q for q, _ in members} - set(gold.query_ids))[:3]
            only_gold = sorted(set(gold.query_ids) - {q for q, _ in members})[:3]
            result.problems.append(
                f"{label}: the gold query set differs from the bundle's "
                f"(only in bundle: {only_bundle}, only in gold: {only_gold}); "
                "wrong dataset revision or query language?"
            )
            continue
        sampled = sampled_ids_from_metadata(
            json.loads(run["metadata_json"] or "{}"), (q for q, _ in members)
        )
        evaluated = [(q, tags) for q, tags in members if sampled is None or q in sampled]
        ranked: dict[str, dict[str, list[RankedChunk]]] = {}
        for stage in ("retrieve", "rerank"):
            by_query = {
                qid: [
                    RankedChunk(c.spans, chunk_cost(c.modality, c.token_count, image_cost))
                    for _, c in sorted(rankings[(run_id, stage, qid)], key=lambda x: x[0])
                ]
                for qid, _ in evaluated
                if (run_id, stage, qid) in rankings
            }
            if by_query:
                ranked[stage] = by_query
        expected = _expected(
            score_run_rows(
                evaluated,
                gold.items,
                ranked,
                policies=[policy_name],
                ks=ks,
                budgets=budgets,
                seed=seed,
                n_boot=n_boot,
                tau=float(params["tau"]),
                image_token_cost=image_cost,
                gain=gain,
            )
        )
        for row in rows:
            key = _row_key(row)
            result.n_checked += 1
            if key not in expected:
                result.mismatches.append(
                    Mismatch(run_id, _describe(key), f"value {row['value']!r}", "no such row")
                )
                continue
            value, lo, hi, n, p = expected[key]
            stored_n, stored_p = row["params"].get("n"), row["params"].get("p_value")
            checks = (
                ("value", row["value"], value),
                ("ci_low", row["ci_low"], lo),
                ("ci_high", row["ci_high"], hi),
                ("params.n", stored_n, n),
                ("params.p_value", stored_p, p),
            )
            for name, stored, recomputed in checks:
                if name in ("params.n", "params.p_value") and recomputed is None:
                    continue
                if _same(stored, recomputed):
                    continue
                if name != "params.n" and _rounding_only(stored, recomputed):
                    result.n_rounding += 1
                    diff = abs(float(stored) - float(recomputed))  # type: ignore[arg-type]
                    result.max_rounding_diff = max(result.max_rounding_diff, diff)
                    continue
                result.mismatches.append(
                    Mismatch(run_id, f"{_describe(key)} {name}", repr(stored), repr(recomputed))
                )
    return result


def pages_of(rows: Sequence[Mapping[str, Any]], slug: str, version: str) -> list[Mapping[str, Any]]:
    return [p for p in rows if p["dataset_slug"] == slug and p["dataset_version"] == version]
