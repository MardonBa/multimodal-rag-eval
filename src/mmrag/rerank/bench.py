"""Latency measurement and smoke runs for rerankers on the bundled tiny_mm pages."""

from __future__ import annotations

import json
import os
import platform
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mmrag.fixtures import load_tiny_mm
from mmrag.interfaces.protocols import Reranker
from mmrag.interfaces.types import InputMode, QueryInput, RerankCandidate, ScoredChunk
from mmrag.rerank.warmup import warmup


def tiny_mm_problem(n_candidates: int) -> tuple[list[QueryInput], list[RerankCandidate]]:
    """All tiny_mm queries and the first `n_candidates` pages (text + image) as candidates."""
    tables = load_tiny_mm()
    pages = [r for r in tables.corpus if r.text and r.image]
    if n_candidates > len(pages):
        raise ValueError(f"tiny_mm has only {len(pages)} pages with text and image")
    candidates = [
        RerankCandidate(r.corpus_id, i + 1, 1.0 - i / 100, text=r.text, image=r.image)
        for i, r in enumerate(pages[:n_candidates])
    ]
    queries = [QueryInput(q.query_id, text=q.text) for q in tables.queries if q.text]
    return queries, candidates


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0..100)."""
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def measure_latency(
    reranker: Reranker,
    input_mode: InputMode,
    n_candidates: int = 20,
    repetitions: int = 30,
    warmup_calls: int = 1,
) -> dict[str, Any]:
    """Wall-clock ms per rerank call after warm-up; queries cycle so calls are not identical."""
    queries, candidates = tiny_mm_problem(n_candidates)
    for _ in range(warmup_calls):
        warmup(reranker, [(input_mode, n_candidates)])
    times: list[float] = []
    for i in range(repetitions):
        start = time.perf_counter()
        reranker.rerank(queries[i % len(queries)], candidates, input_mode)
        times.append((time.perf_counter() - start) * 1000)
    return {
        "reranker": reranker.name,
        "input_mode": input_mode,
        "n_candidates": n_candidates,
        "repetitions": repetitions,
        "warmup_calls": warmup_calls,
        "p50_ms": percentile(times, 50),
        "p95_ms": percentile(times, 95),
        "mean_ms": statistics.fmean(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "params": {**reranker.params, "input_mode": input_mode},
        "samples_ms": times,
    }


def smoke(reranker: Reranker, input_mode: InputMode, n_candidates: int = 20) -> dict[str, Any]:
    """Rerank tiny_mm pages for the first query; returns ranked scores and the call latency."""
    queries, candidates = tiny_mm_problem(n_candidates)
    warmup(reranker, [(input_mode, n_candidates)])
    start = time.perf_counter()
    ranked: list[ScoredChunk] = reranker.rerank(queries[0], candidates, input_mode)
    ms = (time.perf_counter() - start) * 1000
    return {"query": queries[0].text, "ranked": ranked, "ms": ms}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def machine_info() -> dict[str, str]:
    import torch

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "mps_available": str(torch.backends.mps.is_available()),
        "loadavg_at_end": ",".join(f"{x:.0f}" for x in os.getloadavg()),
    }
