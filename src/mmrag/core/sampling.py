"""Deterministic query sampling shared by the runner, scoring and export.

A run may evaluate a sample of its query set (`queries: {sample: N, seed: S}` in the experiment,
stored in `run.metadata["queries"]`). The sample depends only on the query external ids, N and
the seed, so every consumer (executor, `score_run`, bundle rescoring) re-derives the same subset.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping
from typing import Any


def sample_external_ids(external_ids: Iterable[str], n: int, seed: int = 0) -> frozenset[str]:
    """`n` ids drawn (seeded) from the sorted ids; all of them when `n` >= the number of ids."""
    ordered = sorted(set(external_ids))
    if n >= len(ordered):
        return frozenset(ordered)
    return frozenset(random.Random(seed).sample(ordered, n))


def sampled_ids_from_metadata(
    metadata: Mapping[str, Any] | None, external_ids: Iterable[str]
) -> frozenset[str] | None:
    """The run's sampled ids per `metadata["queries"]`, or None when the run uses every query."""
    spec = (metadata or {}).get("queries")
    if not spec or spec.get("sample") is None:
        return None
    return sample_external_ids(external_ids, int(spec["sample"]), int(spec.get("seed", 0)))
