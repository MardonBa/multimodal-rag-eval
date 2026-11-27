"""Warm-up: the first call with a new input shape pays compile / kernel-selection costs.

The runner calls `warmup(reranker, shapes)` before timed runs, with one `(input_mode,
n_candidates)` shape per mode and candidate count it will time, and asserts coverage with
`assert_warm`.
"""

from __future__ import annotations

import time
import weakref
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache

from mmrag.fixtures import load_tiny_mm
from mmrag.interfaces.protocols import Reranker
from mmrag.interfaces.types import InputMode, QueryInput, RerankCandidate

Shape = tuple[InputMode, int]

_WARMED: weakref.WeakKeyDictionary[Reranker, set[Shape]] = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class WarmupReport:
    shapes: tuple[Shape, ...]
    ms: tuple[float, ...]  # per shape, same order


@cache
def _pool() -> tuple[tuple[str, str | None, bytes | None], ...]:
    rows = load_tiny_mm().corpus
    return tuple((r.corpus_id, r.text, r.image) for r in rows if r.text and r.image)


def warmup_candidates(n: int) -> list[RerankCandidate]:
    """`n` candidates (text + image) cycled from the bundled tiny_mm pages."""
    pool = _pool()
    return [
        RerankCandidate(
            f"warmup{i}",
            i + 1,
            1.0 - i / 100,
            text=pool[i % len(pool)][1],
            image=pool[i % len(pool)][2],
        )
        for i in range(n)
    ]


def warmup(reranker: Reranker, shapes: Iterable[Shape]) -> WarmupReport:
    """Run one throwaway rerank per shape; remember which shapes are warm for this reranker."""
    done: list[Shape] = []
    times: list[float] = []
    query = QueryInput("warmup", text="What does the document say about revenue?")
    warmed = _WARMED.setdefault(reranker, set())
    for mode, n in dict.fromkeys(shapes):
        if n < 1:
            raise ValueError(f"warm-up needs >= 1 candidate, got {n}")
        start = time.perf_counter()
        reranker.rerank(query, warmup_candidates(n), mode)
        times.append((time.perf_counter() - start) * 1000)
        warmed.add((mode, n))
        done.append((mode, n))
    return WarmupReport(tuple(done), tuple(times))


def is_warm(reranker: Reranker, input_mode: InputMode, n_candidates: int) -> bool:
    return (input_mode, n_candidates) in _WARMED.get(reranker, set())


def assert_warm(reranker: Reranker, shapes: Sequence[Shape]) -> None:
    """Raise if any timed shape was not warmed up for this reranker."""
    cold = [s for s in shapes if not is_warm(reranker, *s)]
    if cold:
        raise AssertionError(f"shapes not warmed up before timing: {cold}")
