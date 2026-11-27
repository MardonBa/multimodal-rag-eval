"""Monotonic stage timer (`time.perf_counter_ns`)."""

from __future__ import annotations

import time
from collections.abc import Callable

NS_PER_MS = 1_000_000


def now_ns() -> int:
    return time.perf_counter_ns()


def elapsed_ms(start_ns: int, end_ns: int) -> float:
    return (end_ns - start_ns) / NS_PER_MS


def time_stage[T](fn: Callable[[], T]) -> tuple[T, float]:
    """Run `fn` and return (result, milliseconds)."""
    start = time.perf_counter_ns()
    result = fn()
    return result, elapsed_ms(start, time.perf_counter_ns())
