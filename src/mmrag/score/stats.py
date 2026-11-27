"""Bootstrap confidence intervals and paired tests over queries (DESIGN.md §7.5).

All procedures are deterministic for a given `seed` (a fresh `numpy.random.default_rng(seed)`
per call), so re-scoring reproduces identical intervals and p-values.

* `bootstrap_ci`: percentile interval of the mean over queries resampled with replacement.
* `paired_bootstrap_ci`: the same for the per-query difference of two runs on the same queries.
* `paired_randomization_test`: two-sided sign-flip randomization test of mean(a - b) = 0 with
  the add-one correction p = (1 + #{|perm mean| >= |observed mean|}) / (1 + n_resamples). Two
  identical runs give p = 1; a uniformly better run gives p = 1 / (1 + n_resamples).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

_Floats = NDArray[np.float64]
_Ints = NDArray[np.int64]
_TOL = 1e-12


def bootstrap_indices(n: int, n_boot: int, seed: int) -> _Ints:
    """(n_boot, n) resample indices; share across metrics so they are resampled together."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n), dtype=np.int64)


def _interval(means: _Floats, alpha: float) -> tuple[float, float]:
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bootstrap_ci(
    values: Sequence[float] | _Floats,
    *,
    seed: int = 0,
    n_boot: int = 1000,
    alpha: float = 0.05,
    indices: _Ints | None = None,
) -> tuple[float, float]:
    """Percentile CI of the mean. Pass `indices` (from `bootstrap_indices`) to reuse resamples."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("cannot bootstrap an empty sample")
    idx = indices if indices is not None else bootstrap_indices(arr.size, n_boot, seed)
    return _interval(arr[idx].mean(axis=1), alpha)


def bootstrap_ci_matrix(
    values: _Floats, *, seed: int = 0, n_boot: int = 1000, alpha: float = 0.05
) -> tuple[_Floats, _Floats]:
    """Percentile CIs of the column means of an (n_queries, n_metrics) matrix.

    All columns share the same resamples (per-query resample counts), so this is much
    faster than calling `bootstrap_ci` per metric and keeps metrics resampled together.
    """
    n = values.shape[0]
    if n == 0:
        raise ValueError("cannot bootstrap an empty sample")
    idx = bootstrap_indices(n, n_boot, seed)
    offsets = np.arange(n_boot, dtype=np.int64)[:, None] * n + idx
    counts = np.bincount(offsets.ravel(), minlength=n_boot * n).reshape(n_boot, n)
    means = counts.astype(np.float64) @ values / n
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return lo, hi


@dataclass(frozen=True)
class PairedResult:
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    n: int


def _diff(a: Sequence[float] | _Floats, b: Sequence[float] | _Floats) -> _Floats:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("paired samples must be 1-D arrays of equal length")
    if x.size == 0:
        raise ValueError("cannot compare empty samples")
    return x - y


def paired_bootstrap_ci(
    a: Sequence[float] | _Floats,
    b: Sequence[float] | _Floats,
    *,
    seed: int = 0,
    n_boot: int = 1000,
    alpha: float = 0.05,
    indices: _Ints | None = None,
) -> tuple[float, float]:
    """Percentile CI of mean(a - b) over queries."""
    return bootstrap_ci(_diff(a, b), seed=seed, n_boot=n_boot, alpha=alpha, indices=indices)


def paired_randomization_test(
    a: Sequence[float] | _Floats,
    b: Sequence[float] | _Floats,
    *,
    seed: int = 0,
    n_resamples: int = 10000,
) -> float:
    """Two-sided sign-flip randomization p-value for mean(a - b) = 0."""
    diff = _diff(a, b)
    observed = abs(float(diff.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, size=(n_resamples, diff.size), dtype=np.int8) * 2 - 1
    perm = np.abs((signs * diff).mean(axis=1))
    extreme = int(np.count_nonzero(perm >= observed - _TOL))
    return (1 + extreme) / (1 + n_resamples)


def paired_compare(
    a: Sequence[float] | _Floats,
    b: Sequence[float] | _Floats,
    *,
    seed: int = 0,
    n_boot: int = 1000,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    indices: _Ints | None = None,
) -> PairedResult:
    """mean(a - b) with a paired-bootstrap CI and a randomization-test p-value."""
    diff = _diff(a, b)
    lo, hi = bootstrap_ci(diff, seed=seed, n_boot=n_boot, alpha=alpha, indices=indices)
    p = paired_randomization_test(a, b, seed=seed, n_resamples=n_resamples)
    return PairedResult(float(diff.mean()), lo, hi, p, int(diff.size))
