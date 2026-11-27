"""Bootstrap CIs and paired tests: determinism and the p-value contract."""

from __future__ import annotations

import numpy as np
import pytest

from mmrag.score import bootstrap_ci, paired_bootstrap_ci, paired_compare, paired_randomization_test


def sample(n: int = 100, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).random(n)


def test_bootstrap_deterministic_per_seed() -> None:
    x = sample()
    assert bootstrap_ci(x, seed=3) == bootstrap_ci(x, seed=3)
    assert bootstrap_ci(x, seed=3) != bootstrap_ci(x, seed=4)


def test_bootstrap_ci_brackets_mean_and_narrows_with_n() -> None:
    small, large = sample(20), sample(2000)
    lo, hi = bootstrap_ci(small)
    assert lo <= small.mean() <= hi
    lo2, hi2 = bootstrap_ci(large)
    assert (hi2 - lo2) < (hi - lo)


def test_bootstrap_constant_sample_has_zero_width() -> None:
    assert bootstrap_ci([0.5] * 10) == (0.5, 0.5)


def test_bootstrap_rejects_empty() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_identical_runs_p_is_one() -> None:
    x = sample()
    res = paired_compare(x, x.copy(), seed=0)
    assert res.p_value == 1.0
    assert res.mean_diff == 0.0
    assert (res.ci_low, res.ci_high) == (0.0, 0.0)


def test_clearly_better_run_is_significant() -> None:
    x = sample()
    better = np.minimum(x + 0.2, 1.0)
    res = paired_compare(better, x, seed=0, n_resamples=2000)
    assert res.p_value < 0.01
    assert res.ci_low > 0


def test_noise_is_not_significant() -> None:
    rng = np.random.default_rng(5)
    a = rng.random(200)
    b = a + rng.normal(0, 0.05, 200)
    assert paired_randomization_test(a, b, seed=0) > 0.05


def test_paired_functions_are_deterministic_and_validate() -> None:
    a, b = sample(seed=1), sample(seed=2)
    assert paired_randomization_test(a, b, seed=7) == paired_randomization_test(a, b, seed=7)
    assert paired_bootstrap_ci(a, b, seed=7) == paired_bootstrap_ci(a, b, seed=7)
    with pytest.raises(ValueError):
        paired_randomization_test(a, b[:-1])
