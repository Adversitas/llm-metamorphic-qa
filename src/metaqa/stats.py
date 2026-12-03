"""Small, dependency-light statistics: bootstrap intervals and the exact McNemar test."""

from __future__ import annotations

from math import comb

import numpy as np


def bootstrap_ci(
    values: list[float] | np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def paired_bootstrap_ci(
    a: list[float], b: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Interval for mean(b - a) on paired observations."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    return bootstrap_ci(d, n_boot=n_boot, alpha=alpha, seed=seed)


def mcnemar_exact(b: int, c: int, alternative: str = "greater") -> float:
    """Exact McNemar test on discordant pairs.

    b = pairs where only the candidate fails, c = pairs where only the baseline fails.
    `greater` tests H1: the candidate fails more often (one-sided); `two-sided` doubles the
    smaller tail. Under H0 b ~ Binomial(b + c, 0.5).
    """
    n = b + c
    if n == 0:
        return 1.0
    upper = sum(comb(n, k) for k in range(b, n + 1)) / 2**n
    if alternative == "greater":
        return float(upper)
    if alternative == "two-sided":
        lower = sum(comb(n, k) for k in range(0, b + 1)) / 2**n
        return float(min(1.0, 2 * min(upper, lower)))
    raise ValueError(alternative)
