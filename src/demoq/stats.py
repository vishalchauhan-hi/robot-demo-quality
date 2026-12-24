"""Statistics for comparing policies from a limited number of trials."""

from __future__ import annotations

import numpy as np
from scipy.stats import fisher_exact, norm


def wilson(successes: int, trials: int, level: float = 0.95) -> tuple[float, float]:
    """Interval for the success rate of one policy."""
    z = norm.ppf(0.5 + level / 2)
    p = successes / trials
    mid = (p + z**2 / (2 * trials)) / (1 + z**2 / trials)
    half = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / (1 + z**2 / trials)
    return max(0.0, mid - half), min(1.0, mid + half)


def bootstrap(values, level: float = 0.95, draws: int = 20_000, seed: int = 0):
    """Mean and interval over training seeds. For paired comparisons, pass the differences."""
    v = np.asarray(values, float)
    idx = np.random.default_rng(seed).integers(len(v), size=(draws, len(v)))
    lo, hi = np.quantile(v[idx].mean(1), [(1 - level) / 2, (1 + level) / 2])
    return float(v.mean()), float(lo), float(hi)


def same_policy_p(a: int, b: int, trials: int) -> float:
    """Fisher exact test: could two success counts come from equally good policies?"""
    return float(fisher_exact([[a, trials - a], [b, trials - b]])[1])


def trials_needed(p1: float, p2: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Trials per policy needed to tell success rates p1 and p2 apart."""
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    mean = (p1 + p2) / 2
    top = za * np.sqrt(2 * mean * (1 - mean)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return int(np.ceil((top / (p1 - p2)) ** 2))
