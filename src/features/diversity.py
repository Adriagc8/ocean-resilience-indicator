"""Hill numbers and coverage-standardised richness for one haul's counts.

Observed Hill numbers of order q = 0, 1, 2 (richness, exp Shannon, inverse
Simpson), Pielou evenness, sample coverage (Chao & Jost 2012), and richness
at a common sample coverage, by rarefaction below the observed sample size
and Chao1-based extrapolation above it (Chao et al. 2014). Richness is the
Hill number most sensitive to sampling effort, so it is the one
standardised; q = 1 and q = 2 are reported as observed.

Counts must be integers of individuals actually caught; raised or per-hour
values are rounded and floored at 1 before use.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def _clean(counts) -> np.ndarray:
    x = np.asarray(counts, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    return np.maximum(np.round(x), 1.0)


def hill(counts, q: float) -> float:
    x = _clean(counts)
    if x.size == 0:
        return 0.0
    p = x / x.sum()
    if q == 0:
        return float(x.size)
    if q == 1:
        return float(np.exp(-(p * np.log(p)).sum()))
    return float((p ** q).sum() ** (1.0 / (1.0 - q)))


def pielou(counts) -> float:
    x = _clean(counts)
    if x.size < 2:
        return np.nan
    return float(np.log(hill(x, 1)) / np.log(x.size))


def _f0_chao1(n: float, f1: float, f2: float) -> float:
    if f2 > 0:
        return (n - 1) / n * f1 ** 2 / (2 * f2)
    return (n - 1) / n * f1 * (f1 - 1) / 2


def _log_comb(a, b):
    return gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)


def coverage(counts, m: float | None = None) -> float:
    """Expected sample coverage at sample size m (default: observed n)."""
    x = _clean(counts)
    n = x.sum()
    f1, f2 = (x == 1).sum(), (x == 2).sum()
    if m is None or m == n:
        if f1 == 0:
            return 1.0
        a = (n - 1) * f1 / ((n - 1) * f1 + 2 * f2) if f2 > 0 else \
            (n - 1) * (f1 - 1) / ((n - 1) * (f1 - 1) + 2) if f1 > 1 else 0.0
        return float(1 - f1 / n * a)
    if m < n:
        k = x[n - x >= m]
        terms = np.exp(_log_comb(n - k, m) - _log_comb(n - 1, m))
        return float(1 - (k / n * terms).sum())
    if f1 == 0:
        return 1.0
    a = (n - 1) * f1 / ((n - 1) * f1 + 2 * f2) if f2 > 0 else \
        (n - 1) * (f1 - 1) / ((n - 1) * (f1 - 1) + 2) if f1 > 1 else 0.0
    return float(1 - f1 / n * a ** (m - n + 1))


def richness_at(counts, m: float) -> float:
    """Expected richness at sample size m (rarefied or extrapolated)."""
    x = _clean(counts)
    n = x.sum()
    s = x.size
    if m <= n:
        k = x[n - x >= m]
        # species with n - X_i < m are certain to appear in a sample of m
        return float(s - np.exp(_log_comb(n - k, m) - _log_comb(n, m)).sum())
    f1, f2 = (x == 1).sum(), (x == 2).sum()
    f0 = _f0_chao1(n, f1, f2)
    if f0 == 0:
        return float(s)
    return float(s + f0 * (1 - (1 - f1 / (n * f0 + f1)) ** (m - n)))


def richness_at_coverage(counts, target: float, max_factor: float = 2.0) -> float:
    """Richness at sample coverage `target`.

    Searches sample sizes from 1 to max_factor x n (Chao et al. recommend not
    extrapolating beyond twice the observed size). Returns NaN when the
    target lies beyond that range.
    """
    x = _clean(counts)
    if x.size == 0:
        return np.nan
    n = x.sum()
    lo, hi = 1.0, max_factor * n
    if coverage(x, hi) < target:
        return np.nan
    if coverage(x, lo) >= target:
        return richness_at(x, lo)
    for _ in range(60):
        mid = (lo + hi) / 2
        if coverage(x, round(mid) if mid < n else mid) < target:
            lo = mid
        else:
            hi = mid
    m = round(hi) if hi < n else hi
    return richness_at(x, m)
