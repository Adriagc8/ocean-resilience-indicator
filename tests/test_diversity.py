"""Diversity contracts: Hill numbers and coverage-based standardisation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from features.diversity import (
    coverage,
    hill,
    pielou,
    richness_at,
    richness_at_coverage,
)


def test_equal_abundances_give_equal_hill_numbers():
    x = [5, 5, 5, 5]
    assert hill(x, 0) == hill(x, 1) == pytest.approx(4.0)
    assert hill(x, 2) == pytest.approx(4.0)
    assert pielou(x) == pytest.approx(1.0)


def test_hill_numbers_decrease_with_order_when_uneven():
    x = [100, 10, 1, 1]
    assert hill(x, 0) > hill(x, 1) > hill(x, 2)


def test_shannon_matches_log_of_hill_one():
    x = np.array([3, 7, 12, 1])
    p = x / x.sum()
    assert math.log(hill(x, 1)) == pytest.approx(-(p * np.log(p)).sum())


def test_zero_and_missing_counts_are_ignored():
    assert hill([4, 0, np.nan, 4], 0) == 2.0


def test_rarefaction_hits_observed_richness_at_n():
    x = [20, 9, 4, 2, 1, 1]
    assert richness_at(x, sum(x)) == pytest.approx(len(x))
    assert richness_at(x, 1) == pytest.approx(1.0)


def test_rarefaction_and_extrapolation_join_continuously():
    x = [20, 9, 4, 2, 1, 1]
    n = sum(x)
    assert richness_at(x, n + 1e-9) == pytest.approx(len(x), abs=1e-6)
    assert coverage(x, n - 1) <= coverage(x) <= coverage(x, n + 5)


def test_extrapolation_never_exceeds_chao1():
    x = [20, 9, 4, 2, 1, 1]
    n = sum(x)
    f1, f2 = 2, 1
    chao1 = len(x) + (n - 1) / n * f1 ** 2 / (2 * f2)
    assert richness_at(x, 50 * n) <= chao1 + 1e-9


def test_no_singletons_means_complete_coverage():
    assert coverage([5, 3, 2]) == 1.0


def test_standardised_richness_is_monotone_in_target():
    x = [50, 20, 10, 5, 3, 2, 1, 1, 1]
    a = richness_at_coverage(x, 0.80)
    b = richness_at_coverage(x, 0.90)
    assert a <= b <= hill(x, 0) + 5


def test_target_beyond_twice_n_is_not_extrapolated():
    assert np.isnan(richness_at_coverage([1, 1, 1, 1], 0.999))
