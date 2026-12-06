"""Aggregation contracts that fail silently and invalidate the thesis."""

from __future__ import annotations

import math

import pandas as pd

from normalisation.catch import (
    biomass_from_category_rows,
    per_haul_count,
    shannon_diversity,
)


def test_c_conversion_matches_raw_haul():
    # 10 fish as R; 20 fish/hour as C on a 30-min haul → both 10.
    r = per_haul_count([10], ["R"], [30])
    c = per_haul_count([20], ["C"], [30])
    assert float(r.iloc[0]) == 10.0
    assert float(c.iloc[0]) == 10.0


def test_r_is_unchanged_by_duration():
    a = per_haul_count([10], ["R"], [30])
    b = per_haul_count([10], ["R"], [60])
    assert float(a.iloc[0]) == float(b.iloc[0]) == 10.0


def test_missing_minus9_becomes_zero_count():
    s = per_haul_count([-9], ["R"], [30])
    assert float(s.iloc[0]) == 0.0


def test_shannon_three_equal_species_is_ln3():
    assert abs(shannon_diversity([1, 1, 1]) - math.log(3)) < 1e-12


def test_shannon_single_species_is_zero():
    assert shannon_diversity([10]) == 0.0


def test_catcatch_dedup_does_not_multiply_by_length_classes():
    # Same 1000 g category repeated across 3 length bins → 1000, not 3000.
    df = pd.DataFrame({
        "_key": ["h1"] * 3,
        "spec": ["cod"] * 3,
        "cat": ["1"] * 3,
        "CatCatchWgt": [1000, 1000, 1000],
        "len": [10, 20, 30],
    })
    bio = biomass_from_category_rows(
        df, key="_key", species="spec", category="cat", weight="CatCatchWgt",
    )
    assert float(bio.loc["h1"]) == 1000.0
