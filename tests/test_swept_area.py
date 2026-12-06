"""Swept-area densities: declared denominator, DATRAS missing, no inf."""

from __future__ import annotations

import math

import pandas as pd

from normalisation.swept_area import density, swept_area_km2


def test_ices_algorithm_spread_times_distance():
    # 20 m wing × 2500 m tow → 0.05 km²
    area = swept_area_km2([20.0], [2500.0])
    assert abs(float(area.iloc[0]) - 0.05) < 1e-12


def test_minus9_spread_is_not_an_area():
    area = swept_area_km2([-9], [2500.0])
    assert pd.isna(area.iloc[0])


def test_density_declares_denominator():
    d = density([5], [0.05], denominator="wing")
    assert d.attrs["denominator"] == "wing"
    assert abs(float(d.iloc[0]) - 100.0) < 1e-9


def test_density_rejects_unknown_denominator():
    try:
        density([1], [1], denominator="mixed")
    except ValueError as e:
        assert "wing" in str(e) and "distance" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_zero_area_is_nan_not_inf():
    d = density([5], [0.0], denominator="door")
    assert pd.isna(d.iloc[0])
    assert not math.isinf(d.iloc[0]) if pd.notna(d.iloc[0]) else True


def test_per_km_density_within_single_gear():
    # D20: within one survey/gear, items per km towed is a valid density.
    d = density([5, 10], [2500.0, 5000.0], denominator="distance")
    assert d.attrs["denominator"] == "distance"
    assert abs(float(d.iloc[0]) - 2.0) < 1e-12
    assert abs(float(d.iloc[1]) - 2.0) < 1e-12


def test_same_concentration_more_area_raises_counts_not_density():
    conc = 50.0  # items / km²
    area_in = pd.Series([0.0634 * 1.36, 0.0634])
    items = conc * area_in
    dens = density(items, area_in, denominator="wing")
    assert abs(float(dens.iloc[0]) - conc) < 1e-9
    assert abs(float(dens.iloc[1]) - conc) < 1e-9
    assert float(items.iloc[0]) > float(items.iloc[1])
