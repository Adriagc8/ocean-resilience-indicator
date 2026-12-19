"""Exploratory analyses: station assignment and station-level exposure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from explore.data import leave_one_out_mean, stations


def test_stations_join_within_radius_only():
    # ~1.1 km and ~5.5 km north of the first haul (0.01 and 0.05 deg latitude)
    d = pd.DataFrame({"lat": [44.00, 44.01, 44.05, 44.00], "lon": [-5.0, -5.0, -5.0, -5.0],
                      "survey": ["S", "S", "S", "T"], "year": [2012, 2013, 2014, 2013],
                      "_key": ["a", "b", "c", "d"]})
    st = stations(d)
    assert st[0] == st[1]                 # same station across years
    assert st[2] != st[0]                 # too far
    assert st[3] != st[0]                 # other survey never shares a station


def test_station_centre_is_the_first_haul_not_a_chain():
    # hauls 2.2 km apart in a line: each is within 3 km of its neighbour,
    # but the third is 4.4 km from the station centre
    d = pd.DataFrame({"lat": [44.00, 44.02, 44.04], "lon": [-5.0] * 3, "survey": "S",
                      "year": [2012, 2013, 2014], "_key": ["a", "b", "c"]})
    st = stations(d)
    assert st[0] == st[1] and st[2] != st[0]


def test_leave_one_out_mean_excludes_own_haul():
    x = pd.Series([1.0, 2.0, 6.0, 5.0])
    out = leave_one_out_mean(x, np.array([0, 0, 0, 1]))
    assert np.allclose(out[:3], [4.0, 3.5, 1.5])
    assert np.isnan(out[3])               # single-haul station


INTERIM = Path(__file__).resolve().parents[1] / "data" / "interim" / "taxa.csv"


@pytest.mark.skipif(not INTERIM.exists(), reason="needs data/interim from P1-P2")
def test_e6_taxa_partition():
    from explore.controls import SWARMING, benthic_invertebrates, pelagic_fish
    from explore.data import SCHOOLING, demersal_species

    inv, pel, dem = benthic_invertebrates(), pelagic_fish(), demersal_species()
    assert not set(inv.name) & SWARMING                   # swarming crab out of the bottom-living set
    assert SCHOOLING <= set(pel.name)                     # schooling fish counted as water-column
    assert not set(pel.aphia) & set(dem.aphia)            # water-column and demersal fish disjoint
    assert not inv.DemersPelag.str.startswith("pelagic").any()


def test_e8_fallback_without_s_renormalises_w5():
    from explore.ori_op import weighted
    from ori.build import W5

    comp = pd.DataFrame({"C": [0.5, 0.8], "S": [np.nan, np.nan], "R": [0.4, 0.9]})
    out = weighted(comp, dict(W5))
    expect = np.exp(2 / 3 * np.log(comp.C) + 1 / 3 * np.log(comp.R))
    assert np.allclose(out, expect)


def test_e8_scale_uses_given_bounds():
    from explore.ori_op import scale

    x = pd.Series([0.0, 5.0, 10.0, 20.0])
    assert np.allclose(scale(x, (0.0, 10.0)), [0.01, 0.5, 1.0, 1.0])
    assert np.allclose(scale(x, (0.0, 10.0), reverse=True), [1.0, 0.5, 0.01, 0.01])


def test_e9_ice_slope_and_scaling():
    from explore.resistance import ice_slope, s_a

    class Lin:
        def predict(self, X):
            return 2.0 * X[:, 0] - 3.0 * X[:, 1]

    X = np.random.default_rng(0).normal(size=(5, 2))
    assert np.allclose(ice_slope(Lin(), X, 0, 1.0, 3.0), 2.0)
    assert np.allclose(ice_slope(Lin(), X, 1, 0.0, 1.0), -3.0)
    keys = [f"h{i}" for i in range(40)]
    sl = pd.DataFrame({"_key": keys * 2, "seed": 0, "window": "p25_75",
                       "pressure": ["a"] * 40 + ["b"] * 40,
                       "slope": np.r_[np.linspace(-1, 0, 40), np.zeros(40)]})
    s = s_a(sl, "p25_75")
    assert s.between(0.01, 1.0).all()
    assert s["h39"] > s["h0"]          # smaller |slope| -> more resistant


def test_e10_condition_parts_match_hill_numbers():
    from explore.circularity import condition_parts
    from features.diversity import hill
    sp = pd.DataFrame({"_key": ["h1"] * 3 + ["h2"] * 2, "aphia": [1, 2, 3, 1, 2],
                       "n": [10.0, 5.0, 0.4, 7.0, 0.0], "biomass_g": [1000.0, 500.0, 10.0, 2000.0, 0.0]})
    area = pd.Series([0.05, 0.1], index=pd.Index(["h1", "h2"], name="_key"))
    p = condition_parts(sp, area)
    assert p.loc["h1", "q1"] == pytest.approx(hill([10.0, 5.0, 0.4], 1))
    assert p.loc["h1", "q2"] == pytest.approx(hill([10.0, 5.0, 0.4], 2))
    assert p.loc["h2", "q1"] == pytest.approx(1.0)           # zero counts dropped
    assert p.loc["h1", "log_fish_biomass_density"] == pytest.approx(np.log1p(1.51 / 0.05))


def test_e10_size_indicators_from_rows():
    from explore.circularity import size
    L = pd.DataFrame({"_key": ["h"] * 2, "aphia": [1, 2], "n": [2.0, 1.0], "cm": [20.0, 50.0],
                      "w": [10.0, 30.0], "w_large": [0.0, 30.0], "ncm": [40.0, 50.0]})
    sp = pd.DataFrame({"_key": ["h", "h"], "aphia": [1, 2], "biomass_g": [100.0, 300.0], "Lmax": [30.0, 90.0]})
    z = size(L, sp).loc["h"]
    assert z.lfi == pytest.approx(0.75)
    assert z.mean_len == pytest.approx(30.0)
    assert z.mml == pytest.approx(75.0)
