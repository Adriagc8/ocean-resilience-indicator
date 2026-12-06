"""P2 feature contracts whose failure would be silent."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features.biology import build as build_catch
from features.biology import length_mm
from features.effort import cell_index, neighbourhood_mean
from features.environment import anomaly, csd, lag_mean
from features.litter import per_haul


def _monthly(values, ids=("a",)):
    t = pd.date_range("2007-01-01", periods=len(values), freq="MS")
    return pd.DataFrame({i: values for i in ids}, index=t)


def test_anomaly_removes_the_seasonal_cycle():
    season = np.tile(np.arange(12, dtype=float), 5)
    a = anomaly(_monthly(season))
    assert np.allclose(a.to_numpy(), 0.0)


def test_lag_mean_excludes_the_haul_month():
    w = _monthly(np.arange(24, dtype=float))
    m = lag_mean(w, 3)
    # row t = mean of t-3..t-1
    assert m.iloc[10, 0] == pytest.approx((7 + 8 + 9) / 3)
    assert np.isnan(m.iloc[2, 0])


def test_csd_window_ends_before_the_haul_month():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    x[130:] *= 10.0                         # variance jumps at month 130
    sd, _ = csd(_monthly(x), window=60)
    assert sd.iloc[130, 0] < 2.0             # window 70..129, before the jump
    assert sd.iloc[131, 0] > sd.iloc[130, 0]


def test_csd_autocorrelation_tracks_ar1_coefficient():
    rng = np.random.default_rng(1)
    phi, x = 0.8, np.zeros((400, 20))
    for t in range(1, 400):
        x[t] = phi * x[t - 1] + rng.normal(size=20)
    t = pd.date_range("2000-01-01", periods=400, freq="MS")
    _, ac = csd(pd.DataFrame(x, index=t), window=300)
    # one 300-month estimate has SE ~0.04; the mean of 20 is tight
    assert ac.iloc[-1].mean() == pytest.approx(phi, abs=0.05)


def test_csd_ignores_a_linear_trend():
    rng = np.random.default_rng(2)
    noise = rng.normal(size=120)
    sd0, _ = csd(_monthly(noise), window=60)
    sd1, _ = csd(_monthly(noise + 0.5 * np.arange(120)), window=60)
    assert np.allclose(sd0.iloc[60:].to_numpy(), sd1.iloc[60:].to_numpy())


def test_gfw_cell_is_the_nearest_centre():
    iy, ix = cell_index([47.54, 47.56, -0.04], [-3.86, -3.84, 0.0])
    assert list(iy) == [475, 476, 0]
    assert list(ix) == [-39, -38, 0]


def test_neighbourhood_mean_counts_missing_cells_as_zero():
    s = pd.Series({(2019, 475, -39): 9.0})
    v = neighbourhood_mean(s, np.array([2019]), np.array([476]), np.array([-38]))
    assert v[0] == pytest.approx(1.0)


def _litter(rows):
    cols = ["_key", "LTREF", "PARAM", "LT_Items", "LT_Weight", "UnitWgt"]
    return pd.DataFrame(rows, columns=cols)


def test_litter_ignores_reco_rows_and_converts_kg():
    lt = _litter([
        ("h1", "C-TS-REV", "A5", 2, 0.01, "kg/haul"),
        ("h1", "C-TS-REV", "B1", 1, 50, "g/haul"),
        ("h1", "RECO-LT", "LT-TOT", 1, -9, "-9"),
        ("h2", "RECO-LT", "LT-TOT", 0, -9, "-9"),
    ])
    h = per_haul(lt)
    assert h.loc["h1", "litter_items"] == 3
    assert h.loc["h1", "plastic_items"] == 2
    assert h.loc["h1", "fishing_plastic_items"] == 2
    assert h.loc["h1", "plastic_grams"] == pytest.approx(10.0)
    assert "h2" not in h.index            # zero litter, filled downstream


def test_synthetic_rope_is_plastic_but_not_fishing_gear():
    h = per_haul(_litter([("h", "C-TS-REV", "A7", 4, 100, "g/haul")]))
    assert h.loc["h", "plastic_items"] == 4
    assert h.loc["h", "fishing_plastic_items"] == 0


def test_length_codes_convert_cm_to_mm():
    v = length_mm([25, 25, 255], ["1", ".", "0"])
    assert list(v) == [250.0, 25.0, 255.0]


def _hl(rows):
    cols = ["_key", "Valid_Aphia", "SpecVal", "CatIdentifier", "Sex", "TotalNo",
            "HLNoAtLngt", "SubFactor", "CatCatchWgt", "LngtClass", "LngtCode"]
    return pd.DataFrame(rows, columns=cols)


def test_catch_takes_total_once_and_applies_datatype_c():
    hl = _hl([
        ("r", 1, 1, 1, "M", 10, 4, 1, 500, 100, "1"),
        ("r", 1, 1, 1, "M", 10, 6, 1, 500, 110, "1"),
        ("c", 1, 1, 1, "M", 20, 20, 1, 1000, 100, "1"),
        ("c", 2, 0, 1, "M", 99, 99, 1, 99, 100, "1"),    # SpecVal 0 dropped
    ])
    hauls = pd.DataFrame({"_key": ["r", "c"], "DataType": ["R", "C"], "HaulDur": [30, 30]})
    sp, length = build_catch(hl, hauls)
    sp = sp.set_index("_key")
    assert sp.loc["r", "n"] == 10 and sp.loc["r", "biomass_g"] == 500
    assert sp.loc["c", "n"] == 10 and sp.loc["c", "biomass_g"] == 500
    assert 2 not in set(sp.aphia)
    assert length[length._key == "r"].n.sum() == 10


def test_block_side_rounds_up_and_is_bounded():
    from validation.variogram import block_side
    assert block_side(61.2) == 70.0
    assert block_side(5.0) == 30.0
    assert block_side(400.0) == 150.0


def test_semivariogram_uses_only_same_survey_year_pairs():
    from validation.variogram import semivariogram
    d = pd.DataFrame({"survey": ["A", "A", "B"], "year": [2012, 2012, 2012],
                      "lat": [45.0, 45.05, 45.0], "lon": [-5.0, -5.0, -5.0]})
    v = semivariogram(d, np.array([0.0, 2.0, 100.0]))
    assert v.pairs.sum() == 1
    assert v.gamma.dropna().iloc[0] == pytest.approx(2.0)


def test_csd_detrending_variants():
    t = pd.date_range("2000-01-01", periods=120, freq="MS")
    rng = np.random.default_rng(0)
    noise = rng.normal(size=120)
    trend = pd.DataFrame({"a": noise + 0.5 * np.arange(120)}, index=t)
    sd_lin, _ = csd(trend, 36, "linear")
    sd_raw, _ = csd(pd.DataFrame({"a": noise}, index=t), 36, "linear")
    assert np.allclose(sd_lin.dropna(), sd_raw.dropna())        # a linear trend is removed exactly
    sd_g, ac_g = csd(trend, 36, "gaussian")
    shifted, _ = csd(pd.DataFrame({"a": noise + 100.0}, index=t), 36, "gaussian")
    noise_g, _ = csd(pd.DataFrame({"a": noise}, index=t), 36, "gaussian")
    assert np.allclose(shifted.dropna(), noise_g.dropna())     # a constant level is removed exactly
    raw_sd = pd.Series(trend.a.to_numpy()).rolling(36).std().shift(1).to_numpy()
    assert (sd_g.a.to_numpy()[36:] < 0.6 * raw_sd[36:]).all()  # most of a steep trend removed
    sd_d, ac_d = csd(trend, 36, "diff")
    assert np.isclose(sd_d.a.iloc[36], np.diff(noise[:36]).std(ddof=1))
    assert ac_d.a.dropna().mean() < -0.3                         # differenced white noise: rho1 = -0.5
    assert sd_g.a.iloc[:36].isna().all() and sd_d.a.iloc[:36].isna().all()
    with pytest.raises(ValueError):
        csd(trend, 36, "loess")
