"""Oceanographic features per haul from the P1 Copernicus series.

For each monthly series (one value per site or cell, 2007-01..2022-12):

- `<v>`          value in the haul month
- `<v>_anom`     haul-month value minus the 2007-2022 climatology of that
                 calendar month at that site
- `<v>_mean{n}`  mean of the n months before the haul month (t-n .. t-1)
- `<v>_sd60`, `<v>_ac1_60`
                 early-warning statistics on the 60 months before the haul:
                 standard deviation and lag-1 autocorrelation of the
                 deseasonalised anomaly after removing a linear trend within
                 the window (ORI recovery, temporal route)

Derived series: bottom and surface current speed from uo/vo, and a
stratification index (surface minus bottom temperature).

    PYTHONPATH=src python -m features.environment
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[2]
SERIES = ROOT / "data" / "raw" / "cmems" / "series"
SITES = ROOT / "data" / "interim" / "cmems_sites.csv"
OUT = ROOT / "data" / "interim" / "env_features.parquet"

CSD_WINDOW = 60
GAUSS_SD_MONTHS = 12.0
LAGS = (3, 6, 12)


def wide(name: str) -> pd.DataFrame:
    """time x id matrix; id is the site, or 'iy_ix' for surface-only fields."""
    d = pd.read_parquet(SERIES / f"{name}.parquet")
    idcol = "cell" if "cell" in d.columns else "site"
    return d.pivot(index="time", columns=idcol, values="value").sort_index()


def anomaly(w: pd.DataFrame) -> pd.DataFrame:
    clim = w.groupby(w.index.month).transform("mean")
    return w - clim


def lag_mean(w: pd.DataFrame, n: int) -> pd.DataFrame:
    return w.rolling(n, min_periods=n).mean().shift(1)


def csd(anom: pd.DataFrame, window: int = CSD_WINDOW,
        detrend: str = "linear") -> tuple[pd.DataFrame, pd.DataFrame]:
    """SD and lag-1 autocorrelation of detrended anomalies.

    Row t holds the statistics of months t-window .. t-1. Detrending within
    the window: "linear" (primary), "gaussian" (Gaussian kernel smoother, SD
    GAUSS_SD_MONTHS) or "diff" (first differences); the last two are RQ6
    variants (PREREGISTRATION C25).
    """
    a = anom.to_numpy()
    win = sliding_window_view(a, window, axis=0)          # (T-w+1, ids, w)
    if detrend == "linear":
        x = np.arange(window) - (window - 1) / 2
        ym = win.mean(axis=-1, keepdims=True)
        slope = ((win - ym) * x).sum(axis=-1, keepdims=True) / (x ** 2).sum()
        r = win - ym - slope * x
    elif detrend == "gaussian":
        t = np.arange(window)
        k = np.exp(-0.5 * ((t[:, None] - t[None, :]) / GAUSS_SD_MONTHS) ** 2)
        r = win - win @ (k / k.sum(1, keepdims=True)).T
    elif detrend == "diff":
        r = np.diff(win, axis=-1)
    else:
        raise ValueError(detrend)
    r = r - r.mean(axis=-1, keepdims=True)                # no-op for "linear"
    sd = r.std(axis=-1, ddof=1)
    r0, r1 = r[..., :-1], r[..., 1:]
    ac1 = (r0 * r1).sum(axis=-1) / np.sqrt((r0 ** 2).sum(axis=-1) * (r1 ** 2).sum(axis=-1))
    pad = np.full((window, a.shape[1]), np.nan)
    # window ending at t-1 -> row t; the last window (ending at T-1) is unused
    sd_full = np.vstack([pad, sd[:-1]])
    ac_full = np.vstack([pad, ac1[:-1]])
    return (pd.DataFrame(sd_full, index=anom.index, columns=anom.columns),
            pd.DataFrame(ac_full, index=anom.index, columns=anom.columns))


def at_hauls(w: pd.DataFrame, month: pd.Series, ids: pd.Series) -> np.ndarray:
    s = w.stack(future_stack=True)
    return s.reindex(list(zip(month, ids))).to_numpy()


def main() -> None:
    sites = pd.read_csv(SITES)
    month = pd.to_datetime(sites.date).dt.to_period("M").dt.start_time
    ids = {"site": sites.site, "cell": sites.iy.astype(str) + "_" + sites.ix.astype(str)}
    out = pd.DataFrame({"_key": sites._key})

    def add(name: str, w: pd.DataFrame, *, anom=False, lags=(), early_warning=False):
        idcol = "cell" if w.columns[0].count("_") == 1 else "site"
        i = ids[idcol]
        out[name] = at_hauls(w, month, i)
        an = anomaly(w)
        if anom:
            out[f"{name}_anom"] = at_hauls(an, month, i)
        for n in lags:
            out[f"{name}_mean{n}"] = at_hauls(lag_mean(w, n), month, i)
        if early_warning:
            sd, ac = csd(an)
            out[f"{name}_sd60"] = at_hauls(sd, month, i)
            out[f"{name}_ac1_60"] = at_hauls(ac, month, i)

    tb, ts = wide("thetao_bottom"), wide("thetao_surface")
    add("temp_bottom", tb, anom=True, lags=LAGS, early_warning=True)
    add("temp_surface", ts, anom=True)
    add("temp_0_50", wide("thetao_mean_0_50"))
    add("strat", ts - tb)
    add("sal_bottom", wide("so_bottom"), anom=True)
    add("sal_surface", wide("so_surface"))
    add("o2_bottom", wide("o2_bottom"), anom=True, lags=LAGS, early_warning=True)
    add("cur_bottom", np.hypot(wide("uo_bottom"), wide("vo_bottom")), lags=(12,))
    add("cur_surface", np.hypot(wide("uo_surface"), wide("vo_surface")))
    add("mld", wide("mlotst"), anom=True)
    add("ssh", wide("zos"), anom=True)
    add("chl_surface", wide("chl_surface"), anom=True, lags=LAGS)
    add("npp", wide("nppv_int_0_200"), anom=True, lags=(12,))
    add("no3_bottom", wide("no3_bottom"))
    add("no3_surface", wide("no3_surface"))
    add("po4_bottom", wide("po4_bottom"))
    add("po4_surface", wide("po4_surface"))

    out.to_parquet(OUT, index=False)
    na = out.drop(columns="_key").isna().sum()
    print(f"{len(out):,} hauls x {out.shape[1] - 1} features -> {OUT.relative_to(ROOT)}")
    print("missing:", na[na > 0].to_dict() or "none")


if __name__ == "__main__":
    main()
