"""E9: resistance from a common pressure window (PREREGISTRATION E9).

For every haul and admitted pressure, the slope of the ICE curve of each of
the five spatial-CV LightGBM A4 biomass models whose test fold holds the
haul, over a common window of the pressure (P25-P75 primary, P10-P90
sensitivity, percentiles over the in-AOA primary hauls), other features at
the haul's own values:

    slope = [f(x, p=hi) - f(x, p=lo)] / (hi - lo)

S-a = mean over pressures of the C15-scaled, reversed mean |slope|.
Everything reported is descriptive.

    data/results/ori/ice_slopes.parquet
    reports/explore/E9_resistance.csv, E9_indicators.csv, E9_summary.json

    PYTHONPATH=src python -m explore.resistance --jobs 8
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict

from models.cv import RESULTS, _data, task_path
from models.design import PRIMARY_TARGET, matrix
from models.estimators import make
from models.folds import K_OUTER, SEEDS, outer_splits
from ori.build import scale
from ori.sensitivity import admitted_pressures
from ori.validate import INDICATORS, SIZE

ROOT = Path(__file__).resolve().parents[2]
ORI = ROOT / "data" / "processed" / "ori_v1.parquet"
SLOPES = RESULTS / "ori" / "ice_slopes.parquet"
REP = ROOT / "reports" / "explore"
WINDOWS = {"p25_75": (25, 75), "p10_90": (10, 90)}


def windows(pressures: list[str]) -> dict[str, dict[str, tuple[float, float]]]:
    d, _ = _data(PRIMARY_TARGET)
    aoa = set(pd.read_parquet(ORI).query("in_aoa")._key)
    x = d[d._key.isin(aoa)]
    return {w: {p: tuple(np.percentile(x[p], q)) for p in pressures} for w, q in WINDOWS.items()}


def ice_slope(est, X: np.ndarray, j: int, lo: float, hi: float) -> np.ndarray:
    a, b = X.copy(), X.copy()
    a[:, j], b[:, j] = lo, hi
    return (est.predict(b) - est.predict(a)) / (hi - lo)


def run_fold(seed: int, fold: int, pressures: list[str], win: dict) -> pd.DataFrame:
    d, y = _data(PRIMARY_TARGET)
    tr, te = outer_splits(d, "spatial", seed)[fold]
    Xdf = matrix(d, "A4")
    cols, X = list(Xdf.columns), Xdf.to_numpy()
    cfg = json.loads(pd.read_parquet(task_path(PRIMARY_TARGET, "spatial", seed, fold, "A4", "lgbm")).config.iloc[0])
    est = make("lgbm", cfg, seed).fit(X[tr], y[tr])
    rows = []
    for w, p in product(win, pressures):
        lo, hi = win[w][p]
        rows.append(pd.DataFrame({"_key": d._key.iloc[te].to_numpy(), "seed": seed, "fold": fold, "window": w,
                                  "pressure": p, "slope": ice_slope(est, X[te], cols.index(p), lo, hi)}))
    return pd.concat(rows, ignore_index=True)


def s_a(slopes: pd.DataFrame, window: str) -> pd.Series:
    s = slopes[slopes.window == window]
    sigma = s.assign(sig=s.slope.abs()).groupby(["_key", "pressure"]).sig.mean().unstack()
    return pd.concat([scale(sigma[p], reverse=True) for p in sigma.columns], axis=1).mean(1)


def oof_r2(y: np.ndarray, X: np.ndarray) -> float:
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=10, random_state=0, n_jobs=-1)
    p = cross_val_predict(rf, X, y, cv=KFold(5, shuffle=True, random_state=0))
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def summarise(slopes: pd.DataFrame, pressures: list[str]) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    d, _ = _data(PRIMARY_TARGET)
    o = pd.read_parquet(ORI)
    o = o.merge(d[["_key"] + pressures], on="_key").merge(pd.read_parquet(SIZE), on="_key", how="left")
    for w in WINDOWS:
        o[f"S_a_{w}"] = s_a(slopes, w).reindex(o._key).to_numpy()
    a = o[o.in_aoa].dropna(subset=["S", "S_a_p25_75"]).copy()
    X = a[pressures].to_numpy()
    res = {"hauls": int(len(a)), "pressures": pressures,
           "sd_S": float(a.S.std()), "sd_S_a": float(a.S_a_p25_75.std()),
           "rho_S_S_a": float(spearmanr(a.S, a.S_a_p25_75).statistic),
           "rho_windows": float(spearmanr(a.S_a_p25_75, a.S_a_p10_90).statistic),
           "oof_r2_S": oof_r2(a.S.to_numpy(), X), "oof_r2_S_a": oof_r2(a.S_a_p25_75.to_numpy(), X),
           "oof_r2_S_a_p10_90": oof_r2(a.S_a_p10_90.to_numpy(), X)}
    s = slopes[slopes._key.isin(set(a._key))]
    pos = s.groupby(["window", "pressure"]).slope.agg(share_positive=lambda v: float((v > 0).mean()),
                                                      mean="mean", sd="std").reset_index()
    by_trawl = a.groupby(pd.qcut(a.log_trawl_h_3x3, 5, labels=[1, 2, 3, 4, 5]), observed=True)[
        ["S", "S_a_p25_75"]].mean()
    res["mean_by_trawl_quintile"] = {k: by_trawl[k].round(3).tolist() for k in by_trawl}
    rows = []
    for comp in ("S", "S_a_p25_75", "S_a_p10_90"):
        for ind, label in INDICATORS.items():
            g = a.dropna(subset=[ind])
            rows.append({"component": comp, "indicator": label, "n": len(g),
                         "rho": spearmanr(g[comp], g[ind]).statistic,
                         **{f"rho_{sv}": spearmanr(x[comp], x[ind]).statistic for sv, x in g.groupby("survey")}})
    return res, pos, pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    from explore.resistance import run_fold  # picklable from the module

    pressures = admitted_pressures()
    win = windows(pressures)
    print(f"admitted pressures {pressures}; windows {win}")
    if not SLOPES.exists():
        parts = Parallel(n_jobs=a.jobs, verbose=5)(
            delayed(run_fold)(s, f, pressures, win) for s, f in product(SEEDS, range(K_OUTER)))
        SLOPES.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_parquet(SLOPES, index=False)
    res, pos, ind = summarise(pd.read_parquet(SLOPES), pressures)
    res["windows"] = {w: {p: list(v) for p, v in x.items()} for w, x in win.items()}
    REP.mkdir(parents=True, exist_ok=True)
    pos.to_csv(REP / "E9_resistance.csv", index=False)
    ind.to_csv(REP / "E9_indicators.csv", index=False)
    (REP / "E9_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(pos.round(4).to_string())
    print(ind.round(3).to_string())


if __name__ == "__main__":
    main()
