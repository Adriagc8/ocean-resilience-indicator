"""Validation, uncertainty and map of the ORI (PREREGISTRATION §8, C9, C13, C19, C21, C22).

    H6           W4 ORI vs size-based indicators (LFI, mean length, mean
                 maximum length): Spearman, Holm, sign per survey, and
                 |rho| against W1 and W5 with bootstrap CIs (C9)
    robustness   Spearman between 0.1-degree cell rankings under W1-W5 (C19)
    spatial      Moran's I and variance of condition residuals per survey-year (C21)
    uncertainty  1,000 Monte Carlo draws of S (seed), W4 (fold x seed model)
                 and haul composition of each cell-year (C13)
    map          median W4 ORI per 0.1-degree cell, multi-year (C22)

    reports/ori/P5_ori.md, ori_map.png, cells.csv, h6.csv

    PYTHONPATH=src python -m ori.validate
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from explain.evaluate import component, importance, load as load_explain
from models.design import PRIMARY_TARGET, load
from models.evaluate import holm
from ori.build import OUT as ORI, W_OUT, ori, resistance, scale
from ori.sensitivity import OUT as SENS
from validation.variogram import projected_km

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "ori"
SIZE = ROOT / "data" / "interim" / "size_indicators.parquet"
COAST = ROOT / "data" / "interim" / "naturalearth" / "ne_10m_coastline" / "ne_10m_coastline.shp"

INDICATORS = {"lfi": "Large fish indicator", "mean_len": "Mean length", "mml": "Mean maximum length"}
SCHEMES = ["W1", "W2", "W3", "W4", "W5"]
N_BOOT, N_MC, ROBUST_RHO = 2000, 1000, 0.7


def cell_of(lat, lon) -> pd.Series:
    return pd.Series([f"{a:.1f}_{b:.1f}" for a, b in zip(np.round(lat, 1), np.round(lon, 1))],
                     index=getattr(lat, "index", None))


def h6(o: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    rng = np.random.default_rng(6)
    rows = []
    for ind, label in INDICATORS.items():
        r = {s: spearmanr(o[f"ori_{s}"], o[ind]) for s in SCHEMES}
        by_survey = {sv: spearmanr(g.ori_W4, g[ind]).statistic for sv, g in o.groupby("survey")}
        boots = {"W1": [], "W5": []}
        a4, a1, a5, x = (o[c].to_numpy() for c in ("ori_W4", "ori_W1", "ori_W5", ind))
        for _ in range(N_BOOT):
            i = rng.integers(0, len(o), len(o))
            r4 = abs(spearmanr(a4[i], x[i]).statistic)
            boots["W1"].append(r4 - abs(spearmanr(a1[i], x[i]).statistic))
            boots["W5"].append(r4 - abs(spearmanr(a5[i], x[i]).statistic))
        ci = {k: np.quantile(v, [0.025, 0.975]) for k, v in boots.items()}
        rows.append({"indicator": label, **{f"rho_{s}": r[s].statistic for s in SCHEMES},
                     "p_W4": r["W4"].pvalue, **{f"rho_W4_{k}": v for k, v in by_survey.items()},
                     "d_W1_lo": ci["W1"][0], "d_W1_hi": ci["W1"][1],
                     "d_W5_lo": ci["W5"][0], "d_W5_hi": ci["W5"][1]})
    t = pd.DataFrame(rows)
    t["p_W4_holm"] = holm(t.p_W4.to_numpy())
    t["a"] = (t.p_W4_holm < 0.05) & (t.rho_W4 > 0)
    t["b"] = t.a & (t["rho_W4_EVHOE"] > 0) & (t["rho_W4_SP-NORTH"] > 0)
    t["c"] = (t.d_W1_lo > 0) & (t.d_W5_lo > 0)
    supported = t.a.sum() >= 2 and t.b.sum() >= 2 and t.c.sum() >= 2
    return t, bool(supported)


def robustness(o: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = o.groupby("cell")[[f"ori_{s}" for s in SCHEMES]].median()
    rho = pd.DataFrame(index=SCHEMES, columns=SCHEMES, dtype=float)
    for a, b in combinations(SCHEMES, 2):
        rho.loc[a, b] = rho.loc[b, a] = spearmanr(cells[f"ori_{a}"], cells[f"ori_{b}"]).statistic
    return rho, cells


def morans_i(xy: np.ndarray, z: np.ndarray, k: int) -> float:
    z = z - z.mean()
    _, nn = cKDTree(xy).query(xy, k + 1)
    lag = z[nn[:, 1:]].mean(1)                 # row-standardised: S0 = n, so I = sum(z lag) / sum(z^2)
    return float((z * lag).sum() / (z ** 2).sum())


def spatial_proxy(o: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sv, yr), g in o.groupby(["survey", "year"]):
        X = np.column_stack([np.ones(len(g)), np.log(g.depth_m)])
        beta, *_ = np.linalg.lstsq(X, g.C.to_numpy(), rcond=None)
        res = g.C.to_numpy() - X @ beta
        xy = np.column_stack(projected_km(g.lat, g.lon))
        rows.append({"survey": sv, "year": yr, "hauls": len(g), "residual_var": float(res.var()),
                     **{f"moran_k{k}": morans_i(xy, res, k) for k in (4, 8, 16)}})
    return pd.DataFrame(rows)


def monte_carlo(o: pd.DataFrame, w: dict) -> pd.DataFrame:
    """90% intervals of the multi-year cell ORI (W4)."""
    rng = np.random.default_rng(13)
    sens = pd.read_parquet(SENS)
    keys = o._key
    S_seed = {}
    for s, g in sens.groupby("seed"):
        sig = g.assign(sig=g.shap_grad.abs()).groupby(["_key", "pressure"]).sig.mean().unstack()
        S_seed[s] = pd.concat([scale(sig[p], reverse=True) for p in sig.columns], axis=1).mean(1) \
            .reindex(keys).to_numpy()
    imp = importance(load_explain(PRIMARY_TARGET, "shap")).loc[("lgbm", "A4", "interv")]
    comp = imp.T.groupby(imp.columns.map(component)).sum().T
    W4s = (comp[["C", "S", "R"]].T / comp[["C", "S", "R"]].sum(1)).T.to_numpy()
    C, R = np.log(o.C.to_numpy()), np.log(o.R.to_numpy())
    cy = (o.cell + "_" + o.year.astype(str)).to_numpy()
    cy_codes, cy_idx = np.unique(cy, return_inverse=True)
    order = np.argsort(cy_idx, kind="stable")
    starts = np.searchsorted(cy_idx[order], np.arange(len(cy_codes)))
    sizes = np.bincount(cy_idx)
    cell_of_cy = pd.Series(cy_codes).str.rsplit("_", n=1).str[0].to_numpy()
    draws = []
    for _ in range(N_MC):
        S = np.log(S_seed[rng.integers(0, 5)])
        wc, ws, wr = W4s[rng.integers(0, len(W4s))]
        v = np.exp(wc * C + ws * S + wr * R)
        pick = order[starts[cy_idx] + (rng.random(len(v)) * sizes[cy_idx]).astype(int)]
        cy_med = pd.Series(v[pick]).groupby(cy_idx).median()
        draws.append(cy_med.groupby(cell_of_cy[cy_med.index]).median())
    D = pd.concat(draws, axis=1)
    return pd.DataFrame({"mc_p05": D.quantile(0.05, axis=1), "mc_p95": D.quantile(0.95, axis=1)})


def plot_map(cells: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import shapefile

    ramp = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
    cmap = LinearSegmentedColormap.from_list("blue", ramp)
    width = (cells.mc_p95 - cells.mc_p05)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4), sharey=True)
    lon0, lon1 = cells.lon.min() - 0.5, cells.lon.max() + 0.5
    lat0, lat1 = cells.lat.min() - 0.4, cells.lat.max() + 0.4
    shp = shapefile.Reader(str(COAST))
    panels = [(cells.ori_W4, "ORI (W4), median 2012–2022", cmap, "ORI (0–1)"),
              (width, "Width of the 90% Monte Carlo interval", "Greys", "Interval width")]
    for ax, (v, title, cm, cbar_label) in zip(axes, panels):
        for sh in shp.shapes():
            b = sh.bbox
            if b[2] < lon0 or b[0] > lon1 or b[3] < lat0 or b[1] > lat1:
                continue
            pts = np.array(sh.points)
            for a, z in zip(sh.parts, list(sh.parts[1:]) + [len(pts)]):
                ax.plot(pts[a:z, 0], pts[a:z, 1], color="#5c5b56", lw=0.6)
        sc = ax.scatter(cells.lon, cells.lat, c=v, cmap=cm, marker="s", s=14, linewidths=0)
        cbar = fig.colorbar(sc, ax=ax, shrink=0.75)
        cbar.set_label(cbar_label, fontsize=10)  # presentation only: axis and colour-bar titles
        cbar.ax.tick_params(labelsize=9)
        ax.set_xlim(lon0, lon1)
        ax.set_ylim(lat0, lat1)
        ax.set_aspect(1 / np.cos(np.radians((lat0 + lat1) / 2)))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Longitude (°E)", fontsize=10)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("Latitude (°N)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def main() -> None:
    REP.mkdir(parents=True, exist_ok=True)
    o_all = pd.read_parquet(ORI)
    meta = json.loads(W_OUT.read_text())
    o_all["cell"] = cell_of(o_all.lat, o_all.lon)
    o = o_all[o_all.in_aoa].merge(pd.read_parquet(SIZE), on="_key", how="left")

    t6, h6_ok = h6(o)
    t6.to_csv(REP / "h6.csv", index=False)
    rho, cells = robustness(o)
    robust = float(np.nanmin(rho.to_numpy())) >= ROBUST_RHO
    sp = spatial_proxy(o)
    mc = monte_carlo(o, meta["weights"])
    geo = o.groupby("cell")[["lat", "lon"]].mean().round(1)
    geo["years"] = o.groupby("cell").year.nunique()
    geo["hauls"] = o.groupby("cell").size()
    cells = cells.join(geo).join(mc)
    cells.to_csv(REP / "cells.csv")
    plot_map(cells, REP / "ori_map.png")

    route = spearmanr(o.ori_W4, o.ori_W4_ale).statistic
    sp_trend = {sv: spearmanr(g.year, g.moran_k8).statistic for sv, g in sp.groupby("survey")}
    yearly = o.groupby(["survey", "year"])[["C", "S", "R", "ori_W4"]].median()
    sn = yearly.loc["SP-NORTH"].reset_index()
    sn_trend = spearmanr(sn.year, sn.ori_W4).statistic

    w = meta["weights"]
    L = ["# P5 — Ocean Resilience Indicator", "",
         "Rules: PREREGISTRATION §8 and clarifications C2–C22. ORI per haul inside the area of "
         "applicability; maps by 0.1° cell.", "",
         "## Components and weights", "",
         f"Hauls: {meta['hauls']}; inside the AOA: {meta['hauls_in_aoa']} "
         f"(DI threshold {meta['aoa_threshold']:.3f}).", "",
         "| Scheme | w_C | w_S | w_R |", "|---|---|---|---|"]
    for s in SCHEMES:
        L.append(f"| {s} | {w[s]['C']:.3f} | {w[s]['S']:.3f} | {w[s]['R']:.3f} |")
    cc = o[["C", "S", "R"]].corr(method="spearman")
    L += ["", f"Component correlations (Spearman): C–S {cc.loc['C', 'S']:+.2f}, C–R {cc.loc['C', 'R']:+.2f}, "
              f"S–R {cc.loc['S', 'R']:+.2f}. S from the SHAP-gradient route vs the ALE route: "
              f"ORI (W4) ρ = {route:.2f}.", "",
          "## H6 — external validation (C9)", "",
          "| Indicator | ρ W4 | p (Holm) | ρ EVHOE | ρ SP-NORTH | ρ W1 | ρ W5 | ρ W2 | ρ W3 | "
          "\\|ρ W4\\| − \\|ρ W1\\| 95% CI | \\|ρ W4\\| − \\|ρ W5\\| 95% CI | (a) | (b) | (c) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in t6.iterrows():
        L.append(f"| {r.indicator} | {r.rho_W4:+.3f} | {r.p_W4_holm:.2g} | {r['rho_W4_EVHOE']:+.3f} | "
                 f"{r['rho_W4_SP-NORTH']:+.3f} | {r.rho_W1:+.3f} | {r.rho_W5:+.3f} | {r.rho_W2:+.3f} | "
                 f"{r.rho_W3:+.3f} | [{r.d_W1_lo:+.3f}, {r.d_W1_hi:+.3f}] | [{r.d_W5_lo:+.3f}, {r.d_W5_hi:+.3f}] | "
                 f"{'✓' if r.a else '✗'} | {'✓' if r.b else '✗'} | {'✓' if r.c else '✗'} |")
    L += ["", "(a) positive and Holm p < 0.05; (b) and positive in each survey; (c) |ρ| above both "
              "W1 and W5, CI excluding 0. Supported if each holds for at least two indicators.", "",
          f"**H6: {'supported' if h6_ok else 'not supported'}.**", "",
          "Regime chronology of Polo et al. (2022): not testable (C14). SP-NORTH median ORI by year: "
          + ", ".join(f"{int(y)} {v:.3f}" for y, v in zip(sn.year, sn.ori_W4))
          + f" (Spearman with year {sn_trend:+.2f}).", "",
          "## Rank robustness across weightings (C19)", "",
          f"{len(cells)} cells. Spearman ρ of cell rankings:", "",
          "| | " + " | ".join(SCHEMES) + " |", "|---|" + "---|" * len(SCHEMES)]
    for a in SCHEMES:
        L.append(f"| {a} | " + " | ".join("–" if a == b else f"{rho.loc[a, b]:.2f}" for b in SCHEMES) + " |")
    L += ["", f"**Minimum pairwise ρ = {np.nanmin(rho.to_numpy()):.2f} → "
              f"{'robust' if robust else 'not robust'} to the weighting (threshold {ROBUST_RHO}).**", "",
          "## Spatial resilience-loss proxy (C21)", "",
          "Moran's I of condition residuals (after log depth) per survey-year; k nearest neighbours.", "",
          "| Survey | Year | hauls | I (k=4) | I (k=8) | I (k=16) | residual variance |",
          "|---|---|---|---|---|---|---|"]
    for _, r in sp.iterrows():
        L.append(f"| {r.survey} | {int(r.year)} | {int(r.hauls)} | {r.moran_k4:+.3f} | {r.moran_k8:+.3f} | "
                 f"{r.moran_k16:+.3f} | {r.residual_var:.4f} |")
    L += ["", "Trend of I (k=8) with year, Spearman: " +
          ", ".join(f"{k} {v:+.2f}" for k, v in sp_trend.items()) + ".", "",
          "## Uncertainty and map (C13, C22)", "",
          f"Monte Carlo ({N_MC} draws): median width of the 90% interval of the multi-year cell ORI "
          f"{(cells.mc_p95 - cells.mc_p05).median():.3f} (ORI SD across cells {cells.ori_W4.std():.3f}).", "",
          "![ORI map](ori_map.png)", ""]
    (REP / "P5_ori.md").write_text("\n".join(L) + "\n")
    print(f"-> {(REP / 'P5_ori.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
