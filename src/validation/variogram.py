"""Spatial block size from the residual semivariogram (PREREGISTRATION §4.1).

A baseline OLS of the primary target on the design covariates (survey, year)
and the A0 features (log depth, distance to coast) is fitted to the primary
set for this purpose only. The empirical semivariogram of its residuals uses
pairs of hauls in the same survey and year, 10 km lags up to 300 km, and an
exponential model is fitted with pair-count weights. The block side is the
practical range rounded up to the next 10 km, bounded to [30, 150] km.

    data/processed/spatial_block.json
    reports/validation/variogram.csv, variogram.png, variogram.pdf

    PYTHONPATH=src python -m validation.variogram
    PYTHONPATH=src python -m validation.variogram --plot-only   # redraw from stored outputs
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "dataset_v1.parquet"
OUT_JSON = ROOT / "data" / "processed" / "spatial_block.json"
REP = ROOT / "reports" / "validation"

TARGET = "log_fish_biomass_density"
LAG_KM, MAX_KM = 10.0, 300.0
BOUNDS_KM = (30.0, 150.0)


def design_matrix(d: pd.DataFrame) -> np.ndarray:
    parts = [np.ones(len(d)), np.log(d.depth_m.to_numpy()), d.dist_coast_km.to_numpy()]
    dummies = pd.get_dummies(d[["survey"]].astype(str).assign(year=d.year.astype(str)),
                             drop_first=True, dtype=float)
    return np.column_stack(parts + [dummies.to_numpy()])


def residuals(d: pd.DataFrame) -> np.ndarray:
    X, y = design_matrix(d), d[TARGET].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def projected_km(lat, lon) -> tuple[np.ndarray, np.ndarray]:
    t = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = t.transform(np.asarray(lon), np.asarray(lat))
    return np.asarray(x) / 1000.0, np.asarray(y) / 1000.0


def semivariogram(d: pd.DataFrame, r: np.ndarray) -> pd.DataFrame:
    x, y = projected_km(d.lat, d.lon)
    edges = np.arange(0.0, MAX_KM + LAG_KM, LAG_KM)
    sums = np.zeros(len(edges) - 1)
    counts = np.zeros(len(edges) - 1)
    dist_sum = np.zeros(len(edges) - 1)
    groups = d.groupby(["survey", "year"]).indices
    for idx in groups.values():
        if len(idx) < 2:
            continue
        i, j = np.triu_indices(len(idx), 1)
        a, b = idx[i], idx[j]
        h = np.hypot(x[a] - x[b], y[a] - y[b])
        g = 0.5 * (r[a] - r[b]) ** 2
        k = np.digitize(h, edges) - 1
        ok = (k >= 0) & (k < len(sums))
        np.add.at(sums, k[ok], g[ok])
        np.add.at(counts, k[ok], 1)
        np.add.at(dist_sum, k[ok], h[ok])
    with np.errstate(invalid="ignore"):
        return pd.DataFrame({"lag_km": dist_sum / counts, "gamma": sums / counts,
                             "pairs": counts.astype(int)})


def exponential(h, nugget, psill, prange):
    return nugget + psill * (1.0 - np.exp(-3.0 * h / prange))


def fit(v: pd.DataFrame) -> dict:
    v = v[v.pairs >= 30].dropna()
    p0 = [v.gamma.iloc[0], v.gamma.max() - v.gamma.iloc[0], 100.0]
    (nug, ps, pr), _ = curve_fit(exponential, v.lag_km, v.gamma, p0=p0,
                                 sigma=1 / np.sqrt(v.pairs),
                                 bounds=([0, 0, 1], [np.inf, np.inf, 2000]))
    return {"nugget": nug, "partial_sill": ps, "practical_range_km": pr}


def block_side(practical_range_km: float) -> float:
    side = math.ceil(practical_range_km / 10.0) * 10.0
    return float(min(max(side, BOUNDS_KM[0]), BOUNDS_KM[1]))


def main() -> None:
    d = pd.read_parquet(DATA)
    d = d[d.analysis_primary].reset_index(drop=True)
    r = residuals(d)
    v = semivariogram(d, r)
    m = fit(v)
    side = block_side(m["practical_range_km"])
    REP.mkdir(parents=True, exist_ok=True)
    v.to_csv(REP / "variogram.csv", index=False)
    out = {"target": TARGET, "n_hauls": int(len(d)), "residual_sd": float(r.std()),
           **{k: round(float(val), 4) for k, val in m.items()},
           "block_side_km": side, "bounds_km": list(BOUNDS_KM),
           "nugget_to_sill": round(m["nugget"] / (m["nugget"] + m["partial_sill"]), 3)}
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

    plot(v, m, side)


def plot(v: pd.DataFrame, m: dict, side: float) -> None:
    """Semivariogram figure. Presentation only: draws the given lags and fit, no refit."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType text in the vector PDF
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    vv = v[v.pairs >= 30]
    ax.scatter(vv.lag_km, vv.gamma, s=np.clip(vv.pairs / 40, 6, 60), color="#2b6cb0",
               label="Empirical (same\nsurvey-year pairs)", zorder=3)
    h = np.linspace(0, MAX_KM, 300)
    pr = m["practical_range_km"]
    ax.plot(h, exponential(h, m["nugget"], m["partial_sill"], pr),
            color="#c05621", lw=1.8, label="Exponential fit")
    ax.axvline(pr, ls="--", color="#c05621", lw=1.3)
    ax.axvline(side, ls=":", color="#2f855a", lw=1.8)
    ax.set_ylim(0, 1.8)
    ax.set_xlim(0, MAX_KM + 5)
    top = ax.get_xaxis_transform()
    ax.text(side - 4, 0.97, f"block side\n{side:.0f} km", transform=top, ha="right", va="top",
            fontsize=12, color="#2f855a")
    ax.text(pr - 4, 0.97, f"practical range\n{pr:.0f} km", transform=top, ha="right", va="top",
            fontsize=12, color="#c05621")
    ax.set_xlabel("Distance between hauls (km)", fontsize=13)
    ax.set_ylabel("Semivariance of residuals", fontsize=13)
    ax.tick_params(labelsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=12, loc="lower left", borderaxespad=0.3)
    fig.tight_layout()
    fig.savefig(REP / "variogram.png", dpi=300)
    fig.savefig(REP / "variogram.pdf")


def plot_stored() -> None:
    """Redraw the figure from reports/validation/variogram.csv and spatial_block.json."""
    v = pd.read_csv(REP / "variogram.csv")
    m = json.loads(OUT_JSON.read_text())
    plot(v, m, m["block_side_km"])


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot_stored()
    else:
        main()
