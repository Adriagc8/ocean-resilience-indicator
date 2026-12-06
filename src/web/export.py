"""Export the data of the interactive results page (docs/index.html).

Only derived results are written, never raw source data: per haul inside the
area of applicability, its position, survey, year, depth, the three ORI
components (C, S, R), the E9 common-window resistance (S-a), the three size
indicators, the top-10 SHAP contributions and the quintile (1-5) of trawling
pressure. Fishing hours from Global Fishing Watch are not written per haul.
Model-level curves (median ALE of the pressures), the C28 table and a
simplified Natural Earth coastline complete the file.

    docs/data.json

    PYTHONPATH=src python -m web.export
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile

from explore.resistance import SLOPES, s_a
from models.design import PRIMARY_TARGET
from ori.validate import COAST

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "data.json"
RES = ROOT / "data" / "results" / PRIMARY_TARGET / "explain"
BBOX = (-11.8, -0.8, 41.6, 52.2)
PRESSURES = {"log_plastic_density": "Plastic", "log_nonplastic_density": "Non-plastic litter",
             "log_trawl_h_3x3": "Trawler hours", "log_fish_h_cell": "All-gear fishing hours"}
LABELS = {
    "survey": "Survey", "year": "Year", "depth_m": "Depth", "dist_coast_km": "Distance to coast",
    "temp_bottom_anom": "Bottom temperature anomaly", "temp_bottom_mean12": "Bottom temperature (12 mo)",
    "sal_bottom": "Bottom salinity", "o2_bottom": "Bottom oxygen", "o2_bottom_mean12": "Bottom oxygen (12 mo)",
    "cur_bottom": "Bottom current", "mld": "Mixed layer depth", "strat": "Stratification",
    "chl_surface_anom": "Chlorophyll anomaly", "chl_surface_mean6": "Chlorophyll (6 mo)",
    "npp_mean12": "Primary production (12 mo)", "no3_bottom": "Bottom nitrate", "ssh_anom": "Sea level anomaly",
    "log_plastic_density": "Plastic", "log_nonplastic_density": "Non-plastic litter",
    "log_trawl_h_3x3": "Trawler hours", "log_fish_h_cell": "All-gear fishing hours",
    "slope_deg": "Seabed slope", "dist_river_mouth_km": "Distance to river mouth",
    "temp_bottom_sd60": "Temperature variability (5 y)", "temp_bottom_ac1_60": "Temperature autocorrelation (5 y)",
    "o2_bottom_sd60": "Oxygen variability (5 y)", "o2_bottom_ac1_60": "Oxygen autocorrelation (5 y)",
}


def r3(v) -> list:
    return [None if pd.isna(x) else round(float(x), 3) for x in v]


def hauls() -> tuple[pd.DataFrame, list[str]]:
    d = pd.read_parquet(ROOT / "data" / "processed" / "dataset_v1.parquet")
    o = pd.read_parquet(ROOT / "data" / "processed" / "ori_v1.parquet").query("in_aoa")
    o = o.merge(pd.read_parquet(ROOT / "data" / "interim" / "size_indicators.parquet"), on="_key", how="left")
    o = o.merge(d[["_key", "log_trawl_h_3x3", "plastic_items", "log_plastic_density", "log_nonplastic_density"]], on="_key", how="left")
    slopes = pd.read_parquet(SLOPES)
    o["S_a"] = s_a(slopes, "p25_75").reindex(o._key).to_numpy()
    o["trawl_q"] = pd.qcut(o.log_trawl_h_3x3.rank(method="first"), 5, labels=False) + 1
    shap = pd.concat([pd.read_parquet(p) for p in sorted(RES.glob("s*_f*_A4_lgbm.shap.parquet"))])
    shap = shap[shap.kind == "interv"]
    feats = [c for c in shap.columns if c not in ("kind", "additivity_residual", "_key")]
    o = o.merge(shap.groupby("_key")[feats].mean().reset_index(), on="_key", how="left", suffixes=("", "_shap"))
    return o.sort_values(["year", "lat"]).reset_index(drop=True), feats


def top_shap(o: pd.DataFrame, feats: list[str], k: int = 10) -> list:
    cols = [f + "_shap" if f + "_shap" in o.columns else f for f in feats]
    m = o[cols].to_numpy(dtype=float)
    out = []
    for row in m:
        idx = np.argsort(-np.abs(row))[:k]
        out.append([[int(i), round(float(row[i]), 4)] for i in idx])
    return out


def ale() -> dict:
    a = pd.concat([pd.read_parquet(p).assign(model=p.name) for p in sorted(RES.glob("s*_f*_A4_lgbm.ale.parquet"))])
    res = {}
    for f, lab in PRESSURES.items():
        g = a[a.feature == f]
        grid = np.linspace(g.x.min(), g.x.max(), 60)
        y = np.median([np.interp(grid, h.x, h.ale) for _, h in g.groupby("model")], axis=0)
        res[f] = {"label": lab, "x": r3(grid), "y": r3(y)}
    return res


def coast() -> list:
    lon0, lon1, lat0, lat1 = BBOX
    lines = []
    for s in shapefile.Reader(str(COAST)).shapes():
        pts = np.array(s.points)
        keep = (pts[:, 0] > lon0 - 1) & (pts[:, 0] < lon1 + 1) & (pts[:, 1] > lat0 - 1) & (pts[:, 1] < lat1 + 1)
        if keep.sum() < 2:
            continue
        pts = pts[keep][::2]
        lines.append([[round(x, 3), round(y, 3)] for x, y in pts])
    return lines


def main() -> None:
    o, feats = hauls()
    cell = o.lat.round(1).astype(str) + "_" + o.lon.round(1).astype(str)
    codes, uniq = pd.factorize(cell)
    centres = o.assign(c=codes).groupby("c")[["lat", "lon"]].mean().reindex(range(len(uniq)))
    c28 = pd.read_csv(ROOT / "reports" / "ori" / "C28_components.csv")
    weights = json.load(open(ROOT / "data" / "processed" / "ori_weights.json"))["weights"]
    data = {
        "n": len(o),
        "weights": {k: {c: round(v, 4) for c, v in w.items()} for k, w in weights.items()},
        "features": [LABELS[f] for f in feats],
        "hauls": {
            "lat": r3(o.lat), "lon": r3(o.lon), "year": o.year.astype(int).tolist(),
            "survey": o.survey.tolist(), "depth": o.depth_m.round(0).astype(int).tolist(),
            "plastic_items": o.plastic_items.astype(int).tolist(),
            "log_plastic_density": r3(o.log_plastic_density), "log_nonplastic_density": r3(o.log_nonplastic_density),
            "C": r3(o.C), "S": r3(o.S), "R": r3(o.R), "S_a": r3(o.S_a),
            "lfi": r3(o.lfi), "mean_len": r3(o.mean_len), "mml": r3(o.mml),
            "cell": codes.tolist(), "trawl_q": o.trawl_q.astype(int).tolist(), "shap": top_shap(o, feats),
        },
        "cells": {"lat": r3(centres.lat), "lon": r3(centres.lon)},
        "ale": ale(),
        "c28": [{"component": r.component, "indicator": r.indicator, "rho": round(r.rho, 3),
                 "ok": bool(r.a and r.b)} for r in c28.itertuples()],
        "e9_by_trawl_q": {k: o.groupby("trawl_q")[k].mean().round(3).tolist() for k in ("S", "S_a")},
        "coast": coast(),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"{OUT.relative_to(ROOT)}: {len(o)} hauls, {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
