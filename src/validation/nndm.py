"""Prediction grid and NNDM leave-one-out CV (Milà et al. 2022).

Prediction domain: centres of a 5 km grid (EPSG:3035) that lie inside the
convex hull of a survey's hauls and within that survey's range of haul
depths (EMODnet DTM 2022 at the centre; cells outside the downloaded tiles
are dropped). This is the area the ORI map covers before the area-of-
applicability mask.

NNDM follows CAST::nndm: starting from the shortest leave-one-out
nearest-neighbour distance, a haul's nearest training neighbour is removed
while the empirical CDF of those distances exceeds the CDF of
prediction-to-haul distances, up to phi (the practical range of the residual
variogram) and keeping at least half the hauls for training. The result is a
radius per haul: haul j is predicted from the hauls at distance >= radius_j.

    data/processed/prediction_grid.parquet
    data/processed/nndm_v1.parquet          _key, radius_km, n_train
    reports/validation/nndm.json, nndm.png

    PYTHONPATH=src python -m validation.nndm
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from shapely import contains_xy
from shapely.geometry import MultiPoint

from models.design import load
from validation.variogram import projected_km

ROOT = Path(__file__).resolve().parents[2]
TILES = ROOT / "data" / "raw" / "emodnet"
BLOCK_JSON = ROOT / "data" / "processed" / "spatial_block.json"
GRID_OUT = ROOT / "data" / "processed" / "prediction_grid.parquet"
OUT = ROOT / "data" / "processed" / "nndm_v1.parquet"
REP = ROOT / "reports" / "validation"

CELL_KM = 5.0
MIN_TRAIN = 0.5


def tile_depth(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Positive-down EMODnet depth at each point; NaN outside the tiles."""
    depth = np.full(len(lon), np.nan)
    for path in sorted(TILES.glob("*.tif")):
        with rasterio.open(path) as src:
            b = src.bounds
            inside = (lon >= b.left) & (lon < b.right) & (lat > b.bottom) & (lat <= b.top)
            if not inside.any():
                continue
            col, row = ~src.transform * (lon[inside], lat[inside])
            z = src.read(1)
            rows = np.clip(np.floor(row).astype(int), 0, z.shape[0] - 1)
            cols = np.clip(np.floor(col).astype(int), 0, z.shape[1] - 1)
            depth[inside] = -z[rows, cols]
    return depth


def prediction_grid(d: pd.DataFrame) -> pd.DataFrame:
    x, y = projected_km(d.lat, d.lon)
    gx = np.arange(np.floor(x.min() / CELL_KM), np.ceil(x.max() / CELL_KM)) * CELL_KM + CELL_KM / 2
    gy = np.arange(np.floor(y.min() / CELL_KM), np.ceil(y.max() / CELL_KM)) * CELL_KM + CELL_KM / 2
    GX, GY = (a.ravel() for a in np.meshgrid(gx, gy))
    inv = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(GX * 1000.0, GY * 1000.0)
    depth = tile_depth(np.asarray(lon), np.asarray(lat))
    keep = np.zeros(len(GX), dtype=bool)
    domain = np.full(len(GX), "", dtype=object)
    for s, g in d.groupby("survey"):
        sx, sy = projected_km(g.lat, g.lon)
        hull = MultiPoint(np.column_stack([sx, sy])).convex_hull
        ok = (contains_xy(hull, GX, GY) & (depth >= g.depth_m.min())
              & (depth <= g.depth_m.max()))
        domain[ok & ~keep] = s
        keep |= ok
    return pd.DataFrame({"x_km": GX[keep], "y_km": GY[keep], "lon": np.asarray(lon)[keep],
                         "lat": np.asarray(lat)[keep], "depth_m": depth[keep],
                         "survey_domain": domain[keep]})


def nndm(train_xy: np.ndarray, pred_xy: np.ndarray, phi: float,
         min_train: float = MIN_TRAIN) -> np.ndarray:
    """Exclusion radius per training point (CAST::nndm, leave-one-out)."""
    n = len(train_xy)
    D = cdist(train_xy, train_xy)
    np.fill_diagonal(D, np.inf)
    Ds = np.sort(D, axis=1)                      # last column is the inf diagonal
    gij = np.sort(cKDTree(train_xy).query(pred_xy)[0])
    ptr = np.zeros(n, dtype=int)
    G = Ds[:, 0].copy()

    def ecdf_pred(r: float) -> float:
        return np.searchsorted(gij, r, side="right") / len(gij)

    rmin = G.min()
    jmin = int(np.flatnonzero(G == rmin)[0])
    while rmin <= phi:
        if ((G <= rmin).sum() - 1) / n >= ecdf_pred(rmin) and (n - 1 - ptr[jmin]) / n > min_train:
            p = ptr[jmin]
            while p < n - 1 and Ds[jmin, p] <= rmin:
                p += 1
            ptr[jmin] = p
            G[jmin] = Ds[jmin, p]
            rmin = G[G >= rmin].min()
        elif not (G > rmin).any():
            break
        else:
            rmin = G[G > rmin].min()
        jmin = int(np.flatnonzero(G == rmin)[0])
    return G


def train_mask(train_xy: np.ndarray, j: int, radius: float) -> np.ndarray:
    dist = np.hypot(*(train_xy - train_xy[j]).T)
    m = dist >= radius
    m[j] = False
    return m


def main() -> None:
    d = load()
    grid = prediction_grid(d)
    grid.to_parquet(GRID_OUT, index=False)

    phi = float(json.loads(BLOCK_JSON.read_text())["practical_range_km"])
    x, y = projected_km(d.lat, d.lon)
    txy = np.column_stack([x, y])
    pxy = grid[["x_km", "y_km"]].to_numpy()
    radius = nndm(txy, pxy, phi)
    D = cdist(txy, txy)
    np.fill_diagonal(D, np.inf)
    n_train = (D >= radius[:, None]).sum(1) - 1     # the diagonal (inf) is not training
    out = pd.DataFrame({"_key": d._key, "radius_km": radius, "n_train": n_train})
    out.to_parquet(OUT, index=False)

    gij = cKDTree(txy).query(pxy)[0]
    loo = D.min(1)
    summ = {"grid_cells": int(len(grid)), "cell_km": CELL_KM, "phi_km": round(phi, 1),
            "pred_to_haul_nn_km_median": round(float(np.median(gij)), 2),
            "loo_nn_km_median": round(float(np.median(loo)), 2),
            "nndm_nn_km_median": round(float(np.median(radius)), 2),
            "hauls_with_exclusion": int((radius > loo).sum()),
            "n_train_min": int(n_train.min()), "n_train_median": int(np.median(n_train))}
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "nndm.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for v, lab, c in [(gij, "prediction grid → nearest haul", "#2d3748"),
                      (loo, "random LOO", "#c05621"), (radius, "NNDM LOO", "#2b6cb0")]:
        s = np.sort(v)
        ax.step(s, np.arange(1, len(s) + 1) / len(s), where="post", label=lab, color=c)
    ax.set_xlim(0, np.quantile(gij, 0.995) * 1.5)
    ax.set_xlabel("nearest-neighbour distance (km)")
    ax.set_ylabel("ECDF")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(REP / "nndm.png", dpi=200)


if __name__ == "__main__":
    main()
