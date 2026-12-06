"""Apparent fishing effort per haul from the GFW monthly 0.1 deg table.

GFW labels are 0.1 deg cell centres, so a haul's cell is (round(lat, 1),
round(lon, 1)); this was checked against the API (a polygon inside one bin
returns the four cells split at the x.x5 lines). A missing cell-month means
zero apparent effort.

Effort is summed over the haul's calendar year, which is complete for every
haul (2012-2022); a 12-month window before the haul would be truncated for
the 2012 hauls. AIS coverage grows over the period, so these features are
only compared across years together with a year term.

- `trawl_h_cell`   trawler hours, haul cell, haul year
- `trawl_h_3x3`    trawler hours, mean over the 3x3 cells around the haul
- `fish_h_cell`    all-gear fishing hours, haul cell, haul year

    PYTHONPATH=src python -m features.effort
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GFW = ROOT / "data" / "interim" / "gfw_effort_monthly.parquet"
POINTS = ROOT / "data" / "interim" / "haul_points.csv"
OUT = ROOT / "data" / "interim" / "effort_features.parquet"


def cell_index(lat, lon) -> tuple[np.ndarray, np.ndarray]:
    """Integer 0.1 deg cell indices; label = index / 10 is the cell centre."""
    return (np.round(np.asarray(lat, float) * 10).astype(int),
            np.round(np.asarray(lon, float) * 10).astype(int))


def yearly(g: pd.DataFrame, gear: str | None) -> pd.Series:
    if gear is not None:
        g = g[g.geartype == gear]
    iy, ix = cell_index(g.lat, g.lon)
    return (g.assign(iy=iy, ix=ix, year=g.date.str[:4].astype(int))
            .groupby(["year", "iy", "ix"]).hours.sum())


def lookup(s: pd.Series, year, iy, ix) -> np.ndarray:
    return s.reindex(list(zip(year, iy, ix))).fillna(0.0).to_numpy()


def neighbourhood_mean(s: pd.Series, year, iy, ix) -> np.ndarray:
    tot = np.zeros(len(iy))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            tot += lookup(s, year, iy + dy, ix + dx)
    return tot / 9.0


def main() -> None:
    pts = pd.read_csv(POINTS)
    g = pd.read_parquet(GFW)
    iy, ix = cell_index(pts.lat, pts.lon)
    year = pd.to_datetime(pts.date).dt.year.to_numpy()
    trawl, allg = yearly(g, "trawlers"), yearly(g, None)
    out = pd.DataFrame({
        "_key": pts._key,
        "trawl_h_cell": lookup(trawl, year, iy, ix),
        "trawl_h_3x3": neighbourhood_mean(trawl, year, iy, ix),
        "fish_h_cell": lookup(allg, year, iy, ix),
    })
    out.to_parquet(OUT, index=False)
    print(f"{len(out):,} hauls -> {OUT.relative_to(ROOT)}")
    print(out.describe().T[["mean", "50%", "max"]].round(1).to_string())
    print("zero trawler effort in cell:", int((out.trawl_h_cell == 0).sum()))


if __name__ == "__main__":
    main()
