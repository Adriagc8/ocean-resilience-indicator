"""Haul point table: one row per analysis haul with date, position and depth.

Every environmental extraction (Copernicus, GFW, EMODnet, coastline) joins on
this table, so it is built once from the cached DATRAS HH records and frozen.

Position is the tow midpoint (mean of shoot and haul positions) when both are
valid, otherwise the shoot position. The source is recorded per haul.

    PYTHONPATH=src python -m matching.haul_points
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEAS = ROOT / "feasibility"
GATE3 = FEAS / "out" / "hauls_gate3.csv"
OUT = ROOT / "data" / "interim" / "haul_points.csv"

SURVEYS = ["SP-NORTH", "EVHOE"]
START_YEAR, END_YEAR = 2012, 2022


def _feasibility():
    """Import the Gate 1–3 helpers so the haul key is built identically."""
    sys.path.insert(0, str(FEAS))
    import check_hauls
    import screen_regions
    screen_regions.CACHE_DIR = FEAS / "cache"   # module default is cwd-relative
    return screen_regions, check_hauls


def load_hh() -> pd.DataFrame:
    sr, ch = _feasibility()
    frames = []
    for s in SURVEYS:
        for y in [y for y in sr.get_years(s) if START_YEAR <= y <= END_YEAR]:
            for q in sr.get_quarters(s, y):
                hh = sr.get_hauls(s, y, q)
                if hh.empty:
                    continue
                k = ch.haul_key(hh)
                if k is None:
                    continue
                f = pd.DataFrame({"_key": k})
                for c in ("Year", "Month", "Day", "TimeShot", "HaulDur", "Depth"):
                    f[c] = ch.num(hh, c if c in hh.columns else None)
                # ch.num masks every value <= -9, which also drops real
                # longitudes west of 9°W (western Galicia). Mask only the code.
                for c in ("ShootLat", "ShootLong", "HaulLat", "HaulLong"):
                    v = pd.to_numeric(hh[c], errors="coerce")
                    f[c] = v.mask(v == ch.MISSING)
                frames.append(f)
    return pd.concat(frames, ignore_index=True).drop_duplicates("_key")


def build(hh: pd.DataFrame, gate3: pd.DataFrame) -> pd.DataFrame:
    g = gate3[gate3["_analysis_extended"].astype(bool)]
    d = g[["_key", "survey", "year", "quarter", "_analysis_primary"]].merge(
        hh, on="_key", how="left", validate="1:1")

    shoot_ok = d.ShootLat.notna() & d.ShootLong.notna()
    haul_ok = d.HaulLat.notna() & d.HaulLong.notna()
    both = shoot_ok & haul_ok
    d["lat"] = np.where(both, (d.ShootLat + d.HaulLat) / 2,
                        np.where(shoot_ok, d.ShootLat, d.HaulLat))
    d["lon"] = np.where(both, (d.ShootLong + d.HaulLong) / 2,
                        np.where(shoot_ok, d.ShootLong, d.HaulLong))
    d["coord_source"] = np.select([both, shoot_ok, haul_ok],
                                  ["midpoint", "shoot", "haul"], "missing")

    d["date"] = pd.to_datetime(
        dict(year=d.Year, month=d.Month, day=d.Day), errors="coerce")
    return pd.DataFrame({
        "_key": d["_key"],
        "survey": d["survey"],
        "year": d["year"],
        "quarter": d["quarter"],
        "date": d["date"].dt.strftime("%Y-%m-%d"),
        "lat": d["lat"].round(5),
        "lon": d["lon"].round(5),
        "depth_m": d["Depth"],
        "coord_source": d["coord_source"],
        "analysis_primary": d["_analysis_primary"].astype(bool),
    })


def main() -> None:
    points = build(load_hh(), pd.read_csv(GATE3))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    points.to_csv(OUT, index=False)
    print(f"{len(points):,} hauls "
          f"({points.analysis_primary.sum():,} primary) -> {OUT.relative_to(ROOT)}")
    print("coord_source:", points.coord_source.value_counts().to_dict())
    print("missing date:", points.date.isna().sum(),
          "| missing depth:", points.depth_m.isna().sum())
    print(f"lat {points.lat.min():.2f}–{points.lat.max():.2f}, "
          f"lon {points.lon.min():.2f}–{points.lon.max():.2f}, "
          f"dates {points.date.min()}–{points.date.max()}")


if __name__ == "__main__":
    main()
