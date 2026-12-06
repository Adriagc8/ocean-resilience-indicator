"""EMODnet Bathymetry DTM 2022 at the haul positions: depth and local slope.

1 x 1 deg GeoTIFF tiles (1/16 arcmin, ~115 m) are pulled from the WCS only
where hauls fall, kept unedited in data/raw/emodnet/, and sampled per haul:

    emodnet_depth_m   positive-down depth at the tow midpoint
    slope_deg         mean slope within +-0.01 deg (~1 km) of the midpoint

    PYTHONPATH=src python -m matching.emodnet_extract
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.merge import merge

ROOT = Path(__file__).resolve().parents[2]
POINTS = ROOT / "data" / "interim" / "haul_points.csv"
RAW = ROOT / "data" / "raw" / "emodnet"
OUT = ROOT / "data" / "interim" / "emodnet_bathy.csv"

WCS = "https://ows.emodnet-bathymetry.eu/wcs"
COVERAGE = "emodnet__mean_2022"
HALF = 0.01          # slope window half-width, degrees
EARTH_M = 6371008.8


def tile_path(lat0: int, lon0: int) -> Path:
    return RAW / f"{COVERAGE}_{lat0:+03d}_{lon0:+04d}.tif"


def fetch_tile(lat0: int, lon0: int) -> Path:
    out = tile_path(lat0, lon0)
    if out.exists():
        return out
    r = requests.get(WCS, params=[
        ("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"),
        ("coverageId", COVERAGE), ("format", "image/tiff"),
        ("subset", f"Lat({lat0},{lat0 + 1})"),
        ("subset", f"Long({lon0},{lon0 + 1})"),
    ], timeout=600)
    r.raise_for_status()
    if not r.content.startswith((b"II*", b"MM\x00*")):
        raise RuntimeError(f"tile {lat0},{lon0}: not a GeoTIFF: {r.content[:200]!r}")
    out.write_bytes(r.content)
    return out


def needed_tiles(p: pd.DataFrame) -> set[tuple[int, int]]:
    tiles = set()
    for dy in (-HALF, HALF):
        for dx in (-HALF, HALF):
            tiles |= set(zip(np.floor(p.lat + dy).astype(int),
                             np.floor(p.lon + dx).astype(int)))
    return tiles


def sample(srcs, lat: float, lon: float) -> tuple[float, float]:
    arr, tr = merge(srcs, bounds=(lon - HALF, lat - HALF, lon + HALF, lat + HALF),
                    nodata=np.nan, dtype="float32")
    z = arr[0]
    # metres per pixel at this latitude
    dx = tr.a * np.pi / 180 * EARTH_M * np.cos(np.radians(lat))
    dy = -tr.e * np.pi / 180 * EARTH_M
    gy, gx = np.gradient(z, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    r, c = z.shape[0] // 2, z.shape[1] // 2
    return -float(z[r, c]), float(np.nanmean(slope))


def main() -> None:
    p = pd.read_csv(POINTS)
    RAW.mkdir(parents=True, exist_ok=True)
    tiles = sorted(needed_tiles(p))
    print(f"{len(tiles)} tiles")
    paths = [fetch_tile(a, b) for a, b in tiles]

    srcs = [rasterio.open(x) for x in paths]
    depth, slope = zip(*(sample(srcs, a, b) for a, b in zip(p.lat, p.lon)))
    out = pd.DataFrame({"_key": p._key, "emodnet_depth_m": np.round(depth, 1),
                        "slope_deg": np.round(slope, 3)})
    out.to_csv(OUT, index=False)

    diff = out.emodnet_depth_m - p.depth_m
    print(f"{len(out):,} hauls -> {OUT.relative_to(ROOT)}")
    print(f"missing depth {out.emodnet_depth_m.isna().sum()}, "
          f"missing slope {out.slope_deg.isna().sum()}")
    print(f"EMODnet - recorded depth: median {diff.median():.1f} m, "
          f"|diff| > 50 m in {(diff.abs() > 50).sum()} hauls")
    print(out.slope_deg.describe().round(2).to_dict())


if __name__ == "__main__":
    main()
