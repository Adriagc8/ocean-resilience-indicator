"""Copernicus Marine IBI reanalysis series at the haul sites.

Each haul is snapped to the nearest wet model cell. Its bottom level is the
model level nearest the recorded haul depth, capped at the model seabed.
For every (cell, level) site the full monthly series 2007-01..2022-12 is
pulled, because anomalies, lags and the variability features need history
at the location, not one value.

Only the server chunks that contain haul sites are fetched, each once, from
the public spatially chunked ARCO Zarr store. No regional cube is written.

Output, immutable once written:
    data/raw/cmems/static/*.nc          model grid (deptho, deptho_lev, mask)
    data/interim/cmems_sites.csv        haul -> site, with match offsets
    data/raw/cmems/series/<name>.parquet long table: site, time, value

    PYTHONPATH=src python -m matching.cmems_extract [--only NAME ...]
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
POINTS = ROOT / "data" / "interim" / "haul_points.csv"
STATIC = ROOT / "data" / "raw" / "cmems" / "static" / \
    "cmems_mod_ibi_phy_my_0.027deg-3D_static.nc"
SITES = ROOT / "data" / "interim" / "cmems_sites.csv"
SERIES = ROOT / "data" / "raw" / "cmems" / "series"

BBOX = dict(minimum_longitude=-11.4, maximum_longitude=-1.1,
            minimum_latitude=41.8, maximum_latitude=52.0)
START, END = "2007-01-01", "2022-12-31"
EARTH_KM = 6371.0088
TILE = 64          # server chunk edge (lat, lon) of the spatially chunked store
WORKERS = 16


@dataclass(frozen=True)
class Spec:
    name: str        # output name, e.g. so_bottom
    dataset: str
    variable: str
    level: str       # 2d | surface | bottom | mean_0_50 | int_0_200


PHY = "cmems_mod_ibi_phy-{}_my_0.027deg_P1M-m"
BGC = "cmems_mod_ibi_bgc-{}_my_0.027deg_P1M-m"
SPECS = [
    # Not the product's bottomT: it is blank where the model seabed is deeper
    # than ~260-500 m, and it sits at the model floor, not the haul depth.
    Spec("thetao_bottom", PHY.format("temp"), "thetao", "bottom"),
    Spec("thetao_surface", PHY.format("temp"), "thetao", "surface"),
    Spec("thetao_mean_0_50", PHY.format("temp"), "thetao", "mean_0_50"),
    Spec("so_surface", PHY.format("sal"), "so", "surface"),
    Spec("so_bottom", PHY.format("sal"), "so", "bottom"),
    Spec("uo_surface", PHY.format("cur"), "uo", "surface"),
    Spec("vo_surface", PHY.format("cur"), "vo", "surface"),
    Spec("uo_bottom", PHY.format("cur"), "uo", "bottom"),
    Spec("vo_bottom", PHY.format("cur"), "vo", "bottom"),
    Spec("mlotst", PHY.format("mld"), "mlotst", "2d"),
    Spec("zos", PHY.format("ssh"), "zos", "2d"),
    Spec("chl_surface", BGC.format("plankton"), "chl", "surface"),
    Spec("nppv_int_0_200", BGC.format("plankton"), "nppv", "int_0_200"),
    Spec("o2_bottom", BGC.format("o2"), "o2", "bottom"),
    Spec("no3_surface", BGC.format("nut"), "no3", "surface"),
    Spec("no3_bottom", BGC.format("nut"), "no3", "bottom"),
    Spec("po4_surface", BGC.format("nut"), "po4", "surface"),
    Spec("po4_bottom", BGC.format("nut"), "po4", "bottom"),
]


# --------------------------------------------------------------------------
# haul -> site
# --------------------------------------------------------------------------

def level_bounds(depth: np.ndarray) -> np.ndarray:
    """Layer edges from level centres: 0, midpoints, last + half-gap."""
    mid = (depth[1:] + depth[:-1]) / 2
    return np.concatenate([[0.0], mid, [depth[-1] + (depth[-1] - mid[-1])]])


def assign_sites(points: pd.DataFrame, static: xr.Dataset) -> pd.DataFrame:
    lat = static.latitude.values
    lon = static.longitude.values
    nlev = static.deptho_lev.values
    wet_iy, wet_ix = np.nonzero(np.nan_to_num(nlev) > 0)

    lat0 = np.radians(points.lat.mean())
    def xy(la, lo):
        return np.column_stack([np.radians(la), np.radians(lo) * np.cos(lat0)])
    tree = cKDTree(xy(lat[wet_iy], lon[wet_ix]))
    dist, j = tree.query(xy(points.lat.values, points.lon.values))

    iy, ix = wet_iy[j], wet_ix[j]
    depth = static.depth.values
    n_wet = nlev[iy, ix].astype(int)
    model_depth = static.deptho.values[iy, ix]
    haul_depth = points.depth_m.values
    nearest = np.abs(depth[None, :] - np.nan_to_num(haul_depth, nan=1e9)[:, None]).argmin(1)
    k = np.where(np.isnan(haul_depth), n_wet - 1, np.minimum(nearest, n_wet - 1))

    out = points[["_key", "date", "lat", "lon", "depth_m"]].copy()
    out["iy"], out["ix"], out["k_bottom"] = iy, ix, k
    out["cell_lat"], out["cell_lon"] = lat[iy], lon[ix]
    out["offset_km"] = (dist * EARTH_KM).round(3)
    out["model_depth_m"] = model_depth.round(1)
    out["bottom_level_depth_m"] = depth[k].round(1)
    out["depth_offset_m"] = (out.bottom_level_depth_m - out.depth_m).round(1)
    out["site"] = [f"{a}_{b}_{c}" for a, b, c in zip(iy, ix, k)]
    # Monthly means: temporal offset is haul day vs mid-month.
    d = pd.to_datetime(out.date)
    mid = d.dt.to_period("M").dt.start_time + pd.to_timedelta(
        d.dt.days_in_month / 2, unit="D")
    out["time_offset_days"] = (d - mid).dt.days
    return out


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------

def _store(dataset: str) -> str:
    """URI of the spatially chunked ARCO store (the 'arco-time-series' service)."""
    import copernicusmarine as cm
    part = cm.describe(dataset_id=dataset).products[0].datasets[0].versions[-1].parts[0]
    (uri,) = [x.uri for x in part.services if x.service_name == "arco-time-series"]
    return uri


def _public_s3():
    from fsspec.implementations.http import HTTPFileSystem

    class PublicS3(HTTPFileSystem):
        """The bucket answers 403, not 404, for chunks never written (all-NaN
        tiles, e.g. land at that level). Map only 403 to missing so zarr fills
        with NaN; every other HTTP error still raises."""

        def _raise_not_found_for_status(self, response, url):
            if response.status in (403, 404):
                raise FileNotFoundError(url)
            response.raise_for_status()

    return PublicS3


def _PublicS3(**kw):
    return _public_s3()(**kw)


def _open(spec: Spec) -> xr.DataArray:
    """Native-chunk lazy array (time 74 x level 2 x 64 x 64), full domain.

    copernicusmarine.open_dataset rechunks, so a small slice pulls several
    server chunks. Opening the public Zarr store directly keeps one task per
    server chunk, and dask then fetches each chunk once.
    """
    from zarr.storage import FsspecStore
    store = FsspecStore(_PublicS3(asynchronous=True), read_only=True,
                        path=_store(spec.dataset))
    ds = xr.open_zarr(store, chunks={}, zarr_format=2, consolidated=True)
    return ds[spec.variable].sel(time=slice(START, END))


def _offsets(da: xr.DataArray, static: xr.Dataset) -> tuple[int, int]:
    oy = int(np.abs(da.latitude.values - static.latitude.values[0]).argmin())
    ox = int(np.abs(da.longitude.values - static.longitude.values[0]).argmin())
    ny, nx = static.sizes["latitude"], static.sizes["longitude"]
    assert np.allclose(da.latitude.values[oy:oy + ny], static.latitude.values, atol=1e-4)
    assert np.allclose(da.longitude.values[ox:ox + nx], static.longitude.values, atol=1e-4)
    return oy, ox


def _elev(da: xr.DataArray, static: xr.Dataset, k: int) -> int:
    """Index on the store's elevation axis (ascending, surface last) of level k."""
    e = da.sizes["elevation"] - 1 - k
    assert abs(-float(da.elevation[e]) - float(static.depth[k])) < 0.05
    return e


def _gather(da: xr.DataArray, gy: np.ndarray, gx: np.ndarray, elev=None) -> np.ndarray:
    """Values at global cells (gy, gx): array (time, [level,] n).

    elev: None (2-D field), an int per cell (one level each), or a slice
    (a profile, same for every cell). One slice per (chunk tile, level);
    a single dask.compute dedupes the server chunks they share.
    """
    per_cell = elev is not None and not isinstance(elev, slice)
    df = pd.DataFrame({"gy": gy, "gx": gx, "i": np.arange(len(gy)),
                       "e": elev if per_cell else 0})
    keys = [df.gy // TILE, df.gx // TILE] + ([df.e] if per_cell else [])
    groups = [g for _, g in df.groupby(keys)]

    lazy = []
    for g in groups:
        y0, x0 = g.gy.min(), g.gx.min()
        sel = dict(latitude=slice(y0, g.gy.max() + 1), longitude=slice(x0, g.gx.max() + 1))
        if elev is not None:
            sel["elevation"] = int(g.e.iloc[0]) if per_cell else elev
        lazy.append(da.isel(sel).data)

    blocks = dask.compute(*lazy, scheduler="threads", num_workers=WORKERS)
    out = None
    for g, block in zip(groups, blocks):
        v = block[..., g.gy.values - g.gy.min(), g.gx.values - g.gx.min()]
        if out is None:
            out = np.full(v.shape[:-1] + (len(gy),), np.nan, dtype="float32")
        out[..., g.i.values] = v
    return out


def extract(spec: Spec, sites: pd.DataFrame, static: xr.Dataset) -> pd.DataFrame:
    u = sites.drop_duplicates("site")[["site", "iy", "ix", "k_bottom"]]
    if spec.level == "2d":
        u = u.drop_duplicates(["iy", "ix"])
    u = u.reset_index(drop=True)

    da = _open(spec)
    oy, ox = _offsets(da, static)
    gy, gx = u.iy.values + oy, u.ix.values + ox

    if spec.level == "2d":
        vals = _gather(da, gy, gx)
    elif spec.level == "surface":
        vals = _gather(da, gy, gx, elev=np.full(len(u), _elev(da, static, 0)))
    elif spec.level == "bottom":
        e = np.array([_elev(da, static, int(k)) for k in u.k_bottom])
        vals = _gather(da, gy, gx, elev=e)
    else:
        top = 50.0 if spec.level == "mean_0_50" else 200.0
        depth = static.depth.values
        kmax = int(np.searchsorted(depth, top))           # first level below top
        e_top, e_bot = _elev(da, static, 0), _elev(da, static, kmax)
        prof = _gather(da, gy, gx, elev=slice(e_bot, e_top + 1))[:, ::-1, :]
        edges = np.clip(level_bounds(depth[:kmax + 1]), 0, top)
        thick = np.diff(edges)[None, :, None]               # time, level, site
        w = thick * ~np.isnan(prof)
        total = np.nansum(prof * w, axis=1)
        wsum = w.sum(axis=1)
        vals = total / np.where(wsum > 0, wsum, np.nan) \
            if spec.level == "mean_0_50" else np.where(wsum > 0, total, np.nan)

    ids = [f"{a}_{b}" for a, b in zip(u.iy, u.ix)] if spec.level == "2d" else u.site.values
    df = pd.DataFrame(vals, index=pd.Index(da.time.values, name="time"), columns=ids)
    out = df.stack(future_stack=True).rename("value").reset_index()
    out.columns = ["time", "cell" if spec.level == "2d" else "site", "value"]
    out["value"] = out["value"].astype("float32")
    return out


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", help="spec names to (re)extract")
    p.add_argument("--force", action="store_true", help="overwrite existing series")
    args = p.parse_args()

    static = xr.open_dataset(STATIC)
    sites = assign_sites(pd.read_csv(POINTS), static)
    SITES.parent.mkdir(parents=True, exist_ok=True)
    sites.to_csv(SITES, index=False)
    print(f"{len(sites):,} hauls -> {sites.site.nunique():,} sites, "
          f"{sites[['iy', 'ix']].drop_duplicates().shape[0]:,} cells")

    SERIES.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        if args.only and spec.name not in args.only:
            continue
        out = SERIES / f"{spec.name}.parquet"
        if out.exists() and not args.force:
            print(f"  {spec.name:18} cached")
            continue
        t = time.time()
        df = extract(spec, sites, static)
        df.attrs = {"dataset": spec.dataset, "variable": spec.variable,
                    "level": spec.level}
        df.to_parquet(out, index=False)
        print(f"  {spec.name:18} {len(df):>9,} rows  "
              f"nan {df.value.isna().mean():.1%}  {time.time() - t:6.0f}s")


if __name__ == "__main__":
    main()
