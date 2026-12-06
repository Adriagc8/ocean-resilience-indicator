"""Index logic of the P1 extractors, on synthetic grids. No network."""

import numpy as np
import pandas as pd
import xarray as xr

from matching.cmems_extract import _gather, assign_sites, level_bounds
from matching.haul_points import build


def _static():
    lat = np.arange(43.0, 43.5, 0.1)
    lon = np.arange(-10.0, -9.5, 0.1)
    depth = np.array([1.0, 10.0, 50.0, 100.0, 200.0])
    nlev = np.full((5, 5), 5.0)
    nlev[:, 0] = np.nan                       # westmost column is land
    return xr.Dataset(
        {"deptho_lev": (("latitude", "longitude"), nlev),
         "deptho": (("latitude", "longitude"), np.full((5, 5), 250.0))},
        coords={"latitude": lat, "longitude": lon, "depth": depth})


def test_level_bounds_bracket_centres():
    d = np.array([1.0, 3.0, 7.0])
    e = level_bounds(d)
    assert e[0] == 0 and np.all(np.diff(e) > 0)
    assert np.all((e[:-1] < d) & (d < e[1:]))


def test_assign_sites_snaps_to_wet_cell_and_haul_depth():
    pts = pd.DataFrame({"_key": ["a", "b"], "date": ["2015-10-01", "2015-10-31"],
                        "lat": [43.2, 43.1], "lon": [-10.0, -9.7],
                        "depth_m": [95.0, np.nan]})
    s = assign_sites(pts, _static())
    assert s.ix.iloc[0] == 1                  # land column skipped
    assert s.bottom_level_depth_m.iloc[0] == 100.0
    assert s.k_bottom.iloc[1] == 4            # no haul depth -> model floor
    assert s.time_offset_days.abs().max() <= 16


def test_gather_picks_cells_across_tiles_and_levels():
    t, e, ny, nx = 3, 4, 130, 130             # spans several 64-cell tiles
    data = np.arange(t * e * ny * nx, dtype="float32").reshape(t, e, ny, nx)
    da = xr.DataArray(data, dims=("time", "elevation", "latitude", "longitude")
                      ).chunk({"time": 2, "elevation": 2, "latitude": 64, "longitude": 64})
    gy = np.array([0, 63, 64, 129, 70])
    gx = np.array([5, 64, 0, 129, 70])
    lev = np.array([0, 3, 1, 2, 3])
    got = _gather(da, gy, gx, elev=lev)
    assert np.array_equal(got, data[:, lev, gy, gx])
    prof = _gather(da, gy, gx, elev=slice(1, 3))
    assert np.array_equal(prof, data[:, 1:3][..., gy, gx])
    flat = _gather(da.isel(elevation=0), gy, gx)
    assert np.array_equal(flat, data[:, 0, gy, gx])


def test_haul_points_keeps_west_longitudes_and_midpoint():
    hh = pd.DataFrame({"_key": ["k1", "k2"], "Year": [2015, 2016], "Month": [10, 9],
                       "Day": [3, 30], "TimeShot": [900, 900], "HaulDur": [30, 30],
                       "ShootLat": [43.0, 44.0], "ShootLong": [-9.5, -2.0],
                       "HaulLat": [43.2, np.nan], "HaulLong": [-9.3, np.nan],
                       "Depth": [120.0, 80.0]})
    g = pd.DataFrame({"_key": ["k1", "k2"], "survey": ["SP-NORTH", "EVHOE"],
                      "year": [2015, 2016], "quarter": [4, 3],
                      "_analysis_primary": [True, False],
                      "_analysis_extended": [True, True]})
    p = build(hh, g).set_index("_key")
    assert p.loc["k1", "lon"] == -9.4 and p.loc["k1", "coord_source"] == "midpoint"
    assert p.loc["k2", "coord_source"] == "shoot"
    assert p.loc["k2", "date"] == "2016-09-30"
