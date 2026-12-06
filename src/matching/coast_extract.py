"""Distance from each haul to the coast and to the nearest river mouth.

Natural Earth 10 m coastline and river centrelines (global + Europe
supplement). A river mouth is a river line endpoint within MOUTH_KM of the
coastline; mouths closer than 2 km to each other are merged. Distances are
planar in ETRS89-LAEA (EPSG:3035), adequate at these ranges.

    PYTHONPATH=src python -m matching.coast_extract
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shapefile
from pyproj import Transformer
from shapely import STRtree, points
from shapely.geometry import LineString, box
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
POINTS = ROOT / "data" / "interim" / "haul_points.csv"
NE = ROOT / "data" / "interim" / "naturalearth"
OUT = ROOT / "data" / "interim" / "coast_distances.csv"
MOUTHS = ROOT / "data" / "interim" / "river_mouths.csv"

AREA = box(-14, 39, 2, 55)       # lon/lat window wider than the study box
MOUTH_KM = 5.0
TO_LAEA = Transformer.from_crs(4326, 3035, always_xy=True)


def _lines(name: str):
    r = shapefile.Reader(str(NE / name / f"{name}.shp"))
    fields = [f[0] for f in r.fields[1:]]
    for sr in r.iterShapeRecords():
        rec = dict(zip(fields, sr.record))
        pts, parts = sr.shape.points, list(sr.shape.parts) + [len(sr.shape.points)]
        for a, b in zip(parts[:-1], parts[1:]):
            seg = pts[a:b]
            if len(seg) > 1 and LineString(seg).intersects(AREA):
                yield rec, seg


def _laea(seg) -> LineString:
    x, y = TO_LAEA.transform(*zip(*seg))
    return LineString(zip(x, y))


def river_mouths(coast) -> pd.DataFrame:
    rows = []
    for name in ("ne_10m_rivers_lake_centerlines", "ne_10m_rivers_europe"):
        for rec, seg in _lines(name):
            for lon, lat in (seg[0], seg[-1]):
                x, y = TO_LAEA.transform(lon, lat)
                d = coast.distance(points(x, y)) / 1000
                if d <= MOUTH_KM:
                    rows.append({"name": rec.get("name") or "", "lon": lon,
                                 "lat": lat, "x": x, "y": y,
                                 "coast_km": round(d, 2), "source": name})
    m = pd.DataFrame(rows)
    keep = []                       # merge mouths within 2 km, named first
    for i, r in m.sort_values("name", ascending=False).iterrows():
        if all(np.hypot(r.x - m.at[j, "x"], r.y - m.at[j, "y"]) > 2000 for j in keep):
            keep.append(i)
    return m.loc[keep].reset_index(drop=True)


def main() -> None:
    p = pd.read_csv(POINTS)
    coast = unary_union([_laea(s) for _, s in _lines("ne_10m_coastline")])
    mouths = river_mouths(coast)
    mouths.drop(columns=["x", "y"]).to_csv(MOUTHS, index=False)

    x, y = TO_LAEA.transform(p.lon.values, p.lat.values)
    pts = points(x, y)
    dist_coast = coast.distance(pts) / 1000
    mp = points(mouths.x.values, mouths.y.values)
    tree = STRtree(mp)
    j = tree.nearest(pts)
    dist_mouth = np.array([a.distance(mp[k]) for a, k in zip(pts, j)]) / 1000

    out = pd.DataFrame({"_key": p._key,
                        "dist_coast_km": np.round(dist_coast, 2),
                        "dist_river_mouth_km": np.round(dist_mouth, 2),
                        "nearest_river": mouths.name.values[j]})
    out.to_csv(OUT, index=False)
    print(f"{len(mouths)} river mouths ({(mouths.name != '').sum()} named) "
          f"-> {MOUTHS.relative_to(ROOT)}")
    print(f"{len(out):,} hauls -> {OUT.relative_to(ROOT)}")
    print(out[["dist_coast_km", "dist_river_mouth_km"]].describe().round(1))
    print("most frequent nearest rivers:",
          out.nearest_river.value_counts().head(8).to_dict())


if __name__ == "__main__":
    main()
