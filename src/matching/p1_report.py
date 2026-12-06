"""P1 coverage inventory and match-quality report -> data/interim/P1_coverage_report.md

Per source: how many of the 2,329 hauls are covered, missing values per
variable before any imputation, and the space / time / depth offsets between
each haul and the grid cell or level it was matched to.

    PYTHONPATH=src python -m matching.p1_report
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
I = ROOT / "data" / "interim"
SERIES = ROOT / "data" / "raw" / "cmems" / "series"
OUT = I / "P1_coverage_report.md"


def q(s: pd.Series, fmt="{:.1f}") -> str:
    p = s.quantile([0, .5, .95, 1]).values
    return " / ".join(fmt.format(v) for v in p)


def haul_month_values(sites: pd.DataFrame) -> pd.DataFrame:
    """Value of every series at each haul's own month (missing-data check)."""
    month = pd.to_datetime(sites.date).dt.to_period("M").dt.start_time
    cell = sites.iy.astype(str) + "_" + sites.ix.astype(str)
    out = pd.DataFrame(index=sites._key)
    for f in sorted(SERIES.glob("*.parquet")):
        d = pd.read_parquet(f)
        idcol = "cell" if "cell" in d.columns else "site"
        d = d.set_index(["time", idcol]).value
        ids = cell if idcol == "cell" else sites.site
        out[f.stem] = d.reindex(list(zip(month, ids))).values
    return out


def main() -> None:
    pts = pd.read_csv(I / "haul_points.csv")
    sites = pd.read_csv(I / "cmems_sites.csv")
    bathy = pd.read_csv(I / "emodnet_bathy.csv")
    coast = pd.read_csv(I / "coast_distances.csv")
    gfw = pd.read_parquet(I / "gfw_effort_monthly.parquet")
    L = ["# P1 coverage inventory and match quality", ""]
    n = len(pts)
    L += [f"Hauls: **{n:,}** extended ({pts.analysis_primary.sum():,} primary), "
          f"{pts.survey.value_counts().to_dict()}, "
          f"{pts.date.min()} to {pts.date.max()}.", ""]

    # ---- haul table
    L += ["## Haul table (DATRAS HH)", "",
          f"- Position: tow midpoint for {(pts.coord_source == 'midpoint').sum():,} hauls, "
          f"shoot only for {(pts.coord_source == 'shoot').sum()}.",
          f"- Recorded depth missing for {pts.depth_m.isna().sum()} hauls "
          "(bottom level taken at the model floor; EMODnet depth available).",
          "- Longitudes west of 9°W are kept (503 hauls). The Gate 2 `lon` column "
          "had masked them with the −9 missing code; the frozen haul set itself "
          "did not depend on longitude.", ""]

    # ---- CMEMS
    hm = haul_month_values(sites)
    L += ["## Copernicus Marine IBI reanalysis (v202511, monthly, 0.027°)", "",
          f"{sites.site.nunique():,} sites ({sites[['iy', 'ix']].drop_duplicates().shape[0]:,} "
          "cells × bottom level); series 2007-01 to 2022-12 per site.", "",
          "| Offset | min / median / p95 / max |", "|---|---|",
          f"| Haul to wet-cell centre (km) | {q(sites.offset_km, '{:.2f}')} |",
          f"| Haul day to mid-month (days) | {q(sites.time_offset_days.abs(), '{:.0f}')} |",
          f"| Bottom level − recorded depth (m) | {q(sites.depth_offset_m.dropna())} |",
          f"| Model floor − recorded depth (m) | {q((sites.model_depth_m - sites.depth_m).dropna())} |",
          "",
          f"- |bottom level − recorded depth| > 50 m: "
          f"**{(sites.depth_offset_m.abs() > 50).sum()}** hauls "
          f"(model floor shallower than the haul by > 50 m: "
          f"{((sites.depth_m - sites.model_depth_m) > 50).sum()}). Flag, do not drop.",
          f"- Bottom oxygen below 150 mmol m⁻³ at the haul month: "
          f"{(hm.o2_bottom < 150).sum()} hauls. Low values in the series come from "
          "shallow (20–45 m) cells in the Vilaine Bay and off the Loire, where summer "
          "hypoxia is documented; kept as real. The BGC product is a non-assimilative "
          "hindcast, so oxygen and nutrients are model estimates.",
          "", "| Variable | missing at haul month | series missing (all months) |",
          "|---|---|---|"]
    for c in hm.columns:
        d = pd.read_parquet(SERIES / f"{c}.parquet")
        L.append(f"| `{c}` | {hm[c].isna().sum()} / {n} | {d.value.isna().mean():.2%} |")
    L.append("")

    # ---- GFW
    cell_lat = np.round(pts.lat, 1)
    cell_lon = np.round(pts.lon, 1)
    ym = pd.to_datetime(pts.date).dt.strftime("%Y-%m")
    tr = gfw[gfw.geartype == "trawlers"]
    key = set(zip(tr.lat.round(1), tr.lon.round(1), tr.date))
    hit_month = np.array([(a, b, c) in key for a, b, c in
                          zip(cell_lat.round(1), cell_lon.round(1), ym)])
    yr = gfw.assign(y=gfw.date.str[:4])
    ykey = set(zip(yr.lat.round(1), yr.lon.round(1), yr.y))
    hit_year = np.array([(a, b, str(y)) in ykey for a, b, y in
                         zip(cell_lat.round(1), cell_lon.round(1), pts.year)])
    L += ["## Global Fishing Watch (v5.0, 0.1° monthly, by gear)", "",
          f"- {len(gfw):,} cell-month-gear rows, {gfw.hours.sum():,.0f} fishing hours, "
          f"{gfw.date.min()} to {gfw.date.max()}.",
          f"- Hauls whose 0.1° cell has any effort in the haul year: "
          f"**{hit_year.sum():,} / {n:,}**; trawler effort in the haul month: "
          f"{hit_month.sum():,} / {n:,}. Absence of a record means zero apparent "
          "effort, not missing data.",
          "- Hours by year: " + ", ".join(
              f"{y} {h / 1e6:.2f} M" for y, h in
              gfw.groupby(gfw.date.str[:4]).hours.sum().items()) + ". 2012 is low "
          "(AIS coverage ramp-up): effort is not comparable across years without "
          "a year term.",
          "- Cell convention: GFW labels are 0.1° cell centres (a label covers ±0.05°), "
          "so a haul's cell is round(lat, 1), round(lon, 1). Checked against the API "
          "with polygons inside one 0.1° bin, which return the four cells split at the "
          "x.x5 lines.", ""]

    # ---- EMODnet + coast
    diff = bathy.emodnet_depth_m - pts.depth_m
    L += ["## EMODnet Bathymetry DTM 2022 and Natural Earth", "",
          f"- Depth and slope for {bathy.emodnet_depth_m.notna().sum():,} / {n:,} hauls. "
          f"EMODnet − recorded depth: median {diff.median():.1f} m, "
          f"|diff| > 50 m in {(diff.abs() > 50).sum()} hauls.",
          f"- Slope within ~1 km (deg): {q(bathy.slope_deg, '{:.2f}')}.",
          f"- Distance to coast (km): {q(coast.dist_coast_km)}; to nearest major "
          f"river mouth (km): {q(coast.dist_river_mouth_km)}. Natural Earth 10 m "
          "omits small Cantabrian rivers, and places the Gironde and Loire mouths at "
          "the inland end of the estuary.", ""]

    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
