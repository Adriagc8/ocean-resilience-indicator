#!/usr/bin/env python3
"""
Gate 2 — haul-level validation
==============================

The screening (gate 1) answered "are there enough paired hauls?".
This answers the two questions that decide whether those hauls are usable:

  Q1. Can swept area actually be DERIVED for each haul?
      Gate 1 reported has_swept_area=True, but that was a FALSE POSITIVE:
      the matched column was `Distance` (tow distance in metres), which is
      not an area. Without a real swept area, litter counts cannot be
      normalised, and un-normalised counts invalidate every downstream
      comparison. This is the hard blocker.

  Q2. Is species-level catch (getHLdata) retrievable for the SAME hauls,
      and at what join rate?
      Without it there is no biodiversity target variable and the paired-
      haul design collapses.

It also reports, per haul, the litter zero fraction and density
distribution — which decides whether a hurdle model is needed.

SWEPT AREA ALGORITHM
--------------------
Follows the ICES DATRAS documented approach
(https://www.ices.dk/data/Documents/DATRAS/Swept_area_km2_algorithms_pdf.pdf):

  swept_area_km2 = spread_m * distance_m / 1e6

with a declared fallback hierarchy, and every haul tagged with the tier
that produced it so the thesis can report exactly how many hauls used
each route.

  Spread tier:  W1 WingSpread  ->  W2 DoorSpread  ->  W3 gear-year median
  Distance tier: D1 Distance   ->  D2 HaulDur x GroundSpeed  ->  D3 haversine

WingSpread and DoorSpread measure DIFFERENT things (net mouth vs door
opening). Mixing them without flagging would be a silent error, so hauls
resolved by W2 are reported separately and excluded by default.

MISSING VALUES
--------------
DATRAS uses -9 as the missing code. It is converted to NaN before any
arithmetic. Gate 1 reported depth minima of -9; those are missing values,
not bathymetry.

USAGE
-----
    python check_hauls.py --surveys SP-NORTH EVHOE --start-year 2012 --end-year 2022
    python check_hauls.py --surveys SP-NORTH --start-year 2012 --end-year 2023 --skip-hl
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from screen_regions import (
    OUT_DIR,
    call,
    get_hauls,
    get_litter,
    get_quarters,
    get_years,
    resolve,
    to_frame,
)

MISSING = -9
# Full DATRAS haul key. Fields absent from a payload are skipped.
HAUL_KEY_FIELDS = ["Survey", "Quarter", "Country", "Ship", "Gear",
                   "SweepLngt", "GearEx", "DoorType", "StNo", "HaulNo", "Year"]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def num(df: pd.DataFrame, col: str | None) -> pd.Series:
    """Numeric column with DATRAS missing codes converted to NaN."""
    if col is None or col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    s = pd.to_numeric(df[col], errors="coerce")
    return s.mask(s <= MISSING)


def haul_key(df: pd.DataFrame) -> pd.Series | None:
    present = [f for f in HAUL_KEY_FIELDS if f in df.columns]
    if len(present) < 5:
        return None
    key = df[present[0]].astype(str).str.strip()
    for f in present[1:]:
        key = key + "|" + df[f].astype(str).str.strip()
    return key


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


# --------------------------------------------------------------------------
# swept area
# --------------------------------------------------------------------------

def compute_swept_area(hh: pd.DataFrame) -> pd.DataFrame:
    """Add swept_area_km2 plus the tier tags that produced it."""
    out = hh.copy()

    wing = num(out, "WingSpread")
    door = num(out, "DoorSpread")
    dist = num(out, "Distance")
    dur = num(out, "HaulDur")
    speed = num(out, "GroundSpeed")

    # --- distance (metres) ---
    dist_m = dist.copy()
    dtier = pd.Series("D1_distance", index=out.index, dtype=object)
    dtier[dist_m.isna()] = None

    need = dist_m.isna()
    if need.any():
        alt = (dur / 60.0) * 1852.0 * speed          # knots -> m
        dist_m = dist_m.fillna(alt)
        dtier[need & alt.notna()] = "D2_dur_x_speed"

    need = dist_m.isna()
    if need.any() and {"ShootLat", "ShootLong", "HaulLat", "HaulLong"} <= set(out.columns):
        hav = haversine_km(num(out, "ShootLat"), num(out, "ShootLong"),
                           num(out, "HaulLat"), num(out, "HaulLong")) * 1000.0
        dist_m = dist_m.fillna(hav)
        dtier[need & hav.notna()] = "D3_haversine"

    dtier = dtier.fillna("D_FAIL")

    # --- spread (metres) ---
    spread = wing.copy()
    stier = pd.Series("W1_wingspread", index=out.index, dtype=object)
    stier[spread.isna()] = None

    need = spread.isna()
    if need.any():
        spread = spread.fillna(door)
        stier[need & door.notna()] = "W2_doorspread"

    # gear x year median wing spread, as a last resort
    need = spread.isna()
    if need.any() and "Gear" in out.columns and "Year" in out.columns:
        med = wing.groupby([out["Gear"], out["Year"]]).transform("median")
        spread = spread.fillna(med)
        stier[need & med.notna()] = "W3_gear_year_median"

    stier = stier.fillna("W_FAIL")

    out["_distance_m"] = dist_m
    out["_spread_m"] = spread
    out["_dist_tier"] = dtier
    out["_spread_tier"] = stier
    out["swept_area_km2"] = spread * dist_m / 1e6
    # Only W1 x (D1|D2|D3) is a clean wing-swept area.
    out["_sa_clean"] = (stier == "W1_wingspread") & (dtier != "D_FAIL")
    return out


# --------------------------------------------------------------------------
# biology
# --------------------------------------------------------------------------

def get_hl(survey: str, year: int, quarter: int) -> pd.DataFrame:
    return to_frame(call("getHLdata", survey=survey, year=year, quarter=quarter))


def summarise_biology(hl: pd.DataFrame) -> pd.DataFrame:
    """Per-haul richness, abundance and Shannon diversity from HL records."""
    if hl.empty:
        return pd.DataFrame()
    key = haul_key(hl)
    if key is None:
        return pd.DataFrame()
    hl = hl.assign(_key=key)

    spec = next((c for c in ("Valid_Aphia", "SpecCode", "SpecCodeType")
                 if c in hl.columns), None)
    if spec is None:
        return pd.DataFrame()

    n = num(hl, "HLNoAtLngt")
    sub = num(hl, "SubFactor").fillna(1.0)
    if n.isna().all():
        n = num(hl, "TotalNo")

    # DataType harmonisation. Per the ICES reference implementation
    # (ices-tools-prod/DATRAS, CPUE_per_length_per_hour_and_swept_area.R):
    #   R / S -> counts are PER HAUL      (ICES scales them by 60/HaulDur)
    #   C     -> counts are already PER HOUR
    # This thesis needs per-swept-area, so everything is brought to
    # per-haul raw counts first: C values are multiplied by HaulDur/60,
    # the inverse of the ICES step. Mixing the two without this makes
    # abundance and biomass meaningless across hauls.
    dtype = (hl["DataType"].astype(str).str.strip().str.upper()
             if "DataType" in hl.columns else pd.Series("R", index=hl.index))
    dur = num(hl, "HaulDur")
    factor = pd.Series(1.0, index=hl.index)
    is_c = dtype.eq("C") & dur.notna() & (dur > 0)
    factor[is_c] = dur[is_c] / 60.0
    hl = hl.assign(_n=(n * sub * factor).fillna(0.0),
                   _dtype_c=is_c)

    per_sp = hl.groupby(["_key", spec], dropna=True)["_n"].sum().reset_index()

    # Biomass. CatCatchWgt is recorded once per (haul, species, category) but
    # REPEATS across every length row of that category — summing it directly
    # multiplies the catch by the number of length classes. Deduplicate first.
    biomass = None
    if "CatCatchWgt" in hl.columns:
        cat = "CatIdentifier" if "CatIdentifier" in hl.columns else spec
        w = hl.assign(_w=num(hl, "CatCatchWgt") * factor)   # same C correction
        w = w.drop_duplicates(subset=["_key", spec, cat])
        biomass = w.groupby("_key")["_w"].sum().rename("biomass")

    def shannon(g):
        v = g[g > 0]
        if len(v) < 2:
            return 0.0
        p = v / v.sum()
        return float(-(p * np.log(p)).sum())

    agg = per_sp.groupby("_key").agg(
        richness=(spec, "nunique"),
        abundance=("_n", "sum"),
    )
    agg["shannon"] = per_sp.groupby("_key")["_n"].apply(shannon)
    if biomass is not None:
        agg = agg.join(biomass, how="left")
    return agg.reset_index()


# --------------------------------------------------------------------------
# litter
# --------------------------------------------------------------------------

def summarise_litter(lt: pd.DataFrame, plastic_codes: list[str]) -> pd.DataFrame:
    if lt.empty:
        return pd.DataFrame()
    key = haul_key(lt)
    if key is None:
        return pd.DataFrame()
    lt = lt.assign(_key=key)

    cnt_col = resolve(lt, "litter_count")
    cls_col = resolve(lt, "litter_class")
    if cnt_col is None:
        return pd.DataFrame()

    lt = lt.assign(_c=pd.to_numeric(lt[cnt_col], errors="coerce").fillna(0.0))
    if cls_col:
        first = lt[cls_col].astype(str).str.upper().str.strip().str[:1]
        lt = lt.assign(_plastic=first.isin([c[0].upper() for c in plastic_codes]))
    else:
        lt = lt.assign(_plastic=False)

    return lt.groupby("_key").agg(
        litter_items=("_c", "sum"),
        plastic_items=("_c", lambda s: float(s[lt.loc[s.index, "_plastic"]].sum())),
        litter_records=("_c", "size"),
    ).reset_index()


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--surveys", nargs="+", required=True)
    ap.add_argument("--start-year", type=int, default=2012)
    ap.add_argument("--end-year", type=int, default=2022)
    ap.add_argument("--plastic-codes", nargs="+", default=["A"],
                    help="litter category codes counted as plastic (confirm with `inspect`)")
    ap.add_argument("--skip-hl", action="store_true",
                    help="skip species data (much faster; swept-area check only)")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    hauls_all, diag = [], []

    for s in args.surveys:
        years = [y for y in get_years(s) if args.start_year <= y <= args.end_year]
        print(f"\n{s}: {len(years)} years in range")

        for y in years:
            for q in get_quarters(s, y):
                hh = get_hauls(s, y, q)
                if hh.empty:
                    continue
                k = haul_key(hh)
                if k is None:
                    print(f"  ! {y} Q{q}: no haul key")
                    continue
                hh = compute_swept_area(hh.assign(_key=k))

                lt = summarise_litter(get_litter(s, y, q), args.plastic_codes)
                bio = pd.DataFrame() if args.skip_hl else summarise_biology(get_hl(s, y, q))

                df = hh[["_key", "swept_area_km2", "_sa_clean",
                         "_spread_tier", "_dist_tier"]].copy()
                df["survey"], df["year"], df["quarter"] = s, y, q
                df["depth"] = num(hh, "Depth")
                df["lat"] = num(hh, "ShootLat")
                df["lon"] = num(hh, "ShootLong")

                df["has_litter"] = df._key.isin(lt._key) if not lt.empty else False
                if not lt.empty:
                    df = df.merge(lt, on="_key", how="left")
                else:
                    df[["litter_items", "plastic_items", "litter_records"]] = np.nan

                df["has_bio"] = df._key.isin(bio._key) if not bio.empty else False
                if not bio.empty:
                    df = df.merge(bio, on="_key", how="left")
                else:
                    df[["richness", "abundance", "shannon"]] = np.nan

                hauls_all.append(df)
                diag.append({
                    "survey": s, "year": y, "quarter": q,
                    "n_hh": len(df),
                    "n_litter": int(df.has_litter.sum()),
                    "n_bio": int(df.has_bio.sum()),
                    "n_sa_clean": int(df._sa_clean.sum()),
                })
                print(f"  {y} Q{q}: hh={len(df):>4} litter={int(df.has_litter.sum()):>4} "
                      f"bio={int(df.has_bio.sum()):>4} sa_clean={int(df._sa_clean.sum()):>4}")

    if not hauls_all:
        print("\nNo data collected.")
        return

    H = pd.concat(hauls_all, ignore_index=True)
    H.to_csv(OUT_DIR / "hauls_validated.csv", index=False)
    pd.DataFrame(diag).to_csv(OUT_DIR / "gate2_diagnostics.csv", index=False)

    # ---------------- report ----------------
    L = ["# Gate 2 — haul-level validation", ""]
    L.append(f"Surveys: {', '.join(args.surveys)} · Years {args.start_year}–{args.end_year}")
    L.append(f"Total hauls retrieved: **{len(H):,}**\n")

    L.append("## Q1 — Swept area derivability\n")
    L.append("| Survey | Hauls | Clean (W1) | % | DoorSpread only | Unresolvable |")
    L.append("|---|---|---|---|---|---|")
    for s, g in H.groupby("survey"):
        clean = int(g._sa_clean.sum())
        door = int((g._spread_tier == "W2_doorspread").sum())
        fail = int((g._spread_tier == "W_FAIL").sum() | (g._dist_tier == "D_FAIL").sum())
        L.append(f"| {s} | {len(g):,} | {clean:,} | {100*clean/len(g):.1f}% | {door:,} | {fail:,} |")

    L.append("\n**Spread tier breakdown**\n")
    L.append(H._spread_tier.value_counts().to_frame("hauls").to_markdown())
    L.append("\n**Distance tier breakdown**\n")
    L.append(H._dist_tier.value_counts().to_frame("hauls").to_markdown())

    sa = H.loc[H._sa_clean, "swept_area_km2"].dropna()
    if len(sa):
        L.append(f"\n**Clean swept area (km²):** n={len(sa):,} · "
                 f"median={sa.median():.4f} · "
                 f"p05={sa.quantile(.05):.4f} · p95={sa.quantile(.95):.4f}")
        implausible = int(((sa <= 0) | (sa > 1.0)).sum())
        L.append(f"\nImplausible values (≤0 or >1 km²): **{implausible}** "
                 f"({100*implausible/len(sa):.2f}%)")

    L.append("\n## Q2 — Species data join\n")
    if args.skip_hl:
        L.append("_Skipped (`--skip-hl`)._")
    else:
        L.append("| Survey | Hauls | With litter | With species | **Fully paired** | % |")
        L.append("|---|---|---|---|---|---|")
        for s, g in H.groupby("survey"):
            both = int((g.has_litter & g.has_bio).sum())
            L.append(f"| {s} | {len(g):,} | {int(g.has_litter.sum()):,} | "
                     f"{int(g.has_bio.sum()):,} | **{both:,}** | {100*both/len(g):.1f}% |")

        usable = H[H.has_litter & H.has_bio & H._sa_clean]
        L.append(f"\n### Analysis-ready hauls\n")
        L.append(f"litter + species + clean swept area: **{len(usable):,}**")
        if len(usable):
            L.append(f"\nYears: {int(usable.year.min())}–{int(usable.year.max())} · "
                     f"Lat {usable.lat.min():.1f}–{usable.lat.max():.1f} · "
                     f"Depth {usable.depth.min():.0f}–{usable.depth.max():.0f} m")
            L.append("\nPer survey-year:\n")
            L.append(usable.groupby(["survey", "year"]).size()
                     .unstack(0).fillna(0).astype(int).to_markdown())

    L.append("\n## Q3 — Litter zero fraction (hurdle model decision)\n")
    lit = H[H.has_litter & H._sa_clean].copy()
    if len(lit):
        lit["plastic_density"] = lit.plastic_items.fillna(0) / lit.swept_area_km2
        lit["litter_density"] = lit.litter_items.fillna(0) / lit.swept_area_km2
        L.append("| Survey | Hauls | Zero plastic | % zero | Median dens. | p95 dens. |")
        L.append("|---|---|---|---|---|---|")
        for s, g in lit.groupby("survey"):
            z = int((g.plastic_items.fillna(0) == 0).sum())
            d = g.plastic_density.replace([np.inf, -np.inf], np.nan).dropna()
            L.append(f"| {s} | {len(g):,} | {z:,} | {100*z/len(g):.1f}% | "
                     f"{d.median():.1f} | {d.quantile(.95):.1f} |")
        zf = (lit.plastic_items.fillna(0) == 0).mean()
        L.append(f"\n**Overall zero fraction: {100*zf:.1f}%**\n")
        if zf > 0.5:
            L.append("> Above 50% — a hurdle / zero-inflated formulation is REQUIRED. "
                     "Model presence-absence and positive density separately.")
        elif zf > 0.25:
            L.append("> 25–50% — a hurdle model is RECOMMENDED; compare against a "
                     "single-stage model and report both.")
        else:
            L.append("> Below 25% — a single-stage model on log1p(density) is adequate.")

        dens = lit.plastic_density.replace([np.inf, -np.inf], np.nan).dropna()
        dens = dens[dens > 0]
        if len(dens) > 10:
            ratio = dens.quantile(.95) / max(dens.quantile(.05), 1e-9)
            note = ("adequate" if ratio >= 10 else
                    "NARROW — a weak gradient limits what any model can detect")
            L.append(f"\n**Pressure gradient (p95/p05 of positive densities): "
                     f"{ratio:.1f}x** — {note}")

    L.append("\n## Verdict\n")
    if len(H):
        clean_pct = 100 * H._sa_clean.mean()
        if clean_pct < 50:
            L.append(f"**BLOCKED.** Only {clean_pct:.1f}% of hauls yield a clean "
                     "wing-swept area. Options: (a) accept DoorSpread-derived areas "
                     "and declare it as a limitation; (b) restrict to survey-years "
                     "where WingSpread is populated; (c) request the ICES "
                     "swept-area data product directly.")
        else:
            L.append(f"**PROCEED.** {clean_pct:.1f}% of hauls yield a clean "
                     "wing-swept area. Restrict the analysis set to these and "
                     "report the excluded fraction in the thesis.")

    (OUT_DIR / "gate2_report.md").write_text("\n".join(L))
    print("\n" + "\n".join(L))
    print(f"\nWrote {OUT_DIR/'gate2_report.md'}, hauls_validated.csv, gate2_diagnostics.csv")


if __name__ == "__main__":
    main()
