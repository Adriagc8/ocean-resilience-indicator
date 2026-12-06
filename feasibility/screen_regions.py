#!/usr/bin/env python3
"""
Region feasibility screening for the TFM
========================================

    Machine Learning for Ocean Resilience Assessment Using
    Plastic Pollution, Biodiversity and Oceanographic Data

WHAT THIS ANSWERS
-----------------
The entire thesis design rests on one number that nobody has yet:

    How many trawl hauls record BOTH seafloor litter AND biodiversity,
    per region, per year?

That number decides the study region, the target variable, whether a
hurdle model is needed, and whether the regional indicator field (Layer 2)
is buildable at all. This script goes and gets it.

IMPORTANT — READ BEFORE RUNNING
-------------------------------
This script has NOT been executed against the live DATRAS API (it was
written in an environment without network access to data endpoints).
Web service schemas drift. Therefore it is built defensively:

  * Run `probe` FIRST. It discovers what actually exists and dumps the
    real column names, without assuming anything.
  * Then run `screen`. If a column name differs from what is expected,
    `probe` output tells you exactly what to change in COLUMN_ALIASES.

Treat `probe` output as the ground truth, not this file's assumptions.

USAGE
-----
    pip install requests pandas lxml tqdm

    # Step 1 — what exists?
    python screen_regions.py probe

    # Step 2 — inspect one survey in detail (schemas, sample rows)
    python screen_regions.py inspect --survey SP-NORTH --year 2019 --quarter 4

    # Step 3 — full screening (slow: many API calls, results are cached)
    python screen_regions.py screen --start-year 2010 --end-year 2023

    # Step 4 — report
    python screen_regions.py report

Outputs land in ./out/ ; raw API responses are cached in ./cache/ so
re-runs are cheap and the API is not hammered.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

BASE = "https://datras.ices.dk/WebServices/DATRASWebService.asmx"

CACHE_DIR = Path("cache")
OUT_DIR = Path("out")
REQUEST_PAUSE = 0.5          # be polite to the API
TIMEOUT = 120

# Survey code -> region label. Extend after `probe` shows the real list.
# These are the a-priori candidates from the technical design; `probe`
# will reveal the authoritative set and flag anything unmapped.
SURVEY_REGIONS: dict[str, str] = {
    # --- Priority 1: Cantabrian Sea / Bay of Biscay ---
    "SP-NORTH": "cantabrian",       # Spanish North Coast (DEMERSALES), Q4
    "EVHOE": "biscay",              # French Bay of Biscay + Celtic Sea, Q4
    # CORRECTED in v2: SP-PORC surveys the Porcupine Bank, west of Ireland
    # (~52-54N, 12-15W). It is NOT the Bay of Biscay. Pooling it under
    # "biscay" in v1 created an ecologically incoherent region spanning
    # 42N to 54N and including deep Atlantic bank habitat.
    "SP-PORC": "porcupine",
    # --- Iberian Atlantic (adjacent, may be pooled) ---
    "PT-IBTS": "iberian_atlantic",
    "SP-ARSA": "gulf_of_cadiz",
    # --- Priority 2: Mediterranean ---
    "MEDITS": "mediterranean",
    # --- Wider European (fallback / priority 5) ---
    "NS-IBTS": "north_sea",
    "BTS": "north_sea",
    "FR-CGFS": "channel",
    "IE-IGFS": "celtic_sea",
    "NIGFS": "irish_sea",
    "SCOWCGFS": "west_scotland",
    "SWC-IBTS": "west_scotland",
    "ROCKALL": "rockall",
    "BITS": "baltic",
}

# Composite regions evaluated in addition to the atomic ones.
COMPOSITE_REGIONS: dict[str, list[str]] = {
    "cantabrian_biscay": ["cantabrian", "biscay"],          # SP-NORTH + EVHOE
    "iberian_atlantic_all": ["cantabrian", "biscay", "iberian_atlantic"],
    "iberian_plus_cadiz": ["cantabrian", "biscay", "iberian_atlantic", "gulf_of_cadiz"],
    "spanish_coast": ["cantabrian", "gulf_of_cadiz", "mediterranean"],
    "european_shelf": sorted(set(SURVEY_REGIONS.values())),
}

# Tolerated spellings for the fields we need. `probe` prints the real
# names; add to these lists rather than editing logic further down.
COLUMN_ALIASES: dict[str, list[str]] = {
    "survey": ["Survey", "survey"],
    "year": ["Year", "year", "YearShip"],
    "quarter": ["Quarter", "quarter"],
    "country": ["Country", "country"],
    "ship": ["Ship", "ship"],
    "gear": ["Gear", "gear"],
    "station": ["StNo", "StatRec", "Station", "StationName"],
    "haul": ["HaulNo", "haulno", "Haul"],
    "lat": ["ShootLat", "HaulLat", "Latitude", "lat"],
    "lon": ["ShootLong", "HaulLong", "Longitude", "lon"],
    "depth": ["Depth", "depth", "BotDepth"],
    # NOTE: `Distance` was WRONGLY listed here in v1. Distance is tow length
    # in metres, not an area. Its presence made has_swept_area a false
    # positive for every survey. Swept area must be DERIVED — see
    # check_hauls.py, which does it properly with a tier hierarchy.
    "swept_area": ["SweptArea", "SweptAreaDSKM2", "SweptAreaWSKM2"],
    "spread": ["WingSpread", "DoorSpread"],
    "haul_dur": ["HaulDur"],
    "ground_speed": ["GroundSpeed"],
    "distance": ["Distance"],
    # DATRAS litter exchange field names FIRST — these are the real ones.
    # v2 omitted LT_Items and silently reported litter=0 everywhere.
    "litter_count": ["LT_Items", "Number", "LitterNumber", "Count", "N"],
    "litter_weight": ["LT_Weight", "Weight", "LitterWeight", "WeightKg"],
    # v3 FIX: LTREF removed and PARAM promoted to first.
    # v2 listed LTREF ahead of PARAM. LTREF is a REFERENCE STRING
    # ("RECO-LT"), not a category code — first letter 'R', so nothing ever
    # matched the plastic prefix 'A' and plastic_items silently read 0 for
    # every haul. The category codes live in PARAM (A1, A2, B1, ...).
    "litter_class": ["PARAM", "LT_ID", "LitterClass", "TypeCode", "Class"],
    "haul_valid": ["HaulVal"],
    "data_type": ["DataType"],
    "haul_dur": ["HaulDur"],
}

# Guard against the failure mode above: a column can resolve by NAME but
# still hold the wrong KIND of value. A validator rejects such a match and
# resolution continues to the next candidate.
COLUMN_VALIDATORS: dict[str, "callable"] = {
    # Litter categories look like A1, A2, B1... A reference string such as
    # "RECO-LT" must not be accepted as a category column.
    "litter_class": lambda s: (
        s.dropna().astype(str).str.strip()
         .str.match(r"^[A-Za-z]\d", na=False).mean() >= 0.5
    ),
}

# Litter categories that count as plastic. Verify against `probe` output —
# DATRAS uses letter codes (A = plastic in the ICES/OSPAR scheme) but the
# exact encoding must be confirmed, not assumed.
PLASTIC_CODE_HINTS = ["A", "PLASTIC", "PL"]


# --------------------------------------------------------------------------
# HTTP with caching
# --------------------------------------------------------------------------

def _cache_path(op: str, params: dict) -> Path:
    key = hashlib.sha256(
        (op + json.dumps(params, sort_keys=True)).encode()
    ).hexdigest()[:20]
    return CACHE_DIR / f"{op}__{key}.xml"


def call(op: str, use_cache: bool = True, **params) -> Optional[str]:
    """Call a DATRAS web service operation, returning raw XML text."""
    CACHE_DIR.mkdir(exist_ok=True)
    cp = _cache_path(op, params)
    if use_cache and cp.exists():
        return cp.read_text(encoding="utf-8")

    url = f"{BASE}/{op}"
    try:
        r = requests.get(url, params=params, timeout=TIMEOUT)
    except requests.RequestException as e:
        print(f"  ! network error on {op}{params}: {e}", file=sys.stderr)
        return None

    if r.status_code != 200:
        print(f"  ! HTTP {r.status_code} on {op}{params}", file=sys.stderr)
        return None

    cp.write_text(r.text, encoding="utf-8")
    time.sleep(REQUEST_PAUSE)
    return r.text


def to_frame(xml_text: Optional[str]) -> pd.DataFrame:
    """Parse a DATRAS XML payload into a DataFrame, tolerantly."""
    if not xml_text or len(xml_text.strip()) == 0:
        return pd.DataFrame()
    try:
        # pandas >= 3 treats a bare string as a path; wrap it.
        df = pd.read_xml(io.StringIO(xml_text))
    except Exception:
        # Records are sometimes nested one level deeper.
        for xpath in (".//Record", ".//*[local-name()='Record']", ".//*"):
            try:
                df = pd.read_xml(io.StringIO(xml_text), xpath=xpath)
                if not df.empty:
                    break
            except Exception:
                continue
        else:
            return pd.DataFrame()
    return df


def resolve(df: pd.DataFrame, logical: str, verbose: bool = False) -> Optional[str]:
    """
    Find the actual column name for a logical field, or None.

    A candidate that matches by name but fails the field's validator is
    REJECTED and resolution continues. Without this, a name match on a
    column holding the wrong kind of value produces silent, plausible-looking
    zeros rather than an error — which is exactly what happened with
    LTREF vs PARAM.
    """
    if df.empty:
        return None
    lowered = {c.lower(): c for c in df.columns}
    validator = COLUMN_VALIDATORS.get(logical)

    for cand in COLUMN_ALIASES.get(logical, []):
        col = cand if cand in df.columns else lowered.get(cand.lower())
        if col is None:
            continue
        if validator is not None:
            try:
                if not validator(df[col]):
                    if verbose:
                        print(f"  ~ rejected '{col}' for '{logical}': "
                              f"values fail validation "
                              f"(e.g. {df[col].dropna().head(3).tolist()})")
                    continue
            except Exception:
                continue
        return col
    return None


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------

def _pick_col(df: pd.DataFrame, names: list[str], lo: int, hi: int) -> Optional[str]:
    """
    Choose a column BY NAME, falling back to the first column whose values
    parse as integers inside [lo, hi].

    v2 used df.columns[0] positionally. When the payload led with `Survey`
    instead of `Year`, get_years returned zero years and everything
    downstream silently reported nothing. Never index payload columns
    positionally — the API is free to reorder them.
    """
    lowered = {c.lower(): c for c in df.columns}
    for n in names:
        if n in df.columns:
            return n
        if n.lower() in lowered:
            return lowered[n.lower()]
    for c in df.columns:
        vals = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(vals) and vals.between(lo, hi).all():
            return c
    return None


def _ints(df: pd.DataFrame, col: Optional[str]) -> list[int]:
    if col is None or df.empty:
        return []
    vals = pd.to_numeric(df[col], errors="coerce").dropna().astype(int)
    return sorted(set(vals.tolist()))


def get_surveys() -> list[str]:
    df = to_frame(call("getSurveyList"))
    if df.empty:
        return []
    lowered = {c.lower(): c for c in df.columns}
    col = lowered.get("survey", df.columns[0])
    return sorted(str(v).strip() for v in df[col].dropna().unique())


def get_years(survey: str) -> list[int]:
    df = to_frame(call("getSurveyYearList", survey=survey))
    if df.empty:
        return []
    return _ints(df, _pick_col(df, ["Year", "year"], 1900, 2100))


def get_quarters(survey: str, year: int) -> list[int]:
    df = to_frame(call("getSurveyYearQuarterList", survey=survey, year=year))
    if df.empty:
        return []
    return _ints(df, _pick_col(df, ["Quarter", "quarter"], 1, 4))


def get_hauls(survey: str, year: int, quarter: int) -> pd.DataFrame:
    return to_frame(call("getHHdata", survey=survey, year=year, quarter=quarter))


def get_litter(survey: str, year: int, quarter: int) -> pd.DataFrame:
    """
    Try the known litter operations in order. DATRAS has exposed litter
    under more than one name over time; `probe` reports which one works.
    """
    for op in ("getLitterAssessmentOutput", "getLTdata", "getLitterData"):
        df = to_frame(call(op, survey=survey, year=year, quarter=quarter))
        if not df.empty:
            df.attrs["source_op"] = op
            return df
    return pd.DataFrame()


# --------------------------------------------------------------------------
# Command: probe
# --------------------------------------------------------------------------

def cmd_probe(args) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    print("=" * 72)
    print("PROBE — discovering what actually exists in DATRAS")
    print("=" * 72)

    surveys = get_surveys()
    if not surveys:
        print("\nFAILED to retrieve the survey list.")
        print("Check network access and that the endpoint is still:")
        print(f"  {BASE}/getSurveyList")
        print("If the API has moved, everything below needs the new base URL.")
        return

    print(f"\n{len(surveys)} surveys found:\n")
    rows = []
    for s in surveys:
        region = SURVEY_REGIONS.get(s, "UNMAPPED")
        rows.append({"survey": s, "region": region})
        flag = "" if region != "UNMAPPED" else "   <-- not in SURVEY_REGIONS"
        print(f"  {s:<14} {region:<20}{flag}")

    unmapped = [r["survey"] for r in rows if r["region"] == "UNMAPPED"]
    if unmapped:
        print(f"\n{len(unmapped)} unmapped surveys. If any of these cover a")
        print("candidate region, add them to SURVEY_REGIONS before screening.")

    pd.DataFrame(rows).to_csv(OUT_DIR / "surveys_discovered.csv", index=False)

    # Probe litter availability on the priority surveys.
    print("\n" + "-" * 72)
    print("LITTER AVAILABILITY on priority surveys")
    print("-" * 72)

    priority = [s for s in surveys if SURVEY_REGIONS.get(s) in
                ("cantabrian", "biscay", "mediterranean")]
    if not priority:
        priority = surveys[:4]
        print("(no priority surveys matched; sampling the first few instead)")

    summary = []
    for s in priority:
        years = get_years(s)
        if not years:
            print(f"\n{s}: no years returned")
            continue
        recent = [y for y in years if y >= 2015] or years[-3:]
        probe_years = recent[-3:]
        print(f"\n{s}: {len(years)} years ({min(years)}–{max(years)}); "
              f"probing {probe_years}")

        for y in probe_years:
            for q in get_quarters(s, y):
                hh = get_hauls(s, y, q)
                lt = get_litter(s, y, q)
                op = lt.attrs.get("source_op", "-") if not lt.empty else "-"
                print(f"    {y} Q{q}: hauls={len(hh):>5}  "
                      f"litter_rows={len(lt):>6}  via={op}")
                summary.append({
                    "survey": s, "year": y, "quarter": q,
                    "n_hauls": len(hh), "n_litter_rows": len(lt),
                    "litter_op": op,
                })
                if not lt.empty and args.dump_schema:
                    print(f"      HH columns:     {list(hh.columns)}")
                    print(f"      LITTER columns: {list(lt.columns)}")

    if summary:
        sdf = pd.DataFrame(summary)
        sdf.to_csv(OUT_DIR / "probe_summary.csv", index=False)
        print(f"\nWrote {OUT_DIR/'probe_summary.csv'}")

        has_litter = sdf[sdf.n_litter_rows > 0]
        print("\n" + "=" * 72)
        print("VERDICT")
        print("=" * 72)
        if has_litter.empty:
            print("NO litter data returned by any probed operation.")
            print("\nThis does not necessarily mean the data is unavailable —")
            print("it may require the interactive download portal rather than")
            print("the web service:")
            print("  https://datras.ices.dk/data_products/download/download_data_public.aspx")
            print("\nNext action: download manually for one survey-year and")
            print("re-run `screen --from-files <dir>`.")
        else:
            print("Litter data IS reachable. Surveys with litter rows:")
            for s in sorted(has_litter.survey.unique()):
                sub = has_litter[has_litter.survey == s]
                print(f"  {s:<14} {len(sub)} survey-year-quarters probed, "
                      f"{sub.n_litter_rows.sum()} litter rows")
            print("\nNext action: python screen_regions.py screen")


# --------------------------------------------------------------------------
# Command: inspect
# --------------------------------------------------------------------------

def cmd_inspect(args) -> None:
    print(f"Inspecting {args.survey} {args.year} Q{args.quarter}\n")

    hh = get_hauls(args.survey, args.year, args.quarter)
    lt = get_litter(args.survey, args.year, args.quarter)

    for name, df in (("HAUL (HH)", hh), ("LITTER", lt)):
        print("=" * 72)
        print(name)
        print("=" * 72)
        if df.empty:
            print("  (empty)\n")
            continue
        print(f"  rows: {len(df)}")
        print(f"  source op: {df.attrs.get('source_op', 'n/a')}")
        print(f"  columns ({len(df.columns)}):")
        for c in df.columns:
            nn = df[c].notna().sum()
            sample = df[c].dropna().head(3).tolist()
            print(f"    {c:<28} non-null={nn:<6} e.g. {sample}")
        print("\n  Resolved logical fields:")
        for logical in COLUMN_ALIASES:
            got = resolve(df, logical)
            if got:
                print(f"    {logical:<16} -> {got}")
        print()

    if not lt.empty:
        cls = resolve(lt, "litter_class")
        if cls:
            print("=" * 72)
            print(f"LITTER CATEGORIES in column '{cls}'")
            print("=" * 72)
            print(lt[cls].value_counts().to_string())
            print("\nConfirm which codes mean PLASTIC and set PLASTIC_CODE_HINTS.")


# --------------------------------------------------------------------------
# Command: screen
# --------------------------------------------------------------------------

def build_haul_key(df: pd.DataFrame) -> Optional[pd.Series]:
    """Composite haul identifier, from whatever fields are present."""
    parts = []
    for logical in ("survey", "year", "quarter", "country", "ship",
                    "gear", "station", "haul"):
        col = resolve(df, logical)
        if col is not None:
            parts.append(df[col].astype(str).str.strip())
    if len(parts) < 4:
        return None
    key = parts[0]
    for p in parts[1:]:
        key = key + "|" + p
    return key


def cmd_screen(args) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    surveys = get_surveys()
    targets = [s for s in surveys if s in SURVEY_REGIONS]
    if args.only:
        targets = [s for s in targets if s in args.only]

    print(f"Screening {len(targets)} surveys, {args.start_year}–{args.end_year}\n")

    records = []
    for s in targets:
        years = [y for y in get_years(s)
                 if args.start_year <= y <= args.end_year]
        if not years:
            continue
        print(f"{s} ({SURVEY_REGIONS[s]}): {len(years)} years")

        for y in years:
            for q in get_quarters(s, y):
                hh = get_hauls(s, y, q)
                lt = get_litter(s, y, q)
                if hh.empty:
                    continue

                hh_key = build_haul_key(hh)
                if hh_key is None:
                    print(f"    ! {y} Q{q}: cannot build haul key from HH")
                    continue
                hh = hh.assign(_key=hh_key)

                n_hauls = hh._key.nunique()
                n_paired = 0
                litter_rows = 0
                plastic_items = 0
                total_items = 0

                if not lt.empty:
                    lt_key = build_haul_key(lt)
                    if lt_key is not None:
                        lt = lt.assign(_key=lt_key)
                        paired_keys = set(hh._key) & set(lt._key)
                        n_paired = len(paired_keys)
                        litter_rows = len(lt)

                        cnt_col = resolve(lt, "litter_count")
                        cls_col = resolve(lt, "litter_class")
                        if cnt_col:
                            counts = pd.to_numeric(lt[cnt_col], errors="coerce")
                            total_items = float(counts.sum(skipna=True))
                            if cls_col:
                                mask = lt[cls_col].astype(str).str.upper().str[:1].isin(
                                    [h[0] for h in PLASTIC_CODE_HINTS]
                                )
                                plastic_items = float(counts[mask].sum(skipna=True))

                lat_col, lon_col = resolve(hh, "lat"), resolve(hh, "lon")
                depth_col = resolve(hh, "depth")
                sa_col = resolve(hh, "swept_area")

                records.append({
                    "survey": s,
                    "region": SURVEY_REGIONS[s],
                    "year": y,
                    "quarter": q,
                    "n_hauls": n_hauls,
                    "n_paired": n_paired,
                    "litter_rows": litter_rows,
                    "total_items": total_items,
                    "plastic_items": plastic_items,
                    "has_coords": bool(lat_col and lon_col),
                    "has_depth": bool(depth_col),
                    "has_swept_area": bool(sa_col),
                    "lat_min": pd.to_numeric(hh[lat_col], errors="coerce").min() if lat_col else None,
                    "lat_max": pd.to_numeric(hh[lat_col], errors="coerce").max() if lat_col else None,
                    "lon_min": pd.to_numeric(hh[lon_col], errors="coerce").min() if lon_col else None,
                    "lon_max": pd.to_numeric(hh[lon_col], errors="coerce").max() if lon_col else None,
                    "depth_min": pd.to_numeric(hh[depth_col], errors="coerce").min() if depth_col else None,
                    "depth_max": pd.to_numeric(hh[depth_col], errors="coerce").max() if depth_col else None,
                })
                print(f"    {y} Q{q}: hauls={n_hauls:>5} paired={n_paired:>5}")

    if not records:
        print("\nNo records collected. Run `probe` and fix the config first.")
        return

    df = pd.DataFrame(records)
    df.to_csv(OUT_DIR / "screening_raw.csv", index=False)
    print(f"\nWrote {OUT_DIR/'screening_raw.csv'} ({len(df)} survey-year-quarters)")
    cmd_report(args)


# --------------------------------------------------------------------------
# Command: report
# --------------------------------------------------------------------------

# C3 CORRECTED in v2. v1 required >=20 survey-year-quarters, which silently
# penalised single-season surveys: SP-NORTH samples only in Q4, so 12 years of
# excellent annual data scored 12 and "failed". Seasonal replication is not
# the same thing as temporal coverage — and for this thesis a single-season
# survey is an ADVANTAGE, because season drops out as a confounder.
# C3 is now years-with-data, which is what was actually meant.
THRESHOLDS = {
    "C1_paired_hauls": 500,
    "C2_year_span": 8,
    "C3_years_with_data": 8,
}
RELAXED = {
    "C1_paired_hauls": 250,
    "C2_year_span": 5,
    "C3_years_with_data": 5,
}


def score_region(sub: pd.DataFrame) -> dict:
    import math
    n_paired = int(sub.n_paired.sum())
    # Years that actually contributed paired hauls — not merely years present.
    years = sorted(sub.loc[sub.n_paired > 0, "year"].unique())
    span = (max(years) - min(years) + 1) if years else 0
    n_years = len(years)
    syq = len(sub)

    total = float(sub.total_items.sum())
    plastic = float(sub.plastic_items.sum())
    plastic_share = (plastic / total) if total > 0 else float("nan")

    volume = math.log10(max(n_paired, 1))
    temporal = n_years / 10.0          # v2: years with data, not quarters
    score = volume * temporal

    return {
        "n_paired_hauls": n_paired,
        "n_total_hauls": int(sub.n_hauls.sum()),
        "year_min": min(years) if years else None,
        "year_max": max(years) if years else None,
        "year_span": span,
        "n_years_with_data": n_years,
        "survey_year_quarters": syq,
        "surveys": ", ".join(sorted(sub.survey.unique())),
        "total_litter_items": total,
        "plastic_items": plastic,
        "plastic_share": round(plastic_share, 3) if total > 0 else None,
        "lat_range": f"{sub.lat_min.min():.1f}–{sub.lat_max.max():.1f}"
                     if sub.lat_min.notna().any() else None,
        "lon_range": f"{sub.lon_min.min():.1f}–{sub.lon_max.max():.1f}"
                     if sub.lon_min.notna().any() else None,
        "depth_range": f"{sub.depth_min.min():.0f}–{sub.depth_max.max():.0f}"
                       if sub.depth_min.notna().any() else None,
        "has_swept_area": bool(sub.has_swept_area.any()),
        "score": round(score, 3),
    }


def verdict(row: dict, thresholds: dict) -> tuple[bool, list[str]]:
    fails = []
    if row["n_paired_hauls"] < thresholds["C1_paired_hauls"]:
        fails.append(f"C1 paired hauls {row['n_paired_hauls']} < {thresholds['C1_paired_hauls']}")
    if row["year_span"] < thresholds["C2_year_span"]:
        fails.append(f"C2 span {row['year_span']}y < {thresholds['C2_year_span']}y")
    if row["n_years_with_data"] < thresholds["C3_years_with_data"]:
        fails.append(f"C3 years with data {row['n_years_with_data']} "
                     f"< {thresholds['C3_years_with_data']}")
    # NOTE: swept area is NOT checked here in v2. The v1 check was a false
    # positive (it matched `Distance`). Swept-area derivability is gate 2 —
    # run check_hauls.py.
    return (len(fails) == 0, fails)


PRIORITY = ["cantabrian", "cantabrian_biscay", "iberian_atlantic_all",
            "mediterranean", "spanish_coast", "european_shelf"]


def cmd_report(args) -> None:
    path = OUT_DIR / "screening_raw.csv"
    if not path.exists():
        print("No screening_raw.csv — run `screen` first.")
        return
    df = pd.read_csv(path)

    rows = {}
    for region in sorted(df.region.unique()):
        rows[region] = score_region(df[df.region == region])
    for name, members in COMPOSITE_REGIONS.items():
        sub = df[df.region.isin(members)]
        if not sub.empty:
            rows[name] = score_region(sub)

    res = pd.DataFrame(rows).T
    res.index.name = "region"
    res = res.sort_values("score", ascending=False)
    res.to_csv(OUT_DIR / "region_scores.csv")

    lines = ["# Region screening results", ""]
    lines.append(f"Source: `{path}` — {len(df)} survey-year-quarters\n")
    lines.append("## Scores\n")
    lines.append(res.to_markdown())
    lines.append("\n## Threshold verdicts\n")
    lines.append("| Region | Strict | Relaxed | Failures (strict) |")
    lines.append("|---|---|---|---|")

    passing_strict, passing_relaxed = [], []
    for region, row in res.iterrows():
        d = row.to_dict()
        ok_s, fails_s = verdict(d, THRESHOLDS)
        ok_r, _ = verdict(d, RELAXED)
        if ok_s:
            passing_strict.append(region)
        if ok_r:
            passing_relaxed.append(region)
        lines.append(
            f"| {region} | {'PASS' if ok_s else 'fail'} | "
            f"{'PASS' if ok_r else 'fail'} | {'; '.join(fails_s) or '—'} |"
        )

    lines.append("\n## Recommendation\n")
    chosen = next((r for r in PRIORITY if r in passing_strict), None)
    if chosen:
        lines.append(f"**Primary region: `{chosen}`** — highest-priority region "
                     f"passing all strict thresholds.")
        second = next((r for r in PRIORITY
                       if r in passing_strict and r != chosen
                       and not _overlaps(r, chosen)), None)
        if second:
            lines.append(f"\n**Transferability test: `{second}`** — also passes "
                         f"strict thresholds and is spatially independent, so an "
                         f"out-of-region generalisation test is affordable.")
    else:
        chosen_r = next((r for r in PRIORITY if r in passing_relaxed), None)
        if chosen_r:
            lines.append(f"No region passes strict thresholds. Highest-priority "
                         f"region passing RELAXED thresholds: **`{chosen_r}`**.")
            lines.append("\nProceed with reduced ambition: shorter time window "
                         "or coarser spatial unit, documented as a constraint.")
        else:
            lines.append("**No region passes even relaxed thresholds.**\n")
            lines.append("Fall back to the grid-based design described in the "
                         "technical design document, and state the confounding "
                         "limitations prominently. Alternatively, widen the "
                         "survey set or the year range and re-run.")

    lines.append("\n## Follow-up questions this does NOT answer\n")
    lines.append("- Zero fraction per haul (needs haul-level litter joins, not counts)")
    lines.append("- Whether species-level catch is retrievable for the same hauls (getHLdata)")
    lines.append("- Licence terms for each survey series")
    lines.append("- Whether swept area is populated or merely present as a column")

    (OUT_DIR / "region_screening_report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nWrote {OUT_DIR/'region_screening_report.md'}")
    print(f"Wrote {OUT_DIR/'region_scores.csv'}")


def _overlaps(a: str, b: str) -> bool:
    ma = set(COMPOSITE_REGIONS.get(a, [a]))
    mb = set(COMPOSITE_REGIONS.get(b, [b]))
    return bool(ma & mb)


# --------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("probe", help="discover surveys and litter availability")
    pp.add_argument("--dump-schema", action="store_true",
                    help="print column names for each payload")
    pp.set_defaults(func=cmd_probe)

    pi = sub.add_parser("inspect", help="dump schemas for one survey-year-quarter")
    pi.add_argument("--survey", required=True)
    pi.add_argument("--year", type=int, required=True)
    pi.add_argument("--quarter", type=int, required=True)
    pi.set_defaults(func=cmd_inspect)

    ps = sub.add_parser("screen", help="full screening across regions")
    ps.add_argument("--start-year", type=int, default=2010)
    ps.add_argument("--end-year", type=int, default=2023)
    ps.add_argument("--only", nargs="*", help="restrict to these survey codes")
    ps.set_defaults(func=cmd_screen)

    pr = sub.add_parser("report", help="re-generate the report from cached results")
    pr.set_defaults(func=cmd_report)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
