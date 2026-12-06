#!/usr/bin/env python3
"""
Gate 3 — exclusion audit, spread recovery, and dataset freeze
=============================================================

Gate 2 said PROCEED with 2,032 analysis-ready hauls (73.2% W1 clean).
Before freezing that set, three things must be settled.

WHY THIS MATTERS
----------------
The W1 exclusion is **not missing-at-random**. Gate 2 reported whole years
with ZERO clean hauls — SP-NORTH 2013, 2014, 2018 and EVHOE 2012, 2014.
That is a systematic, year-level pattern, almost certainly a change in what
each survey recorded or transmitted, not a random dropout.

Two consequences follow, and they pull in opposite directions:

  RISK        If the excluded years differ systematically in litter density,
              depth, latitude or community composition, then dropping 26.8%
              of hauls biases the analysis — and the bias would be invisible
              in every downstream metric. This must be TESTED, not assumed.

  OPPORTUNITY 574 hauls have DoorSpread but no WingSpread. The two are
              strongly related within a gear, so WingSpread can be imputed
              by regression. ICES does exactly this (per-country/year
              regression algorithms, WKSAE_algorithms.csv). If the missing
              years have DoorSpread, imputation RESTORES them and the
              temporal gaps close.

WHAT ELSE THIS CATCHES
----------------------
Two fields Gate 2 ignored that can corrupt results silently:

  HaulVal   Invalid hauls ('I') should never enter the analysis. Their
            presence likely explains part of SP-NORTH's lower species join
            rate (84.4% vs EVHOE's 96.7%).

  DataType  DATRAS records catch as R (raw by haul), S (subsampled) or
            C (CPUE per hour). If C is mixed with R/S, HL numbers mean
            DIFFERENT THINGS between hauls and summing them is meaningless.
            This is a silent, catastrophic error if unchecked.
            See https://www.ices.dk/data/Documents/DATRAS/DATRAS_dataproducts_units.pdf

USAGE
-----
    python gate3_audit.py --surveys SP-NORTH EVHOE --start-year 2012 --end-year 2022
    python gate3_audit.py --surveys SP-NORTH EVHOE --no-impute   # audit only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from screen_regions import OUT_DIR, get_hauls, get_quarters, get_years
from check_hauls import MISSING, haul_key, num

try:
    from scipy.stats import mannwhitneyu
    HAVE_SCIPY = True
except ImportError:                                     # pragma: no cover
    HAVE_SCIPY = False


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------

def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Non-parametric effect size in [-1, 1]. |d|: .15 small, .33 medium, .47 large."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    if HAVE_SCIPY:
        u = mannwhitneyu(a, b, alternative="two-sided").statistic
        return float(2.0 * u / (len(a) * len(b)) - 1.0)
    # rank-based fallback
    allv = np.concatenate([a, b])
    r = pd.Series(allv).rank().to_numpy()
    ra = r[:len(a)].sum()
    u = ra - len(a) * (len(a) + 1) / 2.0
    return float(2.0 * u / (len(a) * len(b)) - 1.0)


MIN_N = 30          # per-group minimum before an effect size is quotable


def _delta_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 400) -> tuple:
    """Bootstrap 95% CI for Cliff's delta. A wide CI means 'do not quote this'."""
    rng = np.random.default_rng(11)
    out = np.empty(n_boot)
    for i in range(n_boot):
        out[i] = cliffs_delta(rng.choice(a, len(a), replace=True),
                              rng.choice(b, len(b), replace=True))
    return (round(float(np.nanpercentile(out, 2.5)), 3),
            round(float(np.nanpercentile(out, 97.5)), 3))


def stratified_delta(df: pd.DataFrame, value: str, group: str, stratum: str,
                     min_per_stratum: int = 5, n_boot: int = 400) -> dict:
    """
    Cliff's delta pooled ACROSS strata while fully controlling for stratum.

    Why this exists: requiring >=20 hauls of each group per survey-year admits
    only 2 survey-years (264 hauls, 8.7% of the data). Every Tier A conclusion
    then rests on SP-NORTH 2012 and 2017 alone. Lowering the bar to >=5 per
    stratum and pooling the within-stratum deltas — weighted by n1*n2, the
    natural weighting for the U statistic, as in the van Elteren stratified
    rank test — uses far more of the data with year still fully controlled.

    Returns the pooled delta, a bootstrap CI resampled WITHIN strata, and the
    per-stratum breakdown so heterogeneity is visible rather than hidden.
    """
    parts, weights, detail = [], [], []
    for s, g in df.groupby(stratum):
        a = pd.to_numeric(g.loc[g[group], value], errors="coerce").dropna()
        b = pd.to_numeric(g.loc[~g[group], value], errors="coerce").dropna()
        if len(a) < min_per_stratum or len(b) < min_per_stratum:
            continue
        d = cliffs_delta(a.to_numpy(), b.to_numpy())
        if not np.isfinite(d):
            continue
        w = len(a) * len(b)
        parts.append(d)
        weights.append(w)
        detail.append({"stratum": str(s), "n_incl": len(a), "n_excl": len(b),
                       "delta": round(d, 3)})

    if not parts:
        return {"variable": value, "n_strata": 0, "delta": np.nan,
                "ci_low": np.nan, "ci_high": np.nan, "flag": "insufficient",
                "quotable": False, "detail": []}

    parts_a, w_a = np.array(parts), np.array(weights, dtype=float)
    pooled = float((parts_a * w_a).sum() / w_a.sum())

    rng = np.random.default_rng(23)
    boot = np.empty(n_boot)
    strata = [s for s, g in df.groupby(stratum)
              if len(pd.to_numeric(g.loc[g[group], value], errors="coerce").dropna()) >= min_per_stratum
              and len(pd.to_numeric(g.loc[~g[group], value], errors="coerce").dropna()) >= min_per_stratum]
    groups = {s: df[df[stratum] == s] for s in strata}
    for i in range(n_boot):
        ds, ws = [], []
        for s in strata:
            g = groups[s]
            a = pd.to_numeric(g.loc[g[group], value], errors="coerce").dropna().to_numpy()
            b = pd.to_numeric(g.loc[~g[group], value], errors="coerce").dropna().to_numpy()
            ra = rng.choice(a, len(a), replace=True)
            rb = rng.choice(b, len(b), replace=True)
            d = cliffs_delta(ra, rb)
            if np.isfinite(d):
                ds.append(d)
                ws.append(len(a) * len(b))
        boot[i] = (np.array(ds) @ np.array(ws, dtype=float) / sum(ws)) if ds else np.nan
    lo = round(float(np.nanpercentile(boot, 2.5)), 3)
    hi = round(float(np.nanpercentile(boot, 97.5)), 3)

    mag = abs(pooled)
    flag = ("negligible" if mag < 0.15 else "SMALL" if mag < 0.33
            else "MEDIUM" if mag < 0.47 else "LARGE")
    total_n = int(sum(d["n_incl"] + d["n_excl"] for d in detail))
    return {"variable": value, "n_strata": len(detail), "n_hauls": total_n,
            "delta": round(pooled, 3), "ci_low": lo, "ci_high": hi,
            "flag": flag, "quotable": not (lo <= 0 <= hi), "detail": detail}


def compare(group_a: pd.Series, group_b: pd.Series, label: str,
            min_n: int = MIN_N) -> dict:
    """
    Compare two groups with an effect size, a bootstrap CI, and a POWER GUARD.

    The guard matters. A Cliff's delta of 0.558 computed on n=83 vs n=24 is
    not a finding — its confidence interval spans most of the possible range.
    Without the guard such a number reads identically to a well-powered one
    in the output table, and gets quoted as if it were solid.
    """
    a = pd.to_numeric(group_a, errors="coerce").dropna()
    b = pd.to_numeric(group_b, errors="coerce").dropna()
    base = {"variable": label, "n_included": len(a), "n_excluded": len(b)}
    if len(a) < 3 or len(b) < 3:
        return {**base, "median_incl": np.nan, "median_excl": np.nan,
                "cliffs_delta": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "p_value": np.nan, "flag": "insufficient", "quotable": False}

    d = cliffs_delta(a.to_numpy(), b.to_numpy())
    p = (float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
         if HAVE_SCIPY else np.nan)
    lo, hi = _delta_ci(a.to_numpy(), b.to_numpy())

    mag = abs(d) if not np.isnan(d) else 0.0
    flag = ("negligible" if mag < 0.15 else "SMALL" if mag < 0.33
            else "MEDIUM" if mag < 0.47 else "LARGE")

    underpowered = min(len(a), len(b)) < min_n
    ci_spans_zero = (lo <= 0 <= hi)
    if underpowered:
        flag = f"{flag} (UNDERPOWERED n={min(len(a), len(b))})"
    quotable = (not underpowered) and (not ci_spans_zero or mag < 0.15)

    return {**base,
            "median_incl": round(float(a.median()), 4),
            "median_excl": round(float(b.median()), 4),
            "cliffs_delta": round(d, 3), "ci_low": lo, "ci_high": hi,
            "p_value": p, "flag": flag, "quotable": quotable}


# --------------------------------------------------------------------------
# spread imputation
# --------------------------------------------------------------------------

def fit_spread_model(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """
    Fit WingSpread ~ a + b*DoorSpread (+ c*log1p(Depth)) per (survey, gear),
    on hauls where BOTH spreads are observed. Falls back to a pooled
    per-survey model when a gear group is too small.

    Returns (models, diagnostics). Each model is evaluated by a 5-fold
    holdout so the reported R2 is out-of-sample, not the fit to its own data.
    """
    train = df[df.WingSpread.notna() & df.DoorSpread.notna()].copy()
    models, diag = {}, []

    def _fit(sub: pd.DataFrame, key: tuple, level: str):
        if len(sub) < 30:
            return
        X = np.column_stack([
            np.ones(len(sub)),
            sub.DoorSpread.to_numpy(float),
            np.log1p(sub.Depth.fillna(sub.Depth.median()).to_numpy(float)),
        ])
        y = sub.WingSpread.to_numpy(float)

        rng = np.random.default_rng(42)
        folds = rng.permutation(len(sub)) % 5
        preds = np.full(len(sub), np.nan)
        for f in range(5):
            tr, te = folds != f, folds == f
            if tr.sum() < 10 or te.sum() < 1:
                continue
            beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
            preds[te] = X[te] @ beta
        ok = ~np.isnan(preds)
        if ok.sum() < 10:
            return
        ss_res = float(((y[ok] - preds[ok]) ** 2).sum())
        ss_tot = float(((y[ok] - y[ok].mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        rmse = float(np.sqrt(ss_res / ok.sum()))

        beta_full, *_ = np.linalg.lstsq(X, y, rcond=None)
        models[key] = beta_full
        diag.append({"level": level, "key": "|".join(map(str, key)),
                     "n_train": len(sub), "cv_r2": round(r2, 3),
                     "cv_rmse_m": round(rmse, 3),
                     "mean_wingspread_m": round(float(y.mean()), 2)})

    for (s, g), sub in train.groupby(["survey", "Gear"], dropna=True):
        _fit(sub, (s, g), "survey|gear")
    for s, sub in train.groupby("survey"):
        _fit(sub, (s,), "survey")

    return models, pd.DataFrame(diag)


def apply_spread_model(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    out = df.copy()
    out["WingSpread_imputed"] = np.nan
    out["_impute_level"] = None

    need = out.WingSpread.isna() & out.DoorSpread.notna()
    for i in out.index[need]:
        row = out.loc[i]
        depth = row.Depth if pd.notna(row.Depth) else out.Depth.median()
        x = np.array([1.0, float(row.DoorSpread), float(np.log1p(max(depth, 0)))])
        for key, level in (((row.survey, row.Gear), "survey|gear"),
                           ((row.survey,), "survey")):
            if key in models:
                out.at[i, "WingSpread_imputed"] = float(x @ models[key])
                out.at[i, "_impute_level"] = level
                break
    return out


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--surveys", nargs="+", required=True)
    ap.add_argument("--start-year", type=int, default=2012)
    ap.add_argument("--end-year", type=int, default=2022)
    ap.add_argument("--no-impute", action="store_true")
    ap.add_argument("--min-r2", type=float, default=0.5,
                    help="per-group out-of-sample R2 required to impute (default 0.5)")
    ap.add_argument("--valid-codes", nargs="+", default=["V"],
                    help="HaulVal codes accepted into the analysis set. "
                         "Default V only. 'A' is undocumented in the public "
                         "DATRAS FAQ — confirm with DatrasAdministration@ices.dk "
                         "before including it.")
    ap.add_argument("--gate2-csv", default=str(OUT_DIR / "hauls_validated.csv"))
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)

    g2path = Path(args.gate2_csv)
    if not g2path.exists():
        print(f"Missing {g2path} — run check_hauls.py first.")
        return
    G2 = pd.read_csv(g2path)
    print(f"Gate 2 set: {len(G2):,} hauls\n")

    # ---- re-pull HH for the raw fields Gate 2 discarded (cached: fast) ----
    frames = []
    for s in args.surveys:
        for y in [y for y in get_years(s) if args.start_year <= y <= args.end_year]:
            for q in get_quarters(s, y):
                hh = get_hauls(s, y, q)
                if hh.empty:
                    continue
                k = haul_key(hh)
                if k is None:
                    continue
                keep = pd.DataFrame({"_key": k})
                keep["survey"] = s
                for c in ("Gear", "HaulVal", "DataType", "Country", "Ship"):
                    keep[c] = hh[c].astype(str).str.strip() if c in hh.columns else None
                for c in ("WingSpread", "DoorSpread", "Depth", "Distance", "HaulDur"):
                    keep[c] = num(hh, c if c in hh.columns else None)
                frames.append(keep)

    if not frames:
        print("No HH data retrieved.")
        return
    HH = pd.concat(frames, ignore_index=True).drop_duplicates("_key")
    D = G2.merge(HH, on="_key", how="left", suffixes=("", "_hh"))
    print(f"Merged raw HH fields onto {D._key.notna().sum():,} hauls\n")

    L = ["# Gate 3 — exclusion audit, spread recovery, dataset freeze", ""]
    L.append(f"Surveys: {', '.join(args.surveys)} · {args.start_year}–{args.end_year}")
    L.append(f"Hauls: **{len(D):,}**\n")

    # ================= 1. HaulVal / DataType =================
    L.append("## 1. Validity and catch-type checks\n")
    L.append("_Two fields Gate 2 ignored. Both corrupt results silently if wrong._\n")

    if D.HaulVal.notna().any():
        vc = D.HaulVal.value_counts(dropna=False)
        L.append("**HaulVal**\n")
        L.append(vc.to_frame("hauls").to_markdown())
        n_inv = int((D.HaulVal.astype(str).str.upper() != "V").sum())
        L.append(f"\nNon-valid hauls: **{n_inv:,}** ({100*n_inv/len(D):.1f}%) — "
                 f"{'exclude these' if n_inv else 'nothing to exclude'}.")
        if n_inv:
            L.append("\n> Likely explains part of the SP-NORTH species join gap "
                     "(84.4% vs EVHOE 96.7%): invalid hauls have no catch record.")
    else:
        L.append("**HaulVal** not present in payload — cannot filter invalid hauls. "
                 "Note as a limitation.")

    L.append("\n**DataType**\n")
    if D.DataType.notna().any():
        dt = D.DataType.value_counts(dropna=False)
        L.append(dt.to_frame("hauls").to_markdown())
        types = set(D.DataType.dropna().astype(str).str.upper().unique())
        if "C" in types and types & {"R", "S"}:
            L.append("\n> **WARNING — MIXED CATCH TYPES.** DataType 'C' is CPUE "
                     "per hour; 'R'/'S' are raw counts per haul. Summing them "
                     "together is meaningless. Either restrict to one type or "
                     "convert explicitly using HaulDur before any aggregation.")
        else:
            L.append(f"\nSingle catch-type regime ({', '.join(sorted(types))}) — "
                     "abundance figures are comparable across hauls.")
    else:
        L.append("Not present in payload — verify manually before aggregating catch.")

    # ================= 2. Exclusion bias audit =================
    L.append("\n## 2. Is the W1 exclusion informative?\n")
    L.append("_Gate 2 reported whole years with zero clean hauls "
             "(SP-NORTH 2013/2014/2018, EVHOE 2012/2014). That is systematic, "
             "not random. If included and excluded hauls differ, dropping 26.8% "
             "biases everything downstream — invisibly._\n")

    D["_included"] = D["_sa_clean"].astype(bool)
    inc0, exc0 = D[D._included], D[~D._included]
    L.append(f"Included (W1): **{len(inc0):,}** · Excluded: **{len(exc0):,}** "
             f"({100*len(exc0)/len(D):.1f}%)\n")

    # ---- 2a. DENOMINATOR DIAGNOSTIC -------------------------------------
    # v3 used `swept_area_km2` for both groups. That column is TIER-DEPENDENT:
    # W1 hauls carry a WING-swept area, W2 hauls a DOOR-swept area, and door
    # spread is roughly 4x wider than wing spread. Dividing by different
    # denominators makes excluded hauls look ~4x cleaner no matter what the
    # litter actually is. Any "density bias" measured that way is measuring
    # the spread definition, not the litter.
    L.append("### 2a. Denominator diagnostic — read this before the tests\n")
    wing_med = float(D.loc[D.WingSpread.notna(), "WingSpread"].median() or np.nan)
    door_med = float(D.loc[D.DoorSpread.notna(), "DoorSpread"].median() or np.nan)
    if np.isfinite(wing_med) and np.isfinite(door_med) and wing_med > 0:
        spread_ratio = door_med / wing_med
        L.append(f"- Median WingSpread: **{wing_med:.1f} m** · "
                 f"Median DoorSpread: **{door_med:.1f} m** · "
                 f"ratio **{spread_ratio:.2f}×**")
        L.append(f"\n> A haul measured by door spread yields a density "
                 f"**{spread_ratio:.2f}× smaller** than the same haul measured by "
                 f"wing spread. If the observed included/excluded density gap is "
                 f"close to this ratio, the 'bias' is the denominator, not the data.")

    # ---- 2b. DENOMINATOR-FREE TESTS -------------------------------------
    L.append("\n### 2b. Denominator-free comparisons\n")
    L.append("_Raw counts and community metrics cannot be confounded by the "
             "spread field. These are the trustworthy tests._\n")

    tests = [compare(inc0[c], exc0[c], name) for c, name in [
        ("plastic_items", "Plastic items (raw count)"),
        ("litter_items", "Litter items (raw count)"),
        ("richness", "Species richness"),
        ("shannon", "Shannon diversity"),
        ("depth", "Depth (m)"),
        ("lat", "Latitude"),
        ("Distance", "Tow distance (m)"),
    ] if c in D.columns]
    T = pd.DataFrame(tests)
    L.append(T.to_markdown(index=False))
    T.to_csv(OUT_DIR / "gate3_exclusion_tests.csv", index=False)

    # ---- 2c. COMMON-DENOMINATOR DENSITY ---------------------------------
    L.append("\n### 2c. Density on a COMMON denominator\n")
    L.append("_Both groups divided by door-swept area, which most hauls carry. "
             "Same denominator on both sides, so the comparison is valid._\n")
    with np.errstate(divide="ignore", invalid="ignore"):
        sa_door = (D.DoorSpread * D.Distance / 1e6).replace(0, np.nan)
        D["_sa_door"] = sa_door          # kept: raw counts scale with area swept
        D["_dens_door"] = np.log1p(
            (D.plastic_items / sa_door).replace([np.inf, -np.inf], np.nan))

        # PER-DISTANCE normalisation. DoorSpread is missing in exactly the
        # excluded hauls we need, which starves the door-density test (n=24).
        # Distance is populated far more widely (n=55) and is the only
        # POWERED effort measure available. Within a single survey using a
        # single gear, spread is near-constant, so items-per-km-towed is
        # proportional to items-per-area — a valid density proxy with more
        # than twice the sample.
        km = (D.Distance / 1000.0).replace(0, np.nan)
        D["_dens_dist"] = np.log1p(
            (D.plastic_items / km).replace([np.inf, -np.inf], np.nan))
        # Biomass and abundance scale with area swept just as counts do.
        # Putting RAW biomass in the response tier repeats the exact error
        # that raw plastic counts made. Normalise both.
        if "biomass" in D.columns:
            D["_biomass_dist"] = np.log1p(
                (D.biomass / km).replace([np.inf, -np.inf], np.nan))
        if "abundance" in D.columns:
            D["_abund_dist"] = np.log1p(
                (D.abundance / km).replace([np.inf, -np.inf], np.nan))
        # tier-dependent version, kept only to demonstrate the artefact
        D["_dens_mixed"] = np.log1p(
            (D.plastic_items / D.swept_area_km2.replace(0, np.nan))
            .replace([np.inf, -np.inf], np.nan))

    both = D[D._dens_door.notna()]
    n_ok = len(both)
    L.append(f"Hauls with a door-swept area on both sides: **{n_ok:,}** "
             f"({100*n_ok/len(D):.1f}%)\n")
    if n_ok > 50:
        cmp_rows = [
            compare(both.loc[both._included, "_dens_door"],
                    both.loc[~both._included, "_dens_door"],
                    "log1p plastic density — COMMON denominator"),
            compare(D.loc[D._included, "_dens_mixed"],
                    D.loc[~D._included, "_dens_mixed"],
                    "log1p plastic density — mixed denominator (INVALID)"),
        ]
        C = pd.DataFrame(cmp_rows)
        L.append(C.to_markdown(index=False))
        C.to_csv(OUT_DIR / "gate3_density_denominator.csv", index=False)
        clean_d = C.iloc[0]["cliffs_delta"]
        dirty_d = C.iloc[1]["cliffs_delta"]
        L.append(f"\n> Mixed denominator: δ={dirty_d}. Common denominator: "
                 f"δ={clean_d}. If the effect collapses, the density 'bias' was "
                 f"an artefact of comparing wing-swept against door-swept areas — "
                 f"**not evidence that excluded hauls are cleaner.**")

    # ---- 2d. YEAR-MATCHED -----------------------------------------------
    L.append("\n### 2d. Year-matched comparison\n")
    L.append("_Exclusion is structured BY YEAR (whole years have zero W1 hauls), "
             "so ordinary between-group tests conflate an exclusion effect with "
             "ordinary between-year variation. Restricting to survey-years that "
             "contain both groups isolates the exclusion effect._\n")
    grp = D.groupby(["survey", "year"])["_included"]
    counts = grp.agg(["size", "sum"]).reset_index()
    counts["n_excl"] = counts["size"] - counts["sum"]
    mixed_years = counts[(counts["sum"] >= 20) & (counts["n_excl"] >= 20)]
    L.append(f"Survey-years with ≥20 hauls in BOTH groups: **{len(mixed_years)}**")
    if len(mixed_years):
        keys = set(zip(mixed_years.survey, mixed_years.year))
        M = D[[k in keys for k in zip(D.survey, D.year)]]
        mi, me = M[M._included], M[~M._included]
        ym = [compare(mi[c], me[c], name) for c, name in [
            # response side — biases the biological inference
            # response — richness and Shannon are effort-robust (richness
            # saturates, Shannon uses proportions). Biomass and abundance are
            # NOT: they scale with area swept exactly as raw counts do, so the
            # per-distance versions are the ones that belong in the verdict.
            ("richness", "RESPONSE · Species richness"),
            ("shannon", "RESPONSE · Shannon diversity"),
            ("_biomass_dist", "RESPONSE · Biomass per km towed"),
            ("_abund_dist", "RESPONSE · Abundance per km towed"),
            ("biomass", "context · Biomass (raw, effort-confounded)"),
            # pressure side — changes the range the model is fitted over
            ("_dens_dist", "PRESSURE · Plastic per km towed"),
            ("_dens_door", "PRESSURE · Plastic density (door area)"),
            ("plastic_items", "context · Plastic items (raw, effort-confounded)"),
            # effort side — the mechanical explanation for any raw-count gap
            ("Distance", "EFFORT · Tow distance (m)"),
            ("_sa_door", "EFFORT · Door-swept area (km²)"),
        ] if c in M.columns]
        Y = pd.DataFrame(ym)
        L.append(f" · {len(M):,} hauls · years "
                 f"{', '.join(f'{s} {int(y)}' for s, y in sorted(keys))}\n")
        L.append(Y.to_markdown(index=False))
        Y.to_csv(OUT_DIR / "gate3_exclusion_year_matched.csv", index=False)

        # --- the decisive diagnostic: counts vs density in the SAME hauls ---
        def _get(v):
            r = Y[Y.variable.str.contains(v, regex=False)]
            return r.iloc[0] if len(r) else None

        # THREE-STATE, not two. v5 treated UNDERPOWERED as "does not differ",
        # which is absence of evidence used as evidence of absence — it fired
        # the EFFORT conclusion off a test with n=24 that could not have
        # detected anything. A test can differ, not differ, or be unable to tell.
        def state(row) -> str:
            if row is None or not np.isfinite(row.get("cliffs_delta", np.nan)):
                return "unknown"
            if not bool(row.quotable):
                return "unknown"        # underpowered or CI spans zero
            return "same" if str(row.flag).startswith("negligible") else "differs"

        cnt = _get("Plastic items (raw")
        den_dist = _get("Plastic per km towed")
        den_door = _get("Plastic density (door area)")
        dist = _get("Tow distance")
        area = _get("Door-swept area")

        L.append("\n#### Is the raw-count gap litter, or effort?\n")
        L.append("_Raw counts are free of the tier-dependent denominator but NOT "
                 "free of effort: a haul sweeping more seabed catches more items "
                 "at identical concentration. Three outcomes are possible, and "
                 "**'cannot tell' is one of them** — an underpowered test is not "
                 "a negative result._\n")
        for nm, r in [("Plastic items (raw)", cnt),
                      ("Plastic per km towed", den_dist),
                      ("Plastic density (door area)", den_door),
                      ("Tow distance", dist),
                      ("Door-swept area", area)]:
            if r is not None:
                L.append(f"- {nm}: δ={r.cliffs_delta} "
                         f"[{r.ci_low}, {r.ci_high}] — {r.flag} → **{state(r)}**")

        s_cnt = state(cnt)
        # Prefer the per-distance density: same normalisation logic, far more
        # hauls, and distance is the only powered effort measure available.
        s_den = state(den_dist) if state(den_dist) != "unknown" else state(den_door)
        s_eff = state(dist) if state(dist) != "unknown" else state(area)

        if s_cnt == "differs" and s_den == "same" and s_eff == "differs":
            L.append("\n> **EFFORT.** Counts differ, concentration does not, and "
                     "effort does. The gap is area swept, not litter. Model on "
                     "density, never on raw counts.")
        elif s_cnt == "differs" and s_den == "differs":
            L.append("\n> **REAL PRESSURE DIFFERENCE.** Concentration differs too, "
                     "so this is not mechanical. The analysis set is enriched at "
                     "one end of the pressure range — a representativeness issue; "
                     "see the verdict.")
        elif s_cnt == "differs" and s_den == "same" and s_eff == "same":
            L.append("\n> **UNRESOLVED — and worth stating plainly.** Counts differ "
                     "but neither concentration nor effort does. With this sample "
                     "the three measures are mutually inconsistent, which usually "
                     "means the count test is picking up something the density "
                     "test lacks the power to confirm. Treat as open.")
        elif s_cnt == "differs" and s_den == "unknown":
            L.append("\n> **CANNOT DISTINGUISH — no conclusion drawn.** Counts "
                     "differ (quotable), but every concentration test is "
                     "underpowered, so the effort explanation can be neither "
                     "confirmed nor ruled out. **This is not evidence of effort "
                     "and not evidence of pressure bias.** Report the count "
                     "difference as an open question, model on density "
                     "regardless, and note the limitation.")
        elif s_cnt != "differs":
            L.append("\n> No quotable count difference — nothing to explain.")
    else:
        L.append("\n> No survey-year has enough of both groups — exclusion is "
                 "almost perfectly year-structured. The exclusion effect and the "
                 "year effect are then **not separable**, which is itself the "
                 "finding to report: include year as a covariate and do not claim "
                 "the exclusion is unbiased.")

    # ---- 2e. STRATIFIED ACROSS ALL SURVEY-YEARS -------------------------
    L.append("\n### 2e. Stratified across ALL survey-years\n")
    L.append("_The ≥20-per-group rule admits only a handful of survey-years, so "
             "every Tier A conclusion rests on that narrow window. This pools "
             "within-stratum effects across **every** survey-year with ≥5 per "
             "group, weighted by n₁·n₂ (van Elteren stratified rank logic). "
             "Year stays fully controlled, but far more of the data is used — "
             "and the per-stratum breakdown makes heterogeneity visible._\n")

    D["_sy"] = D.survey.astype(str) + " " + D.year.astype(int).astype(str)
    strat_vars = [(c, n) for c, n in [
        ("richness", "RESPONSE · Species richness"),
        ("shannon", "RESPONSE · Shannon diversity"),
        ("_biomass_dist", "RESPONSE · Biomass per km"),
        ("_abund_dist", "RESPONSE · Abundance per km"),
        ("_dens_dist", "PRESSURE · Plastic per km"),
        ("Distance", "EFFORT · Tow distance"),
    ] if c in D.columns]

    strows = []
    details = {}
    for col, name in strat_vars:
        r = stratified_delta(D, col, "_included", "_sy")
        details[name] = r.pop("detail")
        r["variable"] = name
        strows.append(r)
    if strows:
        SD = pd.DataFrame(strows)[["variable", "n_strata", "n_hauls", "delta",
                                   "ci_low", "ci_high", "flag", "quotable"]]
        L.append(SD.to_markdown(index=False))
        SD.to_csv(OUT_DIR / "gate3_stratified.csv", index=False)

        L.append("\n**Per-survey-year breakdown** (heterogeneity check)\n")
        rows = [{**d, "variable": k} for k, v in details.items() for d in v]
        if rows:
            B = pd.DataFrame(rows)
            L.append(B.pivot_table(index="stratum", columns="variable",
                                   values="delta").round(3).to_markdown())
            B.to_csv(OUT_DIR / "gate3_stratified_detail.csv", index=False)
            L.append("\n_A pooled effect driven by one stratum while the others "
                     "sit near zero is a stratum-specific quirk, not a general "
                     "exclusion effect. Check the columns for sign consistency._")

        L.append("\n> **This table supersedes the ≥20 year-matched table** where "
                 "the two disagree: it controls year equally well and uses "
                 "substantially more data. Where they agree, the finding is "
                 "robust to how the window was drawn.")

    # --- stratified by survey: is a pooled difference real, or composition? ---
    L.append("\n### Same tests, stratified by survey\n")
    L.append("_A pooled difference can be an artefact of survey composition. "
             "EVHOE has a higher W1 rate than SP-NORTH, so the W1 set is "
             "enriched in EVHOE — and since the surveys sit at different "
             "latitudes, that alone shifts the pooled latitude. If a difference "
             "vanishes within each survey, it is composition, not a spatial "
             "gradient, and the fix is stratification rather than exclusion._\n")
    strat_rows = []
    for s, g in D.groupby("survey"):
        gi, ge = g[g._included], g[~g._included]
        for c, name in [("depth", "Depth (m)"), ("lat", "Latitude"),
                        ("plastic_items", "Plastic items (raw)"),
                        ("_dens_door", "Plastic density (common denom.)"),
                        ("richness", "Species richness")]:
            if c in g.columns:
                row = compare(gi[c], ge[c], name)
                row["survey"] = s
                strat_rows.append(row)
    if strat_rows:
        S = pd.DataFrame(strat_rows)[
            ["survey", "variable", "n_included", "n_excluded",
             "median_incl", "median_excl", "cliffs_delta",
             "ci_low", "ci_high", "flag", "quotable"]]
        L.append(S.to_markdown(index=False))
        S.to_csv(OUT_DIR / "gate3_exclusion_tests_by_survey.csv", index=False)

        pooled_flagged = set(T.loc[~T.flag.str.startswith("negligible")
                                   & T.quotable, "variable"])
        strat_flagged = set(S.loc[~S.flag.str.startswith("negligible")
                                  & S.quotable, "variable"])
        composition_only = pooled_flagged - strat_flagged
        if composition_only:
            L.append(f"\n> **{', '.join(sorted(composition_only))}**: flagged "
                     "pooled but negligible within every survey → **composition "
                     "artefact**, not real bias. Mitigation: survey as a "
                     "covariate, spatial CV folds stratified by survey, headline "
                     "results confirmed within each survey. No exclusion needed.")
        if strat_flagged:
            L.append(f"\n> **{', '.join(sorted(strat_flagged))}**: still flagged "
                     "within survey. Carry to §2d — only the year-matched test "
                     "can tell a real difference from between-year variation.")

    # ---- VERDICT, from an explicit evidence hierarchy --------------------
    L.append("\n### Verdict on the exclusion\n")
    L.append("_Not all tests carry equal weight. The verdict is computed from "
             "the trustworthy ones only._\n")
    L.append("| Tier | Evidence | Weight |")
    L.append("|---|---|---|")
    L.append("| **A** | Year-matched, adequately powered | Decisive — controls year AND denominator |")
    L.append("| **B** | Denominator-free (raw counts, richness, Shannon) | Strong |")
    L.append("| **C** | Common-denominator density | Supporting |")
    L.append("| — | Mixed-denominator density | **Excluded — invalid by construction** |")
    L.append("| — | Any comparison with n < 30 per group | **Excluded — underpowered** |")

    tierA = locals().get("Y")
    tierB_bad = T[~T.flag.str.startswith("negligible") & T.quotable
                  & T.variable.isin(["Plastic items (raw count)",
                                     "Litter items (raw count)",
                                     "Species richness", "Shannon diversity"])]
    verdict_lines = []
    response_bad = False
    if tierA is not None and len(tierA):
        bad_A = tierA[~tierA.flag.str.startswith("negligible") & tierA.quotable]
        # RESPONSE-side and PRESSURE-side bias are different problems with
        # different consequences. Collapsing them into one verdict was wrong.
        bad_resp = bad_A[bad_A.variable.str.startswith("RESPONSE")]
        bad_press = bad_A[bad_A.variable.str.startswith("PRESSURE")]
        bad_eff = bad_A[bad_A.variable.str.startswith("EFFORT")]
        response_bad = not bad_resp.empty
        # `context ·` rows are effort-confounded by construction and are shown
        # for comparison only — they must never drive the verdict.
        n_unknown = int((~tierA.quotable).sum())
        if n_unknown:
            verdict_lines.append(
                f"**{n_unknown} Tier A test(s) underpowered.** These are "
                "'cannot tell', not 'no difference', and are excluded from the "
                "verdict in both directions. A clean verdict here means *no "
                "quotable difference was found*, not *no difference exists*.")

        if bad_A.empty:
            verdict_lines.append(
                "**Tier A (year-matched): all negligible.** Once year is "
                "controlled, no quotable difference survives.")
        if not bad_resp.empty:
            verdict_lines.append(
                f"**Tier A — RESPONSE side: {', '.join(bad_resp.variable)}.** "
                "The analysis set differs in the biological response itself. "
                "This threatens the validity of the biological inference and "
                "must be declared as a limitation.")
        if not bad_press.empty:
            verdict_lines.append(
                f"**Tier A — PRESSURE side: {', '.join(bad_press.variable)}.** "
                "The analysis set is enriched at one end of the pressure range. "
                "This is a REPRESENTATIVENESS issue, not a confounding one: it "
                "does not bias the fitted relationship, but it narrows where the "
                "model is observationally supported. Mitigation: report the "
                "pressure distribution of the analysis set against the full set, "
                "and mask predictions outside the training range using an "
                "area-of-applicability criterion (Meyer & Pebesma 2021).")
        if not bad_eff.empty:
            verdict_lines.append(
                f"**Tier A — EFFORT side: {', '.join(bad_eff.variable)}.** "
                "Included hauls swept a different area. Any raw-count difference "
                "is mechanical. Model on density, never on raw counts.")
    if tierB_bad.empty:
        verdict_lines.append(
            "**Tier B (denominator-free): all negligible.** Raw counts and "
            "community metrics show no quotable difference.")
    else:
        verdict_lines.append(
            f"**Tier B: {', '.join(tierB_bad.variable)} differ.** Denominator-free, "
            "so this cannot be a spread artefact.")

    L.append("\n" + "\n\n".join(f"> {v}" for v in verdict_lines))

    if not response_bad and tierB_bad.empty:
        L.append("\n> **CONCLUSION — exclusion is benign for the biological "
                 "inference.** No quotable response-side difference survives "
                 "year matching. Any pressure-side or effort-side difference is "
                 "handled by modelling density (not counts) and by masking "
                 "predictions outside the supported pressure range — neither "
                 "invalidates the analysis set.")
    else:
        L.append("\n> **CONCLUSION — exclusion is informative on the RESPONSE "
                 "side.** Declare it as a limitation and run the "
                 "primary/extended sensitivity analysis.")

    if tierA is not None and len(tierA):
        L.append("\n> **Caveat on separability.** If only a handful of "
                 "survey-years contain both groups, exclusion and year effects "
                 "are weakly separable. Include year as a covariate and do not "
                 "claim the exclusion is unbiased with respect to community "
                 "composition — say the data cannot distinguish the two.")

    L.append("\n### Year-level availability\n")
    if {"survey", "year"} <= set(D.columns):
        piv = (D.groupby(["survey", "year"])["_included"]
               .agg(["size", "sum"]).reset_index())
        piv["pct_clean"] = (100 * piv["sum"] / piv["size"]).round(1)
        L.append(piv.pivot(index="year", columns="survey", values="pct_clean")
                 .fillna(0).to_markdown())
        L.append("\n_Percentage of hauls with clean W1 swept area, per survey-year. "
                 "Zero rows are the systematic gaps._")

    # ================= 3. Spread recovery =================
    L.append("\n## 3. Recovering DoorSpread-only hauls\n")
    if args.no_impute:
        L.append("_Skipped (`--no-impute`)._")
    else:
        L.append("_WingSpread and DoorSpread are strongly related within a gear. "
                 "ICES itself derives spread by regression (per-country/year "
                 "algorithms). Fitting WingSpread ~ DoorSpread + log(Depth) on "
                 "hauls where both exist lets the DoorSpread-only hauls be "
                 "recovered — with an out-of-sample R² to justify it._\n")

        models, mdiag = fit_spread_model(D)
        if mdiag.empty:
            L.append("No group had ≥30 hauls with both spreads — imputation not possible.")
        else:
            L.append("**Model performance (5-fold out-of-sample)**\n")
            L.append(mdiag.sort_values("cv_r2", ascending=False).to_markdown(index=False))
            mdiag.to_csv(OUT_DIR / "gate3_spread_models.csv", index=False)

            # v3 FIX: the R2 gate is applied PER GROUP, not to the global best.
            # v2 compared only mdiag.cv_r2.max() against the threshold and then
            # imputed with EVERY model — so a group with R2=0.25 was imputed on
            # the strength of an unrelated group scoring 0.81.
            keep, dropped = {}, []
            for _, r in mdiag.iterrows():
                key = tuple(r["key"].split("|"))
                if key not in models:
                    continue
                if r["cv_r2"] >= args.min_r2:
                    keep[key] = models[key]
                else:
                    dropped.append((r["key"], r["cv_r2"]))

            L.append(f"\n**Per-group R² gate (threshold {args.min_r2}):**\n")
            L.append(f"- Accepted: {len(keep)} model(s)")
            if dropped:
                L.append(f"- **Rejected: {len(dropped)}** — "
                         + ", ".join(f"`{k}` (R²={v:.3f})" for k, v in dropped))
                L.append("\n> Hauls in rejected groups are NOT imputed. They stay "
                         "excluded and are reported as such.")

            if not keep:
                L.append("\n> No group meets the threshold — imputation abandoned. "
                         "Stay with the W1-only set and report the exclusion as "
                         "a limitation.")
            else:
                D = apply_spread_model(D, keep)
                rec = D.WingSpread_imputed.notna() & ~D._included
                D["swept_area_imputed_km2"] = np.where(
                    rec, D.WingSpread_imputed * D.Distance / 1e6, np.nan)
                n_rec = int(rec.sum())
                L.append(f"\n**Hauls recovered: {n_rec:,}** "
                         f"→ analysis set {len(inc0):,} → **{len(inc0)+n_rec:,}** "
                         f"(+{100*n_rec/max(len(inc0),1):.1f}%)")

                if n_rec and {"survey", "year"} <= set(D.columns):
                    L.append("\n**Do the recovered hauls close the year gaps?**\n")
                    before = D.groupby(["survey", "year"])["_included"].sum()
                    after = D.assign(_ok=D._included | rec).groupby(
                        ["survey", "year"])["_ok"].sum()
                    cmp = pd.DataFrame({"W1_only": before, "with_imputed": after})
                    cmp["gap_closed"] = (cmp.W1_only == 0) & (cmp.with_imputed > 0)
                    L.append(cmp.reset_index().to_markdown(index=False))
                    closed = cmp.gap_closed.sum()
                    L.append(f"\n**Year gaps closed: {closed}**")
                    if closed:
                        L.append("\n> This restores temporal continuity, which "
                                 "matters for the temporal hold-out validation "
                                 "and for any trend analysis. Flag imputed hauls "
                                 "and run the headline models both ways.")
                    else:
                        L.append("\n> The gap years have no DoorSpread either — "
                                 "they are genuinely absent, not recoverable. "
                                 "Report them as missing.")

    # ================= 4. Freeze =================
    L.append("\n## 4. Frozen analysis set\n")
    D["_analysis_primary"] = D._included & D.has_litter & D.has_bio
    if "WingSpread_imputed" in D.columns:
        D["_analysis_extended"] = D._analysis_primary | (
            D.WingSpread_imputed.notna() & D.has_litter & D.has_bio)
    else:
        D["_analysis_extended"] = D._analysis_primary
    if D.HaulVal.notna().any():
        accept = [c.upper() for c in args.valid_codes]
        valid = D.HaulVal.astype(str).str.strip().str.upper().isin(accept)
        D["_analysis_primary"] &= valid
        D["_analysis_extended"] &= valid
        L.append(f"- HaulVal codes accepted: {', '.join(accept)}")
        for code, n in D.HaulVal.astype(str).str.strip().str.upper().value_counts().items():
            if code not in accept:
                L.append(f"  - excluded `{code}`: {n:,} hauls")

    # DataType provenance — richness and Shannon are unit-invariant, abundance
    # and biomass are not.
    if D.DataType.notna().any():
        n_c = int((D.DataType.astype(str).str.upper() == "C").sum())
        if n_c:
            L.append(f"\n- **DataType C hauls: {n_c:,}** — converted to per-haul "
                     "counts via HaulDur/60 in `check_hauls.py` (inverse of the "
                     "ICES per-hour step). Richness and Shannon are unaffected by "
                     "DataType; **abundance and biomass depend on this conversion**. "
                     "Run the abundance/biomass models with and without these hauls "
                     "as a sensitivity check.")

    L.append(f"- **Primary set** (W1 + litter + species + valid): "
             f"**{int(D._analysis_primary.sum()):,}** hauls")
    L.append(f"- **Extended set** (primary + imputed spread): "
             f"**{int(D._analysis_extended.sum()):,}** hauls")
    L.append("\nRecommendation: run headline results on the **primary** set; "
             "use the **extended** set as a sensitivity analysis. If they agree, "
             "that is itself evidence the exclusion did not bias anything.")

    D.to_csv(OUT_DIR / "hauls_gate3.csv", index=False)
    (OUT_DIR / "gate3_report.md").write_text("\n".join(L))
    print("\n".join(L))
    print(f"\nWrote {OUT_DIR/'gate3_report.md'} and hauls_gate3.csv")


if __name__ == "__main__":
    main()
