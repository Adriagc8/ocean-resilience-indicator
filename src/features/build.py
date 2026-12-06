"""Merge, document and freeze the modelling dataset (P2).

    data/processed/dataset_v1.parquet          one row per analysis haul
    data/processed/dataset_v1_dictionary.csv   every column: block, unit, source
    data/processed/dataset_v1_correlation.csv  Spearman matrix, model features
    data/processed/dataset_v1.sha256           hash of the parquet file
    data/processed/P2_dataset_report.md        exclusions, missing data,
                                               collinearity, hash

Nothing is fitted here. Transformations are fixed (log1p of densities and
effort hours) and recorded in the dictionary; missing values are reported,
not imputed, except recorded depth, which falls back to EMODnet depth
(flagged).

    PYTHONPATH=src python -m features.build
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
I = ROOT / "data" / "interim"
P = ROOT / "data" / "processed"
GATE3 = ROOT / "feasibility" / "out" / "hauls_gate3.csv"
VERSION = "v1"

# name: (block, unit, source, description)
# Blocks follow the nested ablation A0-A4; "design" enters every model
# (D13 survey, D18 year); "target" and "id"/"flag" never enter as predictors.
MODEL = {
    "survey": ("design", "-", "DATRAS HH", "Survey (SP-NORTH, EVHOE); also fixes the gear"),
    "year": ("design", "year", "DATRAS HH", "Survey year"),
    "depth_m": ("A0_geography", "m", "DATRAS HH / EMODnet", "Haul depth; EMODnet where not recorded"),
    "dist_coast_km": ("A0_geography", "km", "Natural Earth", "Distance to coastline"),
    "temp_bottom_anom": ("A1_ocean", "degC", "CMEMS IBI PHY", "Bottom temperature anomaly vs 2007-2022 monthly climatology"),
    "temp_bottom_mean12": ("A1_ocean", "degC", "CMEMS IBI PHY", "Mean bottom temperature, 12 months before the haul"),
    "sal_bottom": ("A1_ocean", "psu", "CMEMS IBI PHY", "Bottom salinity, haul month"),
    "o2_bottom": ("A1_ocean", "mmol m-3", "CMEMS IBI BGC", "Bottom dissolved oxygen, haul month"),
    "o2_bottom_mean12": ("A1_ocean", "mmol m-3", "CMEMS IBI BGC", "Mean bottom oxygen, 12 months before the haul"),
    "cur_bottom": ("A1_ocean", "m s-1", "CMEMS IBI PHY", "Bottom current speed, haul month"),
    "mld": ("A1_ocean", "m", "CMEMS IBI PHY", "Mixed layer depth, haul month"),
    "strat": ("A1_ocean", "degC", "CMEMS IBI PHY", "Stratification: surface minus bottom temperature"),
    "chl_surface_anom": ("A1_ocean", "mg m-3", "CMEMS IBI BGC", "Surface chlorophyll anomaly"),
    "chl_surface_mean6": ("A1_ocean", "mg m-3", "CMEMS IBI BGC", "Mean surface chlorophyll, 6 months before the haul"),
    "npp_mean12": ("A1_ocean", "mg C m-2 d-1", "CMEMS IBI BGC", "Mean net primary production 0-200 m, 12 months before"),
    "no3_bottom": ("A1_ocean", "mmol m-3", "CMEMS IBI BGC", "Bottom nitrate, haul month"),
    "ssh_anom": ("A1_ocean", "m", "CMEMS IBI PHY", "Sea surface height anomaly"),
    "log_plastic_density": ("A2_plastic", "log1p(items km-2)", "DATRAS litter", "Plastic items per km2 wing-swept area"),
    "log_nonplastic_density": ("A2_plastic", "log1p(items km-2)", "DATRAS litter", "Non-plastic litter items per km2 wing-swept area"),
    "log_trawl_h_3x3": ("A3_fishing", "log1p(h)", "GFW v5.0", "Trawler hours, mean of 3x3 0.1-deg cells, haul year"),
    "log_fish_h_cell": ("A3_fishing", "log1p(h)", "GFW v5.0", "All-gear fishing hours, haul cell, haul year"),
    "slope_deg": ("A4_context", "deg", "EMODnet DTM 2022", "Seabed slope within ~1 km"),
    "dist_river_mouth_km": ("A4_context", "km", "Natural Earth", "Distance to nearest major river mouth"),
    "temp_bottom_sd60": ("A4_context", "degC", "CMEMS IBI PHY", "SD of detrended bottom-temperature anomaly, 60 months before"),
    "temp_bottom_ac1_60": ("A4_context", "-", "CMEMS IBI PHY", "Lag-1 autocorrelation of the same, 60 months before"),
    "o2_bottom_sd60": ("A4_context", "mmol m-3", "CMEMS IBI BGC", "SD of detrended bottom-oxygen anomaly, 60 months before"),
    "o2_bottom_ac1_60": ("A4_context", "-", "CMEMS IBI BGC", "Lag-1 autocorrelation of the same, 60 months before"),
}
TARGETS = {
    "log_fish_biomass_density": ("target", "log1p(kg km-2)", "DATRAS HL", "Fish biomass per km2 wing-swept area (primary target, D7/D8)"),
    "shannon": ("target", "nats", "DATRAS HL", "Shannon diversity of fish (secondary target)"),
    "q0": ("target", "taxa", "DATRAS HL", "Fish richness (Hill q=0)"),
    "q1": ("target", "effective taxa", "DATRAS HL", "Hill q=1 (exp Shannon)"),
    "q2": ("target", "effective taxa", "DATRAS HL", "Hill q=2 (inverse Simpson)"),
    "pielou": ("target", "-", "DATRAS HL", "Pielou evenness"),
    "q0_cov": ("target", "taxa", "DATRAS HL", "Richness at sample coverage 0.99 (sensitivity variant)"),
    "log_fish_n_density": ("target", "log1p(ind km-2)", "DATRAS HL", "Fish individuals per km2 wing-swept area"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def load() -> pd.DataFrame:
    pts = pd.read_csv(I / "haul_points.csv")
    g = pd.read_csv(GATE3, low_memory=False)[["_key", "DataType", "HaulDur", "Gear"]]
    d = (pts.merge(g, on="_key", how="left", validate="1:1")
         .merge(pd.read_csv(I / "cmems_sites.csv")[["_key", "site", "offset_km", "time_offset_days",
                                                    "depth_offset_m", "model_depth_m"]], on="_key", validate="1:1")
         .merge(pd.read_csv(I / "emodnet_bathy.csv"), on="_key", validate="1:1")
         .merge(pd.read_csv(I / "coast_distances.csv"), on="_key", validate="1:1")
         .merge(pd.read_parquet(I / "env_features.parquet"), on="_key", validate="1:1")
         .merge(pd.read_parquet(I / "effort_features.parquet"), on="_key", validate="1:1")
         .merge(pd.read_parquet(I / "litter_hauls.parquet"), on="_key", validate="1:1")
         .merge(pd.read_parquet(I / "targets.parquet"), on="_key", validate="1:1"))
    return d


def derive(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["depth_source"] = np.where(d.depth_m.notna(), "recorded", "emodnet")
    d["depth_m"] = d.depth_m.fillna(d.emodnet_depth_m)
    d["nonplastic_items"] = d.litter_items - d.plastic_items
    with np.errstate(divide="ignore", invalid="ignore"):
        d["nonplastic_density"] = d.nonplastic_items / d.swept_area_km2
    for c in ("plastic_density", "nonplastic_density", "fishing_plastic_density",
              "fish_biomass_density", "fish_n_density"):
        d[f"log_{c}"] = np.log1p(d[c])
    d["log_trawl_h_3x3"] = np.log1p(d.trawl_h_3x3)
    d["log_fish_h_cell"] = np.log1p(d.fish_h_cell)
    d["datatype_c"] = d.DataType.astype(str).str.strip().str.upper().eq("C")
    d["depth_mismatch_50m"] = d.depth_offset_m.abs() > 50

    bad_area = ~(d.swept_area_km2 > 0)
    d["exclusion"] = np.where(bad_area, "wing spread recorded as 0 (no valid wing-swept area)", "")
    d["analysis_extended"] = ~bad_area
    d["analysis_primary"] = d.analysis_primary.astype(bool) & ~bad_area
    return d


def dictionary(cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        if c in MODEL:
            b, u, s, desc = MODEL[c]
            rows.append((c, b, u, s, desc, True))
        elif c in TARGETS:
            b, u, s, desc = TARGETS[c]
            rows.append((c, b, u, s, desc, False))
        else:
            rows.append((c, "auxiliary", "", "", "", False))
    return pd.DataFrame(rows, columns=["column", "block", "unit", "source",
                                       "description", "model_feature"])


def report(d: pd.DataFrame, corr: pd.DataFrame, digest: str, out: Path) -> None:
    ext, pri = d[d.analysis_extended], d[d.analysis_primary]
    feats = list(MODEL)
    L = [f"# P2 dataset report — dataset_{VERSION}", "",
         f"- File: `data/processed/dataset_{VERSION}.parquet`",
         f"- SHA-256: `{digest}`",
         f"- Rows: {len(d):,} hauls; extended set {len(ext):,}, primary set {len(pri):,}.",
         f"- Model features: {len(feats)} ({', '.join(f'{b}: {n}' for b, n in pd.Series([MODEL[f][0] for f in feats]).value_counts().sort_index().items())}).",
         "", "## Exclusions", ""]
    for reason, g in d[d.exclusion != ""].groupby("exclusion"):
        L.append(f"- {len(g)} hauls: {reason} ({', '.join(g._key.str.split('|').str[8] + ' ' + g.year.astype(str))}).")
    L += ["", "## Missing values before any imputation (extended set)", "",
          "| Column | missing |", "|---|---|"]
    na = ext[feats + list(TARGETS)].isna().sum()
    for c, n in na.items():
        if n:
            L.append(f"| `{c}` | {n} |")
    L += ["", f"Recorded depth replaced by EMODnet depth: {int((ext.depth_source == 'emodnet').sum())} hauls.",
          f"All other model features are complete. `q0_cov` is a sensitivity variant only.",
          "", "## Collinearity (Spearman, extended set)", "",
          "Pairs with |rho| >= 0.7:", ""]
    c = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
    for (a, b), r in c[c.abs() >= 0.7].sort_values(key=abs, ascending=False).items():
        L.append(f"- `{a}` – `{b}`: {r:+.2f}")
    L += ["", "## Flags carried for sensitivity analyses", "",
          f"- DataType C hauls (EVHOE 2018, D12): {int(ext.datatype_c.sum())}",
          f"- |model bottom level − recorded depth| > 50 m: {int(ext.depth_mismatch_50m.sum())}",
          f"- Wing spread imputed (extended-only, D14): {int((ext.swept_area_source == 'W1_imputed').sum())}",
          ""]
    out.write_text("\n".join(L) + "\n")


def main() -> None:
    P.mkdir(parents=True, exist_ok=True)
    d = derive(load())
    keep = (["_key", "survey", "year", "quarter", "date", "lat", "lon", "analysis_primary",
             "analysis_extended", "exclusion", "Gear", "datatype_c", "swept_area_km2",
             "swept_area_source", "coord_source", "depth_source", "site", "offset_km",
             "time_offset_days", "depth_offset_m", "depth_mismatch_50m", "emodnet_depth_m",
             "nearest_river", "plastic_items", "litter_items", "fishing_plastic_items",
             "log_fishing_plastic_density", "plastic_share", "fish_biomass_kg", "fish_n",
             "coverage"]
            + list(MODEL) + list(TARGETS))
    keep = list(dict.fromkeys(keep))
    d = d[keep].sort_values("_key").reset_index(drop=True)

    out = P / f"dataset_{VERSION}.parquet"
    d.to_parquet(out, index=False)
    digest = sha256(out)
    (P / f"dataset_{VERSION}.sha256").write_text(f"{digest}  dataset_{VERSION}.parquet\n")
    dictionary(list(d.columns)).to_csv(P / f"dataset_{VERSION}_dictionary.csv", index=False)

    ext = d[d.analysis_extended]
    num = [c for c in MODEL if c != "survey"]
    corr = ext[num].corr(method="spearman")
    corr.round(3).to_csv(P / f"dataset_{VERSION}_correlation.csv")
    report(d, corr, digest, P / "P2_dataset_report.md")
    print(f"{len(d):,} rows x {d.shape[1]} cols -> {out.relative_to(ROOT)}")
    print(f"sha256 {digest}")
    print((P / "P2_dataset_report.md").read_text())


if __name__ == "__main__":
    main()
