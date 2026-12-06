"""Per-haul catch tables from the cached DATRAS HL records.

Two long tables, one row per (haul, taxon) and per (haul, taxon, length):

    data/interim/catch_species.parquet   n and biomass per haul
    data/interim/catch_length.parquet    n per haul by length class (mm)

Catch units are harmonised here, not downstream:

- DataType comes from the HH record. HL rows do not carry it, which is why
  the Gate 2/3 summaries left DataType C (per hour) unconverted. C rows are
  brought to per-haul values with HaulDur/60; R and S rows are already per
  haul.
- Numbers per category: TotalNo when recorded (it repeats on every length
  row, so it is taken once per category), otherwise the sum of
  HLNoAtLngt x SubFactor.
- Biomass: CatCatchWgt once per (haul, taxon, category), in grams.
- SpecVal 0 (invalid record) is dropped.
- Length classes are converted to mm: LngtCode '.' and '0' are already in
  mm, '1', '2' and '5' are in cm.

    PYTHONPATH=src python -m features.biology
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from normalisation.catch import per_haul_factor
from normalisation.swept_area import datras_missing_to_nan

ROOT = Path(__file__).resolve().parents[2]
FEAS = ROOT / "feasibility"
GATE3 = FEAS / "out" / "hauls_gate3.csv"
INTERIM = ROOT / "data" / "interim"
OUT_SPECIES = INTERIM / "catch_species.parquet"
OUT_LENGTH = INTERIM / "catch_length.parquet"

CM_CODES = {"1", "2", "5"}


def _feasibility():
    sys.path.insert(0, str(FEAS))
    import check_hauls
    import screen_regions
    screen_regions.CACHE_DIR = FEAS / "cache"
    return screen_regions, check_hauls


def length_mm(cls, code) -> pd.Series:
    """LngtClass in mm whatever the LngtCode."""
    v = datras_missing_to_nan(cls)
    c = pd.Series(code, index=v.index).astype(str).str.strip()
    return v.where(~c.isin(CM_CODES), v * 10.0)


def category_numbers(hl: pd.DataFrame) -> pd.DataFrame:
    """Numbers per (haul, taxon, category, sex) before the DataType factor."""
    keys = ["_key", "aphia", "CatIdentifier", "Sex"]
    tot = datras_missing_to_nan(hl["TotalNo"])
    at_len = datras_missing_to_nan(hl["HLNoAtLngt"]) * \
        datras_missing_to_nan(hl["SubFactor"]).fillna(1.0)
    d = hl[keys].assign(_tot=tot.values, _len=at_len.values)
    g = d.groupby(keys, dropna=False)
    out = g["_tot"].first().to_frame("total_no")
    out["sum_at_length"] = g["_len"].sum(min_count=1)
    out["n_raw"] = out.total_no.fillna(out.sum_at_length)
    return out.reset_index()


def build(hl: pd.DataFrame, hauls: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`hauls`: _key, DataType, HaulDur for the analysis hauls."""
    hl = hl.merge(hauls[["_key", "DataType", "HaulDur"]], on="_key",
                  how="inner", validate="m:1")
    specval = pd.to_numeric(hl["SpecVal"], errors="coerce")
    hl = hl[specval != 0].copy()
    hl["aphia"] = pd.to_numeric(hl["Valid_Aphia"], errors="coerce")
    hl = hl[hl.aphia.notna() & (hl.aphia > 0)]
    hl["aphia"] = hl.aphia.astype("int64")
    hl["CatIdentifier"] = hl["CatIdentifier"].astype(str).str.strip()
    hl["Sex"] = hl["Sex"].astype(str).str.strip()

    factor = per_haul_factor(hl["DataType"].values, hl["HaulDur"].values)
    factor.index = hl.index
    hl["_factor"] = factor

    per_haul = hl.groupby("_key")["_factor"].first()

    cat = category_numbers(hl)
    cat["n"] = cat.n_raw * cat._key.map(per_haul)
    n = cat.groupby(["_key", "aphia"])["n"].sum(min_count=1)

    w = hl.assign(_w=datras_missing_to_nan(hl["CatCatchWgt"]).values * hl._factor.values)
    w = w.drop_duplicates(subset=["_key", "aphia", "CatIdentifier"])
    biomass = w.groupby(["_key", "aphia"])["_w"].sum(min_count=1)

    species = pd.DataFrame({"n": n, "biomass_g": biomass}).reset_index()

    lm = length_mm(hl["LngtClass"], hl["LngtCode"])
    at_len = datras_missing_to_nan(hl["HLNoAtLngt"]) * \
        datras_missing_to_nan(hl["SubFactor"]).fillna(1.0) * hl._factor
    lt = hl.assign(length_mm=lm.values, n=at_len.values)
    lt = lt[lt.length_mm.notna() & lt.n.notna() & (lt.n > 0)]
    length = (lt.groupby(["_key", "aphia", "length_mm"])["n"].sum()
              .reset_index())
    return species, length


def load_hl(cells) -> pd.DataFrame:
    sr, ch = _feasibility()
    frames = []
    for s, y, q in cells:
        hl = sr.to_frame(sr.call("getHLdata", survey=s, year=y, quarter=q))
        if hl.empty:
            print(f"  ! no HL for {s} {y} Q{q}")
            continue
        hl["_key"] = ch.haul_key(hl)
        frames.append(hl)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    g = pd.read_csv(GATE3, low_memory=False)
    g = g[g["_analysis_extended"].astype(bool)]
    cells = sorted(set(zip(g.survey, g.year.astype(int), g.quarter.astype(int))))
    hl = load_hl(cells)
    species, length = build(hl, g)
    species.to_parquet(OUT_SPECIES, index=False)
    length.to_parquet(OUT_LENGTH, index=False)
    print(f"{species._key.nunique():,} hauls, {species.aphia.nunique():,} taxa, "
          f"{len(species):,} haul-taxon rows -> {OUT_SPECIES.relative_to(ROOT)}")
    print(f"{len(length):,} haul-taxon-length rows -> {OUT_LENGTH.relative_to(ROOT)}")
    missing = set(g._key) - set(species._key)
    print(f"analysis hauls without HL catch: {len(missing)}")


if __name__ == "__main__":
    main()
