"""Per-haul seafloor litter from the cached DATRAS litter records.

All analysis survey-years use one reference list, C-TS-REV (ICES vocabulary
code type 80201e20-...; raw list in data/raw/ices_vocab/C-TS-REV.json.gz).
Material groups are the first letter of PARAM: A plastic, B metal, C rubber,
D glass/ceramics, E natural products, F miscellaneous.

- Counts come from C-TS-REV rows only. RECO-LT / LT-TOT rows are
  "no litter found" records (0 items in 396 of 398), so a haul without
  C-TS-REV rows has zero litter.
- Weights are converted to grams (SP-NORTH reports kg/haul).
- Fishing-related plastic: A5, A6, A8, A16, the codes the list names as
  fishing gear. A7 (synthetic rope) is not labelled as fishing and stays
  in general plastic.

Densities use wing-swept area only (D6, D17): the measured W1 area for the
primary hauls, the imputed wing spread for the extended-only hauls (D14).
Densities are items per km2 of the same denominator for every column.

    PYTHONPATH=src python -m features.litter
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEAS = ROOT / "feasibility"
GATE3 = FEAS / "out" / "hauls_gate3.csv"
OUT = ROOT / "data" / "interim" / "litter_hauls.parquet"

GROUPS = {"A": "plastic", "B": "metal", "C": "rubber", "D": "glass",
          "E": "natural", "F": "misc"}
FISHING_PLASTIC = {"A5", "A6", "A8", "A16"}
TO_GRAMS = {"g/haul": 1.0, "kg/haul": 1000.0}


def _feasibility():
    sys.path.insert(0, str(FEAS))
    import check_hauls
    import screen_regions
    screen_regions.CACHE_DIR = FEAS / "cache"
    return screen_regions, check_hauls


def per_haul(lt: pd.DataFrame) -> pd.DataFrame:
    """Items and grams per haul by material group, from C-TS-REV rows."""
    lt = lt.copy()
    for c in ("LTREF", "PARAM", "UnitWgt"):
        lt[c] = lt[c].astype(str).str.strip()
    lt = lt[lt.LTREF == "C-TS-REV"]
    items = pd.to_numeric(lt.LT_Items, errors="coerce")
    lt["n_items"] = items.where(items >= 0)
    w = pd.to_numeric(lt.LT_Weight, errors="coerce")
    lt["grams"] = w.where(w >= 0) * lt.UnitWgt.map(TO_GRAMS)
    lt["group"] = lt.PARAM.str[0].map(GROUPS)
    lt["fishing_plastic"] = lt.PARAM.isin(FISHING_PLASTIC)

    by_group = lt.pivot_table(index="_key", columns="group", values="n_items",
                              aggfunc="sum", fill_value=0.0)
    by_group = by_group.reindex(columns=list(GROUPS.values()), fill_value=0.0)
    out = by_group.add_suffix("_items")
    out["litter_items"] = by_group.sum(axis=1)
    out["fishing_plastic_items"] = (lt[lt.fishing_plastic]
                                    .groupby("_key").n_items.sum())
    out["plastic_grams"] = lt[lt.group == "plastic"].groupby("_key").grams.sum(min_count=1)
    out["litter_grams"] = lt.groupby("_key").grams.sum(min_count=1)
    out["n_missing_items"] = lt.n_items.isna().groupby(lt._key).sum()
    return out.fillna({"fishing_plastic_items": 0.0, "n_missing_items": 0})


def main() -> None:
    sr, ch = _feasibility()
    g = pd.read_csv(GATE3, low_memory=False)
    g = g[g["_analysis_extended"].astype(bool)].set_index("_key")
    cells = sorted(set(zip(g.survey, g.year.astype(int), g.quarter.astype(int))))
    frames = []
    for s, y, q in cells:
        lt = sr.get_litter(s, y, q)
        lt["_key"] = ch.haul_key(lt)
        frames.append(lt[lt._key.isin(g.index)])
    h = per_haul(pd.concat(frames, ignore_index=True)).reindex(g.index)
    item_cols = [c for c in h.columns if c.endswith("_items")]
    h[item_cols] = h[item_cols].fillna(0.0)

    measured = g["_spread_tier"].eq("W1_wingspread")
    h["swept_area_km2"] = np.where(measured, g.swept_area_km2, g.swept_area_imputed_km2)
    h["swept_area_source"] = np.where(measured, "W1_measured", "W1_imputed")
    for c in ("plastic", "litter", "fishing_plastic"):
        h[f"{c}_density"] = h[f"{c}_items"] / h.swept_area_km2
    h["plastic_share"] = (h.plastic_items / h.litter_items).where(h.litter_items > 0)
    h = h.reset_index()
    h.to_parquet(OUT, index=False)

    print(f"{len(h):,} hauls -> {OUT.relative_to(ROOT)}")
    print("zero litter:", int((h.litter_items == 0).sum()),
          " zero plastic:", int((h.plastic_items == 0).sum()),
          " rows with missing item count:", int(h.n_missing_items.sum()))
    print(h[["litter_items", "plastic_items", "fishing_plastic_items",
             "plastic_density", "litter_density", "plastic_share",
             "swept_area_km2"]].describe().T[["mean", "50%", "max"]].round(3).to_string())
    diff = (h.set_index("_key").litter_items - g.litter_items).abs()
    print("hauls whose total differs from Gate 3:", int((diff > 0).sum()))


if __name__ == "__main__":
    main()
