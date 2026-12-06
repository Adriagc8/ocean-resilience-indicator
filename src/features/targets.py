"""Biological response variables per haul -> data/interim/targets.parquet

Taxonomic scope: fish only (Actinopteri, Elasmobranchii, Holocephali, Myxini,
Petromyzonti). Invertebrates are recorded inconsistently between the two
surveys (SP-NORTH ~3 crustacean taxa per haul and 12% of biomass, EVHOE 0.6
and 0.3%) and between years, so totals including them are not comparable.

- `fish_biomass_density`  kg per km2 of wing-swept area (primary target, D7)
- `fish_n_density`        individuals per km2
- `q0`, `q1`, `q2`        observed Hill numbers (richness, exp Shannon,
                          inverse Simpson); `shannon` = ln q1
- `pielou`                evenness
- `coverage`              sample coverage of the haul
- `q0_cov`                richness at sample coverage C_BASE = 0.99
                          (sensitivity variant; NaN where a haul cannot
                          reach it within twice its sample size)

Why q0_cov is not the headline condition metric: DATRAS numbers are raised
from subsamples, which inflates n and removes singletons, so coverage is
~0.999 for most hauls and rarefying to the minimum observed coverage
(0.905, set by EVHOE 2018 per-hour hauls whose halved counts are partly
rounding artefacts) discards half the species. Every haul is a fixed-effort
tow, and q1 and q2 depend only weakly on sample size (Chao et al. 2014), so
condition uses the observed Hill numbers and q0_cov enters the RQ6
sensitivity analysis.

    PYTHONPATH=src python -m features.targets
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from features.diversity import coverage, hill, pielou, richness_at_coverage

C_BASE = 0.99

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"
SPECIES = INTERIM / "catch_species.parquet"
TAXA = INTERIM / "taxa.csv"
LITTER = INTERIM / "litter_hauls.parquet"
OUT = INTERIM / "targets.parquet"


def main() -> None:
    taxa = pd.read_csv(TAXA)
    fish = set(taxa.loc[taxa.group == "fish", "aphia"])
    s = pd.read_parquet(SPECIES)
    s = s[s.aphia.isin(fish)]
    area = pd.read_parquet(LITTER, columns=["_key", "swept_area_km2"]).set_index("_key")

    rows = []
    for key, g in s.groupby("_key"):
        x = g.n.to_numpy()
        n_int = np.maximum(np.round(x[x > 0]), 1).sum()
        rows.append({
            "_key": key,
            "fish_biomass_kg": g.biomass_g.sum() / 1000.0,
            "fish_n": x.sum(),
            "q0": hill(x, 0), "q1": hill(x, 1), "q2": hill(x, 2),
            "pielou": pielou(x),
            "coverage": coverage(x),
            "coverage_2n": coverage(x, 2 * n_int),
        })
    t = pd.DataFrame(rows).set_index("_key").reindex(area.index)
    c_base = C_BASE
    q0c = {k: richness_at_coverage(g.n.to_numpy(), c_base) for k, g in s.groupby("_key")}
    t["q0_cov"] = pd.Series(q0c).reindex(t.index)
    t["shannon"] = np.log(t.q1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t["fish_biomass_density"] = t.fish_biomass_kg / area.swept_area_km2
        t["fish_n_density"] = t.fish_n / area.swept_area_km2
    t = t.reset_index()
    t.to_parquet(OUT, index=False)
    print(f"{len(t):,} hauls -> {OUT.relative_to(ROOT)};  q0_cov at coverage {c_base}: "
          f"{int(t.q0_cov.isna().sum())} hauls cannot reach it")
    print(t.drop(columns="_key").describe().T[["mean", "50%", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
