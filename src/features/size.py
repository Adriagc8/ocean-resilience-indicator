"""Size-based community indicators per haul for the external validation of
the ORI (H6; PREREGISTRATION C9).

    lfi        large fish indicator: share of fish biomass from individuals
               >= 40 cm, weights from W = a L^b (FishBase Bayesian a, b)
    mean_len   mean total length of the fish caught, cm
    mml        mean maximum length: species Lmax weighted by species biomass

Species-level fish taxa are matched to FishBase v25.04 (`estimate`:
MaxLengthTL, a, b) by scientific name; two synonyms are mapped by hand.
Length records above 1.1 x species Lmax are implausible (unit errors in the
DATRAS length codes, see data/DATRAS_SNAPSHOT.md) and dropped; the counts are
reported. Hauls with no usable length data get NaN for lfi and mean_len.

    data/interim/size_indicators.parquet
    data/interim/fishbase_traits.csv

    PYTHONPATH=src python -m features.size
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
I = ROOT / "data" / "interim"
FB = ROOT / "data" / "raw" / "fishbase" / "v25.04"

LARGE_CM = 40.0
LMAX_TOLERANCE = 1.1
# WoRMS name -> FishBase name
SYNONYMS = {"Phrynorhombus norvegicus": "Zeugopterus norvegicus",
            "Dipturus flossada": "Dipturus batis"}


def traits() -> pd.DataFrame:
    t = pd.read_csv(I / "taxa.csv")
    fish = t[(t.group == "fish") & t.species_level].copy()
    fish["fbname"] = fish.name.replace(SYNONYMS)
    s = pd.read_parquet(FB / "species.parquet", columns=["SpecCode", "Genus", "Species"])
    s["fbname"] = s.Genus + " " + s.Species
    e = pd.read_parquet(FB / "estimate.parquet", columns=["SpecCode", "MaxLengthTL", "a", "b"])
    out = fish.merge(s.merge(e, on="SpecCode"), on="fbname", how="left")
    return out[["aphia", "name", "fbname", "SpecCode", "MaxLengthTL", "a", "b"]]


def indicators(length: pd.DataFrame, species: pd.DataFrame, tr: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    tr = tr.dropna(subset=["MaxLengthTL", "a", "b"]).set_index("aphia")
    L = length[length.aphia.isin(tr.index)].copy()
    L["cm"] = L.length_mm / 10.0
    L = L.join(tr[["MaxLengthTL", "a", "b"]], on="aphia")
    bad = L.cm > LMAX_TOLERANCE * L.MaxLengthTL
    dropped = {"rows": int(bad.sum()), "individuals": float(L.n[bad].sum()),
               "share_individuals": float(L.n[bad].sum() / L.n.sum())}
    L = L[~bad]
    L["w"] = L.n * L.a * L.cm ** L.b
    g = L.groupby("_key")
    out = pd.DataFrame({
        "lfi": g.apply(lambda h: h.w[h.cm >= LARGE_CM].sum() / h.w.sum(), include_groups=False),
        "mean_len": g.apply(lambda h: np.average(h.cm, weights=h.n), include_groups=False),
    })
    S = species[species.aphia.isin(tr.index)].join(tr.MaxLengthTL, on="aphia")
    S = S[S.biomass_g > 0]
    out = out.join(S.groupby("_key").apply(
        lambda h: np.average(h.MaxLengthTL, weights=h.biomass_g), include_groups=False).rename("mml"),
        how="outer")
    return out.rename_axis("_key").reset_index(), dropped


def main() -> None:
    tr = traits()
    tr.to_csv(I / "fishbase_traits.csv", index=False)
    print(f"{tr.SpecCode.notna().sum()} / {len(tr)} species-level fish taxa matched to FishBase")
    out, dropped = indicators(pd.read_parquet(I / "catch_length.parquet"),
                              pd.read_parquet(I / "catch_species.parquet"), tr)
    out.to_parquet(I / "size_indicators.parquet", index=False)
    print(f"implausible lengths dropped: {dropped}")
    print(out.describe().round(3).to_string())


if __name__ == "__main__":
    main()
