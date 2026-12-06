"""Stations, station-level litter exposure and demersal-community targets
for the exploratory analyses (PREREGISTRATION E0-E2).

    station              E0: within each survey, hauls in order of year and
                         _key join the nearest station whose centre (first
                         haul) is within STATION_KM, else found a new one
    plastic_station      E1: mean log_plastic_density of the station's other
    nonplastic_station       hauls (leave-own-haul-out); NaN if none
    log_demersal_biomass_density
                         E2: log1p(kg km-2) of demersal fish
    shannon_demersal     E2: ln Hill q1 over demersal species; NaN if none

Demersal: species-level fish with FishBase DemersPelag in DEMERSAL_CLASSES,
minus SCHOOLING (schooling species fished as pelagic stocks).

    PYTHONPATH=src python -m explore.data
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from features.diversity import hill
from validation.variogram import projected_km

ROOT = Path(__file__).resolve().parents[2]
I = ROOT / "data" / "interim"
FB = ROOT / "data" / "raw" / "fishbase" / "v25.04"

STATION_KM = 3.0
DEMERSAL_CLASSES = {"demersal", "bathydemersal", "benthopelagic", "reef-associated"}
SCHOOLING = {"Capros aper", "Clupea harengus"}


def stations(d: pd.DataFrame) -> np.ndarray:
    x, y = projected_km(d.lat, d.lon)
    xy = np.column_stack([x, y])
    st = np.full(len(d), -1)
    nxt = 0
    for sv in sorted(d.survey.unique()):
        idx = np.flatnonzero(d.survey.to_numpy() == sv)
        idx = idx[np.lexsort((d._key.to_numpy()[idx], d.year.to_numpy()[idx]))]
        centres, ids = [], []
        for i in idx:
            if centres:
                dist = np.linalg.norm(np.asarray(centres) - xy[i], axis=1)
                j = int(np.argmin(dist))
                if dist[j] <= STATION_KM:
                    st[i] = ids[j]
                    continue
            centres.append(xy[i])
            ids.append(nxt)
            st[i] = nxt
            nxt += 1
    return st


def leave_one_out_mean(x: pd.Series, group: np.ndarray) -> pd.Series:
    g = x.groupby(group)
    s, n = g.transform("sum"), g.transform("count")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (s - x) / (n - 1)
    return out.where(n > 1)


def demersal_species() -> pd.DataFrame:
    tr = pd.read_csv(I / "fishbase_traits.csv")
    sp = pd.read_parquet(FB / "species.parquet", columns=["SpecCode", "DemersPelag"])
    tr = tr.merge(sp, on="SpecCode", how="left")
    keep = tr.DemersPelag.isin(DEMERSAL_CLASSES) & ~tr.name.isin(SCHOOLING)
    return tr.loc[keep, ["aphia", "name", "DemersPelag"]]


@lru_cache(maxsize=1)
def _catch() -> pd.DataFrame:
    s = pd.read_parquet(I / "catch_species.parquet")
    return s[s.aphia.isin(set(demersal_species().aphia))]


def demersal_targets(keys: pd.Series, swept_km2: pd.Series) -> pd.DataFrame:
    s = _catch()
    s = s[s._key.isin(set(keys))]
    kg = s.groupby("_key").biomass_g.sum().reindex(keys).fillna(0.0).to_numpy() / 1000.0
    q1 = s.groupby("_key").n.apply(lambda x: hill(x.to_numpy(), 1)).reindex(keys).to_numpy()
    return pd.DataFrame({"log_demersal_biomass_density": np.log1p(kg / swept_km2.to_numpy()),
                         "shannon_demersal": np.log(q1)}, index=keys.index)


def augment(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["station"] = stations(d)
    for c in ("plastic", "nonplastic"):
        d[f"{c}_station"] = leave_one_out_mean(d[f"log_{c}_density"], d.station.to_numpy())
    return d.join(demersal_targets(d._key, d.swept_area_km2))


def main() -> None:
    from models.design import load

    d = augment(load())
    n = d.groupby("station").agg(hauls=("_key", "size"), years=("year", "nunique"))
    print(f"stations {len(n)}; with >= 2 years {(n.years >= 2).sum()} ({d.station.map(n.years).ge(2).sum()} hauls); "
          f">= 3 hauls {(n.hauls >= 3).sum()} ({d.station.map(n.hauls).ge(3).sum()} hauls)")
    print(f"single-haul stations (no station exposure): {int(d.plastic_station.isna().sum())} hauls")
    sp = demersal_species()
    print(f"demersal species {len(sp)}; classes {sp.DemersPelag.value_counts().to_dict()}")
    print(d[["plastic_station", "nonplastic_station", "log_demersal_biomass_density",
             "shannon_demersal", "log_fish_biomass_density", "shannon"]].describe().round(3).to_string())
    print("hauls with no demersal fish:", int(d.shannon_demersal.isna().sum()))


if __name__ == "__main__":
    main()
