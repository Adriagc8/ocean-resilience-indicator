"""DATRAS HL aggregation: DataType C conversion, CatCatchWgt dedup, Shannon."""

from __future__ import annotations

import numpy as np
import pandas as pd

from normalisation.swept_area import datras_missing_to_nan

MISSING = -9


def per_haul_factor(data_type, haul_dur_min) -> pd.Series:
    """Scale HL numbers to per-haul counts.

    ICES DATRAS: R/S are per haul; C is already per hour.
    For swept-area densities we want per-haul, so C × HaulDur/60
    (inverse of the ICES CPUE-per-hour step).
    """
    dtype = pd.Series(data_type).astype(str).str.strip().str.upper()
    dur = datras_missing_to_nan(haul_dur_min)
    dur.index = dtype.index
    factor = pd.Series(1.0, index=dtype.index)
    is_c = dtype.eq("C") & dur.notna() & (dur > 0)
    factor.loc[is_c] = dur.loc[is_c] / 60.0
    return factor


def per_haul_count(n, data_type, haul_dur_min, subfactor=1.0) -> pd.Series:
    n = datras_missing_to_nan(n).fillna(0.0)
    sub = datras_missing_to_nan(subfactor).fillna(1.0)
    return n * sub * per_haul_factor(data_type, haul_dur_min)


def shannon_diversity(abundances) -> float:
    """Shannon entropy on positive abundances. Three equal species → ln(3)."""
    v = np.asarray(abundances, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size < 2:
        return 0.0
    p = v / v.sum()
    return float(-(p * np.log(p)).sum())


def biomass_from_category_rows(
    df: pd.DataFrame,
    *,
    key: str,
    species: str,
    category: str,
    weight: str,
    factor: pd.Series | None = None,
) -> pd.Series:
    """Sum CatCatchWgt once per (haul, species, category).

    The field repeats on every length class of that category. Summing the
    raw column multiplies catch by the number of length bins.
    """
    w = datras_missing_to_nan(df[weight])
    if factor is not None:
        w = w * factor.reindex(df.index).fillna(1.0)
    tmp = df.assign(_w=w).drop_duplicates(subset=[key, species, category])
    return tmp.groupby(key, dropna=True)["_w"].sum().rename("biomass")
