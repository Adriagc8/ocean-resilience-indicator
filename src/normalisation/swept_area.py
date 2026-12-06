"""Swept-area densities. Denominator must be declared and identical on both sides."""

from __future__ import annotations

import numpy as np
import pandas as pd

MISSING = -9


def datras_missing_to_nan(values) -> pd.Series:
    s = pd.Series(pd.to_numeric(values, errors="coerce"), dtype=float)
    return s.mask(s <= MISSING)


def swept_area_km2(spread_m, distance_m):
    """ICES: spread_m × distance_m / 1e6.

    `spread_m` is WingSpread (W1) or DoorSpread (W2) — never mix them in one
    density column (Gate 3 D17). Distance is tow length in metres, not an area.
    """
    spread = datras_missing_to_nan(spread_m)
    dist = datras_missing_to_nan(distance_m)
    area = spread * dist / 1e6
    return area.mask(area <= 0)


def density(count, effort, *, denominator: str) -> pd.Series:
    """count / effort. `denominator` is recorded so mixed-tier bugs cannot hide.

    D20: raw counts, raw biomass and raw abundance are never used as
    comparators or targets. Normalise by wing-swept area, door-swept area,
    or — within a single-gear survey — tow distance (metres → km).
    Zero or missing effort → NA, never inf.
    """
    if denominator not in {"wing", "door", "distance"}:
        raise ValueError(
            f"denominator must be 'wing', 'door' or 'distance', got {denominator!r}"
        )
    c = pd.Series(pd.to_numeric(count, errors="coerce"), dtype=float)
    e = pd.Series(pd.to_numeric(effort, errors="coerce"), dtype=float)
    if denominator == "distance":
        e = e / 1000.0  # metres → km
    out = c / e.replace(0, np.nan)
    out.attrs["denominator"] = denominator
    return out
