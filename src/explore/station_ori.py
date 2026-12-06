"""E5: the ORI at station level (PREREGISTRATION E5).

Stations (explore.data) with at least MIN_HAULS hauls inside the area of
applicability. Station ORI = median of its haul ORIs (W1-W5); size
indicators = station means. Reported: the H6 criteria (a)-(c) at station
level (bootstrap over stations), rank robustness of W1-W5 (min pairwise
Spearman rho), and test-retest reliability (Spearman rho between the station
ORI from even and from odd years, stations with hauls in both).

    reports/explore/E5_station_ori.csv, E5_retest.csv

    PYTHONPATH=src python -m explore.station_ori
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from models.cv import _data
from models.design import PRIMARY_TARGET
from ori.build import OUT as ORI
from ori.validate import INDICATORS, ROBUST_RHO, SCHEMES, SIZE, h6, robustness

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "explore"
MIN_HAULS = 3


def haul_frame() -> pd.DataFrame:
    d, _ = _data(PRIMARY_TARGET)
    o = pd.read_parquet(ORI)
    o = o[o.in_aoa].merge(d[["_key", "station"]], on="_key").merge(pd.read_parquet(SIZE), on="_key", how="left")
    return o[o.station.map(o.station.value_counts()) >= MIN_HAULS]


def station_frame(o: pd.DataFrame) -> pd.DataFrame:
    cols = [f"ori_{s}" for s in SCHEMES]
    s = o.groupby("station").agg({**{c: "median" for c in cols}, **{c: "mean" for c in INDICATORS},
                                  "survey": "first"})
    return s.assign(cell=s.index).reset_index()


def retest(o: pd.DataFrame) -> pd.DataFrame:
    half = np.where(o.year % 2 == 0, "even", "odd")
    m = o.assign(half=half).groupby(["station", "half"])[[f"ori_{s}" for s in SCHEMES]].median().unstack()
    m = m.dropna()
    return pd.DataFrame([{"scheme": s, "stations": len(m),
                          "rho": spearmanr(m[(f"ori_{s}", "even")], m[(f"ori_{s}", "odd")]).statistic}
                         for s in SCHEMES])


def main() -> None:
    o = haul_frame()
    s = station_frame(o)
    t, ok = h6(s.dropna(subset=list(INDICATORS)))
    rho, _ = robustness(s)
    rt = retest(o)
    REP.mkdir(parents=True, exist_ok=True)
    t.assign(stations=len(s), min_rho_weights=float(np.nanmin(rho.to_numpy())), h6=ok) \
        .to_csv(REP / "E5_station_ori.csv", index=False)
    rt.to_csv(REP / "E5_retest.csv", index=False)
    print(f"{len(s)} stations ({len(o)} hauls)")
    print(t[["indicator", "rho_W4", "rho_W1", "rho_W5", "p_W4_holm", "d_W5_lo", "d_W5_hi", "a", "b", "c"]]
          .round(3).to_string())
    print(f"H6 criteria at station level: {'met' if ok else 'not met'}; "
          f"min pairwise rho W1-W5 {np.nanmin(rho.to_numpy()):.2f} (threshold {ROBUST_RHO})")
    print(rho.round(2).to_string())
    print(rt.round(3).to_string())


if __name__ == "__main__":
    main()
