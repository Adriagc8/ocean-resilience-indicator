"""ORI-level sensitivity analyses (RQ6; PREREGISTRATION §9, C24-C27).

    csd        R recomputed for CSD window 36/60/84 months x detrending
               linear/gaussian/diff (C25); S, W4 and the AOA unchanged
    q0_cov     C with coverage-standardised richness added (C24)
    subsets    H6 without DataType C hauls and without depth-mismatch hauls (C27)
    strata     spatial proxy per survey x depth stratum (C26)

For every ORI variant: H6 (a)-(c), minimum pairwise rho of the W1-W5 cell
rankings (C19), rho of its W4 cell ranking with the primary one on the
common hauls, and the SP-NORTH trend of the yearly median ORI.

    reports/ori/RQ6_ori.md, reports/ori/rq6_ori.csv, reports/ori/rq6_strata.csv

    PYTHONPATH=src python -m ori.robustness
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from features.environment import SITES, anomaly, at_hauls, csd, wide
from models.design import PRIMARY_TARGET, load
from models.folds import SHELF_M
from ori.build import OUT as ORI, ori, recovery, scale, weights
from ori.validate import REP, ROBUST_RHO, SIZE, cell_of, h6, morans_i, robustness
from validation.variogram import projected_km

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = (36, 60, 84)
DETRENDS = ("linear", "gaussian", "diff")
MIN_STRATUM = 20


def r_variant(keys: pd.Series, window: int, detrend: str) -> pd.Series:
    sites = pd.read_csv(SITES)
    month = pd.to_datetime(sites.date).dt.to_period("M").dt.start_time
    cols = {}
    for v, series in (("temp_bottom", "thetao_bottom"), ("o2_bottom", "o2_bottom")):
        sd, ac = csd(anomaly(wide(series)), window, detrend)
        # named as the primary columns so that build.recovery applies unchanged
        cols[f"{v}_sd60"] = at_hauls(sd, month, sites.site)
        cols[f"{v}_ac1_60"] = at_hauls(ac, month, sites.site)
    return recovery(pd.DataFrame(cols, index=sites._key).reindex(keys))


def condition_q0(d: pd.DataFrame) -> pd.Series:
    c = pd.concat([scale(d[c]) for c in (PRIMARY_TARGET, "q0_cov", "q1", "q2")], axis=1).mean(1)
    return c.set_axis(d._key)


def with_components(base: pd.DataFrame, **comp: pd.Series) -> pd.DataFrame:
    """ORI of every scheme after replacing components; hauls with no ORI dropped."""
    o = base.copy()
    for k, v in comp.items():
        o[k] = o._key.map(v)
    o = o.dropna(subset=["C", "S", "R"])
    for name, w in weights(o[["C", "S", "R"]]).items():
        o[f"ori_{name}"] = ori(o[["C", "S", "R"]], w)
    return o


def summary(label: str, o: pd.DataFrame, base: pd.DataFrame) -> dict:
    t, ok = h6(o)
    rho, cells = robustness(o)
    common = o._key[o._key.isin(base._key)]
    ref = base[base._key.isin(common)].groupby("cell").ori_W4.median()
    rank = spearmanr(cells.ori_W4.reindex(ref.index), ref).statistic
    sn = o[o.survey == "SP-NORTH"].groupby("year").ori_W4.median()
    return {"variant": label, "hauls": len(o),
            **{f"rho_W4_{k}": v for k, v in zip(t.indicator, t.rho_W4)},
            "a": int(t.a.sum()), "b": int(t.b.sum()), "c": int(t.c.sum()), "h6": ok,
            "min_rho_weights": float(np.nanmin(rho.to_numpy())),
            "rho_rank_primary": float(rank),
            "sp_north_trend": float(spearmanr(sn.index, sn.to_numpy()).statistic)}


def strata_proxy(o: pd.DataFrame) -> pd.DataFrame:
    o = o.assign(stratum=np.where(o.depth_m >= SHELF_M, "slope", "shelf"))
    rows = []
    for (sv, st, yr), g in o.groupby(["survey", "stratum", "year"]):
        if len(g) < MIN_STRATUM:
            continue
        X = np.column_stack([np.ones(len(g)), np.log(g.depth_m)])
        beta, *_ = np.linalg.lstsq(X, g.C.to_numpy(), rcond=None)
        res = g.C.to_numpy() - X @ beta
        xy = np.column_stack(projected_km(g.lat, g.lon))
        rows.append({"survey": sv, "stratum": st, "year": yr, "hauls": len(g),
                     "moran_k8": morans_i(xy, res, 8), "residual_var": float(res.var())})
    return pd.DataFrame(rows)


def main() -> None:
    d = load()
    o_all = pd.read_parquet(ORI)
    o_all["cell"] = cell_of(o_all.lat, o_all.lon)
    o_all = o_all.merge(d[["_key", "q0_cov", "q1", "q2", PRIMARY_TARGET, "datatype_c",
                           "depth_mismatch_50m"]], on="_key")
    base = o_all[o_all.in_aoa].merge(pd.read_parquet(SIZE), on="_key", how="left").reset_index(drop=True)

    # variants are scaled over the whole primary set, as in ori.build
    c_q0 = condition_q0(o_all)
    rows = [summary("primary", base, base)]
    for w, dt in product(WINDOWS, DETRENDS):
        if (w, dt) == (60, "linear"):
            continue
        rows.append(summary(f"CSD {w} months, {dt}", with_components(base, R=r_variant(o_all._key, w, dt)), base))
        print(rows[-1]["variant"], flush=True)
    rows.append(summary("C with q0_cov", with_components(base, C=c_q0), base))
    rows.append(summary("without DataType C", base[~base.datatype_c], base))
    rows.append(summary("without depth mismatch", base[~base.depth_mismatch_50m], base))
    t = pd.DataFrame(rows)
    t.to_csv(REP / "rq6_ori.csv", index=False)

    sp = strata_proxy(base)
    sp.to_csv(REP / "rq6_strata.csv", index=False)
    sp_q0 = strata_proxy(with_components(base, C=c_q0))
    trend = lambda s: {k: (spearmanr(g.year, g.moran_k8).statistic, len(g))
                       for k, g in s.groupby(["survey", "stratum"])}
    tr, tr_q0 = trend(sp), trend(sp_q0)

    ind = [c for c in t.columns if c.startswith("rho_W4_")]
    L = ["# RQ6 — ORI-level sensitivity", "",
         "Rules: PREREGISTRATION §9, C24–C27. H6 criteria as in C9 (count of the three size indicators "
         "meeting each); rank robustness as in C19 (threshold "
         f"{ROBUST_RHO}); ρ with primary = Spearman ρ of the W4 cell ranking against the primary ranking "
         "on the same hauls.", "",
         "| Variant | hauls | " + " | ".join(f"ρ W4 {c[7:]}" for c in ind)
         + " | (a) | (b) | (c) | H6 | min ρ W1–W5 | ρ with primary | SP-NORTH trend |",
         "|---|---|" + "---|" * len(ind) + "---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {r.variant} | {r.hauls} | " + " | ".join(f"{r[c]:+.3f}" for c in ind)
                 + f" | {r.a} | {r.b} | {r.c} | {'supported' if r.h6 else 'not supported'} | "
                   f"{r.min_rho_weights:.2f} | {r.rho_rank_primary:.2f} | {r.sp_north_trend:+.2f} |")
    flips = t[t.h6 != t.h6.iloc[0]].variant.tolist()
    rank_low = t[t.rho_rank_primary < ROBUST_RHO].variant.tolist()
    L += ["", f"H6 verdict differs from the primary in: {', '.join(flips) or 'no variant'}. "
              f"W4 cell ranking below ρ {ROBUST_RHO} against the primary in: {', '.join(rank_low) or 'no variant'}.", "",
          "## Spatial proxy by survey × depth stratum (C26)", "",
          f"Moran's I (k = 8) of the condition residuals per stratum-year with at least {MIN_STRATUM} hauls; "
          "Spearman trend with year.", "",
          "| Survey | Stratum | years | trend (C primary) | trend (C with q0_cov) |", "|---|---|---|---|---|"]
    for k, (rho, n) in tr.items():
        L.append(f"| {k[0]} | {k[1]} | {n} | {rho:+.2f} | {tr_q0.get(k, (np.nan,))[0]:+.2f} |")
    (REP / "RQ6_ori.md").write_text("\n".join(L) + "\n")
    print(t.round(3).to_string())
    print(f"-> {(REP / 'RQ6_ori.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
