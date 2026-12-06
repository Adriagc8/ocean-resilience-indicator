"""E8: operational ORI variant at station scale (PREREGISTRATION E8).

    C_op  mean of scaled station means of demersal biomass and demersal
          Shannon (E2)
    S_op  1 - scaled |interventional SHAP gradient| of predicted demersal
          biomass to each admitted pressure, from the E4 station LightGBM A4
          models (refitted; the 5 models whose test fold holds the station),
          mean over admitted pressures (C4 rule on station-model ALE)
    R_op  station median of the haul R of ORI v1
    ORI-op = C^wC * S^wS * R^wR under W1, W4_op (station SHAP shares), W5

Checks: (v1) validity against the station size indicators, (v2) even/odd-year
test-retest, (v3) rank robustness of W1, W4_op and W5.

    reports/explore/E8_stations.csv, E8_validity.csv, E8_checks.json

    PYTHONPATH=src python -m explore.ori_op
"""

from __future__ import annotations

import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr

from explain.evaluate import MIN_AGREE, PRESSURES, component
from explain.run import N_BACKGROUND, ale
from explore.station_cv import MIN_HAULS, S_VARIANTS, station_frame, task_path
from models.cv import _data
from models.design import PRIMARY_TARGET
from models.estimators import make
from models.evaluate import holm
from models.folds import K_OUTER, SEEDS, spatial_folds
from ori.build import FLOOR, OUT as ORI_V1, W5, ori
from ori.validate import INDICATORS, SIZE

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "explore"
TGT = "log_demersal_biomass_density"
COND = [TGT, "shannon_demersal"]
COLS = S_VARIANTS["A4"]
STEP_SD = 0.25
ROBUST_RHO = 0.7
RETEST_RHO = 0.7
N_BOOT = 2000
DRIFT = 1e-6


def bounds(x) -> np.ndarray:
    return np.nanpercentile(np.asarray(x, float), [5, 95])


def scale(x, b, reverse: bool = False):
    u = (x - b[0]) / (b[1] - b[0])
    return ((1.0 - u) if reverse else u).clip(FLOOR, 1.0)


def features(s: pd.DataFrame) -> np.ndarray:
    return s[COLS].assign(survey=(s.survey == "EVHOE").astype(float)).to_numpy(float)


def hauls() -> pd.DataFrame:
    """Primary-set hauls of the E4 stations, with the ORI v1 R and a year half."""
    d, _ = _data(PRIMARY_TARGET)
    d = d[d.station.map(d.station.value_counts()) >= MIN_HAULS]
    r = pd.read_parquet(ORI_V1, columns=["_key", "R"])
    return d.merge(r, on="_key", how="left").assign(half=np.where(d.year % 2 == 0, "even", "odd"))


def halves(h: pd.DataFrame, s: pd.DataFrame) -> dict[str, pd.DataFrame]:
    num = [c for c in COLS if c != "survey"]
    out = {}
    for half, g in h.groupby("half"):
        m = g.groupby("station").agg({**{c: "mean" for c in num + COND}, "R": "median"})
        m = m.join(s.set_index("station")[["survey"]], how="inner")
        out[half] = m.reindex(s.station)                  # aligned with the station frame
    return out


def gradient(ex, X: np.ndarray, j: int, h: float) -> np.ndarray:
    up, dn = X.copy(), X.copy()
    up[:, j] += h
    dn[:, j] -= h
    return (ex.shap_values(up, check_additivity=False)[:, j]
            - ex.shap_values(dn, check_additivity=False)[:, j]) / (2 * h)


def run_fold(seed: int, fold: int, s: pd.DataFrame, half: dict[str, pd.DataFrame]) -> dict:
    import shap

    X, y = features(s), s[TGT].to_numpy()
    f = spatial_folds(s, K_OUTER, seed)
    tr, te = np.flatnonzero(f != fold), np.flatnonzero(f == fold)
    stored = pd.read_parquet(task_path(TGT, seed, fold, "A4", "lgbm"))
    est = make("lgbm", json.loads(stored.config.iloc[0]), seed).fit(X[tr], y[tr])
    drift = float(np.max(np.abs(est.predict(X[te]) - stored.pred.to_numpy())))
    if drift > DRIFT:
        raise RuntimeError(f"refit differs from E4 ({drift:.2e}) for seed {seed} fold {fold}")
    rng = np.random.default_rng(seed * 100 + fold)
    bg = X[tr][rng.choice(len(tr), N_BACKGROUND, replace=False)]
    ex = shap.TreeExplainer(est, data=bg, feature_perturbation="interventional")
    imp = pd.Series(np.abs(ex.shap_values(X[te], check_additivity=False)).mean(0), index=COLS)

    contrast, grads = {}, []
    for p in PRESSURES:
        j = COLS.index(p)
        edges, a = ale(est.predict, X[tr], j)
        p10, p90 = np.quantile(X[tr, j], [0.1, 0.9])
        contrast[p] = float(np.interp(p90, edges, a) - np.interp(p10, edges, a))
        h = STEP_SD * X[:, j].std()
        grads.append(pd.DataFrame({"station": s.station.iloc[te].to_numpy(), "seed": seed, "pressure": p,
                                   "period": "all", "grad": gradient(ex, X[te], j, h)}))
        for name, m in half.items():
            Xh = features(m.reset_index())[te]
            ok = ~np.isnan(Xh).any(1)
            grads.append(pd.DataFrame({"station": s.station.iloc[te[ok]].to_numpy(), "seed": seed,
                                       "pressure": p, "period": name, "grad": gradient(ex, Xh[ok], j, h)}))
    return {"seed": seed, "fold": fold, "drift": drift, "imp": imp, "contrast": contrast,
            "grads": pd.concat(grads, ignore_index=True)}


def aoa(s: pd.DataFrame, imp: pd.Series) -> tuple[np.ndarray, float]:
    """C20 dissimilarity index on the station features."""
    X = pd.DataFrame(features(s), columns=COLS)
    Z = ((X - X.mean()) / X.std(ddof=0) * imp.reindex(COLS).to_numpy()).to_numpy()
    fold = spatial_folds(s, K_OUTER, 0)
    D = cdist(Z, Z)
    D[fold[:, None] == fold[None, :]] = np.inf
    di = D.min(1) / pdist(Z).mean()
    q1, q3 = np.percentile(di, [25, 75])
    return di, q3 + 1.5 * (q3 - q1)


def components(cond: pd.DataFrame, r: pd.Series, sig: pd.DataFrame, b: dict) -> pd.DataFrame:
    """C, S and R of each station, scaled with the bounds b of the full period."""
    C = pd.concat([scale(cond[c], b[c]) for c in COND], axis=1).mean(1)
    S = pd.concat([scale(sig[p], b[p], reverse=True) for p in sig.columns], axis=1).mean(1) \
        if sig.shape[1] else pd.Series(np.nan, index=cond.index)
    return pd.DataFrame({"C": C, "S": S, "R": r.clip(FLOOR, 1.0)})


def weighted(comp: pd.DataFrame, w: dict) -> pd.Series:
    if comp.S.isna().all():                                  # registered fallback: C and R only
        w = {"C": w["C"] / (w["C"] + w["R"]), "S": 0.0, "R": w["R"] / (w["C"] + w["R"])}
        comp = comp.assign(S=1.0)
    return ori(comp, w)


def main() -> None:
    s = station_frame()
    h = hauls()
    s = s.join(h.groupby("station")[["shannon_demersal"]].mean(), on="station")
    s = s.join(h.groupby("station").R.median(), on="station")
    half = halves(h, s)
    res = [run_fold(sd, f, s, half) for sd, f in product(SEEDS, range(K_OUTER))]
    print(f"{len(s)} stations; max refit drift {max(r['drift'] for r in res):.1e}")

    neg = {p: int(sum(r["contrast"][p] < 0 for r in res)) for p in PRESSURES}
    admitted = [p for p in PRESSURES if neg[p] >= MIN_AGREE]
    print(f"ALE contrast negative in (of {len(res)}): {neg}; admitted {admitted}")
    imp = pd.concat([r["imp"] for r in res], axis=1).mean(1)
    g = pd.concat([r["grads"] for r in res], ignore_index=True)
    sig = g.assign(a=g.grad.abs()).groupby(["period", "station", "pressure"]).a.mean().unstack()
    sig = sig[admitted] if admitted else sig[[]]
    full = sig.loc["all"].reindex(s.station)

    b = {c: bounds(s[c]) for c in COND} | {p: bounds(full[p]) for p in admitted}
    comp = components(s.set_index("station")[COND], s.set_index("station").R, full, b)
    di, thr = aoa(s, imp)
    comp["in_aoa"] = di <= thr
    comp.loc[~comp.in_aoa, "S"] = np.nan

    shares = imp.groupby(imp.index.map(component)).sum()
    w = {"W1": {k: 1 / 3 for k in "CSR"},
         "W4": {k: float(shares.get(k, 0.0) / shares.sum()) for k in "CSR"}, "W5": dict(W5)}
    for name, ww in w.items():
        comp[f"ori_{name}"] = weighted(comp[["C", "S", "R"]], ww).where(comp.in_aoa)

    st = s.set_index("station")[["survey", "lat", "lon", "hauls"]].join(comp)
    size = h.merge(pd.read_parquet(SIZE), on="_key", how="left").groupby("station")[list(INDICATORS)].mean()
    st = st.join(size)
    ok = st[st.in_aoa]

    # (v1) validity, and the paired comparison with the station ORI v1 (E5)
    from explore.station_ori import haul_frame, station_frame as e5_frame
    e5 = e5_frame(haul_frame()).set_index("station").ori_W5.rename("ori_v1_W5")
    rng = np.random.default_rng(8)
    rows = []
    for ind, label in INDICATORS.items():
        v = ok.dropna(subset=[ind])
        r = spearmanr(v.ori_W5, v[ind])
        sv = {k: spearmanr(x.ori_W5, x[ind]).statistic for k, x in v.groupby("survey")}
        pv = v.join(e5, how="inner")
        a, c, x = pv.ori_W5.to_numpy(), pv.ori_v1_W5.to_numpy(), pv[ind].to_numpy()
        d = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(pv), len(pv))
            d.append(abs(spearmanr(a[i], x[i]).statistic) - abs(spearmanr(c[i], x[i]).statistic))
        rows.append({"indicator": label, "stations": len(v), "rho_W1": spearmanr(v.ori_W1, v[ind]).statistic,
                     "rho_W4": spearmanr(v.ori_W4, v[ind]).statistic, "rho_W5": r.statistic, "p_W5": r.pvalue,
                     **{f"rho_W5_{k}": x for k, x in sv.items()},
                     "rho_v1_W5": spearmanr(c, x).statistic, "paired_stations": len(pv),
                     "d_lo": np.quantile(d, 0.025), "d_hi": np.quantile(d, 0.975)})
    val = pd.DataFrame(rows)
    val["p_W5_holm"] = holm(val.p_W5.to_numpy())
    val["met"] = (val.p_W5_holm < 0.05) & (val.rho_W5 > 0) & (val["rho_W5_EVHOE"] > 0) \
        & (val["rho_W5_SP-NORTH"] > 0)
    v1 = int(val.met.sum()) >= 2

    # (v2) test-retest: halves scaled with the full-period bounds, S from the same fold models
    hv = {}
    for name, m in half.items():
        sg = sig.loc[name].reindex(s.station) if name in sig.index.get_level_values(0) else full.iloc[:, :0]
        c = components(m[COND], m.R, sg, b)
        hv[name] = weighted(c, w["W5"])
    both = pd.concat(hv, axis=1).loc[ok.index].dropna()
    retest = spearmanr(both["even"], both["odd"]).statistic
    v2 = retest >= RETEST_RHO

    # (v3) rank robustness
    pairs = {f"{a}-{b_}": spearmanr(ok[f"ori_{a}"], ok[f"ori_{b_}"]).statistic
             for a, b_ in combinations(w, 2)}
    v3 = min(pairs.values()) >= ROBUST_RHO

    fails = [n for n, m in (("v1 validity", v1), ("v2 reliability", v2), ("v3 rank robustness", v3)) if not m]
    checks = {"stations": len(s), "in_aoa": int(comp.in_aoa.sum()), "aoa_threshold": float(thr),
              "admitted": admitted, "ale_negative": neg, "weights": w,
              "retest_rho": float(retest), "retest_stations": len(both), "rank_rho": pairs,
              "v1": v1, "v2": bool(v2), "v3": bool(v3),
              "verdict": "operationally adequate" if not fails else "not adequate: " + ", ".join(fails),
              "component_rho": ok[["C", "S", "R"]].corr(method="spearman").round(3).to_dict()}
    REP.mkdir(parents=True, exist_ok=True)
    st.reset_index().to_csv(REP / "E8_stations.csv", index=False)
    val.to_csv(REP / "E8_validity.csv", index=False)
    (REP / "E8_checks.json").write_text(json.dumps(checks, indent=2, default=float) + "\n")
    print(json.dumps(checks, indent=1, default=float))
    print(val.drop(columns=["p_W5"]).round(3).T.to_string())


if __name__ == "__main__":
    main()
