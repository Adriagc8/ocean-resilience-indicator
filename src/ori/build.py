"""Ocean Resilience Indicator per haul (PREREGISTRATION §8, C7-C8, C15-C20).

    C   condition: mean of scaled log fish biomass density, Hill q1, Hill q2
    S   modelled resistance (proxy): 1 - scaled |local sensitivity| of
        predicted biomass to each admitted pressure, mean over pressures;
        primary route SHAP gradient, secondary route ALE slope (S_ale)
    R   recovery (temporal route): mean over bottom temperature and bottom
        oxygen of 1 - (scaled 60-month lag-1 autocorrelation + scaled SD) / 2
    ORI = C^wC * S^wS * R^wR under W1 (equal), W2 (PCA), W3 (CRITIC),
        W4 (SHAP-derived, C7), W5 (expert-style, C8)

Scaling (C15): clip((x - P5) / (P95 - P5), 0.01, 1) over the primary set.
Area of applicability (C20): dissimilarity index of Meyer and Pebesma
(2021); hauls outside get no S and no ORI.

    data/processed/ori_v1.parquet    one row per primary-set haul
    data/processed/ori_weights.json  weights of W1-W5

    PYTHONPATH=src python -m ori.build
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist

from explain.evaluate import component
from models.design import PRIMARY_TARGET, VARIANTS, load, matrix
from models.folds import spatial_folds
from ori.sensitivity import OUT as SENS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "ori_v1.parquet"
W_OUT = ROOT / "data" / "processed" / "ori_weights.json"
IMPORTANCE = ROOT / "reports" / "explain" / PRIMARY_TARGET / "importance.csv"

FLOOR = 0.01
W5 = {"C": 0.5, "S": 0.25, "R": 0.25}


def scale(x: pd.Series, reverse: bool = False) -> pd.Series:
    lo, hi = np.nanpercentile(x, [5, 95])
    u = (x - lo) / (hi - lo)
    return ((1.0 - u) if reverse else u).clip(FLOOR, 1.0)


def condition(d: pd.DataFrame) -> pd.Series:
    return pd.concat([scale(d[c]) for c in (PRIMARY_TARGET, "q1", "q2")], axis=1).mean(1)


def recovery(d: pd.DataFrame) -> pd.Series:
    parts = [1.0 - (scale(d[f"{v}_ac1_60"]) + scale(d[f"{v}_sd60"])) / 2
             for v in ("temp_bottom", "o2_bottom")]
    return pd.concat(parts, axis=1).mean(1).clip(FLOOR, 1.0)


def resistance(keys: pd.Series, route: str) -> pd.Series:
    s = pd.read_parquet(SENS)
    sigma = s.assign(sig=s[route].abs()).groupby(["_key", "pressure"]).sig.mean().unstack()
    per_pressure = pd.concat([scale(sigma[p], reverse=True) for p in sigma.columns], axis=1)
    return per_pressure.mean(1).reindex(keys).set_axis(keys.index)


def aoa(d: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Cross-validated dissimilarity index of every haul, and the AOA threshold."""
    X = matrix(d, "A4")
    imp = pd.read_csv(IMPORTANCE, index_col=0).mean_abs_shap.reindex(X.columns)
    Z = (X - X.mean()) / X.std(ddof=0) * imp.to_numpy()
    Z = Z.to_numpy()
    fold = spatial_folds(d, 5, 0)
    D = cdist(Z, Z)
    D[fold[:, None] == fold[None, :]] = np.inf
    di = D.min(1) / pdist(Z).mean()
    q1, q3 = np.percentile(di, [25, 75])
    return di, q3 + 1.5 * (q3 - q1)


def weights(comp: pd.DataFrame) -> dict[str, dict[str, float]]:
    z = (comp - comp.mean()) / comp.std()
    vals, vecs = np.linalg.eigh(np.cov(z.T))
    pc1 = vecs[:, np.argmax(vals)] ** 2
    sd = comp.std().to_numpy()
    r = comp.corr().to_numpy()
    critic = sd * (1 - r).sum(1)
    imp = pd.read_csv(IMPORTANCE, index_col=0)
    shares = imp.groupby(imp.index.map(component)).mean_abs_shap.sum()
    norm = lambda v: {k: float(x / sum(v)) for k, x in zip("CSR", v)}
    return {"W1": norm([1, 1, 1]), "W2": norm(pc1), "W3": norm(critic),
            "W4": norm([shares["C"], shares["S"], shares["R"]]), "W5": dict(W5)}


def ori(comp: pd.DataFrame, w: dict[str, float]) -> pd.Series:
    return np.exp(sum(w[k] * np.log(comp[k]) for k in "CSR"))


def main() -> None:
    d = load()
    di, thr = aoa(d)
    out = d[["_key", "survey", "year", "lat", "lon", "depth_m"]].copy()
    out["di"], out["in_aoa"] = di, di <= thr
    out["C"] = condition(d)
    out["R"] = recovery(d)
    out["S"] = resistance(d._key, "shap_grad")
    out["S_ale"] = resistance(d._key, "ale_slope")
    out.loc[~out.in_aoa, ["S", "S_ale"]] = np.nan

    ok = out.in_aoa
    w = weights(out.loc[ok, ["C", "S", "R"]])
    for name, ww in w.items():
        out[f"ori_{name}"] = ori(out[["C", "S", "R"]], ww)
    out["ori_W4_ale"] = ori(out[["C", "S_ale", "R"]].rename(columns={"S_ale": "S"}), w["W4"])
    out.to_parquet(OUT, index=False)
    W_OUT.write_text(json.dumps({"weights": w, "aoa_threshold": thr,
                                 "hauls_in_aoa": int(ok.sum()), "hauls": len(out)}, indent=2) + "\n")
    print(json.dumps(w, indent=1))
    print(f"AOA: {ok.sum()} / {len(out)} hauls inside (threshold DI {thr:.3f})")
    print(out[["C", "S", "S_ale", "R", "ori_W1", "ori_W4"]].describe().round(3).to_string())
    print(out.loc[ok, ["C", "S", "R"]].corr(method="spearman").round(2).to_string())


if __name__ == "__main__":
    main()
