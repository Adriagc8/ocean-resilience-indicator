"""Local sensitivity of predicted biomass to each admitted pressure (C16).

For every haul, the five spatial-CV LightGBM A4 biomass models (one per
seed) whose test fold contains it are refitted from the stored P3
configurations and give:

    shap_grad   central finite difference of the interventional SHAP value
                of the pressure, step +-0.25 SD of the pressure (primary)
    ale_slope   slope of the ALE segment (P4 curves of the same model) that
                contains the haul's pressure value (secondary)

Admitted pressures are re-derived from the P4 direction check (C4), not
hard-coded.

    data/results/ori/sensitivity.parquet   _key, seed, pressure, shap_grad, ale_slope

    PYTHONPATH=src python -m ori.sensitivity --jobs 6
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from explain.evaluate import MIN_AGREE, direction, load as load_explain
from explain.run import N_BACKGROUND
from models.cv import RESULTS, _data, task_path
from models.design import PRIMARY_TARGET, matrix
from models.estimators import make
from models.folds import K_OUTER, SEEDS, outer_splits

OUT = RESULTS / "ori" / "sensitivity.parquet"
STEP_SD = 0.25


def admitted_pressures() -> list[str]:
    dirs = direction(load_explain(PRIMARY_TARGET, "ale"), "lgbm")
    return [f for f in dirs.index if dirs.loc[f, "negative"] >= MIN_AGREE]


def ale_slope(curve: pd.DataFrame, x: np.ndarray) -> np.ndarray:
    xs, a = curve.x.to_numpy(), curve.ale.to_numpy()
    k = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 2)
    return (a[k + 1] - a[k]) / (xs[k + 1] - xs[k])


def run_fold(seed: int, fold: int, pressures: list[str]) -> pd.DataFrame:
    import shap

    tgt = PRIMARY_TARGET
    d, y = _data(tgt)
    tr, te = outer_splits(d, "spatial", seed)[fold]
    Xdf = matrix(d, "A4")
    cols, X = list(Xdf.columns), Xdf.to_numpy()
    cfg = json.loads(pd.read_parquet(task_path(tgt, "spatial", seed, fold, "A4", "lgbm")).config.iloc[0])
    est = make("lgbm", cfg, seed).fit(X[tr], y[tr])
    rng = np.random.default_rng(seed * 100 + fold)          # same background as P4
    bg = X[tr][rng.choice(len(tr), N_BACKGROUND, replace=False)]
    ex = shap.TreeExplainer(est, data=bg, feature_perturbation="interventional")
    ale = pd.read_parquet(RESULTS / tgt / "explain" / f"s{seed}_f{fold}_A4_lgbm.ale.parquet")
    rows = []
    for p in pressures:
        j = cols.index(p)
        h = STEP_SD * X[:, j].std()
        up, dn = X[te].copy(), X[te].copy()
        up[:, j] += h
        dn[:, j] -= h
        grad = (ex.shap_values(up, check_additivity=False)[:, j]
                - ex.shap_values(dn, check_additivity=False)[:, j]) / (2 * h)
        rows.append(pd.DataFrame({"_key": d._key.iloc[te].to_numpy(), "seed": seed, "fold": fold,
                                  "pressure": p, "shap_grad": grad,
                                  "ale_slope": ale_slope(ale[ale.feature == p], X[te, j])}))
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    from ori.sensitivity import run_fold  # picklable from the module

    pressures = admitted_pressures()
    print(f"admitted pressures: {pressures}")
    parts = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(run_fold)(s, f, pressures) for s, f in product(SEEDS, range(K_OUTER)))
    out = pd.concat(parts, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(out.groupby("pressure")[["shap_grad", "ale_slope"]].describe().T.round(4).to_string())
    print(f"-> {OUT.relative_to(Path(__file__).resolve().parents[2])}")


if __name__ == "__main__":
    main()
