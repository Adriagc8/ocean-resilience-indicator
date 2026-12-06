"""Explanations of the spatial-CV models (P4; PREREGISTRATION §7, C4-C6).

One task = (target, seed, fold, model, feature set) of the spatial block
scheme. The model is refitted on the outer training set with the
configuration stored by models.cv (same seed, so the same model; the test
predictions are checked against the stored ones) and explained on the outer
test set:

    shap    TreeSHAP per test haul, path-dependent and interventional
            (100 background hauls from the training fold); the per-haul
            additivity residual of the interventional values is stored
            (shap 0.54 leaves one on ~1% of hauls in deep trees). For the GAM the
            exact interventional SHAP is its centred term contribution.
    ale     first-order ALE of every feature on the training fold (20
            quantile bins), plus the contrast ALE(P90) - ALE(P10) used in
            the ecological-direction check (C4).
    perm    permutation importance on the test fold, values permuted
            between spatial blocks (5 repeats): rise in RMSE.
    inter   mean |SHAP interaction| on the test fold (LightGBM A4 only).

    data/results/<target>/explain/s<seed>_f<fold>_<variant>_<model>.<kind>.parquet

    PYTHONPATH=src python -m explain.run --targets log_fish_biomass_density shannon --jobs 4
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from models.cv import RESULTS, _data, task_path
from models.design import PRIMARY_TARGET, SECONDARY_TARGET, matrix
from models.estimators import make
from models.folds import K_OUTER, SEEDS, block_ids, block_side_km, outer_splits

TASKS = [("lgbm", "A4"), ("rf", "A4"), ("xgb", "A4"), ("gam", "A4"), ("lgbm", "A2"), ("lgbm", "A3")]
N_BACKGROUND = 100
ALE_BINS = 20
PERM_REPEATS = 5


def out_path(tgt: str, seed: int, fold: int, variant: str, model: str, kind: str):
    return RESULTS / tgt / "explain" / f"s{seed}_f{fold}_{variant}_{model}.{kind}.parquet"


def ale(predict, X: np.ndarray, j: int, bins: int = ALE_BINS) -> tuple[np.ndarray, np.ndarray]:
    """First-order ALE (Apley and Zhu 2020) at the bin edges, centred."""
    x = X[:, j]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return edges, np.zeros(len(edges))
    k = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    lo, hi = X.copy(), X.copy()
    lo[:, j], hi[:, j] = edges[k], edges[k + 1]
    diff = predict(hi) - predict(lo)
    n = np.bincount(k, minlength=len(edges) - 1)
    step = np.bincount(k, diff, minlength=len(edges) - 1) / np.maximum(n, 1)
    acc = np.concatenate([[0.0], np.cumsum(step)])
    centre = np.sum((acc[:-1] + acc[1:]) / 2 * n) / n.sum()
    return edges, acc - centre


def block_permutation(predict, X: np.ndarray, y: np.ndarray, blocks: np.ndarray,
                      rng: np.random.Generator) -> np.ndarray:
    """Rise in RMSE when a feature's values are swapped between spatial blocks."""
    base = np.sqrt(np.mean((predict(X) - y) ** 2))
    ub = np.unique(blocks)
    members = {b: np.flatnonzero(blocks == b) for b in ub}
    rise = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        for _ in range(PERM_REPEATS):
            target_block = dict(zip(ub, rng.permutation(ub)))
            src = np.array([rng.choice(members[target_block[b]]) for b in blocks])
            Xp = X.copy()
            Xp[:, j] = X[src, j]
            rise[j] += np.sqrt(np.mean((predict(Xp) - y) ** 2)) - base
    return rise / PERM_REPEATS


def gam_shap(est, X: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Centred term contributions of the additive model = its exact SHAP values."""
    Z = (X - est.mu_) / est.sd_
    Zb = (background - est.mu_) / est.sd_
    out = np.empty_like(Z)
    for j in range(Z.shape[1]):
        out[:, j] = (est.gam_.partial_dependence(term=j, X=Z)
                     - est.gam_.partial_dependence(term=j, X=Zb).mean())
    return out


def run_task(tgt: str, seed: int, fold: int, model: str, variant: str) -> str:
    done = out_path(tgt, seed, fold, variant, model, "shap")
    if done.exists():
        return "skip"
    import shap

    d, y = _data(tgt)
    tr, te = outer_splits(d, "spatial", seed)[fold]
    Xdf = matrix(d, variant)
    cols = list(Xdf.columns)
    X = Xdf.to_numpy()
    stored = pd.read_parquet(task_path(tgt, "spatial", seed, fold, variant, model))
    cfg = json.loads(stored.config.iloc[0])
    est = make(model, cfg, seed).fit(X[tr], y[tr])
    pred = est.predict(X[te])
    drift = float(np.max(np.abs(pred - stored.pred.to_numpy())))
    if drift > 1e-6:
        raise RuntimeError(f"refit differs from P3 ({drift:.2e}) for {done.name}")

    done.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed * 100 + fold)
    bg = X[tr][rng.choice(len(tr), N_BACKGROUND, replace=False)]
    keys = d._key.iloc[te].to_numpy()
    frames = []
    if model == "gam":
        frames.append(pd.DataFrame(gam_shap(est, X[te], bg), columns=cols)
                      .assign(kind="interv", additivity_residual=np.nan))
    else:
        path = shap.TreeExplainer(est, feature_perturbation="tree_path_dependent").shap_values(X[te])
        # shap 0.54 interventional TreeSHAP leaves a residual on ~1% of hauls in deep
        # trees (tree conversion and base value are exact); it is stored, not hidden
        ex = shap.TreeExplainer(est, data=bg, feature_perturbation="interventional")
        interv = ex.shap_values(X[te], check_additivity=False)
        resid = np.abs(interv.sum(1) + ex.expected_value - pred)
        frames += [pd.DataFrame(path, columns=cols).assign(kind="path", additivity_residual=np.nan),
                   pd.DataFrame(interv, columns=cols).assign(kind="interv", additivity_residual=resid)]
        if model == "lgbm" and variant == "A4":
            iv = shap.TreeExplainer(est, feature_perturbation="tree_path_dependent") \
                .shap_interaction_values(X[te])
            m = np.abs(iv).mean(0)
            pd.DataFrame(m, index=cols, columns=cols).rename_axis("feature").reset_index() \
                .to_parquet(out_path(tgt, seed, fold, variant, model, "inter"), index=False)
    shp = pd.concat([f.assign(_key=keys) for f in frames], ignore_index=True)

    rows = []
    Xtr = X[tr]
    for j, c in enumerate(cols):
        edges, a = ale(est.predict, Xtr, j)
        p10, p90 = np.quantile(Xtr[:, j], [0.1, 0.9])
        contrast = float(np.interp(p90, edges, a) - np.interp(p10, edges, a))
        rows.append(pd.DataFrame({"feature": c, "x": edges, "ale": a, "contrast_p10_p90": contrast}))
    ale_df = pd.concat(rows, ignore_index=True)

    blocks = block_ids(d, block_side_km())[te]
    perm = pd.DataFrame({"feature": cols,
                         "rmse_rise": block_permutation(est.predict, X[te], y[te], blocks, rng)})

    ale_df.to_parquet(out_path(tgt, seed, fold, variant, model, "ale"), index=False)
    perm.to_parquet(out_path(tgt, seed, fold, variant, model, "perm"), index=False)
    shp.to_parquet(done, index=False)  # written last: marks the task complete
    return "done"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=[PRIMARY_TARGET, SECONDARY_TARGET])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    from explain.run import run_task  # picklable from the module, not __main__

    order = {"rf": 0, "lgbm": 1, "xgb": 2, "gam": 3}
    for tgt in a.targets:
        t0 = time.time()
        tasks = [delayed(run_task)(tgt, s, f, m, v)
                 for (m, v), s, f in product(sorted(TASKS, key=lambda t: order[t[0]]),
                                             a.seeds, range(K_OUTER))]
        res = Parallel(n_jobs=a.jobs, verbose=5)(tasks)
        print(f"{tgt}: {res.count('done')} done, {res.count('skip')} skipped, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
