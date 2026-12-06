"""Nested cross-validation of every model x feature set (PREREGISTRATION §4-5).

One task = (scheme, seed, outer fold, feature set, model). Inside the outer
training set, each configuration is scored by 3-fold spatial block CV (mean
of the fold RMSEs); the best one is refitted on the whole outer training set
and predicts the outer test set. Schemes:

    spatial, random, temporal   outer splits from models.folds
    nndm                        leave-one-out with the radii of
                                validation.nndm; haul j is predicted with the
                                configuration tuned in the spatial fold that
                                held j out (same seed, feature set, model),
                                so tuning never saw j. Needs spatial first.

Each task writes data/results/<target>/<scheme>/<task>.parquet (_key, y,
pred, config, inner_rmse) and is skipped if that file exists, so an
interrupted run resumes. LightGBM tasks also write the mean |TreeSHAP|
(path-dependent) of every feature on the test hauls (<task>.shap.parquet),
used for H4.

Settings (RQ6, PREREGISTRATION C23) change the hauls or the block side and
write to data/results/<target>__<setting>/; "base" is the primary analysis.

    PYTHONPATH=src python -m models.cv --target log_fish_biomass_density \
        --schemes spatial random temporal nndm --jobs 8
    PYTHONPATH=src python -m models.cv --setting block75 --schemes spatial \
        --models rf lgbm mean
"""

from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from explore.data import augment
from models.design import PRIMARY_TARGET, VARIANTS, load, matrix, target
from models.estimators import MODELS, N_SEARCH, configs, make
from models.folds import K_OUTER, SEEDS, inner_splits, outer_splits, spatial_folds
from validation.nndm import OUT as NNDM_FILE
from validation.nndm import train_mask
from validation.variogram import projected_km

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data" / "results"
NNDM_CHUNKS = 20

# setting -> (analysis set, boolean column of hauls to drop, block side km)
SETTINGS = {
    "base": ("primary", None, None),
    "extended": ("extended", None, None),
    "no_datatype_c": ("primary", "datatype_c", None),
    "no_depth_mismatch": ("primary", "depth_mismatch_50m", None),
    "block75": ("primary", None, 75.0),
    "block225": ("primary", None, 225.0),
}


@lru_cache(maxsize=None)
def _data(name: str, setting: str = "base") -> tuple[pd.DataFrame, np.ndarray]:
    analysis_set, drop, _ = SETTINGS[setting]
    d = load(analysis_set)
    if drop:
        d = d[~d[drop]].reset_index(drop=True)
    d = augment(d)              # exploratory columns (E0-E2); frozen columns untouched
    y = target(d, name)
    keep = ~np.isnan(y)
    return d[keep].reset_index(drop=True), y[keep]


def _rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def tune(model: str, X: np.ndarray, y: np.ndarray, d_train: pd.DataFrame,
         seed: int, n_search: int, side_km: float | None = None) -> tuple[dict, float]:
    cands = configs(model, seed, n_search)
    if len(cands) == 1:
        return cands[0], float("nan")
    splits = inner_splits(d_train, seed, side_km)
    scores = [np.mean([_rmse(make(model, c, seed).fit(X[tr], y[tr]).predict(X[te]), y[te])
                       for tr, te in splits]) for c in cands]
    i = int(np.argmin(scores))
    return cands[i], float(scores[i])


def result_dir(tgt: str, setting: str = "base") -> str:
    return tgt if setting == "base" else f"{tgt}__{setting}"


def task_path(tgt: str, scheme: str, seed: int, fold: int | str, variant: str, model: str,
              setting: str = "base") -> Path:
    return RESULTS / result_dir(tgt, setting) / scheme / f"s{seed}_f{fold}_{variant}_{model}.parquet"


def run_outer(tgt: str, scheme: str, seed: int, fold: int, variant: str, model: str,
              n_search: int, setting: str = "base") -> str:
    out = task_path(tgt, scheme, seed, fold, variant, model, setting)
    if out.exists():
        return "skip"
    d, y = _data(tgt, setting)
    side = SETTINGS[setting][2]
    tr, te = outer_splits(d, scheme, seed, side)[fold]
    Xdf = matrix(d, variant)
    X = Xdf.to_numpy()
    cfg, inner = tune(model, X[tr], y[tr], d.iloc[tr].reset_index(drop=True), seed, n_search, side)
    est = make(model, cfg, seed).fit(X[tr], y[tr])
    res = pd.DataFrame({"_key": d._key.iloc[te].to_numpy(), "y": y[te], "pred": est.predict(X[te]),
                        "config": json.dumps(cfg), "inner_rmse": inner})
    out.parent.mkdir(parents=True, exist_ok=True)
    if model == "lgbm":
        contrib = est.predict(X[te], pred_contrib=True)[:, :-1]
        pd.DataFrame({"feature": Xdf.columns, "mean_abs_shap": np.abs(contrib).mean(0)}) \
            .to_parquet(out.with_suffix(".shap.parquet"), index=False)
    res.to_parquet(out, index=False)
    return "done"


def run_nndm(tgt: str, seed: int, chunk: int, variant: str, model: str) -> str:
    out = task_path(tgt, "nndm", seed, f"c{chunk}", variant, model)
    if out.exists():
        return "skip"
    d, y = _data(tgt)
    radius = pd.read_parquet(NNDM_FILE).set_index("_key").radius_km.reindex(d._key).to_numpy()
    sfold = spatial_folds(d, K_OUTER, seed)
    cfgs = {f: pd.read_parquet(task_path(tgt, "spatial", seed, f, variant, model),
                               columns=["config"]).config.iloc[0] for f in range(K_OUTER)}
    txy = np.column_stack(projected_km(d.lat, d.lon))
    X = matrix(d, variant).to_numpy()
    idx = np.array_split(np.arange(len(d)), NNDM_CHUNKS)[chunk]
    pred = np.empty(len(idx))
    for i, j in enumerate(idx):
        m = train_mask(txy, j, radius[j])
        cfg = json.loads(cfgs[sfold[j]])
        pred[i] = make(model, cfg, seed).fit(X[m], y[m]).predict(X[j:j + 1])[0]
    res = pd.DataFrame({"_key": d._key.iloc[idx].to_numpy(), "y": y[idx], "pred": pred,
                        "config": [cfgs[sfold[j]] for j in idx], "inner_rmse": np.nan})
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out, index=False)
    return "done"


def collect(tgt: str, scheme: str) -> pd.DataFrame:
    parts = []
    for p in sorted((RESULTS / tgt / scheme).glob("s*_f*_*.parquet")):
        if p.name.endswith(".shap.parquet"):
            continue
        seed, fold, variant, model = p.stem.split("_", 3)
        parts.append(pd.read_parquet(p).assign(seed=int(seed[1:]), fold=fold[1:],
                                               variant=variant, model=model))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=PRIMARY_TARGET)
    ap.add_argument("--setting", default="base", choices=list(SETTINGS))
    ap.add_argument("--schemes", nargs="+", default=["spatial", "random", "temporal", "nndm"])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--n-search", type=int, default=N_SEARCH)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    # workers must unpickle the task functions from the module, not __main__
    from models.cv import run_nndm, run_outer

    # slowest models first, so the pool stays busy at the end
    order = {"rf": 0, "xgb": 1, "lgbm": 2, "gam": 3, "ridge": 4, "mean": 5}
    models = sorted(a.models, key=order.get)
    for scheme in a.schemes:
        t0 = time.time()
        if scheme == "nndm":
            if a.setting != "base":
                raise ValueError("NNDM runs only on the base setting")
            tasks = [delayed(run_nndm)(a.target, s, c, v, m)
                     for m, s, v, c in product(models, a.seeds, a.variants, range(NNDM_CHUNKS))]
        else:
            folds = range(1 if scheme == "temporal" else K_OUTER)
            tasks = [delayed(run_outer)(a.target, scheme, s, f, v, m, a.n_search, a.setting)
                     for m, s, f, v in product(models, a.seeds, folds, a.variants)]
        res = Parallel(n_jobs=a.jobs, verbose=5)(tasks)
        print(f"{a.setting} {scheme}: {res.count('done')} done, {res.count('skip')} skipped, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
