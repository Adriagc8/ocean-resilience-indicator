"""E4: prediction at station scale (PREREGISTRATION E4).

Stations (explore.data) with at least MIN_HAULS hauls; target and features
are station means, year is dropped and survey kept. Nested spatial block CV
as in P3 (150 km blocks on the station centroids, K = 5, seeds 0-4, 3-fold
inner spatial tuning) for the global mean, ridge, random forest and
LightGBM on A0-A4 and P.

    data/results/explore/station/<target>/s{seed}_f{fold}_{variant}_{model}.parquet

    PYTHONPATH=src python -m explore.station_cv --jobs 8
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

from models.cv import RESULTS, _data, tune
from models.design import PRIMARY_TARGET, VARIANTS
from models.estimators import N_SEARCH, make
from models.folds import K_OUTER, SEEDS, spatial_folds

OUT = RESULTS / "explore" / "station"
TARGETS = [PRIMARY_TARGET, "log_demersal_biomass_density"]
MODELS = ["rf", "lgbm", "ridge", "mean"]
MIN_HAULS = 3
S_VARIANTS = {k: [c for c in v if c != "year"] for k, v in VARIANTS.items()}


@lru_cache(maxsize=None)
def station_frame() -> pd.DataFrame:
    d, _ = _data(PRIMARY_TARGET)
    n = d.groupby("station").size()
    d = d[d.station.map(n) >= MIN_HAULS]
    num = sorted(set(sum(S_VARIANTS.values(), [])) - {"survey"} | set(TARGETS) | {"lat", "lon", "depth_m"})
    s = d.groupby("station").agg({**{c: "mean" for c in num}, "survey": "first", "_key": "size"})
    return s.rename(columns={"_key": "hauls"}).reset_index()


def task_path(tgt: str, seed: int, fold: int, variant: str, model: str) -> Path:
    return OUT / tgt / f"s{seed}_f{fold}_{variant}_{model}.parquet"


def run(tgt: str, seed: int, fold: int, variant: str, model: str) -> str:
    out = task_path(tgt, seed, fold, variant, model)
    if out.exists():
        return "skip"
    s = station_frame()
    X = s[S_VARIANTS[variant]].assign(survey=(s.survey == "EVHOE").astype(float)).to_numpy(float)
    y = s[tgt].to_numpy()
    f = spatial_folds(s, K_OUTER, seed)
    tr, te = np.flatnonzero(f != fold), np.flatnonzero(f == fold)
    cfg, inner = tune(model, X[tr], y[tr], s.iloc[tr].reset_index(drop=True), seed, N_SEARCH)
    pred = make(model, cfg, seed).fit(X[tr], y[tr]).predict(X[te])
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"_key": s.station.iloc[te].to_numpy(), "y": y[te], "pred": pred,
                  "config": json.dumps(cfg), "inner_rmse": inner}).to_parquet(out, index=False)
    return "done"


def collect(tgt: str) -> pd.DataFrame:
    parts = []
    for p in sorted((OUT / tgt).glob("s*_f*_*.parquet")):
        seed, fold, variant, model = p.stem.split("_", 3)
        parts.append(pd.read_parquet(p).assign(seed=int(seed[1:]), fold=fold[1:], variant=variant, model=model))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    from explore.station_cv import run  # picklable from the module

    s = station_frame()
    print(f"{len(s)} stations with >= {MIN_HAULS} hauls ({int(s.hauls.sum())} hauls)")
    t0 = time.time()
    res = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(run)(t, sd, f, v, m) for m, t, sd, f, v in
        product(MODELS, TARGETS, SEEDS, range(K_OUTER), S_VARIANTS))
    print(f"{res.count('done')} done, {res.count('skip')} skipped, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
