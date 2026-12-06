"""Reproducibility check: integrity hashes plus a fresh recomputation of one
headline result of the thesis.

1. The frozen part of PREREGISTRATION.md (first 9,635 bytes) matches
   PREREGISTRATION.sha256.
2. data/processed/dataset_v1.parquet matches dataset_v1.sha256 (needs
   `make p1 p2` on a fresh clone).
3. LightGBM on the full feature set (A4), spatial block CV, nested tuning with
   the pre-registered 50 configurations, is recomputed from the frozen dataset
   and the frozen folds. Nothing is read from, or written to, the P3 cache in
   data/results/. The result is compared with Table 4.1 of the thesis
   (RMSE 1.106, R2 0.05, mean over folds and seeds) and, if the P3 cache
   exists, prediction by prediction with the stored run.

    PYTHONPATH=src python -m verify               # seeds 0-4: 25 tasks, ~5 min on 8 cores
    PYTHONPATH=src python -m verify --seeds 0      # quick: 5 tasks, ~1 min
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
PREREG, PREREG_BYTES = ROOT / "PREREGISTRATION.md", 9635
DATASET = ROOT / "data" / "processed" / "dataset_v1.parquet"
FOLDS = ROOT / "data" / "processed" / "folds_v1.parquet"
THESIS = {"rmse": 1.106, "r2": 0.05}          # Table 4.1, LightGBM, A4, spatial blocks
TARGET, VARIANT, MODEL, SCHEME = "log_fish_biomass_density", "A4", "lgbm", "spatial"

OK, FAIL = "\033[32mOK\033[0m", "\033[31mFAIL\033[0m"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def recorded(path: Path, name: str) -> str:
    for line in path.read_text().splitlines():
        h, _, f = line.partition("  ")
        if f.strip() == name:
            return h
    raise ValueError(f"{name} not in {path}")


def check_hashes() -> bool:
    print("1. Frozen pre-registration")
    got = sha256(PREREG.read_bytes()[:PREREG_BYTES])
    want = recorded(ROOT / "PREREGISTRATION.sha256", "PREREGISTRATION.md")
    ok1 = got == want
    print(f"   first {PREREG_BYTES:,} bytes  {got[:16]}...  expected {want[:16]}...  {OK if ok1 else FAIL}")

    print("2. Frozen dataset")
    if not DATASET.exists():
        print("   data/processed/dataset_v1.parquet not found: run `make p1 p2` first")
        return False
    got = sha256(DATASET.read_bytes())
    want = recorded(DATASET.with_suffix(".sha256"), DATASET.name)
    ok2 = got == want
    print(f"   dataset_v1.parquet  {got[:16]}...  expected {want[:16]}...  {OK if ok2 else FAIL}")
    return ok1 and ok2


def task(seed: int, fold: int) -> pd.DataFrame:
    """Same computation as models.cv.run_outer, without the cache."""
    from models.cv import _data, tune
    from models.design import matrix
    from models.estimators import N_SEARCH, make
    from models.folds import outer_splits

    d, y = _data(TARGET)
    tr, te = outer_splits(d, SCHEME, seed)[fold]
    X = matrix(d, VARIANT).to_numpy()
    cfg, _ = tune(MODEL, X[tr], y[tr], d.iloc[tr].reset_index(drop=True), seed, N_SEARCH)
    pred = make(MODEL, cfg, seed).fit(X[tr], y[tr]).predict(X[te])
    return pd.DataFrame({"_key": d._key.iloc[te].to_numpy(), "y": y[te], "pred": pred,
                         "seed": seed, "fold": fold})


def fold_scores(p: pd.DataFrame) -> pd.DataFrame:
    def f(g):
        e = g.y - g.pred
        return pd.Series({"rmse": np.sqrt((e ** 2).mean()),
                          "r2": 1 - (e ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum()})
    return p.groupby(["seed", "fold"]).apply(f, include_groups=False)


def recompute(seeds: list[int], jobs: int) -> bool:
    from models.cv import task_path
    from models.folds import K_OUTER

    print(f"3. Recomputing LightGBM {VARIANT}, spatial block CV, seeds {seeds} "
          f"({len(seeds) * K_OUTER} tasks, 50 configurations each, nested tuning)")
    if not FOLDS.exists():
        print("   data/processed/folds_v1.parquet not found: run `make folds` first")
        return False
    t0 = time.time()
    parts = Parallel(n_jobs=jobs)(delayed(task)(s, f) for s in seeds for f in range(K_OUTER))
    p = pd.concat(parts, ignore_index=True)
    print(f"   done in {(time.time() - t0) / 60:.1f} min")

    s = fold_scores(p)
    print("   fold   RMSE    R2")
    for (seed, fold), r in s.iterrows():
        print(f"   s{seed} f{fold}  {r.rmse:.3f}  {r.r2:+.3f}")
    rmse, r2 = s.rmse.mean(), s.r2.mean()
    print(f"   mean   {rmse:.3f}  {r2:+.3f}   (thesis, 5 seeds: RMSE {THESIS['rmse']}, R2 {THESIS['r2']})")

    ok = True
    stored = {sd: [task_path(TARGET, SCHEME, sd, f, VARIANT, MODEL) for f in range(K_OUTER)] for sd in seeds}
    if all(x.exists() for xs in stored.values() for x in xs):
        ref = pd.concat([pd.read_parquet(x, columns=["_key", "pred"]).assign(seed=sd)
                         for sd, xs in stored.items() for x in xs])
        m = p.merge(ref, on=["_key", "seed"], suffixes=("", "_p3"))
        diff = float(np.abs(m.pred - m.pred_p3).max())
        same = len(m) == len(p) and diff < 1e-9
        print(f"   vs stored P3 run: {len(m)} predictions, max |difference| {diff:.1e}  {OK if same else FAIL}")
        ok &= same
    else:
        print("   stored P3 run not found (data/results/): comparison by prediction skipped")
    if len(seeds) == 5:
        match = round(rmse, 3) == THESIS["rmse"] and round(r2, 2) == THESIS["r2"]
        print(f"   matches Table 4.1 of the thesis  {OK if match else FAIL}")
        ok &= match
    else:
        print("   (Table 4.1 averages seeds 0-4; run with --seeds 0 1 2 3 4 to compare the number)")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    ok = check_hashes()
    if DATASET.exists():
        ok = recompute(a.seeds, a.jobs) and ok
    print("\nVERIFY:", "all checks passed" if ok else "some checks failed")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
