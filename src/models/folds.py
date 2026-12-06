"""Outer and inner splits of PREREGISTRATION §4.

    spatial    K = 5 folds of square blocks (side from data/processed/
               spatial_block.json, EPSG:3035 grid with origin 0). Blocks are
               assigned to folds so that each fold's size and survey x depth
               stratum (shelf < 200 m, slope >= 200 m) composition stay close
               to the whole set: best of 500 seeded greedy assignments.
    random     K = 5, shuffled.
    temporal   train 2012-2019, test 2020-2022 (one split).
    inner      3-fold spatial block split of an outer training set, same
               balancing; used for tuning in every scheme.

Seeds 0-4 change the block-to-fold assignment, the random shuffle and the
inner split. The assignments are written to data/processed/folds_v1.parquet
so that P4 and P5 reuse exactly the same folds.

    PYTHONPATH=src python -m models.folds
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from models.design import load
from validation.variogram import projected_km

ROOT = Path(__file__).resolve().parents[2]
BLOCK_JSON = ROOT / "data" / "processed" / "spatial_block.json"
OUT = ROOT / "data" / "processed" / "folds_v1.parquet"

K_OUTER, K_INNER = 5, 3
SEEDS = (0, 1, 2, 3, 4)
SHELF_M = 200.0
TEST_FROM = 2020
RESTARTS = 500


def block_side_km() -> float:
    return float(json.loads(BLOCK_JSON.read_text())["block_side_km"])


def block_ids(d: pd.DataFrame, side_km: float) -> np.ndarray:
    x, y = projected_km(d.lat, d.lon)
    bx = np.floor(x / side_km).astype(int)
    by = np.floor(y / side_km).astype(int)
    return pd.factorize(pd.Series(list(zip(bx, by))))[0]


def strata(d: pd.DataFrame) -> np.ndarray:
    deep = (d.depth_m.to_numpy() >= SHELF_M).astype(int)
    return pd.factorize(d.survey.astype(str) + "_" + deep.astype(str))[0]


def assign_blocks(block: np.ndarray, stratum: np.ndarray, k: int,
                  rng: np.random.Generator, restarts: int = RESTARTS) -> np.ndarray:
    """Fold of every row; whole blocks go to one fold."""
    ub, bi = np.unique(block, return_inverse=True)
    ns = stratum.max() + 1
    B = np.zeros((len(ub), ns))
    np.add.at(B, (bi, stratum), 1)
    size = B.sum(1)
    n, p = size.sum(), B.sum(0) / size.sum()
    if len(ub) < k:
        raise ValueError(f"{len(ub)} blocks for {k} folds")
    best, best_score = None, np.inf
    for _ in range(restarts):
        order = rng.permutation(len(ub))
        fold = np.empty(len(ub), dtype=int)
        tot = np.zeros(k)
        comp = np.zeros((k, ns))
        for b in order:
            f = int(np.argmin(tot + rng.random(k) * 1e-9))
            fold[b] = f
            tot[f] += size[b]
            comp[f] += B[b]
        if (tot == 0).any():
            continue
        score = ((tot / n - 1 / k) ** 2).sum() + ((comp / tot[:, None] - p) ** 2).sum()
        if score < best_score:
            best, best_score = fold, score
    return best[bi]


def spatial_folds(d: pd.DataFrame, k: int, seed: int, side_km: float | None = None) -> np.ndarray:
    side = side_km or block_side_km()
    return assign_blocks(block_ids(d, side), strata(d), k, np.random.default_rng(seed))


def random_folds(n: int, k: int, seed: int) -> np.ndarray:
    fold = np.empty(n, dtype=int)
    for f, (_, te) in enumerate(KFold(k, shuffle=True, random_state=seed).split(np.zeros(n))):
        fold[te] = f
    return fold


def outer_splits(d: pd.DataFrame, scheme: str, seed: int,
                 side_km: float | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    if scheme == "temporal":
        te = d.year.to_numpy() >= TEST_FROM
        return [(np.flatnonzero(~te), np.flatnonzero(te))]
    if scheme == "spatial":
        fold = spatial_folds(d, K_OUTER, seed, side_km)
    elif scheme == "random":
        fold = random_folds(len(d), K_OUTER, seed)
    else:
        raise ValueError(scheme)
    return [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(K_OUTER)]


def inner_splits(d_train: pd.DataFrame, seed: int,
                 side_km: float | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    # offset keeps the inner assignment independent of the outer one
    fold = spatial_folds(d_train.reset_index(drop=True), K_INNER, 1000 + seed, side_km)
    return [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(K_INNER)]


def main() -> None:
    d = load()
    side = block_side_km()
    rows = []
    for seed in SEEDS:
        sp = spatial_folds(d, K_OUTER, seed, side)
        rd = random_folds(len(d), K_OUTER, seed)
        rows.append(pd.DataFrame({"_key": d._key, "seed": seed, "spatial": sp, "random": rd}))
    out = pd.concat(rows, ignore_index=True)
    out["block"] = np.tile(block_ids(d, side), len(SEEDS))
    out.to_parquet(OUT, index=False)

    st = pd.Series(strata(d)).map(dict(enumerate(pd.factorize(
        d.survey.astype(str) + "_" + (d.depth_m >= SHELF_M).astype(int).astype(str))[1])))
    print(f"block side {side:.0f} km, {out.block.nunique()} blocks, {len(d):,} hauls")
    for seed in SEEDS:
        f = out[out.seed == seed].spatial.to_numpy()
        tab = pd.crosstab(f, st.to_numpy(), normalize="index").round(2)
        print(f"seed {seed}: fold sizes {np.bincount(f).tolist()}")
        if seed == 0:
            print(tab.to_string())
    print(f"overall: {st.value_counts(normalize=True).round(2).to_dict()}")
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
