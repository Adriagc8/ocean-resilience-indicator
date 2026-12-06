"""Model tiers of PREREGISTRATION §5 and their tuning spaces.

    mean       global mean of the training targets (reference)
    ridge      standardised features, alpha tuned on a grid of 13
    gam        pyGAM LinearGAM: a spline per continuous feature, linear
               terms for survey and year; one smoothing penalty tuned on 7
    rf         random forest, 300 trees, random search of 50
    lgbm       LightGBM, random search of 50 (primary candidate)
    xgb        XGBoost, random search of 50

Every model runs single-threaded; parallelism is across tasks (models.cv).
"""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMRegressor
from pygam import LinearGAM, l, s
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

MODELS = ("mean", "ridge", "gam", "rf", "lgbm", "xgb")
N_SEARCH = 50

GRIDS = {
    "mean": [{}],
    "ridge": list(ParameterGrid({"alpha": np.logspace(-3, 3, 13).tolist()})),
    "gam": list(ParameterGrid({"lam": np.logspace(-2, 4, 7).tolist()})),
}

SPACES = {
    "rf": {
        "max_features": [0.2, 0.33, 0.5, 0.7, 1.0],
        "min_samples_leaf": [1, 2, 5, 10, 20],
        "max_depth": [None, 8, 16],
    },
    "lgbm": {
        "n_estimators": randint(100, 1001),
        "learning_rate": loguniform(0.01, 0.2),
        "num_leaves": randint(4, 65),
        "min_child_samples": randint(5, 51),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.5, 0.5),
        "reg_lambda": loguniform(1e-3, 10),
    },
    "xgb": {
        "n_estimators": randint(100, 1001),
        "learning_rate": loguniform(0.01, 0.2),
        "max_depth": randint(2, 9),
        "min_child_weight": randint(1, 21),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.5, 0.5),
        "reg_lambda": loguniform(1e-3, 10),
    },
}


def configs(model: str, seed: int, n_search: int = N_SEARCH) -> list[dict]:
    if model in GRIDS:
        return GRIDS[model]
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()}
            for c in ParameterSampler(SPACES[model], n_search, random_state=seed)]


class GAM:
    """sklearn-style wrapper; survey and year (first two columns) enter linearly."""

    def __init__(self, lam: float = 1.0, n_linear: int = 2, n_splines: int = 10):
        self.lam, self.n_linear, self.n_splines = lam, n_linear, n_splines

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu_) / self.sd_
        terms = l(0, lam=self.lam)
        for j in range(1, X.shape[1]):
            if j < self.n_linear:
                terms += l(j, lam=self.lam)
            else:
                terms += s(j, n_splines=self.n_splines, lam=self.lam)
        self.gam_ = LinearGAM(terms, max_iter=200).fit(Z, y)
        return self

    def predict(self, X):
        Z = (np.asarray(X, dtype=float) - self.mu_) / self.sd_
        return self.gam_.predict(Z)


def make(model: str, params: dict, seed: int):
    if model == "mean":
        return DummyRegressor(strategy="mean")
    if model == "ridge":
        return make_pipeline(StandardScaler(), Ridge(**params))
    if model == "gam":
        return GAM(**params)
    if model == "rf":
        return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=1, **params)
    if model == "lgbm":
        return LGBMRegressor(subsample_freq=1, random_state=seed, n_jobs=1, verbose=-1, **params)
    if model == "xgb":
        return XGBRegressor(tree_method="hist", random_state=seed, n_jobs=1, **params)
    raise ValueError(model)
