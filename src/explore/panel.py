"""E3: within-station panel regression of the community on litter
(PREREGISTRATION E3).

Sample: stations (explore.data) with hauls in at least two years. OLS of
each standardised outcome on standardised litter, fishing effort (A3) and
oceanography (A1), with station and survey x year fixed effects; standard
errors clustered by station. Coefficients are SD of the outcome per SD of
the regressor. Alongside, descriptively: the between-station regression of
station means on the same regressors plus log depth and survey, standard
errors clustered by 150 km block.

The station and survey x year dummies share one exact linear dependency
(each survey is spanned by both sets), so statsmodels reports a rank-
deficient design; every regressor stays identified (checked: rank rises by
the number of regressors), only the dummies' split is arbitrary.

    reports/explore/E3_panel.csv

    PYTHONPATH=src python -m explore.panel
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import SingularMatrixWarning

from models.cv import _data
from models.design import A1, A3, PRIMARY_TARGET, SECONDARY_TARGET
from models.folds import block_ids, block_side_km

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "explore" / "E3_panel.csv"
OUTCOMES = [PRIMARY_TARGET, "log_demersal_biomass_density", SECONDARY_TARGET, "shannon_demersal"]
LITTER = ["log_plastic_density", "log_nonplastic_density"]
REGRESSORS = LITTER + A3 + A1


def zscore(x: pd.DataFrame) -> pd.DataFrame:
    return (x - x.mean()) / x.std()


def dummies(s: pd.Series) -> pd.DataFrame:
    return pd.get_dummies(s.astype(str), prefix=s.name, drop_first=True, dtype=float)


def within(d: pd.DataFrame, y: str, regressors: list[str] = REGRESSORS) -> tuple[pd.DataFrame, dict]:
    fit, d = within_fit(d, y, regressors)
    return _table(fit, "within", regressors), {"n": len(d), "stations": d.station.nunique()}


def within_fit(d: pd.DataFrame, y: str, regressors: list[str] = REGRESSORS):
    """The fitted within model and the hauls it used."""
    d = d.dropna(subset=[y] + regressors)
    fe = sm.add_constant(pd.concat([dummies(d.station),
                                    dummies((d.survey + "_" + d.year.astype(str)).rename("sy"))], axis=1))
    X = pd.concat([zscore(d[regressors]), fe], axis=1)
    if np.linalg.matrix_rank(X.to_numpy()) != np.linalg.matrix_rank(fe.to_numpy()) + len(regressors):
        raise RuntimeError(f"{y}: a regressor is not identified under the fixed effects")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)      # dummy dependency, see docstring
        fit = sm.OLS(zscore(d[[y]])[y], X).fit(cov_type="cluster", cov_kwds={"groups": d.station.to_numpy()})
    return fit, d


def between(d: pd.DataFrame, y: str) -> tuple[pd.DataFrame, dict]:
    num = REGRESSORS + [y, "lat", "lon", "depth_m"]
    s = d.dropna(subset=[y] + REGRESSORS).groupby("station").agg(
        {**{c: "mean" for c in num}, "survey": "first"})
    s["log_depth"] = np.log(s.depth_m)
    X = pd.concat([zscore(s[REGRESSORS + ["log_depth"]]), dummies(s.survey)], axis=1)
    block = block_ids(s.reset_index(), block_side_km())
    fit = sm.OLS(zscore(s[[y]])[y], sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": block})
    return _table(fit, "between"), {"n": len(s), "stations": len(s)}


def _table(fit, design: str, regressors: list[str] = REGRESSORS) -> pd.DataFrame:
    ci = fit.conf_int()
    keep = [c for c in fit.params.index if c in regressors or c == "log_depth"]
    return pd.DataFrame({"design": design, "term": keep, "coef": fit.params[keep].to_numpy(),
                         "se": fit.bse[keep].to_numpy(), "p": fit.pvalues[keep].to_numpy(),
                         "lo": ci.loc[keep, 0].to_numpy(), "hi": ci.loc[keep, 1].to_numpy(),
                         "r2": fit.rsquared})


def main() -> None:
    d, _ = _data(PRIMARY_TARGET)
    years = d.groupby("station").year.nunique()
    panel = d[d.station.map(years) >= 2]
    rows = []
    for y in OUTCOMES:
        for fn in (within, between):
            t, meta = fn(panel, y)
            rows.append(t.assign(outcome=y, **meta))
    out = pd.concat(rows, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    show = out[out.term.isin(LITTER + A3)]
    print(show[["outcome", "design", "term", "coef", "lo", "hi", "p", "n", "stations"]].round(3).to_string())
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
