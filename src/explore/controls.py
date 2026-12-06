"""E6: negative controls for the within-station plastic association
(PREREGISTRATION E6).

    log_benthic_invertebrate_density
                    log1p(kg km-2) of species-level invertebrates whose
                    SeaLifeBase DemersPelag is in BOTTOM_CLASSES, minus
                    SWARMING
    log_pelagic_fish_density
                    log1p(kg km-2) of species-level fish with a FishBase
                    DemersPelag that are not demersal under E2

E6a: the E3 within-station model (explore.panel.within) on both outcomes;
plastic and non-plastic coefficients Holm-corrected as a family of four.
E6b (descriptive): the plastic coefficient of the within model for demersal
fish biomass and for bottom-living invertebrates, with and without the gear
geometry of the DATRAS HH record (Netopening, DoorSpread) on the hauls that
have both.
E6c: E6a per survey; the plastic coefficient on bottom-living invertebrates
is tested only where the survey's demersal-fish coefficient is positive
(unadjusted p < 0.05), against that coefficient.
E7: plastic split into fishing-related (P2 fishing_plastic_items) and other
plastic in the within model for demersal fish biomass; Wald test of the
difference and the within-station correlation of the two terms.

    reports/explore/E6_controls.csv, E6_gear.csv, E6c_surveys.csv, E7_fishing_plastic.csv

    PYTHONPATH=src python -m explore.controls
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from explore import panel
from explore.data import DEMERSAL_CLASSES, FB, I, SCHOOLING
from matching.haul_points import END_YEAR, START_YEAR, SURVEYS, _feasibility
from models.cv import _data
from models.design import PRIMARY_TARGET
from models.evaluate import ALPHA, holm

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "explore"
SLB = ROOT / "data" / "raw" / "sealifebase" / "v25.04"

BOTTOM_CLASSES = {"benthic", "sessile", "demersal", "bathydemersal", "reef-associated"}
SWARMING = {"Polybius henslowii"}
INVERTEBRATE_GROUPS = {"crustacean", "cephalopod", "other_invertebrate"}
GEAR = ["Netopening", "DoorSpread"]
E3_DEMERSAL_COEF = 0.084          # E3 within, plastic -> demersal fish biomass (registered threshold)
BENTHIC, PELAGIC = "log_benthic_invertebrate_density", "log_pelagic_fish_density"
DEMERSAL = "log_demersal_biomass_density"
FISHING, OTHER = "log_fishing_plastic_density", "log_other_plastic_density"
E7_REGRESSORS = [FISHING, OTHER] + [c for c in panel.REGRESSORS if c != "log_plastic_density"]


def benthic_invertebrates() -> pd.DataFrame:
    t = pd.read_csv(I / "taxa.csv")
    t = t[t.group.isin(INVERTEBRATE_GROUPS) & t.species_level]
    s = pd.read_parquet(SLB / "species.parquet", columns=["Genus", "Species", "DemersPelag"])
    s = s.assign(name=s.Genus + " " + s.Species).drop_duplicates("name")
    t = t.merge(s[["name", "DemersPelag"]], on="name", how="left")
    keep = t.DemersPelag.isin(BOTTOM_CLASSES) & ~t.name.isin(SWARMING)
    return t.loc[keep, ["aphia", "name", "group", "DemersPelag"]]


def pelagic_fish() -> pd.DataFrame:
    tr = pd.read_csv(I / "fishbase_traits.csv")
    sp = pd.read_parquet(FB / "species.parquet", columns=["SpecCode", "DemersPelag"])
    tr = tr.merge(sp, on="SpecCode", how="left")
    keep = tr.DemersPelag.notna() & (~tr.DemersPelag.isin(DEMERSAL_CLASSES) | tr.name.isin(SCHOOLING))
    return tr.loc[keep, ["aphia", "name", "DemersPelag"]]


def density(aphia: set, keys: pd.Series, swept_km2: pd.Series) -> np.ndarray:
    c = pd.read_parquet(I / "catch_species.parquet")
    c = c[c.aphia.isin(aphia) & c._key.isin(set(keys))]
    kg = c.groupby("_key").biomass_g.sum().reindex(keys).fillna(0.0).to_numpy() / 1000.0
    return np.log1p(kg / swept_km2.to_numpy())


@lru_cache(maxsize=1)
def gear() -> pd.DataFrame:
    sr, ch = _feasibility()
    frames = []
    for s in SURVEYS:
        for y in [y for y in sr.get_years(s) if START_YEAR <= y <= END_YEAR]:
            for q in sr.get_quarters(s, y):
                hh = sr.get_hauls(s, y, q)
                if hh.empty:
                    continue
                k = ch.haul_key(hh)
                if k is None:
                    continue
                f = pd.DataFrame({"_key": k})
                for c in GEAR:
                    v = pd.to_numeric(hh[c], errors="coerce").to_numpy() if c in hh.columns else np.nan
                    f[c] = v
                frames.append(f)
    g = pd.concat(frames, ignore_index=True).drop_duplicates("_key")
    g[GEAR] = g[GEAR].where(g[GEAR] > 0)
    return g


def panel_frame() -> pd.DataFrame:
    d, _ = _data(PRIMARY_TARGET)
    d = d.assign(**{BENTHIC: density(set(benthic_invertebrates().aphia), d._key, d.swept_area_km2),
                    PELAGIC: density(set(pelagic_fish().aphia), d._key, d.swept_area_km2)})
    if (d.fishing_plastic_items > d.plastic_items).any():
        raise ValueError("fishing-related plastic exceeds plastic in some hauls")
    other = (d.plastic_items - d.fishing_plastic_items) / d.swept_area_km2
    d = d.assign(**{OTHER: np.log1p(other)})
    years = d.groupby("station").year.nunique()
    return d[d.station.map(years) >= 2].merge(gear(), on="_key", how="left")


def verdict(r, threshold: float = E3_DEMERSAL_COEF) -> str:
    if r.p_holm < ALPHA:
        return "supported" if r.coef > 0 else "not supported"
    return "not supported" if r.hi < threshold else "inconclusive"


def e6a(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for y in (BENTHIC, PELAGIC):
        t, meta = panel.within(p, y)
        rows.append(t[t.term.isin(panel.LITTER)].assign(outcome=y, **meta))
    t = pd.concat(rows, ignore_index=True)
    t["p_holm"] = holm(t.p.to_numpy())
    rule = (t.outcome == BENTHIC) & (t.term == "log_plastic_density")
    t["verdict"] = ""
    t.loc[rule, "verdict"] = t[rule].apply(verdict, axis=1)
    return t


def e6b(p: pd.DataFrame) -> pd.DataFrame:
    q = p.dropna(subset=GEAR)
    rows = []
    for y in (DEMERSAL, BENTHIC):
        for adj in (False, True):
            t, meta = panel.within(q, y, panel.REGRESSORS + (GEAR if adj else []))
            t = t.set_index("term")
            r = t.loc["log_plastic_density"]
            rows.append({"outcome": y, "gear": adj, "coef": r.coef, "lo": r.lo, "hi": r.hi, "p": r.p, **meta,
                         **({f"coef_{g}": t.coef[g] for g in GEAR} if adj else {})})
    return pd.DataFrame(rows)


def e6c(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sv, g in p.groupby("survey"):
        for y in (DEMERSAL, BENTHIC, PELAGIC):
            t, meta = panel.within(g, y)
            r = t.set_index("term").loc["log_plastic_density"]
            rows.append({"survey": sv, "outcome": y, "coef": r.coef, "lo": r.lo, "hi": r.hi, "p": r.p, **meta})
    t = pd.DataFrame(rows)
    ref = t[t.outcome == DEMERSAL].set_index("survey")
    test = t.outcome == BENTHIC
    t["p_holm"] = np.nan
    t.loc[test, "p_holm"] = holm(t.loc[test, "p"].to_numpy())
    t["verdict"] = ""
    for i in t.index[test]:
        d = ref.loc[t.survey[i]]
        applies = d.coef > 0 and d.p < ALPHA
        t.loc[i, "verdict"] = verdict(t.loc[i], d.coef) if applies else "not applicable"
    return t


def residualise(x: pd.DataFrame, fe: pd.DataFrame) -> np.ndarray:
    F = fe.to_numpy()
    beta, *_ = np.linalg.lstsq(F, x.to_numpy(), rcond=None)
    return x.to_numpy() - F @ beta


def e7(p: pd.DataFrame) -> pd.DataFrame:
    fit, d = panel.within_fit(p, DEMERSAL, E7_REGRESSORS)
    t = panel._table(fit, "within", E7_REGRESSORS).set_index("term").loc[[FISHING, OTHER]].reset_index()
    t["p_holm"] = holm(t.p.to_numpy())
    w = fit.t_test(f"{FISHING} - {OTHER} = 0")
    fe = pd.concat([panel.dummies(d.station), panel.dummies((d.survey + "_" + d.year.astype(str)).rename("sy"))],
                   axis=1).assign(const=1.0)
    r = residualise(d[[FISHING, OTHER]], fe)
    f, o = t.set_index("term").loc[FISHING], t.set_index("term").loc[OTHER]
    if f.p_holm < ALPHA and f.coef < 0:
        v = "not supported"
    elif f.p_holm < ALPHA and f.coef > 0 and float(w.effect[0]) > 0 and float(w.pvalue) < ALPHA:
        v = "supported"
    elif f.p_holm >= ALPHA and o.p_holm < ALPHA and o.coef > 0:
        v = "not supported"
    else:
        v = "inconclusive"
    ci = w.conf_int()[0]
    return t.assign(outcome=DEMERSAL, n=len(d), stations=d.station.nunique(),
                    diff=float(w.effect[0]), diff_lo=ci[0], diff_hi=ci[1], diff_p=float(w.pvalue),
                    within_corr=float(np.corrcoef(r.T)[0, 1]),
                    share_fishing=float(d.fishing_plastic_items.sum() / d.plastic_items.sum()),
                    hauls_fishing=int((d.fishing_plastic_items > 0).sum()), verdict=v)


def main() -> None:
    inv, pel = benthic_invertebrates(), pelagic_fish()
    print(f"bottom-living invertebrate species {len(inv)} ({inv.group.value_counts().to_dict()}); "
          f"water-column fish species {len(pel)}")
    p = panel_frame()
    print(f"panel {len(p)} hauls in {p.station.nunique()} stations; zero bottom-living invertebrates in "
          f"{int((p[BENTHIC] == 0).sum())} hauls, zero water-column fish in {int((p[PELAGIC] == 0).sum())}; "
          f"gear complete in {int(p[GEAR].notna().all(axis=1).sum())} hauls")
    a, b = e6a(p), e6b(p)
    REP.mkdir(parents=True, exist_ok=True)
    a.to_csv(REP / "E6_controls.csv", index=False)
    b.to_csv(REP / "E6_gear.csv", index=False)
    print(a[["outcome", "term", "coef", "lo", "hi", "p", "p_holm", "verdict", "n", "stations"]].round(4).to_string())
    print(b.round(4).to_string())
    c, e = e6c(p), e7(p)
    c.to_csv(REP / "E6c_surveys.csv", index=False)
    e.to_csv(REP / "E7_fishing_plastic.csv", index=False)
    print(c.round(4).to_string())
    print(e.round(4).T.to_string())


if __name__ == "__main__":
    main()
