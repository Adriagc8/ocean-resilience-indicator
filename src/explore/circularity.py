"""E10: how much of the validity of condition comes from the shared catch
(PREREGISTRATION E10).

Condition C (scaled log fish biomass density, q1, q2; C15) and the C9 size
indicators (LFI, mean length, mean maximum length) are computed from the same
catch. Three descriptive checks, on the C28 hauls (primary set, inside the
AOA):

    E10a  Spearman rho of each scaled sub-component of C with each indicator
    E10b  random halves of the fish taxa (seeds 0-199): C from one half, the
          indicators from the other, both directions
    E10c  station-year means (E0 stations): C in year t against the
          indicators in year t+1 at the same station, bootstrap over stations

Everything reported is descriptive; no verdict changes.

    reports/explore/E10_subcomponents.csv, E10_split.csv, E10_split_draws.csv,
    E10_lag.csv, E10_summary.json, E10_circularity.md

    PYTHONPATH=src python -m explore.circularity
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from explore.data import stations
from features.size import LARGE_CM, LMAX_TOLERANCE, traits
from models.design import PRIMARY_TARGET, load
from ori.build import scale
from ori.validate import INDICATORS, SIZE

ROOT = Path(__file__).resolve().parents[2]
I = ROOT / "data" / "interim"
ORI = ROOT / "data" / "processed" / "ori_v1.parquet"
REP = ROOT / "reports" / "explore"
SEEDS = range(200)
BOOT = 2000
IND = list(INDICATORS)


# ---------------------------------------------------------------- catch tables

def catch(keys: pd.Index) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fish species rows (n, biomass) and length rows (n, cm, weight, Lmax) of
    the given hauls, with the C9 rules of features.size already applied."""
    taxa = pd.read_csv(I / "taxa.csv")
    fish = set(taxa.loc[taxa.group == "fish", "aphia"])
    sp = pd.read_parquet(I / "catch_species.parquet")
    sp = sp[sp.aphia.isin(fish) & sp._key.isin(keys)].copy()

    tr = traits().dropna(subset=["MaxLengthTL", "a", "b"]).set_index("aphia")
    L = pd.read_parquet(I / "catch_length.parquet")
    L = L[L.aphia.isin(tr.index) & L._key.isin(keys)].copy()
    L["cm"] = L.length_mm / 10.0
    L = L.join(tr[["MaxLengthTL", "a", "b"]], on="aphia")
    L = L[~(L.cm > LMAX_TOLERANCE * L.MaxLengthTL)]
    L["w"] = L.n * L.a * L.cm ** L.b
    L["w_large"] = L.w.where(L.cm >= LARGE_CM, 0.0)
    L["ncm"] = L.n * L.cm

    sp["Lmax"] = sp.aphia.map(tr.MaxLengthTL)
    return sp, L


def condition_parts(sp: pd.DataFrame, area: pd.Series) -> pd.DataFrame:
    """Unscaled sub-components of C per haul from the species rows given:
    log1p(kg km-2), q1, q2 (features.diversity rules: counts rounded, min 1)."""
    x = sp[sp.n > 0]
    cnt = np.maximum(np.round(x.n.to_numpy()), 1.0)
    x = x.assign(c=cnt)
    tot = x.groupby("_key").c.transform("sum")
    p = x.c / tot
    g = x.assign(plogp=p * np.log(p), p2=p ** 2).groupby("_key")
    out = pd.DataFrame({"q1": np.exp(-g.plogp.sum()), "q2": 1.0 / g.p2.sum()})
    bio = sp.groupby("_key").biomass_g.sum() / 1000.0
    out = out.reindex(area.index)
    out[PRIMARY_TARGET] = np.log1p(bio.reindex(area.index) / area)
    return out


def condition(parts: pd.DataFrame) -> pd.Series:
    """C15 scaling over the primary set, mean of the three; NaN where the half
    holds no fish."""
    ok = parts.q1.notna()
    s = pd.concat([scale(parts.loc[ok, c]) for c in (PRIMARY_TARGET, "q1", "q2")], axis=1).mean(axis=1)
    return s.reindex(parts.index)


def size(L: pd.DataFrame, sp: pd.DataFrame) -> pd.DataFrame:
    g = L.groupby("_key")
    w = g.w.sum()
    out = pd.DataFrame({"lfi": g.w_large.sum() / w.where(w > 0), "mean_len": g.ncm.sum() / g.n.sum()})
    s = sp[(sp.biomass_g > 0) & sp.Lmax.notna()]
    s = s.assign(lb=s.Lmax * s.biomass_g).groupby("_key")
    return out.join((s.lb.sum() / s.biomass_g.sum()).rename("mml"), how="outer")


# ---------------------------------------------------------------- statistics

def rho(a: pd.Series, b: pd.Series) -> float:
    m = a.notna() & b.notna()
    return float(spearmanr(a[m], b[m]).statistic) if m.sum() > 2 else np.nan


def e10a(o: pd.DataFrame, parts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in (PRIMARY_TARGET, "q1", "q2", "C"):
        v = scale(parts[c]) if c != "C" else o.C
        for ind in IND:
            r = {"part": c, "indicator": INDICATORS[ind], "rho": rho(v.loc[o.index], o[ind])}
            for sv, x in o.groupby("survey"):
                r[f"rho_{sv}"] = rho(v.loc[x.index], x[ind])
            rows.append(r)
    return pd.DataFrame(rows)


def e10b(o: pd.DataFrame, sp: pd.DataFrame, L: pd.DataFrame, area: pd.Series) -> pd.DataFrame:
    taxa = np.sort(sp.aphia.unique())
    rows = []
    for seed in SEEDS:
        half_a = set(taxa[np.random.default_rng(seed).random(len(taxa)) < 0.5])
        for direction, (cset, sset) in {"A->B": (True, False), "B->A": (False, True)}.items():
            in_c = sp.aphia.isin(half_a) == cset
            c = condition(condition_parts(sp[in_c], area)).loc[o.index]
            z = size(L[L.aphia.isin(half_a) == sset], sp[sp.aphia.isin(half_a) == sset]).reindex(o.index)
            for ind in IND:
                r = {"seed": seed, "direction": direction, "indicator": INDICATORS[ind],
                     "n": int((c.notna() & z[ind].notna()).sum()), "rho": rho(c, z[ind])}
                for sv, x in o.groupby("survey"):
                    r[f"rho_{sv}"] = rho(c.loc[x.index], z.loc[x.index, ind])
                rows.append(r)
    return pd.DataFrame(rows)


def summarise_split(draws: pd.DataFrame, full: dict) -> pd.DataFrame:
    rows = []
    for ind, g in draws.groupby("indicator", sort=False):
        r = {"indicator": ind, "draws": len(g), "median_n": float(g.n.median()),
             "median_rho": g.rho.median(), "p2.5": g.rho.quantile(0.025), "p97.5": g.rho.quantile(0.975),
             "share_positive": float((g.rho > 0).mean()), "rho_all_species": full[ind],
             "ratio": g.rho.median() / full[ind]}
        for c in [c for c in g.columns if c.startswith("rho_") and c != "rho"]:
            r[f"median_{c}"] = g[c].median()
        rows.append(r)
    return pd.DataFrame(rows)


def e10c(o: pd.DataFrame) -> pd.DataFrame:
    sy = o.groupby(["survey", "station", "year"])[["C"] + IND].mean().reset_index()
    nxt = sy.assign(year=sy.year - 1)
    pairs = sy.merge(nxt, on=["survey", "station", "year"], suffixes=("_t", "_t1"))
    rng = np.random.default_rng(0)

    def stats(p: pd.DataFrame, ind: str) -> dict:
        return {"cross": rho(p.C_t, p[f"{ind}_t1"]), "same": rho(p.C_t, p[f"{ind}_t"]),
                "persist_C": rho(p.C_t, p.C_t1), "persist_ind": rho(p[f"{ind}_t"], p[f"{ind}_t1"])}

    rows = []
    for scope, p in [("all", pairs)] + list(pairs.groupby("survey")):
        st = p.station.unique()
        by = {s: g for s, g in p.groupby("station")}
        boot = {ind: [] for ind in IND}
        for _ in range(BOOT):
            b = pd.concat([by[s] for s in rng.choice(st, len(st))])
            for ind in IND:
                boot[ind].append(stats(b, ind))
        for ind in IND:
            m = p.dropna(subset=["C_t", f"{ind}_t", f"{ind}_t1"])
            r = {"scope": scope, "indicator": INDICATORS[ind], "pairs": len(m), "stations": m.station.nunique(),
                 **stats(p, ind)}
            bt = pd.DataFrame(boot[ind])
            for k in bt.columns:
                r[f"{k}_lo"], r[f"{k}_hi"] = bt[k].quantile(0.025), bt[k].quantile(0.975)
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- report

PART = {PRIMARY_TARGET: "log fish biomass density", "q1": "q1", "q2": "q2", "C": "C (mean of the three)"}


def report(a: pd.DataFrame, b: pd.DataFrame, c: pd.DataFrame, s: dict) -> str:
    L = ["# E10 — shared catch of condition and the size indicators (descriptive)", "",
         f"Registered in PREREGISTRATION.md (2026-12-19) before running. {s['hauls']} C28 hauls, "
         f"{s['taxa']} fish taxa. **Exploratory: H1–H6 and C28 unchanged.**", "",
         "## E10a — sub-components of C (Spearman ρ)", "",
         "| Part | Indicator | ρ | ρ EVHOE | ρ SP-NORTH |", "|---|---|---|---|---|"]
    for r in a.itertuples(index=False):
        L.append(f"| {PART[r.part]} | {r.indicator} | {r.rho:+.3f} | {r.rho_EVHOE:+.3f} | {r[4]:+.3f} |")
    L += ["", "## E10b — C from one half of the taxa, indicators from the other (200 splits × 2)", "",
          "| Indicator | median ρ | 2.5–97.5% | share > 0 | ρ all species (C28) | ratio | median ρ EVHOE | "
          "median ρ SP-NORTH |", "|---|---|---|---|---|---|---|---|"]
    for r in b.itertuples(index=False):
        L.append(f"| {r.indicator} | {r.median_rho:+.3f} | [{r[4]:+.3f}, {r[5]:+.3f}] | {r.share_positive:.2f} | "
                 f"{r.rho_all_species:+.3f} | {r.ratio:.2f} | {r[9]:+.3f} | {r[10]:+.3f} |")
    L += ["", "## E10c — C in year t, indicators in year t+1, same station (station-year means)", "",
          "95% intervals: bootstrap over stations (2,000 draws).", "",
          "| Scope | Indicator | pairs (stations) | ρ(C_t, ind_t+1) | ρ(C_t, ind_t) | persistence C | "
          "persistence ind |", "|---|---|---|---|---|---|---|"]
    f = lambda r, k: f"{r[k]:+.3f} [{r[k + '_lo']:+.3f}, {r[k + '_hi']:+.3f}]"
    for _, r in c.iterrows():
        L.append(f"| {r.scope} | {r.indicator} | {r.pairs} ({r.stations}) | {f(r, 'cross')} | {f(r, 'same')} | "
                 f"{f(r, 'persist_C')} | {f(r, 'persist_ind')} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main

def frame() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    d = load()
    d["station"] = stations(d)
    area = d.set_index("_key").swept_area_km2
    o = pd.read_parquet(ORI)
    o = o[o.in_aoa & o.C.notna()][["_key", "C"]].merge(d[["_key", "survey", "year", "station"]], on="_key")
    o = o.merge(pd.read_parquet(SIZE), on="_key", how="left").set_index("_key")
    sp, L = catch(area.index)
    return o, sp, L, area


def main() -> None:
    o, sp, L, area = frame()
    parts = condition_parts(sp, area)
    parts["C"] = condition(parts)
    # the all-species rebuild must reproduce C and the C9 indicators
    dc = (parts.C.loc[o.index] - o.C).abs().max()
    z = size(L, sp).reindex(o.index)
    dz = max((z[i] - o[i]).abs().max() for i in IND)
    assert dc < 1e-9 and dz < 1e-9, (dc, dz)

    a = e10a(o, parts)
    full = {INDICATORS[i]: rho(o.C, o[i]) for i in IND}
    draws = e10b(o, sp, L, area)
    b = summarise_split(draws, full)
    c = e10c(o)

    REP.mkdir(parents=True, exist_ok=True)
    a.to_csv(REP / "E10_subcomponents.csv", index=False)
    draws.to_csv(REP / "E10_split_draws.csv", index=False)
    b.to_csv(REP / "E10_split.csv", index=False)
    c.to_csv(REP / "E10_lag.csv", index=False)
    summary = {"hauls": len(o), "taxa": int(sp.aphia.nunique()), "rebuild_max_abs_diff": {"C": dc, "size": dz},
               "rho_all_species": full}
    (REP / "E10_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (REP / "E10_circularity.md").write_text(report(a, b, c, summary))
    pd.set_option("display.width", 200)
    print(json.dumps(summary, indent=1))
    print(a.round(3).to_string(index=False))
    print(b.round(3).to_string(index=False))
    print(c.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
