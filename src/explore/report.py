"""Report of the exploratory analyses E1-E9 (PREREGISTRATION, 2026-11-25).

Collects E1 and E2 (models.cv results), E3 (explore.panel), E4
(explore.station_cv), E5 (explore.station_ori), E6-E7 (explore.controls) and
E8 (explore.ori_op),
and applies one Holm correction to the 14 tests of the litter family.

    reports/explore/Exploratory.md, litter_family.csv, E4_station_cv.csv

    PYTHONPATH=src python -m explore.report
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from explore.panel import LITTER, OUT as E3
from explore.station_cv import TARGETS as E4_TARGETS, collect as collect_station, station_frame
from models.cv import collect
from models.evaluate import ALPHA, MIN_GAIN, compare, holm, summarise, units
from models.robustness import run_setting

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "explore"
LABEL = {"log_fish_biomass_density": "Fish biomass", "log_demersal_biomass_density": "Demersal biomass",
         "shannon": "Shannon", "shannon_demersal": "Demersal Shannon",
         "log_benthic_invertebrate_density": "Bottom-living invertebrates",
         "log_pelagic_fish_density": "Water-column fish"}
E2_TARGETS = ["log_demersal_biomass_density", "shannon_demersal"]


def e1(tgt: str) -> pd.DataFrame:
    p = collect(tgt, "spatial")
    u = units(p[(p.model == "lgbm") & p.variant.isin(["A1", "A1S"])], "spatial")
    return compare(u, [(("A1S", "lgbm"), ("A1", "lgbm"))], "E1", "spatial").assign(target=tgt)


def e4(tgt: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = collect_station(tgt)
    u = units(p, "spatial")
    fam = {"H1": [(("A4", "lgbm"), (v, "lgbm")) for v in ("A0", "A1", "P")],
           "H2": [(("A4", e), ("A4", "ridge")) for e in ("rf", "lgbm")],
           "H3": [(("A2", "lgbm"), ("A1", "lgbm"))],
           "gate": [(("A4", m), ("A4", "mean")) for m in ("ridge", "rf", "lgbm")]}
    t = pd.concat([compare(u, v, k, "spatial") for k, v in fam.items()], ignore_index=True)
    return t.assign(target=tgt), summarise(u, "spatial", p).assign(target=tgt)


def litter_family(e1t, e2t, e3, e4t) -> pd.DataFrame:
    rows = [{"analysis": "E1", "outcome": r.target, "test": "A1S vs A1 (station exposure)", "effect": r.gain,
             "p": r.p, "predictive": True} for r in e1t.itertuples()]
    rows += [{"analysis": "E2", "outcome": r.target, "test": "H3: A2 vs A1", "effect": r.gain, "p": r.p,
              "predictive": True} for r in e2t[e2t.family == "H3"].itertuples()]
    w = e3[(e3.design == "within") & e3.term.isin(LITTER)]
    rows += [{"analysis": "E3", "outcome": r.outcome, "test": f"within-station {r.term}", "effect": r.coef,
              "lo": r.lo, "hi": r.hi, "p": r.p, "predictive": False} for r in w.itertuples()]
    rows += [{"analysis": "E4", "outcome": r.target, "test": "station-scale H3: A2 vs A1", "effect": r.gain,
              "p": r.p, "predictive": True} for r in e4t[e4t.family == "H3"].itertuples()]
    f = pd.DataFrame(rows)
    f["p_holm"] = holm(f.p.fillna(1.0).to_numpy())
    sig = f.p_holm < ALPHA
    f["verdict"] = "not detected"
    f.loc[sig & ~f.predictive, "verdict"] = "detected"
    f.loc[sig & f.predictive & (f.effect > MIN_GAIN), "verdict"] = "detected"
    f.loc[sig & f.predictive & (f.effect <= MIN_GAIN), "verdict"] = "significant, below relevance"
    return f


def e6_section() -> list[str]:
    a, b = pd.read_csv(REP / "E6_controls.csv"), pd.read_csv(REP / "E6_gear.csv")
    term = {"log_plastic_density": "plastic", "log_nonplastic_density": "non-plastic"}
    L = ["## E6 — negative controls for the plastic association", "",
         "E3 within-station model on outcomes that share the sampling path. Four tests, Holm within E6. "
         "Rule (plastic on bottom-living invertebrates): supported if Holm p < 0.05 and coefficient > 0; not "
         "supported if Holm p ≥ 0.05 and upper 95% bound < +0.084, or significant and negative; else "
         "inconclusive.", "",
         "| Outcome | Litter | Effect | 95% CI | p | p (Holm) | Shared-sampling explanation |",
         "|---|---|---|---|---|---|---|"]
    for r in a.itertuples():
        v = r.verdict if isinstance(r.verdict, str) else ""
        L.append(f"| {LABEL[r.outcome]} | {term[r.term]} | {r.coef:+.3f} | [{r.lo:+.3f}, {r.hi:+.3f}] | "
                 f"{r.p:.3g} | {r.p_holm:.3g} | {v} |")
    L += ["", f"{int(a.n.iloc[0]):,} hauls in {int(a.stations.iloc[0])} stations.", "",
          "Gear geometry (descriptive): plastic coefficient of the within model without and with net opening "
          f"and door spread ({int(b.n.iloc[0]):,} hauls with both).", "",
          "| Outcome | Without gear | With gear | Net opening | Door spread |", "|---|---|---|---|---|"]
    for o, g in b.groupby("outcome", sort=False):
        g = g.set_index("gear")
        f = lambda r: f"{r.coef:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"
        L.append(f"| {LABEL[o]} | {f(g.loc[False])} | {f(g.loc[True])} | {g.loc[True, 'coef_Netopening']:+.3f} | "
                 f"{g.loc[True, 'coef_DoorSpread']:+.3f} |")
    c, e = pd.read_csv(REP / "E6c_surveys.csv"), pd.read_csv(REP / "E7_fishing_plastic.csv")
    L += ["", "## E6c — negative controls per survey", "",
          "Plastic coefficient of the within model fitted in each survey (year fixed effects). The rule is applied "
          "only where plastic on demersal fish is positive with unadjusted p < 0.05, against that coefficient; "
          "Holm over the two invertebrate tests.", "",
          "| Survey | Outcome | hauls (stations) | Effect | 95% CI | p | p (Holm) | Shared-sampling explanation |",
          "|---|---|---|---|---|---|---|---|"]
    for r in c.itertuples():
        ph = "–" if pd.isna(r.p_holm) else f"{r.p_holm:.3g}"
        v = r.verdict if isinstance(r.verdict, str) else ""
        L.append(f"| {r.survey} | {LABEL[r.outcome]} | {r.n:,} ({r.stations}) | {r.coef:+.3f} | "
                 f"[{r.lo:+.3f}, {r.hi:+.3f}] | {r.p:.3g} | {ph} | {v} |")
    x = e.iloc[0]
    L += ["", "## E7 — fishing-related and other plastic", "",
          f"Within model for demersal fish biomass with plastic split into fishing-related (C-TS-REV A5, A6, A8, "
          f"A16; {x.share_fishing:.0%} of plastic items, present in {x.hauls_fishing:,} of {x.n:,} hauls) and other "
          f"plastic. Within-station correlation of the two terms: {x.within_corr:.2f}.", "",
          "| Plastic | Effect | 95% CI | p | p (Holm) |", "|---|---|---|---|---|"]
    name = {"log_fishing_plastic_density": "fishing-related", "log_other_plastic_density": "other"}
    for r in e.itertuples():
        L.append(f"| {name[r.term]} | {r.coef:+.3f} | [{r.lo:+.3f}, {r.hi:+.3f}] | {r.p:.3g} | {r.p_holm:.3g} |")
    L += ["", f"Difference fishing-related − other: {x['diff']:+.3f} [{x.diff_lo:+.3f}, {x.diff_hi:+.3f}], "
              f"p = {x.diff_p:.3g}. Lost-gear explanation: **{x.verdict}**."]
    return L + [""]


def e8_section() -> list[str]:
    import json

    c = json.loads((REP / "E8_checks.json").read_text())
    v = pd.read_csv(REP / "E8_validity.csv")
    yn = lambda b: "met" if b else "not met"
    w = c["weights"]
    L = ["## E8 — operational ORI (station scale, demersal community)", "",
         f"{c['stations']} stations, {c['in_aoa']} inside the area of applicability. C from demersal biomass and "
         f"demersal Shannon; S from the station LightGBM A4 models (admitted pressures: "
         f"{', '.join(c['admitted']) or 'none, fallback C and R only'}; ALE contrast negative in "
         + ", ".join(f"{k} {n}/25" for k, n in c["ale_negative"].items()) + "); R as ORI v1.", "",
         "Weights: " + "; ".join(f"{k} C {x['C']:.2f} / S {x['S']:.2f} / R {x['R']:.2f}" for k, x in w.items())
         + ".", "",
         "| Indicator | stations | ρ W1 | ρ W4_op | ρ W5 | p W5 (Holm) | ρ W5 EVHOE / SP-NORTH | ρ ORI v1 W5 (E5) | "
         "\\|ρ op\\| − \\|ρ v1\\| 95% CI | met |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in v.iterrows():
        L.append(f"| {r.indicator} | {r.stations} | {r.rho_W1:+.3f} | {r.rho_W4:+.3f} | {r.rho_W5:+.3f} | "
                 f"{r.p_W5_holm:.2g} | {r['rho_W5_EVHOE']:+.2f} / {r['rho_W5_SP-NORTH']:+.2f} | "
                 f"{r.rho_v1_W5:+.3f} | [{r.d_lo:+.3f}, {r.d_hi:+.3f}] | {'✓' if r.met else '✗'} |")
    L += ["", f"- (v1) validity: {yn(c['v1'])}",
          f"- (v2) test–retest ρ (even vs odd years, {c['retest_stations']} stations): {c['retest_rho']:.3f} (threshold 0.70) — "
          f"{yn(c['v2'])}",
          "- (v3) rank robustness: " + ", ".join(f"{k} {x:.2f}" for k, x in c["rank_rho"].items())
          + f" — {yn(c['v3'])}", "", f"**Verdict: {c['verdict']}.**", ""]
    return L


def e9_section() -> list[str]:
    import json

    s = json.loads((REP / "E9_summary.json").read_text())
    pos = pd.read_csv(REP / "E9_resistance.csv")
    ind = pd.read_csv(REP / "E9_indicators.csv")
    names = {"S": "S (C16, own pressure)", "S_a_p25_75": "S-a, P25–P75", "S_a_p10_90": "S-a, P10–P90"}
    L = ["## E9 — resistance from a common pressure window (descriptive)", "",
         f"{s['hauls']} in-AOA hauls; pressures {', '.join(s['pressures'])}. ICE slope of each of the five "
         "LightGBM A4 models over a common pressure window, other features at the haul's values.", "",
         "| | S (C16) | S-a P25–P75 | S-a P10–P90 |", "|---|---|---|---|",
         f"| Between-haul SD | {s['sd_S']:.3f} | {s['sd_S_a']:.3f} | – |",
         f"| Out-of-fold R² on the two pressure values | {s['oof_r2_S']:.2f} | {s['oof_r2_S_a']:.2f} | "
         f"{s['oof_r2_S_a_p10_90']:.2f} |", "",
         f"ρ(S, S-a) = {s['rho_S_S_a']:.2f}; ρ between the two windows = {s['rho_windows']:.2f}. "
         "Mean by quintile of trawler hours: S " + " / ".join(f"{x:.2f}" for x in s["mean_by_trawl_quintile"]["S"])
         + "; S-a " + " / ".join(f"{x:.2f}" for x in s["mean_by_trawl_quintile"]["S_a_p25_75"]) + ".", "",
         "| Window | Pressure | share of slopes > 0 | mean slope | SD |", "|---|---|---|---|---|"]
    for _, r in pos.iterrows():
        L.append(f"| {r.window} | {r.pressure} | {r.share_positive:.2f} | {r['mean']:+.4f} | {r.sd:.4f} |")
    L += ["", "| Resistance | Indicator | ρ | ρ EVHOE | ρ SP-NORTH |", "|---|---|---|---|---|"]
    for _, r in ind.iterrows():
        L.append(f"| {names[r.component]} | {r.indicator} | {r.rho:+.3f} | {r['rho_EVHOE']:+.3f} | "
                 f"{r['rho_SP-NORTH']:+.3f} |")
    return L + [""]


def main() -> None:
    REP.mkdir(parents=True, exist_ok=True)
    e1t = pd.concat([e1(t) for t in E4_TARGETS], ignore_index=True)
    e2rows, e2tests = zip(*(run_setting("base", t) for t in E2_TARGETS))
    e2m = pd.DataFrame(e2rows).assign(target=E2_TARGETS)
    e2t = pd.concat([t.assign(target=tg) for t, tg in zip(e2tests, E2_TARGETS)], ignore_index=True)
    e3 = pd.read_csv(E3)
    e4t, e4s = map(pd.concat, zip(*(e4(t) for t in E4_TARGETS)))
    e4s.to_csv(REP / "E4_station_cv.csv", index=False)
    fam = litter_family(e1t, e2t, e3, e4t)
    fam.to_csv(REP / "litter_family.csv", index=False)
    e5 = pd.read_csv(REP / "E5_station_ori.csv")
    rt = pd.read_csv(REP / "E5_retest.csv")
    base = {t: run_setting("base", t)[0] for t in ("log_fish_biomass_density",)}

    yn = lambda b: "✓" if b else "✗"
    L = ["# Exploratory analyses E1–E9", "",
         "Registered in PREREGISTRATION.md (2026-11-25) before running. **Exploratory: the verdicts of H1–H6 are "
         "unchanged.** Spatial block CV and the §6 rule as in P3 unless stated.", "",
         "## Litter family (14 tests, one Holm correction)", "",
         "Predictive effects are relative RMSE gains; E3 effects are SD of the outcome per SD of litter "
         "(within-station, station and survey × year fixed effects, SE clustered by station).", "",
         "| Analysis | Outcome | Test | Effect | 95% CI | p | p (Holm) | Verdict |", "|---|---|---|---|---|---|---|---|"]
    for r in fam.itertuples():
        eff = f"{r.effect:+.1%}" if r.predictive else f"{r.effect:+.3f}"
        ci = "–" if r.predictive else f"[{r.lo:+.3f}, {r.hi:+.3f}]"
        L.append(f"| {r.analysis} | {LABEL[r.outcome]} | {r.test} | {eff} | {ci} | {r.p:.3g} | {r.p_holm:.3g} | {r.verdict} |")

    L += ["", "## E2 — demersal-community targets (haul level)", "",
          "| Target | hauls | RMSE A4 mean / RF / LightGBM | R² RF / LightGBM | H1 gains vs A0 / A1 / P | H1 | "
          "H3 gain | gate gain (model) | gate |", "|---|---|---|---|---|---|---|---|---|"]
    b = base["log_fish_biomass_density"]
    for r in [dict(b, target="log_fish_biomass_density")] + e2m.to_dict("records"):
        L.append(f"| {LABEL[r['target']]} | {r['hauls']:,} | {r['rmse_A4_mean']:.3f} / {r['rmse_A4_rf']:.3f} / "
                 f"{r['rmse_A4_lgbm']:.3f} | {r['r2_A4_rf']:.2f} / {r['r2_A4_lgbm']:.2f} | {r['h1_gain_A0']:+.1%} / "
                 f"{r['h1_gain_A1']:+.1%} / {r['h1_gain_P']:+.1%} | {yn(r['h1'])} | {r['h3_gain']:+.1%} | "
                 f"{r['gate_gain']:+.1%} ({r['gate_best']}) | {yn(r['gate'])} |")
    L += ["", "First row: primary target (P3) for reference.", "",
          "## E3 — within- and between-station regressions", "",
          "| Outcome | Design | plastic | non-plastic | trawler hours (3×3) | fishing hours (cell) | R² |",
          "|---|---|---|---|---|---|---|"]
    for (o, dsg), g in e3.groupby(["outcome", "design"], sort=False):
        g = g.set_index("term")
        cell = lambda t: f"{g.coef[t]:+.3f} [{g.lo[t]:+.2f}, {g.hi[t]:+.2f}]{'*' if g.p[t] < 0.05 else ''}"
        L.append(f"| {LABEL[o]} | {dsg} | {cell('log_plastic_density')} | {cell('log_nonplastic_density')} | "
                 f"{cell('log_trawl_h_3x3')} | {cell('log_fish_h_cell')} | {g.r2.iloc[0]:.2f} |")
    n = e3.groupby("design")[["n", "stations"]].first()
    L += ["", f"Within: {n.loc['within', 'n']:,} hauls in {n.loc['within', 'stations']} stations. Between: "
              f"{n.loc['between', 'stations']} station means, SE clustered by 150 km block. * unadjusted p < 0.05 "
              "(the litter coefficients of the within design are Holm-corrected in the litter family above).", "",
          "## E4 — prediction at station scale", "",
          f"{len(station_frame())} stations with at least 3 hauls; station means of target and features.", "",
          "| Target | Model | A0 | A1 | A2 | A3 | A4 | P | R² A4 |", "|---|---|---|---|---|---|---|---|---|"]
    for (tg, m), g in e4s.groupby(["target", "model"], sort=False):
        g = g.set_index("variant")
        L.append(f"| {LABEL[tg]} | {m} | " + " | ".join(f"{g.rmse[v]:.3f}" for v in ("A0", "A1", "A2", "A3", "A4", "P"))
                 + f" | {g.r2['A4']:.2f} |")
    L += ["", "| Target | Family | a | b | gain | p (Holm) | better |", "|---|---|---|---|---|---|---|"]
    for r in e4t.itertuples():
        L.append(f"| {LABEL[r.target]} | {r.family} | {r.a} | {r.b} | {r.gain:+.1%} | {r.p_holm:.3g} | "
                 f"{'**yes**' if r.better else 'no'} |")
    L += ["", "## E5 — the ORI at station level", "",
          f"{int(e5.stations.iloc[0])} stations with at least 3 hauls inside the AOA.", "",
          "| Indicator | ρ W4 | ρ W1 | ρ W5 | p W4 (Holm) | \\|ρ W4\\| − \\|ρ W5\\| 95% CI | (a) | (b) | (c) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in e5.itertuples():
        L.append(f"| {r.indicator} | {r.rho_W4:+.3f} | {r.rho_W1:+.3f} | {r.rho_W5:+.3f} | {r.p_W4_holm:.2g} | "
                 f"[{r.d_W5_lo:+.3f}, {r.d_W5_hi:+.3f}] | {yn(r.a)} | {yn(r.b)} | {yn(r.c)} |")
    L += ["", f"Min pairwise ρ of W1–W5 station rankings: {e5.min_rho_weights.iloc[0]:.2f}.", "",
          "Test–retest (station ORI from even vs odd years, Spearman): "
          + ", ".join(f"{r.scheme} {r.rho:.2f}" for r in rt.itertuples())
          + f" ({int(rt.stations.iloc[0])} stations).", ""]
    L += e6_section()
    L += e8_section()
    L += e9_section()
    (REP / "Exploratory.md").write_text("\n".join(L) + "\n")
    print(fam[["analysis", "outcome", "test", "effect", "p", "p_holm", "verdict"]].round(4).to_string())
    print(f"-> {(REP / 'Exploratory.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
