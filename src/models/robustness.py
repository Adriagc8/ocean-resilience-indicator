"""Model-level sensitivity analyses (RQ6; PREREGISTRATION §9, C12, C23).

Spatial block CV of random forest, LightGBM and the global mean on all six
feature sets, for each setting of models.cv.SETTINGS; "base" is the P3 run
restricted to the same three models. Per setting: H1 and H3 with the P3
families and verdict rules (models.evaluate), the §8 gate as random forest
and LightGBM A4 against the global mean (two-test Holm family; H2 is not
testable without ridge and GAM), and H4 with path-dependent TreeSHAP
(descriptive).

    reports/models/sensitivity/RQ6_models.md, rq6_models.csv, rq6_tests.csv

    PYTHONPATH=src python -m models.robustness
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from models.cv import SETTINGS, _data, collect, result_dir
from models.design import PRIMARY_TARGET
from models.evaluate import compare, families, gains_h3, shap_h4, summarise, units

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "models" / "sensitivity"
MODELS = ("mean", "rf", "lgbm")
LABEL = {"base": "Primary (P3)", "extended": "Extended set", "no_datatype_c": "Without DataType C",
         "no_depth_mismatch": "Without depth mismatch", "block75": "Blocks 75 km",
         "block225": "Blocks 225 km"}


def run_setting(setting: str, target: str = PRIMARY_TARGET) -> tuple[dict, pd.DataFrame]:
    tgt = result_dir(target, setting)
    p = collect(tgt, "spatial")
    p = p[p.model.isin(MODELS)]
    u = units(p, "spatial")
    fam = families()
    fam["gate"] = [(("A4", m), ("A4", "mean")) for m in ("rf", "lgbm")]
    t = pd.concat([compare(u, fam[h], h, "spatial") for h in ("H1", "H3", "gate")], ignore_index=True)
    t.insert(0, "setting", setting)
    s = summarise(u, "spatial", p).set_index(["variant", "model"])
    h3, h4 = gains_h3(u), shap_h4(tgt)
    sp = {h: t[t.family == h] for h in ("H1", "H3", "gate")}
    gate = sp["gate"].sort_values("gain").iloc[-1]
    row = {"setting": setting, "hauls": len(_data(target, setting)[0]),
           "units": int(u.groupby(["variant", "model"]).size().min()),
           **{f"rmse_A4_{m}": s.loc[("A4", m), "rmse"] for m in MODELS},
           "r2_A4_lgbm": s.loc[("A4", "lgbm"), "r2"], "r2_A4_rf": s.loc[("A4", "rf"), "r2"],
           **{f"h1_gain_{b.split('/')[0]}": g for b, g in zip(sp["H1"].b, sp["H1"].gain)},
           # verdict rules of models.evaluate.report
           "h1": bool(sp["H1"].better.all()),
           "h3_gain": float(sp["H3"].gain.iloc[0]), "h3_p": float(sp["H3"].p_holm.iloc[0]),
           "h3": bool(sp["H3"].better.all()) and h3["diff"] > 0,
           "ocean_gain": h3["ocean_gain"], "plastic_gain": h3["plastic_gain"],
           "gate_best": gate.a.split("/")[1], "gate_gain": float(gate.gain), "gate": bool(sp["gate"].better.any()),
           "h4_diff": h4["diff"], "h4_lo": h4["lo"], "h4_hi": h4["hi"]}
    return row, t


def main() -> None:
    REP.mkdir(parents=True, exist_ok=True)
    rows, tests = [], []
    for setting in SETTINGS:
        try:
            r, t = run_setting(setting)
        except (ValueError, KeyError) as e:          # setting not run (yet)
            print(f"{setting}: skipped ({e})")
            continue
        if r["units"] < 25:
            print(f"{setting}: incomplete ({r['units']} units)")
            continue
        rows.append(r)
        tests.append(t)
    m = pd.DataFrame(rows)
    m.to_csv(REP / "rq6_models.csv", index=False)
    pd.concat(tests).to_csv(REP / "rq6_tests.csv", index=False)

    yn = lambda b: "supported" if b else "not supported"
    L = ["# RQ6 — model-level sensitivity (primary target)", "",
         "Rules: PREREGISTRATION §6, §9, C12, C23. Spatial block CV, seeds 0–4 × 5 folds, random forest, "
         "LightGBM and the global mean; same tuning and decision rule as P3 (Holm p < 0.05 and > 10% RMSE "
         "gain). Gate: best of random forest and LightGBM A4 against the global mean. H2 not testable "
         "(ridge and GAM not rerun).", "",
         "## RMSE and fit, A4", "",
         "| Setting | hauls | Global mean | Random forest | LightGBM | R² RF | R² LightGBM |",
         "|---|---|---|---|---|---|---|"]
    for _, r in m.iterrows():
        L.append(f"| {LABEL[r.setting]} | {r.hauls:,} | {r.rmse_A4_mean:.3f} | {r.rmse_A4_rf:.3f} | "
                 f"{r.rmse_A4_lgbm:.3f} | {r.r2_A4_rf:.2f} | {r.r2_A4_lgbm:.2f} |")
    L += ["", "## Verdicts", "",
          "| Setting | H1 gain vs A0 / A1 / P | H1 | H3 gain (p Holm) | ocean − plastic gain | H3 | "
          "gate gain (model) | gate | H4 path A2 − A3 [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in m.iterrows():
        L.append(f"| {LABEL[r.setting]} | {r.h1_gain_A0:+.1%} / {r.h1_gain_A1:+.1%} / {r.h1_gain_P:+.1%} | "
                 f"{yn(r.h1)} | {r.h3_gain:+.1%} ({r.h3_p:.2g}) | "
                 f"{r.ocean_gain - r.plastic_gain:+.3f} | {yn(r.h3)} | {r.gate_gain:+.1%} ({r.gate_best}) | "
                 f"{'pass' if r.gate else 'fail'} | {r.h4_diff:+.4f} [{r.h4_lo:+.4f}, {r.h4_hi:+.4f}] |")
    base = m.set_index("setting").loc["base"]
    flips = [f"{LABEL[s]}: {h}" for s, r in m.set_index("setting").iterrows()
             for h in ("h1", "h3", "gate") if r[h] != base[h]]
    L += ["", f"Verdicts that differ from the primary: {'; '.join(flips) or 'none'}.", ""]
    (REP / "RQ6_models.md").write_text("\n".join(L) + "\n")
    print(m.round(3).T.to_string())
    print(f"-> {(REP / 'RQ6_models.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
