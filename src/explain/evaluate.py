"""H5, H4 (both SHAP variants) and the ecological-direction check (P4).

Implements PREREGISTRATION clarifications C4-C6:

    H5 / stability gate   mean pairwise Spearman rho between the 25 importance
                          rankings (mean |SHAP| on the test hauls) of LightGBM
                          A4, interventional TreeSHAP; pass if >= 0.7
    H4                    fall in plastic importance from A2 to A3 with a
                          bootstrap CI excluding 0 under BOTH SHAP variants
    direction (C4)        ALE(P90) - ALE(P10) of each pressure negative in at
                          least 20 of the 25 LightGBM A4 models

Reported alongside: other models and SHAP variants, the GAM (exact
interventional SHAP), block permutation importance, SHAP interactions and
the block shares behind the W4 weights (C7).

    reports/explain/<target>/P4_explainability.md, importance.csv,
        importance.png, ale_pressures.png

    PYTHONPATH=src python -m explain.evaluate --target log_fish_biomass_density
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from features.build import MODEL
from models.cv import RESULTS
from models.design import A1, A2, A3, PRIMARY_TARGET

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "explain"

PRESSURES = A2 + A3
CSD = ["temp_bottom_sd60", "temp_bottom_ac1_60", "o2_bottom_sd60", "o2_bottom_ac1_60"]
GATE_RHO = 0.7
MIN_AGREE = 20
N_BOOT = 2000
LABEL = {"lgbm": "LightGBM", "rf": "Random forest", "xgb": "XGBoost", "gam": "GAM"}


def component(feature: str) -> str:
    """ORI component a feature informs (C7)."""
    if feature in PRESSURES:
        return "S"
    if feature in A1 or feature in CSD:
        return "R"
    return "C"


def load(tgt: str, kind: str) -> pd.DataFrame:
    parts = []
    for p in sorted((RESULTS / tgt / "explain").glob(f"*.{kind}.parquet")):
        seed, fold, variant, rest = p.name.split("_", 3)
        model = rest.split(".")[0]
        parts.append(pd.read_parquet(p).assign(seed=int(seed[1:]), fold=int(fold[1:]),
                                               variant=variant, model=model))
    return pd.concat(parts, ignore_index=True)


def importance(shap: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per feature for every (model, variant, kind, seed, fold)."""
    keys = ["model", "variant", "kind", "seed", "fold"]
    feats = [c for c in shap.columns if c in MODEL]
    return (shap[keys + feats].assign(**{f: shap[f].abs() for f in feats})
            .groupby(keys)[feats].mean())


def stability(imp: pd.DataFrame, model: str, variant: str, kind: str) -> dict | None:
    try:
        m = imp.loc[(model, variant, kind)].dropna(axis=1, how="all")
    except KeyError:
        return None
    rhos = [spearmanr(m.iloc[i], m.iloc[j]).statistic for i, j in combinations(range(len(m)), 2)]
    return {"model": model, "variant": variant, "kind": kind, "models": len(m),
            "mean_rho": float(np.mean(rhos)), "p5_rho": float(np.percentile(rhos, 5)),
            "min_rho": float(np.min(rhos))}


def boot_ci(x: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(N_BOOT, len(x)), replace=True).mean(1)
    return tuple(np.quantile(m, [0.025, 0.975]))


def h4(imp: pd.DataFrame, kind: str) -> dict:
    a2 = imp.loc[("lgbm", "A2", kind)][A2].sum(1)
    a3 = imp.loc[("lgbm", "A3", kind)][A2].sum(1)
    d = (a2 - a3).dropna().to_numpy()
    lo, hi = boot_ci(d, 4)
    return {"kind": kind, "A2": float(a2.mean()), "A3": float(a3.mean()), "diff": float(d.mean()),
            "rel": float(d.mean() / a2.mean()), "lo": lo, "hi": hi, "pairs": len(d)}


def direction(ale: pd.DataFrame, model: str) -> pd.DataFrame:
    c = (ale[(ale.model == model) & (ale.variant == "A4") & ale.feature.isin(PRESSURES)]
         .groupby(["feature", "seed", "fold"]).contrast_p10_p90.first())
    g = c.groupby("feature")
    return pd.DataFrame({"negative": g.apply(lambda s: int((s < 0).sum())), "models": g.size(),
                         "median_contrast": g.median()}).reindex(PRESSURES)


def plot_ale(ale: pd.DataFrame, d_feat: pd.DataFrame, out: Path, tgt: str) -> None:
    """2 x 2 panels sized for a printed page: thin grey lines are the 25 models
    (one colour, no meaning in the tone), the thick blue line is their median."""
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fs = 11
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.5), sharey=True)
    a = ale[(ale.model == "lgbm") & (ale.variant == "A4")]
    for ax, f in zip(axes.ravel(), PRESSURES):
        lo, hi = np.quantile(d_feat[f], [0.02, 0.98])
        grid = np.linspace(lo, hi, 60)
        curves = []
        for _, g in a[a.feature == f].groupby(["seed", "fold"]):
            v = np.interp(grid, g.x, g.ale)
            curves.append(v)
            ax.plot(grid, v, color="#b4b2ab", lw=0.7)
        ax.plot(grid, np.median(curves, 0), color="#1c5cab", lw=2.4)
        ax.axhline(0, color="#4a4945", lw=0.8, ls="--")
        title = MODEL[f][3].replace("km2", "km$^2$").replace("3x3 0.1-deg", "3$\\times$3 0.1°")
        ax.set_title("\n".join(textwrap.wrap(title, 32, break_on_hyphens=False)), fontsize=fs)
        ax.set_xlabel(MODEL[f][1].replace("log1p(", "log(1 + ").replace("km-2", "km$^{-2}$"),
                      fontsize=fs)
        ax.tick_params(labelsize=fs - 1)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"ALE on {tgt.replace('_', ' ')}", fontsize=fs)
    handles = [Line2D([], [], color="#b4b2ab", lw=0.9, label="each of the 25 models"),
               Line2D([], [], color="#1c5cab", lw=2.4, label="median of the 25 models")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=fs)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=300)


def plot_importance(tab: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = tab.head(15).iloc[::-1]
    colours = {"C": "#2a78d6", "S": "#eb6834", "R": "#1baf7a"}
    fig, ax = plt.subplots(figsize=(6, 4.6))
    for comp, c in colours.items():
        m = t.component == comp
        ax.hlines(np.flatnonzero(m), t.lo[m], t.hi[m], color=c, lw=2)
        ax.plot(t.mean_abs_shap[m], np.flatnonzero(m), "o", color=c, ms=6,
                label={"C": "condition / design", "S": "pressure", "R": "oceanography"}[comp])
    ax.set_yticks(range(len(t)), t.index, fontsize=7)
    ax.set_xlabel("mean |SHAP| (interventional, LightGBM A4); line = 5th–95th pct of 25 models", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=PRIMARY_TARGET)
    tgt = ap.parse_args().target
    out = REP / tgt
    out.mkdir(parents=True, exist_ok=True)

    shap = load(tgt, "shap")
    ale = load(tgt, "ale")
    perm = load(tgt, "perm")
    inter = load(tgt, "inter")
    imp = importance(shap)

    stab = pd.DataFrame([s for s in (stability(imp, m, "A4", k) for m in ("lgbm", "rf", "xgb", "gam")
                                     for k in ("interv", "path")) if s])
    gate = stab[(stab.model == "lgbm") & (stab.kind == "interv")].iloc[0]
    passed = gate.mean_rho >= GATE_RHO

    li = imp.loc[("lgbm", "A4", "interv")]
    tab = pd.DataFrame({"mean_abs_shap": li.mean(), "lo": li.quantile(0.05), "hi": li.quantile(0.95)})
    tab["share"] = tab.mean_abs_shap / tab.mean_abs_shap.sum()
    tab["component"] = [component(f) for f in tab.index]
    tab["block"] = [MODEL[f][0] for f in tab.index]
    tab["path_shap"] = imp.loc[("lgbm", "A4", "path")].mean()
    tab["gam_shap"] = imp.loc[("gam", "A4", "interv")].mean()
    pm = perm[(perm.model == "lgbm") & (perm.variant == "A4")].groupby("feature").rmse_rise.mean()
    tab["perm_rmse_rise"] = pm
    tab = tab.sort_values("mean_abs_shap", ascending=False)
    tab["rank"] = np.arange(1, len(tab) + 1)
    tab.to_csv(out / "importance.csv")

    rho_gam = spearmanr(tab.mean_abs_shap, tab.gam_shap).statistic
    rho_perm = spearmanr(tab.mean_abs_shap, tab.perm_rmse_rise).statistic
    rho_path = spearmanr(tab.mean_abs_shap, tab.path_shap).statistic

    # per-haul agreement of the two SHAP variants for the pressures
    s4 = shap[(shap.model == "lgbm") & (shap.variant == "A4")]
    pv = s4[s4.kind == "path"].set_index(["seed", "fold", "_key"])
    iv = s4[s4.kind == "interv"].set_index(["seed", "fold", "_key"])
    agree = {f: spearmanr(pv[f], iv.loc[pv.index, f]).statistic for f in PRESSURES}

    h4s = [h4(imp, k) for k in ("path", "interv")]
    h4_ok = all(r["diff"] > 0 and r["lo"] > 0 for r in h4s)
    dirs = {m: direction(ale, m) for m in ("lgbm", "rf", "xgb")}
    admitted = [f for f in PRESSURES if dirs["lgbm"].loc[f, "negative"] >= MIN_AGREE]

    im = inter[inter.model == "lgbm"].drop(columns=["seed", "fold", "variant", "model"]) \
        .groupby("feature").mean()
    pairs = [(a, b, im.loc[a, b] * 2) for a, b in combinations(im.index, 2)]
    pairs = pd.DataFrame(pairs, columns=["a", "b", "mean_abs_interaction"]) \
        .sort_values("mean_abs_interaction", ascending=False)
    plastic_pairs = pairs[pairs.a.isin(A2) | pairs.b.isin(A2)].head(5)

    shares = tab.groupby("component").mean_abs_shap.sum() / tab.mean_abs_shap.sum()

    ri = shap[(shap.kind == "interv") & shap.additivity_residual.notna()]
    resid = ri.groupby(["model", "variant"]).additivity_residual.agg(
        median="median", p99=lambda r: r.quantile(0.99), max="max",
        share_over_1e3=lambda r: (r > 1e-3).mean())

    from models.design import load as load_data
    plot_ale(ale, load_data(), out / "ale_pressures.png", tgt)
    plot_importance(tab, out / "importance.png")

    L = [f"# P4 explainability — `{tgt}`", "",
         "Spatial block CV models (25 = 5 folds × 5 seeds), refitted from the stored P3 configurations "
         "(test predictions identical to P3). SHAP on the outer test hauls; ALE on the training folds. "
         "Rules: PREREGISTRATION clarifications C4–C6 (2026-11-01).", "",
         "## H5 — stability of explanations (gate for W4 and S)", "",
         "| Model | SHAP | models | mean pairwise ρ | 5th pct | min |", "|---|---|---|---|---|---|"]
    for _, r in stab.iterrows():
        L.append(f"| {LABEL[r.model]} | {r.kind} | {r.models} | {r.mean_rho:.3f} | {r.p5_rho:.3f} | {r.min_rho:.3f} |")
    L += ["", f"**Gate (LightGBM, interventional): mean ρ = {gate.mean_rho:.3f} → "
              f"{'passes' if passed else 'fails'} (≥ {GATE_RHO}). H5 {'supported' if passed else 'not supported'}.**", "",
          f"Agreement of the fold-averaged LightGBM ranking with: path-dependent SHAP ρ = {rho_path:.2f}; "
          f"GAM (exact SHAP) ρ = {rho_gam:.2f}; block permutation importance ρ = {rho_perm:.2f}.", "",
          "Per-haul agreement of path-dependent and interventional SHAP values for the pressures: "
          + "; ".join(f"`{f}` ρ = {v:.2f}" for f, v in agree.items()) + ".", "",
          "## H4 — plastic importance from A2 to A3, both SHAP variants", "",
          "| SHAP | A2 | A3 | A2 − A3 | relative | 95% CI |", "|---|---|---|---|---|---|"]
    for r in h4s:
        L.append(f"| {r['kind']} | {r['A2']:.4f} | {r['A3']:.4f} | {r['diff']:+.4f} | {r['rel']:+.1%} | "
                 f"[{r['lo']:+.4f}, {r['hi']:+.4f}] |")
    L += ["", f"**H4 (C6, both variants must agree): {'supported' if h4_ok else 'not supported'}.**", "",
          "## Ecological-direction check of the pressures (C4)", "",
          "ALE(P90) − ALE(P10); expected negative. Admitted to S if negative in ≥ 20 of 25 LightGBM models.", "",
          "| Pressure | LightGBM negative / 25 | median contrast | RF negative | XGBoost negative | admitted |",
          "|---|---|---|---|---|---|"]
    for f in PRESSURES:
        r = dirs["lgbm"].loc[f]
        L.append(f"| `{f}` | {int(r.negative)} | {r.median_contrast:+.4f} | {int(dirs['rf'].loc[f, 'negative'])} | "
                 f"{int(dirs['xgb'].loc[f, 'negative'])} | {'yes' if f in admitted else '**no**'} |")
    L += ["", f"**Pressures admitted to S: {', '.join(f'`{f}`' for f in admitted) or 'none'}.**", "",
          "![ALE of the pressures](ale_pressures.png)", "",
          "## Feature importance (LightGBM A4, interventional)", "",
          "| Rank | Feature | block | ORI component | mean \\|SHAP\\| | share | GAM | block-permutation RMSE rise |",
          "|---|---|---|---|---|---|---|---|"]
    for f, r in tab.iterrows():
        L.append(f"| {r['rank']} | `{f}` | {r.block} | {r.component} | {r.mean_abs_shap:.4f} | {r.share:.1%} | "
                 f"{r.gam_shap:.4f} | {r.perm_rmse_rise:+.4f} |")
    L += ["", "![Importance](importance.png)", "",
          "Component shares behind W4 (C7, before admissibility): " +
          ", ".join(f"{k} {v:.1%}" for k, v in shares.items()) + ".", "",
          "## Strongest SHAP interactions (LightGBM A4, path-dependent)", "",
          "| a | b | mean \\|interaction\\| |", "|---|---|---|"]
    for _, r in pairs.head(8).iterrows():
        L.append(f"| `{r.a}` | `{r.b}` | {r.mean_abs_interaction:.4f} |")
    L += ["", "Strongest interactions involving litter:", "", "| a | b | mean \\|interaction\\| |", "|---|---|---|"]
    for _, r in plastic_pairs.iterrows():
        L.append(f"| `{r.a}` | `{r.b}` | {r.mean_abs_interaction:.4f} |")
    L += ["", "## Additivity residual of interventional TreeSHAP", "",
          "|sum of SHAP + base value − prediction| per test haul (shap 0.54.1; tree conversion and base "
          "value verified exact, so the residual comes from the interventional algorithm on deep trees).", "",
          "| Model | features | median | 99th pct | max | hauls > 0.001 |", "|---|---|---|---|---|---|"]
    for (m, v), r in resid.iterrows():
        L.append(f"| {LABEL[m]} | {v} | {r['median']:.1e} | {r.p99:.1e} | {r['max']:.3f} | {r.share_over_1e3:.1%} |")
    (out / "P4_explainability.md").write_text("\n".join(L) + "\n")
    print(f"-> {(out / 'P4_explainability.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
