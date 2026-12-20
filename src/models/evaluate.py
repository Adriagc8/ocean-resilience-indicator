"""Model-comparison tables and tests of H1-H4 (PREREGISTRATION §6).

Fold-level metrics (RMSE, MAE, R2 against the test-fold mean, Spearman rho)
for every scheme; the unit of comparison is one (seed, outer fold), 25 for the
spatial and random schemes and 5 for the temporal hold-out. NNDM is
leave-one-out: its metrics pool all hauls of a seed. CIs are percentile
bootstraps (2,000 resamples) over folds, or over hauls for NNDM.

Decision rule: model a is better than b only if the Wilcoxon signed-rank test
on paired fold RMSEs gives Holm-corrected p < 0.05 within the hypothesis
family AND the mean fold RMSE of a is more than 10% lower. The rule is
applied to the spatial block scheme; random, NNDM and temporal results are
reported alongside (H1 row of PREREGISTRATION §6). NNDM folds are single
hauls and the temporal hold-out is one split, so both pair per-haul squared
errors (averaged over seeds) instead of fold RMSEs. H1, H3 and H4 use LightGBM,
the pre-registered primary candidate; H2 compares the ensembles on A4.

    reports/models/<target>/P3_model_comparison.md
    reports/models/<target>/metrics.csv, tests.csv, rmse_by_variant.png

    PYTHONPATH=src python -m models.evaluate --target log_fish_biomass_density
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from models.cv import RESULTS, collect
from models.design import PLASTIC, PRIMARY_TARGET

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "models"

SCHEMES = ("spatial", "random", "nndm", "temporal")
MODEL_ORDER = ["mean", "ridge", "gam", "rf", "lgbm", "xgb"]
MODEL_LABEL = {"mean": "Global mean", "ridge": "Ridge", "gam": "GAM", "rf": "Random forest",
               "lgbm": "LightGBM", "xgb": "XGBoost"}
VARIANT_ORDER = ["A0", "A1", "A2", "A3", "A4", "P"]
ALPHA, MIN_GAIN = 0.05, 0.10
N_BOOT = 2000
PRIMARY_MODEL = "lgbm"
ENSEMBLES, BASELINES = ("rf", "lgbm", "xgb"), ("ridge", "gam")


def fold_metrics(g: pd.DataFrame) -> pd.Series:
    e = g.pred - g.y
    sst = ((g.y - g.y.mean()) ** 2).sum()
    # a constant (or leave-one-out mean) prediction has no meaningful rank correlation
    rho = spearmanr(g.y, g.pred).statistic if g.pred.std() > 0.01 * g.y.std() else np.nan
    return pd.Series({"rmse": np.sqrt((e ** 2).mean()), "mae": e.abs().mean(),
                      "r2": 1 - (e ** 2).sum() / sst if sst > 0 else np.nan,
                      "rho": rho, "n": len(g)})


def units(p: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """One row per (variant, model, unit) with its metrics."""
    keys = ["variant", "model", "seed"] if scheme == "nndm" else ["variant", "model", "seed", "fold"]
    return p.groupby(keys).apply(fold_metrics, include_groups=False).reset_index()


def boot_ci(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    if len(x) < 2:
        return np.nan, np.nan
    m = rng.choice(x, size=(N_BOOT, len(x)), replace=True).mean(1)
    return tuple(np.quantile(m, [0.025, 0.975]))


def nndm_ci(p: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Haul bootstrap of pooled RMSE (all seeds of a haul resampled together)."""
    rows = []
    for (v, m), g in p.groupby(["variant", "model"]):
        se = ((g.pred - g.y) ** 2).groupby(g._key).agg(["sum", "count"])
        idx = rng.integers(0, len(se), size=(N_BOOT, len(se)))
        s, c = se["sum"].to_numpy()[idx].sum(1), se["count"].to_numpy()[idx].sum(1)
        lo, hi = np.quantile(np.sqrt(s / c), [0.025, 0.975])
        rows.append({"variant": v, "model": m, "rmse_lo": lo, "rmse_hi": hi})
    return pd.DataFrame(rows)


def summarise(u: pd.DataFrame, scheme: str, p: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for (v, m), g in u.groupby(["variant", "model"]):
        if scheme == "nndm":
            pooled = fold_metrics(p[(p.variant == v) & (p.model == m)])
            r = {k: pooled[k] for k in ("rmse", "mae", "r2", "rho")}
            r.update(rmse_lo=np.nan, rmse_hi=np.nan, units=len(g))
        else:
            r = {k: g[k].mean() for k in ("rmse", "mae", "r2", "rho")}
            r["rmse_lo"], r["rmse_hi"] = boot_ci(g.rmse.to_numpy(), rng)
            r["units"] = len(g)
        rows.append({"scheme": scheme, "variant": v, "model": m, **r})
    out = pd.DataFrame(rows)
    if scheme == "nndm":
        ci = nndm_ci(p, rng)
        out = out.drop(columns=["rmse_lo", "rmse_hi"]).merge(ci, on=["variant", "model"])
    return out


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def haul_errors(p: pd.DataFrame) -> pd.DataFrame:
    """Squared error per haul, averaged over seeds (NNDM and temporal pairing)."""
    se = p.assign(se=(p.pred - p.y) ** 2)
    return se.groupby(["variant", "model", "_key"]).se.mean().reset_index()


def compare(u: pd.DataFrame, pairs: list[tuple[tuple[str, str], tuple[str, str]]],
            family: str, scheme: str, h: pd.DataFrame | None = None) -> pd.DataFrame:
    """a better than b? pairs of ((variant, model) a, (variant, model) b).

    Spatial and random: Wilcoxon on paired (seed, fold) RMSEs. NNDM (each LOO
    fold is one haul) and the single temporal split: Wilcoxon on paired
    per-haul squared errors; RMSE and gain from the pooled errors.
    """
    rows = []
    for (va, ma), (vb, mb) in pairs:
        if h is not None:
            a = h[(h.variant == va) & (h.model == ma)].set_index("_key").se
            b = h[(h.variant == vb) & (h.model == mb)].set_index("_key").se
            a, b = a.align(b, join="inner")
            ra, rb = np.sqrt(a.mean()), np.sqrt(b.mean())
        else:
            a = u[(u.variant == va) & (u.model == ma)].set_index(["seed", "fold"]).rmse
            b = u[(u.variant == vb) & (u.model == mb)].set_index(["seed", "fold"]).rmse
            a, b = a.align(b, join="inner")
            ra, rb = a.mean(), b.mean()
        gain = (rb - ra) / rb
        p = wilcoxon(a, b).pvalue if len(a) >= 5 and (a != b).any() else np.nan
        rows.append({"family": family, "scheme": scheme, "a": f"{va}/{ma}", "b": f"{vb}/{mb}",
                     "rmse_a": ra, "rmse_b": rb, "gain": gain, "p": p, "pairs": len(a)})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p.fillna(1.0).to_numpy())
    t["better"] = (t.p_holm < ALPHA) & (t.gain > MIN_GAIN)
    return t


def families() -> dict[str, list]:
    pm = PRIMARY_MODEL
    return {
        "H1": [(("A4", pm), (v, pm)) for v in ("A0", "A1", "P")],
        "H2": [(("A4", e), ("A4", b)) for e in ENSEMBLES for b in BASELINES],
        "H3": [(("A2", pm), ("A1", pm))],
        # admissibility of the modelled resistance S (PREREGISTRATION §8)
        "gate": [(("A4", m), ("A4", "mean")) for m in ("ridge", "gam") + ENSEMBLES],
    }


def gains_h3(u: pd.DataFrame) -> dict:
    """(A1-A0 gain) - (A2-A1 gain) per fold, mean and bootstrap CI."""
    r = {v: u[(u.variant == v) & (u.model == PRIMARY_MODEL)].set_index(["seed", "fold"]).rmse
         for v in ("A0", "A1", "A2")}
    d = ((r["A0"] - r["A1"]) - (r["A1"] - r["A2"])).dropna()
    lo, hi = boot_ci(d.to_numpy(), np.random.default_rng(1))
    return {"ocean_gain": float((r["A0"] - r["A1"]).mean()),
            "plastic_gain": float((r["A1"] - r["A2"]).mean()),
            "diff": float(d.mean()), "lo": lo, "hi": hi}


def shap_h4(tgt: str) -> dict | None:
    """Plastic importance (sum of mean |SHAP| of A2 features) in A2 minus A3."""
    rows = []
    for p in (RESULTS / tgt / "spatial").glob(f"s*_f*_A[23]_{PRIMARY_MODEL}.shap.parquet"):
        seed, fold, variant = p.name.split("_")[:3]
        s = pd.read_parquet(p)
        plastic = s[s.feature.isin(PLASTIC)].mean_abs_shap.sum()
        rows.append({"seed": seed, "fold": fold, "variant": variant, "plastic": plastic,
                     "share": plastic / s.mean_abs_shap.sum()})
    if not rows:
        return None
    t = pd.DataFrame(rows).pivot_table(index=["seed", "fold"], columns="variant",
                                       values=["plastic", "share"])
    d = (t["plastic"]["A2"] - t["plastic"]["A3"]).dropna()
    ds = (t["share"]["A2"] - t["share"]["A3"]).dropna()
    rng = np.random.default_rng(2)
    lo, hi = boot_ci(d.to_numpy(), rng)
    slo, shi = boot_ci(ds.to_numpy(), rng)
    return {"A2": float(t["plastic"]["A2"].mean()), "A3": float(t["plastic"]["A3"].mean()),
            "diff": float(d.mean()), "lo": lo, "hi": hi, "share_A2": float(t["share"]["A2"].mean()),
            "share_A3": float(t["share"]["A3"].mean()), "share_diff": float(ds.mean()),
            "share_lo": slo, "share_hi": shi, "pairs": len(d)}


def plot(metrics: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = dict(zip(["ridge", "gam", "rf", "lgbm", "xgb"],
                       ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
    markers = dict(zip(colours, ["o", "s", "^", "D", "v"]))
    schemes = [s for s in SCHEMES if s in set(metrics.scheme)]
    # Presentation only: 2 x 2 panels, larger labels and markers (same data as before).
    ncol = min(2, len(schemes))
    nrow = int(np.ceil(len(schemes) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.3 * nrow + 0.4), sharey=True,
                             squeeze=False)
    axes = axes.ravel()
    x = np.arange(len(VARIANT_ORDER))
    for ax, sc in zip(axes, schemes):
        m = metrics[metrics.scheme == sc]
        ref = m[m.model == "mean"].rmse.mean()
        ax.axhline(ref, color="#898781", lw=1.2, ls="--")
        for mod, c in colours.items():
            r = m[m.model == mod].set_index("variant").rmse.reindex(VARIANT_ORDER)
            kw = dict(color=c, marker=markers[mod], ms=6.5, mec="white", mew=0.6)
            ax.plot(x[:5], r.iloc[:5], lw=1.6, label=MODEL_LABEL[mod], **kw)
            ax.plot(x[5], r.iloc[5], ls="none", **kw)
        ax.set_xticks(x, VARIANT_ORDER)
        ax.set_title({"spatial": "Spatial blocks", "random": "Random",
                      "nndm": "NNDM (leave-one-out)", "temporal": "Temporal hold-out"}[sc],
                     fontsize=10)
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    for ax in axes[len(schemes):]:
        ax.set_visible(False)
    for ax in axes[::ncol]:
        ax.set_ylabel("RMSE", fontsize=10)
    for ax in axes[(nrow - 1) * ncol:]:
        ax.set_xlabel("Feature set", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#898781", lw=1.2, ls="--"))
    labels.append("Global mean")
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center",
               ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, dpi=200)


def fmt(x, nd=3):
    return "–" if pd.isna(x) else f"{x:.{nd}f}"


def report(tgt: str, metrics: pd.DataFrame, tests: pd.DataFrame, h3: dict | None,
           h4: dict | None, out: Path) -> None:
    L = [f"# P3 model comparison — `{tgt}`", "",
         "Generated by `models.evaluate`. Decision rule (PREREGISTRATION §6): better only if "
         "Holm-corrected Wilcoxon p < 0.05 **and** mean fold RMSE more than 10% lower; "
         "applied to the spatial block scheme. Spatial and random pair 25 (seed, fold) RMSEs; "
         "NNDM and temporal pair per-haul squared errors averaged over the five seeds. "
         "Temporal CIs cover seed variation only (one split).", ""]
    for sc in [s for s in SCHEMES if s in set(metrics.scheme)]:
        m = metrics[metrics.scheme == sc]
        L += [f"## RMSE, {sc}", "", "| Model | " + " | ".join(VARIANT_ORDER) + " |",
              "|---|" + "---|" * len(VARIANT_ORDER)]
        for mod in MODEL_ORDER:
            r = m[m.model == mod].set_index("variant")
            if r.empty:
                continue
            cells = [f"{fmt(r.rmse.get(v))} [{fmt(r.rmse_lo.get(v), 2)}, {fmt(r.rmse_hi.get(v), 2)}]"
                     if v in r.index else "–" for v in VARIANT_ORDER]
            L.append(f"| {MODEL_LABEL[mod]} | " + " | ".join(cells) + " |")
        a4 = m[m.variant == "A4"].set_index("model")
        L += ["", f"A4, other metrics: " + "; ".join(
            f"{MODEL_LABEL[k]} R² {fmt(a4.r2.get(k), 2)}, ρ {fmt(a4.rho.get(k), 2)}"
            for k in MODEL_ORDER if k in a4.index), ""]

    if {"spatial", "random"} <= set(metrics.scheme):
        s = metrics[metrics.scheme == "spatial"].set_index(["variant", "model"]).rmse
        r = metrics[metrics.scheme == "random"].set_index(["variant", "model"]).rmse
        opt = ((s - r) / s).unstack("variant").reindex(columns=VARIANT_ORDER)
        L += ["## Optimism of random CV", "",
              "(spatial − random) / spatial RMSE; positive = random CV looks better than spatial.", "",
              "| Model | " + " | ".join(VARIANT_ORDER) + " |", "|---|" + "---|" * len(VARIANT_ORDER)]
        for mod in MODEL_ORDER:
            if mod in opt.index:
                L.append(f"| {MODEL_LABEL[mod]} | " + " | ".join(f"{x:+.1%}" for x in opt.loc[mod]) + " |")
        L.append("")

    L += ["## Hypothesis tests", ""]
    for fam, label in [("H1", "H1 — the full model (A4) beats A0, A1 and plastic-only (LightGBM)"),
                       ("H2", "H2 — tree ensembles beat ridge and GAM (A4)"),
                       ("H3", "H3 — plastics add value over oceanography (LightGBM, A2 vs A1)")]:
        t = tests[tests.family == fam]
        if t.empty:
            continue
        L += [f"### {label}", "", "| Scheme | a | b | RMSE a | RMSE b | gain | p (Holm) | better |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            L.append(f"| {r.scheme} | {r.a} | {r.b} | {r.rmse_a:.3f} | {r.rmse_b:.3f} | "
                     f"{r.gain:+.1%} | {fmt(r.p_holm, 4)} | {'**yes**' if r.better else 'no'} |")
        sp = t[t.scheme == "spatial"]
        if fam == "H1":
            verdict = sp.better.all()
        elif fam == "H2":
            verdict = any(sp[sp.a == f"A4/{e}"].better.all() and len(sp[sp.a == f"A4/{e}"]) == 2
                          for e in ENSEMBLES)
        else:
            verdict = bool(sp.better.all()) and h3 is not None and h3["diff"] > 0
        L += ["", f"**{fam} under spatial block CV: {'supported' if verdict else 'not supported'}.**", ""]
        if fam == "H3" and h3:
            L += [f"Ocean gain (A0→A1) {h3['ocean_gain']:+.3f}, plastic gain (A1→A2) "
                  f"{h3['plastic_gain']:+.3f}; difference {h3['diff']:+.3f} "
                  f"[{fmt(h3['lo'])}, {fmt(h3['hi'])}] (RMSE units, positive = ocean gain larger).", ""]
    t = tests[tests.family == "gate"]
    if not t.empty:
        L += ["### Baseline gate for the modelled resistance (PREREGISTRATION §8)", "",
              "Each A4 model against the global mean, same rule. §8 admits the sensitivity-based "
              "resistance proxy only from a model that passes.", "",
              "| Scheme | model | RMSE | global mean | gain | p (Holm) | better |",
              "|---|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            L.append(f"| {r.scheme} | {r.a} | {r.rmse_a:.3f} | {r.rmse_b:.3f} | {r.gain:+.1%} | "
                     f"{fmt(r.p_holm, 4)} | {'**yes**' if r.better else 'no'} |")
        passed = sorted(set(t[t.better].scheme))
        L += ["", f"**Schemes in which at least one model passes: {', '.join(passed) or 'none'}.**", ""]
    if h4:
        sup = h4["diff"] > 0 and h4["lo"] > 0
        L += ["### H4 — plastic importance falls when fishing effort enters (LightGBM, A2 vs A3)", "",
              "Path-dependent TreeSHAP on the spatial test folds; plastic importance = summed mean "
              "|SHAP| of the two litter features.", "",
              f"- A2 {h4['A2']:.4f}, A3 {h4['A3']:.4f}; A2 − A3 = {h4['diff']:+.4f} "
              f"[{fmt(h4['lo'], 4)}, {fmt(h4['hi'], 4)}] over {h4['pairs']} folds",
              f"- Share of total |SHAP|: {h4['share_A2']:.1%} → {h4['share_A3']:.1%} "
              f"(difference {h4['share_diff']:+.1%} [{h4['share_lo']:+.1%}, {h4['share_hi']:+.1%}])", "",
              f"**H4: {'supported' if sup else 'not supported'}.**", ""]
    L += ["![RMSE by feature set](rmse_by_variant.png)", ""]
    out.write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=PRIMARY_TARGET)
    tgt = ap.parse_args().target
    out = REP / tgt
    out.mkdir(parents=True, exist_ok=True)

    metrics, tests, h3 = [], [], None
    for sc in SCHEMES:
        if not (RESULTS / tgt / sc).exists():
            continue
        p = collect(tgt, sc)
        u = units(p, sc)
        metrics.append(summarise(u, sc, p))
        for fam, pairs in families().items():
            have = set(zip(u.variant, u.model))
            pairs = [pr for pr in pairs if pr[0] in have and pr[1] in have]
            if pairs:
                h = haul_errors(p) if sc in ("nndm", "temporal") else None
                tests.append(compare(u, pairs, fam, sc, h))
        if sc == "spatial":
            h3 = gains_h3(u)
    metrics, tests = pd.concat(metrics, ignore_index=True), pd.concat(tests, ignore_index=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    tests.to_csv(out / "tests.csv", index=False)
    plot(metrics, out / "rmse_by_variant.png")
    report(tgt, metrics, tests, h3, shap_h4(tgt), out / "P3_model_comparison.md")
    print(f"-> {(out / 'P3_model_comparison.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
