"""C28: component validation of the ORI (PREREGISTRATION §8, C28).

C, S and R of ori_v1.parquet, each against the C9 size indicators (LFI, mean
length, mean maximum length): Spearman rho at haul level on the in-AOA hauls;
(a) positive with Holm p < 0.05, Holm over the nine component x indicator
tests; (b) positive in each survey. A component is "validated" if (a) and (b)
hold for at least two of the three indicators.

    reports/ori/C28_components.csv, reports/ori/C28_components.md

    PYTHONPATH=src python -m ori.components
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from models.evaluate import holm
from ori.validate import INDICATORS, SIZE

ROOT = Path(__file__).resolve().parents[2]
ORI = ROOT / "data" / "processed" / "ori_v1.parquet"
REP = ROOT / "reports" / "ori"
COMPONENTS = {"C": "Condition", "S": "Resistance proxy", "R": "Recovery"}


def frame() -> pd.DataFrame:
    o = pd.read_parquet(ORI)
    o = o[o.in_aoa].merge(pd.read_parquet(SIZE), on="_key", how="left")
    return o


def validate(o: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for comp in COMPONENTS:
        for ind, label in INDICATORS.items():
            g = o.dropna(subset=[comp, ind])
            r = spearmanr(g[comp], g[ind])
            by = {sv: spearmanr(x[comp], x[ind]).statistic for sv, x in g.groupby("survey")}
            rows.append({"component": comp, "indicator": label, "n": len(g), "rho": r.statistic, "p": r.pvalue,
                         **{f"rho_{sv}": v for sv, v in by.items()}})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p.to_numpy())
    surveys = [c for c in t.columns if c.startswith("rho_") and c != "rho"]
    t["a"] = (t.p_holm < 0.05) & (t.rho > 0)
    t["b"] = t.a & (t[surveys] > 0).all(axis=1)
    return t


def report(t: pd.DataFrame) -> str:
    L = ["# C28 — component validation", "",
         "PREREGISTRATION §8 and C28. Spearman ρ at haul level, in-AOA hauls; Holm over the nine tests; "
         "(a) positive and Holm p < 0.05; (b) and positive in each survey.", "",
         "| Component | Indicator | n | ρ | p (Holm) | ρ EVHOE | ρ SP-NORTH | (a) | (b) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {COMPONENTS[r.component]} ({r.component}) | {r.indicator} | {r.n} | {r.rho:+.3f} | "
                 f"{r.p_holm:.2g} | {r['rho_EVHOE']:+.3f} | {r['rho_SP-NORTH']:+.3f} | "
                 f"{'✓' if r.a else '✗'} | {'✓' if r.b else '✗'} |")
    L += [""]
    for comp, g in t.groupby("component", sort=False):
        k = int((g.a & g.b).sum())
        L.append(f"- **{COMPONENTS[comp]} ({comp})**: (a) and (b) met for {k} of 3 indicators → "
                 f"{'validated' if k >= 2 else 'not validated'} against the external indicators.")
    return "\n".join(L) + "\n"


def main() -> None:
    t = validate(frame())
    REP.mkdir(parents=True, exist_ok=True)
    t.to_csv(REP / "C28_components.csv", index=False)
    md = report(t)
    (REP / "C28_components.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
