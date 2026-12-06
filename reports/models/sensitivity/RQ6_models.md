# RQ6 — model-level sensitivity (primary target)

Rules: PREREGISTRATION §6, §9, C12, C23. Spatial block CV, seeds 0–4 × 5 folds, random forest, LightGBM and the global mean; same tuning and decision rule as P3 (Holm p < 0.05 and > 10% RMSE gain). Gate: best of random forest and LightGBM A4 against the global mean. H2 not testable (ridge and GAM not rerun).

## RMSE and fit, A4

| Setting | hauls | Global mean | Random forest | LightGBM | R² RF | R² LightGBM |
|---|---|---|---|---|---|---|
| Primary (P3) | 1,993 | 1.157 | 1.096 | 1.106 | 0.07 | 0.05 |
| Extended set | 2,327 | 1.147 | 1.084 | 1.094 | 0.06 | 0.04 |
| Without DataType C | 1,840 | 1.156 | 1.099 | 1.106 | 0.07 | 0.06 |
| Without depth mismatch | 1,862 | 1.170 | 1.107 | 1.118 | 0.07 | 0.05 |
| Blocks 75 km | 1,993 | 1.152 | 1.076 | 1.079 | 0.11 | 0.11 |
| Blocks 225 km | 1,993 | 1.161 | 1.107 | 1.116 | 0.08 | 0.06 |

## Verdicts

| Setting | H1 gain vs A0 / A1 / P | H1 | H3 gain (p Holm) | ocean − plastic gain | H3 | gate gain (model) | gate | H4 path A2 − A3 [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Primary (P3) | +3.3% / +0.4% / +3.6% | not supported | +0.2% (0.17) | +0.032 | not supported | +5.3% (rf) | fail | +0.0115 [+0.0024, +0.0211] |
| Extended set | +2.1% / +0.3% / +3.9% | not supported | -0.1% (0.62) | +0.021 | not supported | +5.4% (rf) | fail | +0.0162 [+0.0080, +0.0253] |
| Without DataType C | +2.9% / +0.9% / +4.0% | not supported | +0.2% (0.23) | +0.021 | not supported | +5.0% (rf) | fail | +0.0043 [-0.0043, +0.0132] |
| Without depth mismatch | +2.9% / -0.0% / +3.8% | not supported | -0.1% (0.49) | +0.034 | not supported | +5.4% (rf) | fail | +0.0061 [-0.0028, +0.0145] |
| Blocks 75 km | +4.6% / +1.3% / +5.4% | not supported | +0.5% (0.045) | +0.032 | not supported | +6.6% (rf) | fail | +0.0102 [+0.0023, +0.0180] |
| Blocks 225 km | +2.5% / -0.2% / +3.0% | not supported | +0.3% (0.21) | +0.028 | not supported | +4.6% (rf) | fail | +0.0048 [-0.0030, +0.0121] |

Verdicts that differ from the primary: none.

