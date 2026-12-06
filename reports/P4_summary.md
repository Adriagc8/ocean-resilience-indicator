# P4 summary — explainability (2026-11-01)

Rules: PREREGISTRATION §7 and clarifications C4–C6 (appended 2026-11-01, before any P4 computation). Full reports: `reports/explain/log_fish_biomass_density/P4_explainability.md` and `reports/explain/shannon/`.

## What ran

- The 25 spatial-CV models (5 folds × 5 seeds) of LightGBM, random forest, XGBoost and GAM on A4, and LightGBM on A2 and A3, for both targets. Each was refitted from its stored P3 configuration; the test predictions are identical to P3.
- TreeSHAP on the outer test hauls, path-dependent and interventional (100 background hauls from the training fold). GAM: exact SHAP (centred term contributions).
- ALE (20 quantile bins) on the training folds; block permutation importance; SHAP interaction values (LightGBM A4).
- Runtime: 45 min on 4 cores.

## Results

| Test | Primary target (biomass) | Secondary (Shannon) |
|---|---|---|
| **H5** stability, LightGBM A4 interventional, mean pairwise ρ (gate ≥ 0.7) | **0.718 → supported** | 0.681 → not supported |
| Same, random forest / XGBoost | 0.80 / 0.76 | 0.76 / 0.61 |
| Path vs interventional, ranking ρ / per-haul ρ for pressures | 0.99 / 0.98–0.99 | 0.99 / 0.96–0.99 |
| LightGBM vs GAM ranking ρ | 0.63 | 0.58 |
| LightGBM vs block permutation ranking ρ | 0.87 | 0.85 |
| **H4** plastic importance A2 → A3 (both SHAP variants must agree) | −14% [CI excludes 0] in both → **supported** | −4% [CI includes 0] → not supported |

### Ecological-direction check (C4; admitted if ALE(P90) − ALE(P10) < 0 in ≥ 20 of 25 models)

| Pressure | Biomass: negative / 25 | admitted | Shannon: negative / 25 | admitted |
|---|---|---|---|---|
| Plastic density | 0 (contrast +0.16) | no | 20 | yes |
| Non-plastic litter density | 23 | yes | 0 | no |
| Trawler hours (3×3) | 25 (contrast −0.17) | yes | 0 | no |
| All-gear hours (cell) | 10 | no | 20 | yes |

### Shape of the plastic effect (H3, "sign and shape not presupposed")

- **Biomass:** non-monotonic. Predicted biomass falls slowly up to about log1p = 3.3 (≈ 26 items km⁻²), then rises steeply above about 4 (≈ 55 items km⁻²) and stays higher. The same shape appears in all 25 models.
- **Shannon:** flat, then a small drop above the same threshold (≈ 55 items km⁻²).
- High-plastic hauls therefore have more fish biomass and slightly lower diversity. This is consistent with litter and fish co-accumulating in the same retention zones rather than with harm. It is a hypothesis for the discussion, not a tested result.
- Plastic is the **4th most important feature** for biomass (5.7% of |SHAP|) yet adds only +0.2% RMSE in the ablation (P3). Its information is largely shared with location and seabed features: its strongest interaction is with slope.

### Most important features (biomass, LightGBM A4)

Slope (10%), mean bottom temperature over 12 months (8.8%), 60-month oxygen variability (6.3%), plastic density (5.7%), depth (5.4%). Shares by ORI component (C7): C 28%, R 59%, S 13%.

### SHAP additivity

shap 0.54.1 interventional TreeSHAP leaves a residual above 0.001 on 0.2–0.6% of LightGBM test hauls (max 0.06) and 1.4% of random forest hauls (max 0.11). Tree conversion and base values are exact. The residual is stored per haul and reported; it does not affect the rankings (path-dependent and interventional rankings agree at ρ = 0.99).

## Consequences for P5 (ORI), applying C3–C7

1. **Shannon cannot feed S or W4.** Its explanations fail the stability gate (§7, applied per target). S comes from the biomass model only. NNDM for Shannon is no longer needed for S; it still completes the P3 tables.
2. **S (biomass) is built from non-plastic litter and trawler effort**, the two pressures whose modelled effect is consistently negative. Plastic is excluded from S, not inverted, because its modelled association with biomass is positive in 25 of 25 models.
3. **W4 is admissible** (biomass passes the gate): w_C ≈ 0.28, w_R ≈ 0.59, w_S ≈ 0.13, to be recomputed in P5 exactly as C7 states.

## Self-check 2

| Planned P4 task (Table 1.3) | Status | Evidence |
|---|---|---|
| TreeSHAP, both variants | Done | 300 tasks; `data/results/<target>/explain/` |
| ALE and SHAP interaction values | Done | `ale_pressures.png`, interaction tables |
| Stability across folds and seeds (H5) | Done | Primary supported (0.718); Shannon not |
| Ecological-direction check | Done | Table above |
| H4 re-tested with interventional SHAP | Done | Supported for biomass with both variants |
| Tests | 55 pass | `make test` |

**Schedule:** P4 was planned for Nov 25 – Dec 6 and is finished on Nov 1.
