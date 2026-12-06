# P4 explainability — `log_fish_biomass_density`

Spatial block CV models (25 = 5 folds × 5 seeds), refitted from the stored P3 configurations (test predictions identical to P3). SHAP on the outer test hauls; ALE on the training folds. Rules: PREREGISTRATION clarifications C4–C6 (2026-11-01).

## H5 — stability of explanations (gate for W4 and S)

| Model | SHAP | models | mean pairwise ρ | 5th pct | min |
|---|---|---|---|---|---|
| LightGBM | interv | 25 | 0.718 | 0.558 | 0.463 |
| LightGBM | path | 25 | 0.724 | 0.570 | 0.452 |
| Random forest | interv | 25 | 0.802 | 0.704 | 0.631 |
| Random forest | path | 25 | 0.809 | 0.700 | 0.621 |
| XGBoost | interv | 25 | 0.758 | 0.618 | 0.515 |
| XGBoost | path | 25 | 0.761 | 0.632 | 0.489 |
| GAM | interv | 25 | 0.596 | 0.350 | 0.239 |

**Gate (LightGBM, interventional): mean ρ = 0.718 → passes (≥ 0.7). H5 supported.**

Agreement of the fold-averaged LightGBM ranking with: path-dependent SHAP ρ = 0.99; GAM (exact SHAP) ρ = 0.63; block permutation importance ρ = 0.87.

Per-haul agreement of path-dependent and interventional SHAP values for the pressures: `log_plastic_density` ρ = 0.99; `log_nonplastic_density` ρ = 0.98; `log_trawl_h_3x3` ρ = 0.98; `log_fish_h_cell` ρ = 0.98.

## H4 — plastic importance from A2 to A3, both SHAP variants

| SHAP | A2 | A3 | A2 − A3 | relative | 95% CI |
|---|---|---|---|---|---|
| path | 0.0810 | 0.0695 | +0.0115 | +14.1% | [+0.0028, +0.0215] |
| interv | 0.0823 | 0.0704 | +0.0119 | +14.4% | [+0.0023, +0.0227] |

**H4 (C6, both variants must agree): supported.**

## Ecological-direction check of the pressures (C4)

ALE(P90) − ALE(P10); expected negative. Admitted to S if negative in ≥ 20 of 25 LightGBM models.

| Pressure | LightGBM negative / 25 | median contrast | RF negative | XGBoost negative | admitted |
|---|---|---|---|---|---|
| `log_plastic_density` | 0 | +0.1576 | 0 | 0 | **no** |
| `log_nonplastic_density` | 23 | -0.0231 | 4 | 20 | yes |
| `log_trawl_h_3x3` | 25 | -0.1681 | 25 | 25 | yes |
| `log_fish_h_cell` | 10 | +0.0052 | 22 | 14 | **no** |

**Pressures admitted to S: `log_nonplastic_density`, `log_trawl_h_3x3`.**

![ALE of the pressures](ale_pressures.png)

## Feature importance (LightGBM A4, interventional)

| Rank | Feature | block | ORI component | mean \|SHAP\| | share | GAM | block-permutation RMSE rise |
|---|---|---|---|---|---|---|---|
| 1 | `slope_deg` | A4_context | C | 0.1207 | 10.0% | 0.1124 | +0.0283 |
| 2 | `temp_bottom_mean12` | A1_ocean | R | 0.1064 | 8.8% | 0.0617 | +0.0144 |
| 3 | `o2_bottom_sd60` | A4_context | R | 0.0755 | 6.3% | 0.1552 | +0.0078 |
| 4 | `log_plastic_density` | A2_plastic | S | 0.0687 | 5.7% | 0.0615 | +0.0115 |
| 5 | `depth_m` | A0_geography | C | 0.0655 | 5.4% | 0.1051 | +0.0131 |
| 6 | `no3_bottom` | A1_ocean | R | 0.0588 | 4.9% | 0.2860 | +0.0042 |
| 7 | `dist_coast_km` | A0_geography | C | 0.0580 | 4.8% | 0.1733 | +0.0103 |
| 8 | `dist_river_mouth_km` | A4_context | C | 0.0518 | 4.3% | 0.2430 | +0.0013 |
| 9 | `log_trawl_h_3x3` | A3_fishing | S | 0.0516 | 4.3% | 0.1009 | +0.0042 |
| 10 | `temp_bottom_sd60` | A4_context | R | 0.0470 | 3.9% | 0.1451 | +0.0047 |
| 11 | `sal_bottom` | A1_ocean | R | 0.0455 | 3.8% | 0.0387 | +0.0055 |
| 12 | `o2_bottom_mean12` | A1_ocean | R | 0.0388 | 3.2% | 0.0624 | +0.0052 |
| 13 | `year` | design | C | 0.0388 | 3.2% | 0.0405 | +0.0063 |
| 14 | `cur_bottom` | A1_ocean | R | 0.0372 | 3.1% | 0.0761 | +0.0011 |
| 15 | `strat` | A1_ocean | R | 0.0343 | 2.9% | 0.0928 | +0.0015 |
| 16 | `chl_surface_mean6` | A1_ocean | R | 0.0336 | 2.8% | 0.0611 | +0.0016 |
| 17 | `ssh_anom` | A1_ocean | R | 0.0331 | 2.8% | 0.0412 | +0.0015 |
| 18 | `temp_bottom_ac1_60` | A4_context | R | 0.0310 | 2.6% | 0.0384 | +0.0040 |
| 19 | `temp_bottom_anom` | A1_ocean | R | 0.0306 | 2.5% | 0.0548 | +0.0000 |
| 20 | `o2_bottom_ac1_60` | A4_context | R | 0.0297 | 2.5% | 0.0298 | -0.0014 |
| 21 | `mld` | A1_ocean | R | 0.0295 | 2.5% | 0.0477 | -0.0024 |
| 22 | `npp_mean12` | A1_ocean | R | 0.0292 | 2.4% | 0.1161 | -0.0003 |
| 23 | `o2_bottom` | A1_ocean | R | 0.0280 | 2.3% | 0.0749 | +0.0012 |
| 24 | `chl_surface_anom` | A1_ocean | R | 0.0229 | 1.9% | 0.0167 | -0.0006 |
| 25 | `log_fish_h_cell` | A3_fishing | S | 0.0224 | 1.9% | 0.0592 | -0.0005 |
| 26 | `log_nonplastic_density` | A2_plastic | S | 0.0125 | 1.0% | 0.0248 | +0.0005 |
| 27 | `survey` | design | C | 0.0024 | 0.2% | 0.0399 | +0.0002 |

![Importance](importance.png)

Component shares behind W4 (C7, before admissibility): C 28.0%, R 59.1%, S 12.9%.

## Strongest SHAP interactions (LightGBM A4, path-dependent)

| a | b | mean \|interaction\| |
|---|---|---|
| `slope_deg` | `temp_bottom_mean12` | 0.0254 |
| `depth_m` | `slope_deg` | 0.0240 |
| `dist_coast_km` | `slope_deg` | 0.0202 |
| `dist_coast_km` | `temp_bottom_mean12` | 0.0196 |
| `temp_bottom_mean12` | `year` | 0.0192 |
| `slope_deg` | `temp_bottom_sd60` | 0.0166 |
| `o2_bottom_sd60` | `slope_deg` | 0.0159 |
| `log_plastic_density` | `slope_deg` | 0.0157 |

Strongest interactions involving litter:

| a | b | mean \|interaction\| |
|---|---|---|
| `log_plastic_density` | `slope_deg` | 0.0157 |
| `cur_bottom` | `log_plastic_density` | 0.0111 |
| `log_plastic_density` | `o2_bottom_sd60` | 0.0088 |
| `log_plastic_density` | `o2_bottom_ac1_60` | 0.0086 |
| `log_plastic_density` | `no3_bottom` | 0.0084 |

## Additivity residual of interventional TreeSHAP

|sum of SHAP + base value − prediction| per test haul (shap 0.54.1; tree conversion and base value verified exact, so the residual comes from the interventional algorithm on deep trees).

| Model | features | median | 99th pct | max | hauls > 0.001 |
|---|---|---|---|---|---|
| LightGBM | A2 | 1.2e-07 | 1.4e-04 | 0.051 | 0.3% |
| LightGBM | A3 | 1.4e-07 | 9.8e-05 | 0.060 | 0.2% |
| LightGBM | A4 | 1.4e-07 | 3.6e-04 | 0.062 | 0.6% |
| Random forest | A4 | 5.3e-05 | 2.6e-03 | 0.108 | 1.4% |
| XGBoost | A4 | 2.1e-06 | 1.3e-05 | 0.000 | 0.0% |
