# P4 explainability — `shannon`

Spatial block CV models (25 = 5 folds × 5 seeds), refitted from the stored P3 configurations (test predictions identical to P3). SHAP on the outer test hauls; ALE on the training folds. Rules: PREREGISTRATION clarifications C4–C6 (2026-11-01).

## H5 — stability of explanations (gate for W4 and S)

| Model | SHAP | models | mean pairwise ρ | 5th pct | min |
|---|---|---|---|---|---|
| LightGBM | interv | 25 | 0.681 | 0.461 | 0.269 |
| LightGBM | path | 25 | 0.688 | 0.498 | 0.314 |
| Random forest | interv | 25 | 0.763 | 0.640 | 0.560 |
| Random forest | path | 25 | 0.750 | 0.606 | 0.495 |
| XGBoost | interv | 25 | 0.609 | 0.383 | 0.226 |
| XGBoost | path | 25 | 0.603 | 0.374 | 0.172 |
| GAM | interv | 25 | 0.642 | 0.374 | 0.290 |

**Gate (LightGBM, interventional): mean ρ = 0.681 → fails (≥ 0.7). H5 not supported.**

Agreement of the fold-averaged LightGBM ranking with: path-dependent SHAP ρ = 0.99; GAM (exact SHAP) ρ = 0.58; block permutation importance ρ = 0.85.

Per-haul agreement of path-dependent and interventional SHAP values for the pressures: `log_plastic_density` ρ = 0.99; `log_nonplastic_density` ρ = 0.98; `log_trawl_h_3x3` ρ = 0.98; `log_fish_h_cell` ρ = 0.96.

## H4 — plastic importance from A2 to A3, both SHAP variants

| SHAP | A2 | A3 | A2 − A3 | relative | 95% CI |
|---|---|---|---|---|---|
| path | 0.0167 | 0.0161 | +0.0006 | +3.6% | [-0.0012, +0.0022] |
| interv | 0.0168 | 0.0162 | +0.0006 | +3.9% | [-0.0012, +0.0024] |

**H4 (C6, both variants must agree): not supported.**

## Ecological-direction check of the pressures (C4)

ALE(P90) − ALE(P10); expected negative. Admitted to S if negative in ≥ 20 of 25 LightGBM models.

| Pressure | LightGBM negative / 25 | median contrast | RF negative | XGBoost negative | admitted |
|---|---|---|---|---|---|
| `log_plastic_density` | 20 | -0.0089 | 23 | 18 | yes |
| `log_nonplastic_density` | 0 | +0.0163 | 1 | 2 | **no** |
| `log_trawl_h_3x3` | 0 | +0.0404 | 0 | 0 | **no** |
| `log_fish_h_cell` | 20 | -0.0071 | 17 | 16 | yes |

**Pressures admitted to S: `log_plastic_density`, `log_fish_h_cell`.**

![ALE of the pressures](ale_pressures.png)

## Feature importance (LightGBM A4, interventional)

| Rank | Feature | block | ORI component | mean \|SHAP\| | share | GAM | block-permutation RMSE rise |
|---|---|---|---|---|---|---|---|
| 1 | `temp_bottom_mean12` | A1_ocean | R | 0.0765 | 14.8% | 0.0492 | +0.0208 |
| 2 | `survey` | design | C | 0.0462 | 8.9% | 0.1831 | +0.0089 |
| 3 | `dist_coast_km` | A0_geography | C | 0.0313 | 6.1% | 0.0524 | +0.0036 |
| 4 | `temp_bottom_sd60` | A4_context | R | 0.0249 | 4.8% | 0.0630 | +0.0026 |
| 5 | `o2_bottom_sd60` | A4_context | R | 0.0243 | 4.7% | 0.0299 | +0.0038 |
| 6 | `depth_m` | A0_geography | C | 0.0221 | 4.3% | 0.0654 | +0.0034 |
| 7 | `year` | design | C | 0.0218 | 4.2% | 0.0242 | +0.0055 |
| 8 | `no3_bottom` | A1_ocean | R | 0.0211 | 4.1% | 0.1442 | +0.0006 |
| 9 | `chl_surface_mean6` | A1_ocean | R | 0.0209 | 4.0% | 0.0553 | +0.0029 |
| 10 | `log_trawl_h_3x3` | A3_fishing | S | 0.0209 | 4.0% | 0.0367 | +0.0021 |
| 11 | `ssh_anom` | A1_ocean | R | 0.0204 | 3.9% | 0.0396 | +0.0028 |
| 12 | `temp_bottom_anom` | A1_ocean | R | 0.0173 | 3.4% | 0.0296 | +0.0016 |
| 13 | `temp_bottom_ac1_60` | A4_context | R | 0.0150 | 2.9% | 0.0542 | +0.0029 |
| 14 | `slope_deg` | A4_context | C | 0.0149 | 2.9% | 0.0203 | +0.0020 |
| 15 | `mld` | A1_ocean | R | 0.0144 | 2.8% | 0.0616 | +0.0007 |
| 16 | `sal_bottom` | A1_ocean | R | 0.0142 | 2.7% | 0.0271 | +0.0013 |
| 17 | `o2_bottom_mean12` | A1_ocean | R | 0.0133 | 2.6% | 0.0353 | -0.0002 |
| 18 | `npp_mean12` | A1_ocean | R | 0.0124 | 2.4% | 0.0467 | +0.0007 |
| 19 | `o2_bottom` | A1_ocean | R | 0.0116 | 2.2% | 0.0298 | +0.0008 |
| 20 | `o2_bottom_ac1_60` | A4_context | R | 0.0108 | 2.1% | 0.0195 | +0.0007 |
| 21 | `dist_river_mouth_km` | A4_context | C | 0.0107 | 2.1% | 0.0871 | -0.0008 |
| 22 | `cur_bottom` | A1_ocean | R | 0.0107 | 2.1% | 0.0223 | +0.0002 |
| 23 | `strat` | A1_ocean | R | 0.0103 | 2.0% | 0.0536 | +0.0006 |
| 24 | `log_plastic_density` | A2_plastic | S | 0.0098 | 1.9% | 0.0237 | +0.0000 |
| 25 | `chl_surface_anom` | A1_ocean | R | 0.0093 | 1.8% | 0.0076 | +0.0008 |
| 26 | `log_nonplastic_density` | A2_plastic | S | 0.0064 | 1.2% | 0.0226 | +0.0003 |
| 27 | `log_fish_h_cell` | A3_fishing | S | 0.0054 | 1.0% | 0.0159 | -0.0005 |

![Importance](importance.png)

Component shares behind W4 (C7, before admissibility): C 28.4%, R 63.4%, S 8.2%.

## Strongest SHAP interactions (LightGBM A4, path-dependent)

| a | b | mean \|interaction\| |
|---|---|---|
| `survey` | `temp_bottom_mean12` | 0.0167 |
| `ssh_anom` | `temp_bottom_mean12` | 0.0107 |
| `dist_coast_km` | `temp_bottom_mean12` | 0.0094 |
| `depth_m` | `survey` | 0.0082 |
| `log_trawl_h_3x3` | `temp_bottom_mean12` | 0.0076 |
| `chl_surface_mean6` | `temp_bottom_mean12` | 0.0075 |
| `o2_bottom_sd60` | `temp_bottom_mean12` | 0.0069 |
| `temp_bottom_mean12` | `year` | 0.0068 |

Strongest interactions involving litter:

| a | b | mean \|interaction\| |
|---|---|---|
| `log_plastic_density` | `temp_bottom_mean12` | 0.0026 |
| `log_plastic_density` | `npp_mean12` | 0.0019 |
| `log_plastic_density` | `temp_bottom_anom` | 0.0019 |
| `log_plastic_density` | `survey` | 0.0018 |
| `chl_surface_mean6` | `log_plastic_density` | 0.0015 |

## Additivity residual of interventional TreeSHAP

|sum of SHAP + base value − prediction| per test haul (shap 0.54.1; tree conversion and base value verified exact, so the residual comes from the interventional algorithm on deep trees).

| Model | features | median | 99th pct | max | hauls > 0.001 |
|---|---|---|---|---|---|
| LightGBM | A2 | 3.1e-08 | 8.3e-05 | 0.008 | 0.1% |
| LightGBM | A3 | 3.2e-08 | 9.6e-05 | 0.020 | 0.1% |
| LightGBM | A4 | 3.4e-08 | 2.7e-04 | 0.010 | 0.2% |
| Random forest | A4 | 3.2e-05 | 1.5e-03 | 0.011 | 1.3% |
| XGBoost | A4 | 3.4e-07 | 1.6e-06 | 0.000 | 0.0% |
