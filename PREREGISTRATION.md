# Pre-registration of the experimental protocol

**Thesis:** Machine Learning for Ocean Resilience Assessment Using Plastic Pollution, Biodiversity and Oceanographic Data (UOC MSc Data Science, 2026-1)
**Written:** 2026-10-25, before any model is fitted, including the baseline whose residuals set the spatial block size.
**Binds to dataset:** `data/processed/dataset_v1.parquet`, SHA-256 `0a3e5e1b91e8c00372423cd5fa8b5d0b5da8dd9e23dd408e2601cea2679b90a6`
**Integrity:** the SHA-256 of this file is recorded in `PREREGISTRATION.sha256`. The file is not edited after that. Any later deviation is written in a dated *Deviations* section appended at the end, with its reason, and is reported in the thesis.

---

## 1. Data

| Item | Declaration |
|---|---|
| Region and period | Cantabrian Sea and Bay of Biscay (DATRAS SP-NORTH, EVHOE), 2012–2022 |
| Analysis sets | **Primary: 1,993 hauls** (measured wing spread), headline results. **Extended: 2,327 hauls** (adds 334 with imputed wing spread, D14), sensitivity. Two hauls of the frozen 1,995 are excluded because their wing spread is recorded as 0. |
| Unit of analysis | One trawl haul |
| Densities | Items or kg per km² of wing-swept area, the same denominator on every side of every comparison (D6, D17) |
| Taxonomic scope | Fish only (Actinopteri, Elasmobranchii, Holocephali, Myxini, Petromyzonti). Invertebrates are recorded inconsistently between the surveys and between years |
| Catch units | DataType C (EVHOE 2018, 153 hauls) converted to per-haul values with HaulDur/60 |

## 2. Responses

| Role | Variable |
|---|---|
| Primary target (task A) | `log_fish_biomass_density` = log1p(fish kg km⁻²), single-stage model, no hurdle (D7, D8) |
| Secondary target | `shannon` (fish) |
| Condition component $C$ of the ORI | Observed Hill numbers q1 and q2 (fish), combined with biomass density as declared in §8 |
| Sensitivity variant | `q0_cov`, richness at sample coverage 0.99 |

Coverage-standardised richness is not the headline metric because DATRAS numbers are raised from subsamples, which removes singletons and makes coverage-based rarefaction discard most species; every haul is a fixed-effort tow, and q1 and q2 depend only weakly on sample size.

## 3. Predictors and ablation blocks

27 features (`data/processed/dataset_v1_dictionary.csv`). **Survey and year enter every model, A0 included**, as design covariates (D13, D18).

| Model | Adds | Features |
|---|---|---|
| A0 | Geography | depth, distance to coast |
| A1 | + Oceanography | bottom temperature anomaly and 12-month mean, bottom salinity, bottom oxygen and its 12-month mean, bottom current speed, mixed layer depth, stratification, chlorophyll anomaly and 6-month mean, 12-month net primary production, bottom nitrate, sea surface height anomaly |
| A2 | + Plastic pollution | log plastic density, log non-plastic litter density |
| A3 | + Fishing effort | log trawler hours (3×3 cells, haul year), log all-gear hours (haul cell, haul year) |
| A4 | + Remaining context (full model) | slope, distance to river mouth, 60-month SD and lag-1 autocorrelation of bottom temperature and of bottom oxygen |

Plastic and total litter density correlate at ρ = 0.97, so total litter is replaced by non-plastic litter. Fishing-effort features are compared across years only together with the year term (AIS coverage grows over the period).

## 4. Validation

1. **Spatial block size.** A baseline ordinary least squares model of the primary target on the design covariates and A0 features is fitted to the primary set for this purpose only. The empirical semivariogram of its residuals is computed from pairs of hauls in the same survey and year, with 10 km lags up to 300 km, and an exponential model is fitted. The block side is the practical range rounded up to the next 10 km, bounded to [30, 150] km. This baseline is not reported as a result.
2. **Spatial block cross-validation, K = 5.** Square blocks of that side; blocks are assigned to folds so that each fold's survey and depth-stratum (shelf < 200 m, slope ≥ 200 m) composition stays close to the whole set. No block appears in both training and test data of a fold.
3. **Random 5-fold CV and NNDM CV** are run on the same models and reported alongside, not instead of, the spatial result.
4. **Temporal hold-out:** train on 2012–2019, test on 2020–2022.
5. **Tuning** is nested: 3-fold spatial block CV inside each training fold, random search of 50 configurations for each tree ensemble.
6. **Seeds:** 0, 1, 2, 3, 4. Every repeated analysis uses all five.

## 5. Models

| Tier | Model |
|---|---|
| Reference | Global mean |
| Baselines | Ridge regression; GAM |
| Tree ensembles | Random forest; LightGBM (primary candidate); XGBoost |

Spatial deep learning, SVR and MLP are out of scope.

## 6. Metrics, tests and decision rules

- Metrics: RMSE (primary), MAE, R², Spearman ρ; bootstrap 95% CI over folds.
- Model-versus-model: Wilcoxon signed-rank test on paired fold errors, Holm-corrected.
- **A model is better than another only if Holm-corrected p < 0.05 and the RMSE improves by more than 10%.** A significant but smaller improvement is reported as such.
- No effect size is quoted for groups with n < 30, and every effect size has a CI (D19).

| Hypothesis | Test | Supported if |
|---|---|---|
| **H1** three blocks beat any single block | Nested ablation A0→A4 under spatial block CV; random and NNDM CV reported alongside | A4 better than A0, A1 and the plastic-only model under the rule above |
| **H2** tree ensembles beat baselines | Paired comparison of LightGBM, XGBoost, RF against ridge and GAM | At least one ensemble better than both baselines under the rule above |
| **H3** plastics add value, less than oceanography; sign and shape not presupposed | A1 vs A2; SHAP interaction values and ALE shape | A2 better than A1 (significant), and the A1−A0 gain larger than the A2−A1 gain. Any ALE shape, including non-monotonic or positive, is reported as a result |
| **H4** part of the plastics association is shared fishing effort or coastal proximity | A2 vs A3; change in plastic SHAP importance from A2 to A3 | Plastic importance falls from A2 to A3 with a bootstrap CI excluding 0 |
| **H5** explanations are stable | SHAP importance ranks across 5 folds × 5 seeds; interventional vs observational SHAP for pressure variables; comparison with the GAM | Spearman ρ ≥ 0.7 between importance rankings |
| **H6** the learned ORI is informative and beats fixed weights | External validation against size-based community indicators from the same surveys and the regime chronology of Polo et al. (2022); comparison with equal and expert-style weights | Significant correlation with the external indicators, and better discrimination than the fixed-weight versions |
| RQ6 (no hypothesis) | Sensitivity and Monte Carlo uncertainty | Reported, no decision rule |

## 7. Explainability

TreeSHAP on validation folds only; the SHAP variant (interventional or observational) is stated for every result, and both are compared for pressure variables. ALE, not PDP, for marginal effects. Permutation importance permutes by spatial block. The correlation matrix is shown with every importance ranking.

**Stability gate:** if the Spearman correlation of SHAP importance rankings across folds and seeds is below 0.7, the SHAP-derived weights (W4) are dropped and the modelled resistance is reported as not reliably estimable.

## 8. Ocean Resilience Indicator

$\text{ORI}_i = C_i^{w_C} S_i^{w_S} R_i^{w_R}$, $w_C + w_S + w_R = 1$, each component scaled to $(0, 1]$ between the 5th and 95th percentiles of the reference period 2012–2022.

- **Condition $C$:** mean of the scaled log fish biomass density, q1 and q2.
- **Modelled resistance (proxy) $S$:** $1 -$ normalised local sensitivity $|\partial \hat X / \partial P|$ of the fitted model to each pressure variable, by local ALE slope and by local SHAP gradient, both reported. Admissible only if the stability gate passes, the model beats the baseline under §6, the haul lies within the observed covariate range, and the sign of the sensitivity has a plausible ecological reading for that pressure; a pressure that fails the last check is excluded, not inverted.
- **Recovery $R$, temporal route:** $1 - \tfrac12(\tilde\alpha + \tilde v)$ from the 60-month lag-1 autocorrelation and SD of the detrended oceanographic anomalies. This is the only quantity called recovery.
- **Spatial resilience-loss proxy, spatial route:** Moran's I and spatial variance of condition across neighbouring hauls within the same survey and year, computed within depth-stratum × survey strata or on residuals after regressing out depth, gear and survey. Never labelled recovery.
- **Weighting schemes:** W1 equal, W2 PCA, W3 entropy/CRITIC, W4 SHAP-derived, W5 expert-style.
- **Rank robustness:** if Spearman ρ between site rankings under W1–W5 is below 0.7, the indicator is reported as not robust to weighting and is not proposed as operational.
- $C$, $S$ and $R$ are validated separately against the external indicators, not only the combined score.
- The ORI map is masked outside the area of applicability.

## 9. Sensitivity analyses (RQ6)

Primary vs extended set; with and without the DataType C hauls (D12); with and without the 175 hauls whose model bottom level is more than 50 m from the recorded depth; `q0_cov` instead of observed richness; spatial block size ±50%; CSD window 36/60/84 months and detrending (linear, Gaussian kernel, first differences); weighting scheme; spatial-proxy neighbourhood and stratification.

## Deviations

None so far.
