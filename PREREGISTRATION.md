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

---

*Appended after the freeze. The text above this line is the frozen version: its first 9,635 bytes hash to SHA-256 `580c868671cf00f5cb3c9927bbdebebe64604ba7810cb1d4a3edacb1aa83242a` (`PREREGISTRATION.sha256`, git tag `p2-freeze`).*

### 2026-11-01 — Clarifications for P4 and P5

Written after the P3 results (`reports/P3_summary.md`) and before any P4 or P5 computation. Items that P3 results could have influenced say so. Guiding criterion for every open choice: an ORI that can be recomputed every year from the new survey, the reanalysis and AIS effort, i.e. usable operationally.

**C1. P3 choices** (fixed before the full P3 run): random forest with 300 trees; year as a numeric covariate; H1, H3 and H4 judged on LightGBM; H3 "better" under the §6 rule; NNDM and temporal comparisons pair per-haul squared errors averaged over seeds.

**C2. Scheme for the §8 baseline gate: NNDM**, with the spatial-block result reported alongside. In operation the ORI is recomputed each year at the surveyed stations with the model refitted on all data, so the relevant accuracy is prediction within the surveyed domain, which NNDM estimates (Milà et al. 2022); 150 km blocks measure extrapolation to unsampled regions, which the ORI does not do. *Chosen after P3 showed that the A4 ensembles pass under NNDM (+10.7%) and fail under spatial blocks (+5.3%); reported as a post-results choice.*

**C3. Model behind S:** the A4 LightGBM models of the primary target and of Shannon diversity, because C combines biomass and diversity. Each is admitted only if it passes the gate on its own; S is the mean over admitted targets.

**C4. Pressures and ecological direction.** Pressures are `log_plastic_density`, `log_nonplastic_density`, `log_trawl_h_3x3`, `log_fish_h_cell` (blocks A2, A3). Oceanographic variables are drivers, not pressures, and do not enter S. Expected direction for every pressure on both targets: negative. Check: ALE contrast between the 10th and 90th percentile of the pressure, on each of the 25 fold × seed LightGBM A4 models; plausible if negative in at least 20 of 25. A pressure that fails is excluded from S, not inverted.

**C5. H5 and the stability gate.** Statistic: mean pairwise Spearman ρ between the 25 importance rankings (mean |SHAP| over the test hauls) of LightGBM A4, interventional TreeSHAP with 100 background hauls from the training fold; gate and H5 pass if ρ ≥ 0.7. Reported alongside: the 5th percentile of the pairwise ρ, path-dependent TreeSHAP, random forest and XGBoost, and the rank correlation with the GAM (whose exact interventional SHAP is its centred term contribution).

**C6. H4 with both SHAP variants.** H4 is supported only if the fall in plastic importance from A2 to A3 has a bootstrap CI excluding 0 under both path-dependent and interventional TreeSHAP; otherwise it is reported as not robust to the SHAP variant.

**C7. W4 (SHAP-derived weights).** Shares of interventional mean |SHAP| in the admitted A4 LightGBM models, averaged over folds, seeds and targets: w_S ∝ pressures (A2, A3); w_R ∝ oceanography and its variability (A1, and the four 60-month SD and autocorrelation features); w_C ∝ the rest (survey, year, A0, slope, distance to river mouth). If S is not admissible, w_S = 0 and the others are renormalised.

**C8. W5 (expert-style):** w_C = 0.5, w_S = 0.25, w_R = 0.25, following the Ocean Health Index convention that present status weighs as much as the forward-looking terms together (Halpern et al. 2012).

**C9. H6.** External indicators per haul, from the same surveys: large fish indicator (share of fish biomass from individuals ≥ 40 cm), mean fish length, and mean maximum length (species Lmax, FishBase). Length records above 1.1 × species Lmax are dropped and counted. The model-derived ORI is W4. H6 is supported if (a) the W4 ORI has a Spearman correlation with p < 0.05 (Holm over the three indicators) and positive sign with at least two indicators, (b) with the same sign in each survey separately, and (c) its |ρ| exceeds that of both W1 and W5 with a bootstrap CI of the difference excluding 0 for at least two indicators. The regime chronology of Polo et al. (2022) is used only if the 2012–2018 overlap with SP-NORTH contains a documented transition; otherwise it is reported as not testable.

**C10. Recovery R:** computed per haul as in §8 from the 60-month lag-1 autocorrelation and SD of bottom temperature and of bottom oxygen, each variable separately, then averaged.

**C11. Operational unit and map.** The ORI is computed per haul (§8) and mapped by aggregating hauls to 0.1° cells per year (median); multi-year maps use the median over years. Hauls outside the area of applicability (dissimilarity index of Meyer and Pebesma 2021, feature weights from SHAP importance, threshold from the cross-validated dissimilarity) are excluded from the map. No gridded ORI is produced away from hauls, because litter is observed only at hauls and condition is not predictable away from them (spatial-block R² ≤ 0.07). Recovery and fishing pressure, which exist as gridded data, may be shown as context layers.

**C12. Sensitivity reruns (§9):** model reruns use spatial block CV only, with random forest, LightGBM and the global mean; ORI-level factors run on the full pipeline.

**C13. Monte Carlo uncertainty:** 1,000 draws, each taking S and W4 from a random fold × seed model and resampling the hauls of every cell-year with replacement; 90% intervals reported for every mapped value.

### 2026-11-01 (later) — Clarifications for P5

Written after P4 (`reports/P4_summary.md`) and before computing any ORI component, size indicator correlation or map. P4 results that these depend on: the stability gate passes for biomass and fails for Shannon; the admitted pressures for biomass are non-plastic litter and trawler hours.

**C14. Polo et al. (2022).** The full text places the abrupt community shift at 2010 (STARS) / 2012 (TGAM threshold), with 2011–2018 grouped as one regime. The SP-NORTH overlap (2012–2018) therefore contains no transition, so under C9 the regime test is not testable; their description of the post-shift regime (lower resilience, directional change) is compared descriptively only. The 2013 change of survey vessel and footrope they report applies to SP-NORTH and is covered by the year covariate.

**C15. Scaling.** Every component and sub-component is scaled to (0, 1] as clip((x − P5) / (P95 − P5), 0.01, 1), with P5 and P95 over the primary set 2012–2022 (reversed where higher x means lower resilience).

**C16. S, local sensitivity.** Primary route: local SHAP gradient, i.e. the central finite difference of the interventional SHAP value of pressure p with step ±0.25 SD of p, from the five spatial-CV LightGBM biomass models (one per seed) whose test fold contains the haul, averaged. Secondary route: slope of the ALE segment containing the haul's pressure value, same models. σ = |gradient|; S_p = 1 − scaled σ_p; S = mean over the admitted pressures (non-plastic litter, trawler hours). Hauls outside the area of applicability get no S and no ORI.

**C17. R.** For bottom temperature and bottom oxygen: R_v = 1 − ½(α̃ + ṽ) from the scaled 60-month lag-1 autocorrelation (α) and SD (v); R = mean of the two.

**C18. Weights.** W1: 1/3 each. W2: squared PC1 loadings of the three scaled components, normalised to sum 1. W3: CRITIC. W4: C7 from the biomass LightGBM A4 interventional SHAP shares (Shannon excluded by the P4 stability gate). W5: C8. The ORI used for H6 and the map is W4.

**C19. Rank robustness.** Sites are 0.1° cells (cell centre = coordinates rounded to 0.1°), each ranked by its median ORI over all hauls 2012–2022. Robust if the Spearman ρ of every pair of W1–W5 rankings is ≥ 0.7.

**C20. Area of applicability.** Dissimilarity index (Meyer and Pebesma 2021) on the A4 predictors, standardised and weighted by the biomass LightGBM mean |SHAP|. Each haul's DI is its distance to the nearest haul outside its seed-0 spatial fold, over the mean pairwise distance; threshold = Q3 + 1.5 × IQR of those DIs.

**C21. Spatial resilience-loss proxy.** Per survey-year: Moran's I (8 nearest neighbours, row-standardised) and variance of the residuals of C after OLS on log depth; reported as a time series per survey, not part of the ORI. Sensitivity: 4 and 16 neighbours.

**C22. Map.** Median haul ORI (W4) per 0.1° cell and year; multi-year map = median over years; every cell with at least one haul inside the AOA.

### 2026-11-02 — Clarifications for the sensitivity analyses (RQ6, §9)

Written after the P5 core results (`reports/P5_summary.md`) and before any sensitivity computation. A result is called robust to a factor if its verdict under every level of that factor equals the primary verdict; for rankings, if the Spearman ρ with the primary cell ranking is ≥ 0.7 (the C19 threshold).

**C23. Model-level settings** (C12). Primary target only; spatial block CV with seeds 0–4, the same fold-balancing procedure (folds rebuilt for each setting), tuning budget and §6 decision rule; random forest, LightGBM and the global mean; all six feature sets. Settings: (i) extended set (2,327 hauls); (ii) primary set without the 153 DataType C hauls; (iii) primary set without the depth-mismatch hauls (model bottom level more than 50 m from the recorded depth; the 175 of §9 are counted on the extended set, 131 of them are in the primary set); (iv) block side 75 km and (v) 225 km, applied to both the outer and the inner (tuning) splits. Tests: H1 and H3 as in P3; the §8 gate as random forest and LightGBM A4 against the global mean (a two-test Holm family); H2 is not testable because ridge and GAM are not rerun; H4 is reported with path-dependent TreeSHAP only, descriptively.

**C24. `q0_cov` in C.** Observed richness is not part of the primary C (C9, §2), so the §9 factor is implemented as adding the coverage-standardised richness: C_q0 = mean of the scaled log biomass density, `q0_cov`, q1 and q2; the 48 primary-set hauls without `q0_cov` take the mean of the other three.

**C25. CSD window and detrending.** R is recomputed from the reanalysis series for every combination of window (36, 60, 84 months, always ending the month before the haul) and detrending of the deseasonalised anomaly within the window (linear, the primary; Gaussian kernel smoother with SD 12 months; first differences), i.e. 9 variants including the primary. Only R changes: the model features, S, W4 and the AOA stay at the primary specification. The series start in January 2007, so with 84 months hauls before January 2014 get no R; every comparison uses the hauls common to the variants compared. Reported per variant: H6 (a)–(c), ρ of the W4 cell ranking with the primary, and the SP-NORTH ORI trend with year.

**C26. Spatial-proxy stratification.** Besides k = 4 and 16 (C21), Moran's I (k = 8) and residual variance are computed per survey × depth stratum (shelf < 200 m, slope ≥ 200 m) × year, for strata-years with at least 20 hauls; the trend with year is reported per survey × stratum.

**C27. Data subsets at the ORI level.** H6 is recomputed on the primary-set hauls without DataType C and without depth mismatch, with components and weights unchanged.

### 2026-11-25 — Exploratory analyses E1–E5 (written before running them)

Written after all pre-registered analyses (H1–H6, RQ6) were complete. **The verdicts of H1–H6 are final and are not revised by anything below.** E1–E5 ask why H1–H3 and H6 failed. They are reported separately as exploratory, hypothesis-generating results. They were motivated by three descriptive diagnostics, computed before this entry, that involve no relation between litter and any biological response:

1. The surveys revisit fixed stations: 1,870 of 1,993 primary-set hauls have another haul within 2 km in a different year.
2. One haul measures litter exposure poorly. The median haul has 3 plastic items. Only 33% of the variance of `log_plastic_density` lies between stations; between hauls under 10 km apart in different years, ρ = 0.14. Measurement error of this size attenuates any association towards zero.
3. About 65% of fish biomass comes from schooling species (*Capros aper*, *Micromesistius poutassou*, *Trachurus trachurus*, *Engraulis encrasicolus*, *Scomber scombrus*). A bottom trawl samples them by chance encounter, and they have little contact with the seafloor.

**E0. Stations.** Within each survey, hauls are taken in order of year and then `_key`. Each joins the nearest existing station whose centre (its first haul) is within 3 km; otherwise it founds a new station.

**E1. Station-level litter exposure.** `plastic_station` and `nonplastic_station` are the mean `log_plastic_density` and `log_nonplastic_density` of the station's other hauls (leave-own-haul-out); hauls in single-haul stations get NaN. Test: feature set A1S = A1 + both station exposures, against A1. LightGBM, spatial block CV (P3 folds, tuning and §6 rule), on the primary target and on the demersal biomass target of E2.

**E2. Demersal-community targets.** Demersal species are species-level fish taxa with FishBase `DemersPelag` in {demersal, bathydemersal, benthopelagic, reef-associated}, excluding *Capros aper* and *Clupea harengus*: both are schooling species fished as pelagic stocks, although FishBase classes them as demersal and benthopelagic. Targets:
- `log_demersal_biomass_density` = log1p(demersal fish kg per km² of swept area);
- `shannon_demersal` = ln of the observed Hill q1 over demersal species (NaN if the haul has no demersal fish).

Run: spatial block CV, random forest, LightGBM and global mean, feature sets A0–A4 and P. Tests: H1, H3 and the gate as in C23.

**E3. Within-station panel.** Sample: stations with hauls in at least two years.
- Outcomes: `log_fish_biomass_density`, `log_demersal_biomass_density`, `shannon`, `shannon_demersal`.
- Model: OLS with station fixed effects and survey × year fixed effects.
- Regressors: `log_plastic_density`, `log_nonplastic_density`, the A3 features and the A1 features, all standardised over the sample.
- Standard errors: cluster-robust by station.
- Tested coefficients: plastic and non-plastic litter on each outcome. Effects are reported in SD of the outcome per SD of the regressor.
- Also reported, descriptively: a between-station regression of station means on the same regressors plus log depth and survey, with standard errors clustered by 150 km block.

**E4. Station-scale prediction.** Stations with at least 3 hauls. Each station's target and features are the means over its hauls; year is dropped and survey kept. Spatial block CV on the station centroids: 150 km blocks, K = 5, seeds 0–4, 3-fold inner spatial tuning. Models: global mean, ridge, random forest, LightGBM. Feature sets A0–A4 and P. Targets: primary and demersal biomass. Tests, with the P3 families and §6 rule:
- H1 analogue;
- H2 analogue (ensembles vs ridge);
- H3 analogue (A2 vs A1, LightGBM);
- gate (ensembles vs the mean).

**E5. Station-level ORI.**
- Sample: stations with at least 3 hauls inside the AOA.
- Station ORI = median of the haul ORIs (W1–W5). Size indicators are station means.
- Reported: H6 criteria (a)–(c) at station level (2,000-bootstrap over stations), and rank robustness (min pairwise ρ of W1–W5).
- Test–retest reliability: Spearman ρ between station ORIs from even and odd years, for stations with hauls in both.

**Multiplicity.** The *litter family* holds every test of whether litter adds information or is associated with the community: E1 (2 tests), E2 H3 (2), E3 litter coefficients (8) and E4 H3 analogue (2). All 14 are Holm-corrected together. Predictive tests keep the §6 rule (Holm p < 0.05 and > 10% RMSE gain) and are also reported as "significant but below the relevance threshold" when only the first part holds. A regression coefficient is "detected" if its Holm p < 0.05. Every other comparison is Holm-corrected within its P3 family.

### 2026-11-25 — Exploratory analysis E6: negative controls for the plastic association (written before running it)

E3 gave a positive within-station coefficient of plastic litter on demersal fish biomass (+0.084 SD per SD, unadjusted p = 0.001; its Holm verdict in the litter family is pending E1, E2 and E4). A harmful effect of plastic predicts the opposite sign. Two non-ecological explanations predict a positive one:
- *catchability*: a haul with better bottom contact or a wider effective opening catches more of both the litter lying on the seabed and the animals living on it;
- *co-accumulation*: the currents that bring litter to a site in a given year also concentrate animals there.

E6 checks these explanations with outcomes that share the sampling path. Like E1–E5 it is exploratory, and the verdicts of H1–H6 are unchanged.

**Taxa.**
- *Bottom-living invertebrates*: species-level invertebrates of the catch table (crustaceans, cephalopods, other invertebrates), matched by name to SeaLifeBase v25.04 `species` (same release and mirror as FishBase), with `DemersPelag` in {benthic, sessile, demersal, bathydemersal, reef-associated}. *Polybius henslowii* is excluded: SeaLifeBase classes it as benthic, but it forms pelagic swarms (same reasoning as the schooling-fish exclusion of E2). Unmatched taxa are excluded.
- *Water-column fish*: species-level fish with a FishBase `DemersPelag` that are not demersal under E2 (the pelagic classes, plus *Capros aper* and *Clupea harengus*).

**Outcomes.** `log_benthic_invertebrate_density` = log1p(kg per km² of swept area of bottom-living invertebrates); `log_pelagic_fish_density` = log1p(kg per km² of water-column fish).

**E6a. Negative-control outcomes.** The E3 within-station model (same sample, regressors, fixed effects and standard errors) on the two outcomes. The E6 family holds four tests: the plastic and non-plastic coefficients on both outcomes, Holm-corrected within E6. It is kept separate from the litter family because it diagnoses the sampling mechanism; it does not test whether litter affects the community.

Decision rule for the shared-sampling explanation, from the plastic coefficient on bottom-living invertebrates:
- *supported*: Holm p < 0.05 and coefficient > 0;
- *not supported*: Holm p ≥ 0.05 and upper 95% bound below +0.084 (the E3 coefficient for demersal fish), or Holm p < 0.05 and coefficient < 0;
- *inconclusive*: otherwise.

The water-column fish outcome is the contrast: a bottom-contact mechanism predicts a smaller plastic coefficient for it than for bottom-living invertebrates. It is reported with its confidence interval, without a separate rule.

Limitation stated in advance: E6a cannot separate catchability from co-accumulation, since both predict a positive coefficient for bottom-living invertebrates.

**E6b. Gear geometry (descriptive).**
- Data: vertical net opening (`Netopening`) and door spread (`DoorSpread`) from the DATRAS HH records of the cached snapshot, with values ≤ 0 or missing set to NaN. Wing spread already enters the swept area.
- Sample: E3 panel hauls with both values.
- Models: the E3 within model for demersal fish biomass and for bottom-living invertebrates, fitted with and without the two gear variables (standardised) as extra regressors.
- Reported: the plastic coefficient in both fits. A drop towards zero when gear is added points to catchability. No test.

### 2026-11-25 — Exploratory analyses E6c and E7 (written before running them)

E6a did not support a shared-sampling explanation of the positive plastic coefficient on demersal fish biomass: the plastic coefficient on bottom-living invertebrates was +0.003, with 95% CI [−0.042, +0.048]. E6b found the plastic coefficient unchanged when gear geometry was added. Two further checks follow. Both are exploratory, and the verdicts of H1–H6 are unchanged.

**E6c. Negative controls per survey.**
- *Why*: the surveys record invertebrates differently. Crustaceans appear in 1,020 of 1,150 SP-NORTH hauls but only 514 of 1,179 EVHOE hauls, so EVHOE's bottom-living invertebrate biomass is mostly cephalopods.
- *Sample*: the E3 panel split by survey (EVHOE 1,073 hauls in 203 stations; SP-NORTH 806 hauls in 127 stations).
- *Model*: the E3 within model fitted separately in each survey; the survey × year fixed effects become year fixed effects.
- *Outcomes*:
  - demersal fish biomass, the reference;
  - bottom-living invertebrates (E6), tested;
  - water-column fish (E6), descriptive.
- *Family*: two tests, the plastic coefficient on bottom-living invertebrates in each survey, Holm-corrected within E6c.
- *Rule*:
  - The rule applies in a survey only if the plastic coefficient on demersal fish there is positive with unadjusted p < 0.05; otherwise the survey is *not applicable* (no association to explain).
  - Where it applies, the E6a rule is used, with that survey's demersal-fish coefficient as the threshold in place of +0.084.

**E7. Fishing-related and other plastic.**
- *Question*: is the positive plastic coefficient carried by lost fishing gear? That would happen if years with more fish draw more fishing to a station and leave more gear behind. The model already controls for fishing effort (A3), but Global Fishing Watch only sees vessels with AIS.
- *Split*: plastic items are divided into fishing-related plastic (C-TS-REV A5, A6, A8, A16; as `fishing_plastic_items` in P2) and other plastic (`plastic_items − fishing_plastic_items`). Each is expressed as log1p(items per km² of wing-swept area).
- *Model*: the E3 within model for demersal fish biomass, with `log_plastic_density` replaced by `log_fishing_plastic_density` and `log_other_plastic_density`. Non-plastic litter, A3 and A1 are kept.
- *Family*: two tests (fishing-related and other plastic), Holm-corrected within E7. Also reported: a cluster-robust Wald test of the difference (fishing-related − other).
- *Rule for the lost-gear explanation*:
  - *supported*: fishing-related coefficient > 0 with Holm p < 0.05, and difference > 0 with p < 0.05;
  - *not supported*: fishing-related Holm p ≥ 0.05 while other plastic is positive with Holm p < 0.05; or fishing-related coefficient < 0 with Holm p < 0.05;
  - *inconclusive*: otherwise.
- *Also reported, descriptively*: the within-station correlation of the two plastic terms, after station and survey × year fixed effects.

### 2026-11-26 — Exploratory analysis E8: operational ORI variant (written before computing it)

E2, E4 and E5 suggested three changes towards an ORI that can be used in production:
- the demersal community is predictable, while the total fish target is not: spatial-CV R² 0.23 per haul and 0.26 per station, and the gate passes;
- station means are more reliable than single hauls;
- the expert-style weights (W5) track the size indicators best.

E8 builds that variant (ORI-op) and checks it. It is exploratory. The registered ORI, ORI v1 of §8 and C14–C22, and the verdicts of H1–H6 are unchanged.

**Unit.** Stations (E0) with at least 3 primary-set hauls, the 291 stations of E4. Scaling, as in C15: clip((x − P5) / (P95 − P5), 0.01, 1) over the stations.

**Components.**
- *C_op*: the mean of the scaled station means of `log_demersal_biomass_density` and `shannon_demersal` (E2).
- *S_op* (resistance proxy, the C16 route at station scale):
  - Models: the E4 LightGBM A4 models for demersal biomass (stored configurations, 5 seeds × 5 folds), refitted. The refit must reproduce the stored E4 predictions to within 1e-6.
  - Gradient: for each station, the interventional SHAP gradient of each admitted pressure (central difference, ±0.25 SD, background of 100 training stations), from the 5 models whose test fold contains the station. |gradient| is averaged over the 5 models.
  - S_op = mean over admitted pressures of (1 − scaled |gradient|).
  - Admitted pressures: those of A2 + A3 whose ALE contrast P10→P90, computed on the training stations, is negative in at least 20 of the 25 models (the C4 rule at station scale).
  - LightGBM is used instead of ridge, although ridge was equally accurate in E4: a linear model has the same sensitivity at every station, so it cannot rank resistance.
  - Fallback if no pressure is admitted: no S_op, and ORI-op = C_op and R only, with W5 renormalised to 2/3 and 1/3.
- *R_op*: the station median of the haul R of ORI v1 (C17, unchanged; 60-month window, linear detrending).

**Weights.**
- W1 (equal).
- W4_op: shares of mean |interventional SHAP| of the station LightGBM A4 models, grouped by component with the C7 mapping.
- W5 (0.5 / 0.25 / 0.25), the declared primary.
- ORI-op is the weighted geometric mean, as in §8.

**Area of applicability.** The dissimilarity index of C20 computed on the station A4 features, weighted by the station mean |SHAP|, with spatial folds of seed 0. Stations outside get no S_op and no ORI-op.

**Checks.**
- *(v1) Validity.* Spearman ρ of ORI-op (W5) with the station means of LFI, mean length and mean maximum length (C9 indicators, as in E5), Holm over the three. Met if at least 2 of the 3 are positive with Holm p < 0.05 and positive in both surveys.
  Also reported, descriptively: the paired bootstrap (2,000 draws over stations) of |ρ ORI-op| − |ρ station ORI v1 W5| (E5), on stations in both.
- *(v2) Reliability.* Test–retest Spearman ρ, over stations with hauls in both halves, between ORI-op (W5) from even years and from odd years:
  - C from half means and R from half medians;
  - S from the gradients of the same fold models evaluated at the half-mean features;
  - all scaled with the full-period P5/P95 bounds.
  Met if ρ ≥ 0.7.
- *(v3) Rank robustness.* Minimum pairwise Spearman ρ of the station rankings under W1, W4_op and W5. Met if ≥ 0.7.
- *Verdict.* "Operationally adequate" if (v1), (v2) and (v3) are all met; otherwise the failing checks are named.

**Limitations stated in advance.**
- The demersal target and the station scale were chosen from E2 and E4 on predictability, not on the size indicators.
- The weighting, W5, was chosen after E5 had shown it tracks the same size indicators best. For the weighting, (v1) is therefore not an independent test.
- There is no temporal or external hold-out.

### 2026-12-06 — Clarification C28: component validation (§8), written before running it

§8 states that "C, S and R are validated separately against the external indicators, not only the combined score". The P5 code validated only the combined ORI, so this check was never run. C28 fixes how it is run, by reference to C9, and adds no new decision rule.

**Disclosure.** During an external review of the work on 2026-12-06, before this entry was written, the following were computed informally and seen:
- by the author's assistant (Claude, session that built the pipeline): Spearman ρ of C, S and R with LFI, mean length and MML on the in-AOA hauls, overall and per survey (C positive with all three in both surveys; S and R near zero or negative); the out-of-fold R² of S on the two admitted pressures (random forest 0.59; S_ale 0.57) and the mean S by quintile of trawler hours;
- by a second reviewing assistant: the same R² with gradient boosting (0.52 for S, 0.59 for S_ale) and the median S by quintile of trawler hours.
Only the numbers of the registered run below are reported as the result of C28.

**C28. Component validation.**
- Components: C, S (primary SHAP-gradient route, C16) and R (C17) of `ori_v1.parquet`, unchanged.
- Hauls: the primary set inside the area of applicability (C20), with the indicator present.
- Indicators, statistic and criteria: those of C9 — LFI, mean length and mean maximum length; Spearman ρ at haul level; (a) positive with Holm-corrected p < 0.05, (b) positive in each survey separately. The Holm correction is applied over all nine component × indicator tests.
- Reported for each component: ρ, Holm p, ρ per survey, and the number of indicators meeting (a) and (b). A component is reported as "validated against the external indicators" if (a) and (b) hold for at least two of the three indicators, the count C9 uses for H6.
- No comparison between components or with the ORI is tested. The verdicts of H1–H6 are unchanged.

### 2026-12-06 — Exploratory analysis E9: resistance from a common pressure window (written before running it)

**Motivation, disclosed.** E9 is exploratory and changes no verdict. It was motivated by results already seen:
- the informal diagnostics listed under C28: S is largely predictable from the two admitted pressure values (out-of-fold R² 0.52–0.59), and S is higher at higher trawler hours;
- the registered C28 run: S correlates negatively with all three size indicators.
A plausible reading is saturation. C16 measures the slope of the model at each haul's own pressure value. Where pressure is high, the fitted response curve is flat, so the slope is small and S is high: S then partly encodes the pressure level, not a property of the place.

**E9. Resistance from a common pressure window (S-a).**
- Models: the five spatial-CV LightGBM A4 biomass models whose test fold contains the haul (one per seed), refitted from the stored P3 configurations, as in C16.
- Pressures: the admitted pressures of C16 (non-plastic litter, trawler hours 3×3).
- Slope: for each haul i, pressure p and model m, the slope of the individual conditional expectation (ICE) curve over a common window, with every other feature, including the other pressure, held at the haul's own values:
  slope = [f_m(x_i, p = P75) − f_m(x_i, p = P25)] / (P75 − P25),
  where P25 and P75 are percentiles of p over the in-AOA hauls of the primary set.
- S-a: σ_p = mean over the five models of |slope|; S-a_p = scaled σ_p, reversed, as in C15 (bounds P5/P95 over the primary set); S-a = mean over the admitted pressures. Hauls outside the AOA get no S-a.
- Sensitivity, declared now: the same with the P10–P90 window.

**Reported, descriptively, with no decision rule.**
- Between-haul SD of S-a and of S (C16), and Spearman ρ between them.
- Share of haul × model slopes that are positive, per pressure.
- Out-of-fold R² of S-a on the two admitted pressure values: random forest (300 trees, minimum 10 hauls per leaf, random_state 0), random 5-fold CV (random_state 0). The same for S, on the same hauls.
- Spearman ρ between the P25–P75 and P10–P90 versions of S-a.
- Spearman ρ of S-a with LFI, mean length and MML (C9 indicators), overall and per survey.

**Interpretation stated in advance.**
- If the ICE curves are close to parallel, S-a varies little between hauls. This is read as "no evidence that resistance, as measured by the model, differs between places".
- If S-a still correlates with pressure, that can only come through context features correlated with pressure, and it is reported as such.
- The ORI is not recomputed with S-a in E9.

### 2026-12-19 — Exploratory analysis E10: how much of the validity of condition comes from the shared catch (written before running it)

**Motivation, disclosed.** E10 is exploratory and changes no verdict. Condition C (§8: scaled log fish biomass density, q1, q2) and the C9 size indicators (LFI, mean length, mean maximum length) are computed from the same catch of the same haul. Part of their correlation is therefore expected whatever the state of the community: a haul that caught large fish also has a high biomass. The registered C28 run, already seen, found C positive with all three indicators in both surveys. The supervisor's review of 2026-12-19 asked for this shared part to be quantified. No E10 quantity below has been computed or seen before this entry.

**Hauls.** Those of C28: the primary set inside the area of applicability (C20), with C present; for each test, the hauls where the indicator is present.

**E10a. Which part of C carries the association.** Spearman ρ of each scaled sub-component of C (log fish biomass density, q1, q2; C15 scaling) with LFI, mean length and MML, overall and per survey.

**E10b. Split by species (same haul, different fish).**
- Taxa: the fish taxa of `catch_species` (fish as in `features.targets`) present in the primary set.
- Splits: for seeds 0–199 (`numpy.random.default_rng(seed)`), each taxon is assigned to half A or half B with probability 0.5.
- For each split, C_A is computed from half A only, exactly as C: biomass of half A per km² of swept area, log(1 + x); q1 and q2 from the counts of half A; each scaled with C15 bounds recomputed over the primary set; mean of the three. The size indicators are computed from half B only, with the code and rules of C9 (FishBase traits, 1.1 × Lmax filter). The reverse pair (C_B with the indicators of half A) is also computed, so each split gives two values.
- Hauls with no fish in the half used for C, or no usable size data in the other half, are left out of that split; the median number of hauls is reported.
- Reported per indicator, overall and per survey: the median ρ over the 400 values, the 2.5th and 97.5th percentiles, the share of positive values, and the ratio of the median ρ to the C28 ρ on all species.

**E10c. Different catch, same station.**
- Stations as in E0. For each station and survey year, the means of C and of each indicator over its hauls (C28 hauls).
- Pairs: station-years (s, t) for which the same station was sampled in year t + 1.
- Reported per indicator, overall and per survey: ρ(C_t, indicator_t+1), with ρ(C_t, indicator_t) on the same pairs as reference, and the year-to-year persistence ρ(C_t, C_t+1) and ρ(indicator_t, indicator_t+1). 95% intervals from a bootstrap over stations (2,000 draws, `default_rng(0)`). No p-values, because pairs of one station share hauls across years.

**Interpretation stated in advance.**
- If the E10b median ρ stays positive with its 2.5–97.5% range above 0 for an indicator, the association does not depend on counting the same fish twice. What the two halves still share is the tow itself (net efficiency, catchability, haul conditions); E10b cannot remove that.
- If the E10c ρ(C_t, indicator_t+1) is positive with its interval above 0, condition in one year anticipates the size indicators measured on a different catch a year later, which points to lasting differences between stations.
- If both fall to about 0, the validity of C is read as mainly a product of the shared catch, and reported as such.
- The ratio of E10b to C28 is reported as a descriptive measure of the shared part, not as a test.
- The verdicts of H1–H6 and the result of C28 are unchanged. The ORI is not recomputed.

**Limitations stated in advance.**
- A few species carry most of the fish biomass, so a random split can leave one half with little biomass; the spread over 200 splits shows how much this matters.
- E10c mixes a real change between years with sampling noise; low persistence limits how large ρ(C_t, indicator_t+1) can be.
