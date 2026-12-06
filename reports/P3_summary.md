# P3 summary — modelling and ablation (2026-10-27)

Pre-registered protocol run in full on the primary set (1,993 hauls). Full tables: `reports/models/log_fish_biomass_density/P3_model_comparison.md` (primary) and `reports/models/shannon/` (secondary).

## What ran

| | |
|---|---|
| Models | global mean, ridge, GAM, random forest (300 trees), LightGBM, XGBoost |
| Feature sets | A0 → A4 (nested) + P (plastic only); survey and year in all |
| Outer schemes | spatial blocks 150 km, K = 5 (headline); random 5-fold; NNDM leave-one-out; temporal 2012–19 → 2020–22 |
| Tuning | nested 3-fold spatial block CV; 50 random configurations per ensemble, grids for ridge (13) and GAM (7) |
| Seeds | 0–4 everywhere |
| Fits | 6,480 tasks (≈ 0.6 M model fits); 17 h of wall time on 8 cores (NNDM alone 10.3 h) |
| NNDM | Milà et al. (2022), φ = 265 km, 5 km prediction grid (9,776 cells); haul *j* uses the configuration tuned in the spatial fold that held *j* out |

Choices the pre-registration does not fix: random forest with 300 trees; year as a numeric covariate (the temporal hold-out needs unseen years); H1, H3 and H4 judged on LightGBM (the pre-registered primary candidate); NNDM and temporal tests pair per-haul squared errors (per-fold RMSEs give 5 pairs or fewer).

## Results — primary target, log fish biomass density

| Spatial blocks, A4 | RMSE | R² | ρ |
|---|---|---|---|
| Global mean | 1.157 | −0.04 | – |
| Ridge / GAM | 1.151 / 1.162 | −0.03 / −0.05 | 0.18 / 0.22 |
| Random forest | **1.096** | **0.07** | 0.30 |
| LightGBM / XGBoost | 1.106 / 1.102 | 0.05 / 0.06 | 0.29 / 0.30 |

| Hypothesis | Spatial-CV evidence | Verdict |
|---|---|---|
| H1 three blocks > any single block | A4 vs A0 +3.3% (p < 0.001), vs A1 +0.4% (n.s.), vs plastic-only +3.6% (p < 0.001) | **Not supported** (gains < 10%) |
| H2 ensembles > baselines | +3.9% to +5.7% over ridge and GAM, all p < 0.001 | **Not supported** (gains < 10%) |
| H3 plastics add value, less than oceanography | A2 vs A1 +0.2% (n.s.); ocean gain larger than plastic gain, difference CI [0.018, 0.046] | **Not supported** (plastics add nothing measurable); second part holds |
| H4 part of the plastic signal is fishing effort | plastic \|SHAP\| falls 14% from A2 to A3, CI [0.002, 0.021]; share 8.5% → 7.5% | **Supported**, small effect |

Secondary target (Shannon) gives the same pattern: R² 0.10–0.12 for the ensembles under spatial CV; H1–H3 not supported; plastics add +0.0%; H4 not supported (CI includes 0).

## Reading

1. **The signal is real but weak.** Ensembles beat every baseline with p < 0.001, yet explain 5–7% of the variance in haul biomass across new 150 km regions. A single trawl haul is a noisy measure of local biomass (the variogram nugget was 55% of the sill).
2. **Oceanography carries almost all the added information.** A0 → A1 is the only clear step. Plastic, fishing effort and context each add ≤ 1%. The plastic-only model is no better than the global mean.
3. **Validation choice changes the conclusion.** Random CV is 6–10% more optimistic for the ensembles and raises R² from 0.05–0.07 to 0.24. Under random CV the ensembles would pass the 10% rule against ridge (H2) and A4 would pass against plastic-only. NNDM, which matches the distances of the prediction map, sits in between (R² ≈ 0.20). The difference is interpolation inside the surveyed area (feasible) against extrapolation to unsampled regions (barely).
4. **Prediction across years is weaker still** (temporal R² ≤ 0.09). Without the year-specific ocean context, A0 LightGBM does as well as A4.
5. **H4 needs caution.** Adding correlated features also redistributes SHAP credit mechanically. P4 repeats the test with interventional SHAP, as pre-registered.

## Consequence for P5 (pre-registration §8) — decision needed

§8 admits the modelled resistance *S* "only if … the model beats the baseline under §6", without naming the scheme. The baseline gate (A4 vs global mean, same rule):

| Scheme | Best model gain over the global mean | Passes |
|---|---|---|
| Spatial blocks | +5.3% (RF) | no |
| Random | +13.2% (RF) | yes |
| NNDM | +10.7% (RF, XGB) | yes |
| Temporal | +5.8% (RF), n.s. | no |

Shannon: spatial +8.0% (no), random +14.5% (yes), NNDM +14.0% (RF; LightGBM +11.6%, XGBoost +13.0%; yes), temporal +1.7% n.s. (no). NNDM for Shannon completed 2026-11-02; H1–H3 verdicts unchanged, plastic gain under NNDM −0.4%.

Two defensible readings:

- **Spatial (strict):** *S* is reported as "not reliably estimable", and the ORI is built from *C* and *R* only.
- **NNDM (fit for purpose):** the ORI map interpolates within the surveyed domain, and NNDM is designed to estimate exactly that map accuracy (Milà et al. 2022). *S* is admissible, its use restricted to the prediction domain within the area of applicability.

Either choice must be recorded in the Deviations section of PREREGISTRATION.md as a clarification before P5 uses it.

## Outputs

- `data/results/<target>/<scheme>/` — every prediction, configuration and LightGBM SHAP summary (gitignored, regenerable with `make cv`)
- `reports/models/<target>/P3_model_comparison.md`, `metrics.csv`, `tests.csv`, `rmse_by_variant.png`
- `data/processed/folds_v1.parquet`, `nndm_v1.parquet`, `prediction_grid.parquet`; `reports/validation/nndm.{json,png}`
