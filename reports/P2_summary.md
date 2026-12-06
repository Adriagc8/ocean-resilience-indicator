# P2 summary and Self-check 1 (2026-10-25)

P2 (W4–W5): data preparation and freeze. Everything below is reproducible with `make p2` followed by `make blocks`.

## Frozen artefacts

| Artefact | SHA-256 |
|---|---|
| `data/processed/dataset_v1.parquet` | `0a3e5e1b91e8c00372423cd5fa8b5d0b5da8dd9e23dd408e2601cea2679b90a6` |
| `PREREGISTRATION.md` (read-only) | `580c868671cf00f5cb3c9927bbdebebe64604ba7810cb1d4a3edacb1aa83242a` |
| Raw inputs | `data/MANIFEST.csv`, 825 files |

The pre-registration was frozen before any model was fitted. The variogram baseline was the first fit, and it ran after the freeze, as §4.1 requires.

## Dataset

- 2,329 hauls, 64 columns: 2,327 in the extended set and 1,993 in the primary set. 27 model features in 5 ablation blocks plus survey and year.
- Two hauls are excluded because their wing spread is 0.
- Missing values: `pielou` 1, `q0_cov` 51 (sensitivity only). All model features are complete. Recorded depth is replaced by EMODnet depth for 4 hauls.
- Collinearity: 7 pairs with |ρ| ≥ 0.7, the largest being surface chlorophyll vs net primary production at 0.85. The full matrix is in `dataset_v1_correlation.csv`.
- Flags carried for sensitivity analyses:
  - DataType C hauls: 153;
  - model bottom level more than 50 m from the recorded depth: 175;
  - imputed wing spread: 334.

Details are in `data/processed/P2_dataset_report.md` and `dataset_v1_dictionary.csv`.

## Spatial block size

| | |
|---|---|
| Baseline | OLS of `log_fish_biomass_density` on survey, year, log depth and distance to coast; primary set |
| Residual SD | 1.14 |
| Exponential fit | nugget 0.76, partial sill 0.62, practical range 265 km |
| Nugget / sill | 0.55 |
| **Block side** | **150 km** (the range exceeds the pre-registered upper bound) |
| Occupied blocks | 26; the largest holds 10% of hauls, the median holds 77 |
| Sensitivity sides (±50%) | 75 km: 68 blocks. 225 km: 15 blocks. Both allow K = 5 |

Interpretation: about half of the residual variance has no spatial structure at survey scale (the nugget). The rest decays slowly, over about 265 km. With 150 km blocks, some test hauls still sit within the correlation range of training hauls, so spatial-block CV remains mildly optimistic. NNDM CV, reported alongside it, is the check on this. Outputs: `data/processed/spatial_block.json`, `reports/validation/variogram.{csv,png}`.

## Corrections made during P2

| Issue | Effect | Fix |
|---|---|---|
| DataType read from HL records, where it does not exist | EVHOE 2018 counts and biomass ≈ 2× too high in the Gate 2/3 summaries | Taken from HH; `features.biology` |
| SP-NORTH 2022 HL cache held 25 fish taxa (live: 163) | Richness for that survey-year far too low | File replaced, both hashes recorded in `data/DATRAS_SNAPSHOT.md` |
| GFW cell label read as the corner (floor) | Effort assigned to the neighbouring cell | Labels are cell centres (round); P1 report corrected, coverage 2,323 / 2,329 |
| Wing spread 0 in 2 hauls | Infinite densities | Excluded |
| Plastic vs total litter ρ = 0.97 | Redundant A2 features | Non-plastic litter used instead of total |

## Self-check 1

| Planned P2 task (Table 1.3) | Status | Evidence |
|---|---|---|
| Swept-area normalisation | Done | `features.litter`, `features.targets`; one km² denominator on every side |
| Harmonised litter categories and catch units | Done | C-TS-REV groups A–F, fishing plastics A5/A6/A8/A16; DataType C ×60/HaulDur; length codes |
| Feature engineering: diversity, anomalies, lags | Done | Hill q0–q2, Pielou, coverage; monthly anomalies, 3/6/12-month means, 60-month SD and lag-1 autocorrelation |
| Missing-data strategy | Done | No model feature is missing; primary vs extended set for wing spread; `q0_cov` only as sensitivity |
| Variogram → block size | Done | 150 km |
| Pre-registration | Frozen | `PREREGISTRATION.md` + `.sha256` |
| Frozen, hashed dataset | Done | Hash above |
| Tests | 44 pass | `make test` |

**Schedule.** On time: P2 closes at the start of W4 (Oct 25), ahead of its Nov 8 end.

**Risks carried into P3–P5:**
- The block side is set by the upper bound, not by the data. The ±50% sensitivity analysis covers this.
- The SP-NORTH 2021 length codes are inconsistent. Size-based indicators (P5) need a check against species maximum length.
- AIS effort grows over the period. The year term is in every model.
- The biogeochemical variables are unassimilated model estimates.

**Next (P3, W6–W7):** build the CV folds, then run the global mean, ridge, GAM, RF, LightGBM and XGBoost across ablation blocks A0–A4 under spatial, random and NNDM CV and the temporal hold-out (H1, H2).
