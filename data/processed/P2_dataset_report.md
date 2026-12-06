# P2 dataset report — dataset_v1

- File: `data/processed/dataset_v1.parquet`
- SHA-256: `0a3e5e1b91e8c00372423cd5fa8b5d0b5da8dd9e23dd408e2601cea2679b90a6`
- Rows: 2,329 hauls; extended set 2,327, primary set 1,993.
- Model features: 27 (A0_geography: 2, A1_ocean: 13, A2_plastic: 2, A3_fishing: 2, A4_context: 6, design: 2).

## Exclusions

- 2 hauls: wing spread recorded as 0 (no valid wing-swept area) (W0613 2018, W0692 2018).

## Missing values before any imputation (extended set)

| Column | missing |
|---|---|
| `pielou` | 1 |
| `q0_cov` | 51 |

Recorded depth replaced by EMODnet depth: 4 hauls.
All other model features are complete. `q0_cov` is a sensitivity variant only.

## Collinearity (Spearman, extended set)

Pairs with |rho| >= 0.7:

- `chl_surface_mean6` – `npp_mean12`: +0.85
- `log_trawl_h_3x3` – `log_fish_h_cell`: +0.78
- `dist_coast_km` – `temp_bottom_mean12`: -0.76
- `depth_m` – `temp_bottom_sd60`: -0.75
- `depth_m` – `no3_bottom`: +0.74
- `dist_coast_km` – `mld`: +0.74
- `temp_bottom_mean12` – `mld`: -0.73

## Flags carried for sensitivity analyses

- DataType C hauls (EVHOE 2018, D12): 153
- |model bottom level − recorded depth| > 50 m: 175
- Wing spread imputed (extended-only, D14): 334

