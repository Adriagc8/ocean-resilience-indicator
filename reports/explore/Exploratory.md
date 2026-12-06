# Exploratory analyses E1–E9

Registered in PREREGISTRATION.md (2026-11-25) before running. **Exploratory: the verdicts of H1–H6 are unchanged.** Spatial block CV and the §6 rule as in P3 unless stated.

## Litter family (14 tests, one Holm correction)

Predictive effects are relative RMSE gains; E3 effects are SD of the outcome per SD of litter (within-station, station and survey × year fixed effects, SE clustered by station).

| Analysis | Outcome | Test | Effect | 95% CI | p | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|
| E1 | Fish biomass | A1S vs A1 (station exposure) | -0.0% | – | 0.711 | 1 | not detected |
| E1 | Demersal biomass | A1S vs A1 (station exposure) | +0.2% | – | 0.491 | 1 | not detected |
| E2 | Demersal biomass | H3: A2 vs A1 | +1.1% | – | 0.00378 | 0.0492 | significant, below relevance |
| E2 | Demersal Shannon | H3: A2 vs A1 | +0.0% | – | 0.895 | 1 | not detected |
| E3 | Fish biomass | within-station log_plastic_density | +0.013 | [-0.049, +0.075] | 0.672 | 1 | not detected |
| E3 | Fish biomass | within-station log_nonplastic_density | -0.039 | [-0.085, +0.007] | 0.0987 | 1 | not detected |
| E3 | Demersal biomass | within-station log_plastic_density | +0.084 | [+0.033, +0.135] | 0.00121 | 0.0169 | detected |
| E3 | Demersal biomass | within-station log_nonplastic_density | +0.026 | [-0.009, +0.061] | 0.138 | 1 | not detected |
| E3 | Shannon | within-station log_plastic_density | +0.003 | [-0.050, +0.056] | 0.901 | 1 | not detected |
| E3 | Shannon | within-station log_nonplastic_density | +0.031 | [-0.021, +0.083] | 0.246 | 1 | not detected |
| E3 | Demersal Shannon | within-station log_plastic_density | -0.017 | [-0.068, +0.034] | 0.507 | 1 | not detected |
| E3 | Demersal Shannon | within-station log_nonplastic_density | -0.002 | [-0.043, +0.040] | 0.942 | 1 | not detected |
| E4 | Fish biomass | station-scale H3: A2 vs A1 | -0.9% | – | 0.0851 | 1 | not detected |
| E4 | Demersal biomass | station-scale H3: A2 vs A1 | +1.6% | – | 0.0957 | 1 | not detected |

## E2 — demersal-community targets (haul level)

| Target | hauls | RMSE A4 mean / RF / LightGBM | R² RF / LightGBM | H1 gains vs A0 / A1 / P | H1 | H3 gain | gate gain (model) | gate |
|---|---|---|---|---|---|---|---|---|
| Fish biomass | 1,993 | 1.157 / 1.096 / 1.106 | 0.07 / 0.05 | +3.3% / +0.4% / +3.6% | ✗ | +0.2% | +5.3% (rf) | ✗ |
| Demersal biomass | 1,993 | 0.944 / 0.793 / 0.796 | 0.23 / 0.22 | +10.2% / +2.7% / +13.2% | ✗ | +1.1% | +16.0% (rf) | ✓ |
| Demersal Shannon | 1,992 | 0.473 / 0.425 / 0.435 | 0.16 / 0.12 | +3.3% / -1.2% / +7.1% | ✗ | +0.0% | +10.3% (rf) | ✓ |

First row: primary target (P3) for reference.

## E3 — within- and between-station regressions

| Outcome | Design | plastic | non-plastic | trawler hours (3×3) | fishing hours (cell) | R² |
|---|---|---|---|---|---|---|
| Fish biomass | within | +0.013 [-0.05, +0.08] | -0.039 [-0.09, +0.01] | -0.028 [-0.20, +0.15] | +0.075 [-0.04, +0.19] | 0.47 |
| Fish biomass | between | +0.013 [-0.10, +0.13] | +0.018 [-0.12, +0.16] | -0.313 [-0.55, -0.08]* | +0.133 [-0.07, +0.34] | 0.18 |
| Demersal biomass | within | +0.084 [+0.03, +0.13]* | +0.026 [-0.01, +0.06] | +0.030 [-0.10, +0.16] | -0.002 [-0.11, +0.11] | 0.69 |
| Demersal biomass | between | +0.036 [-0.08, +0.15] | +0.140 [+0.06, +0.22]* | -0.570 [-0.74, -0.40]* | +0.232 [+0.08, +0.38]* | 0.46 |
| Shannon | within | +0.003 [-0.05, +0.06] | +0.031 [-0.02, +0.08] | +0.107 [-0.05, +0.26] | -0.116 [-0.22, -0.01]* | 0.45 |
| Shannon | between | -0.010 [-0.14, +0.12] | +0.097 [-0.02, +0.22] | -0.214 [-0.50, +0.07] | +0.135 [-0.08, +0.35] | 0.29 |
| Demersal Shannon | within | -0.017 [-0.07, +0.03] | -0.002 [-0.04, +0.04] | -0.090 [-0.25, +0.07] | -0.028 [-0.15, +0.09] | 0.56 |
| Demersal Shannon | between | +0.039 [-0.07, +0.14] | -0.025 [-0.16, +0.11] | -0.303 [-0.51, -0.10]* | +0.053 [-0.12, +0.23] | 0.35 |

Within: 1,879 hauls in 330 stations. Between: 330 station means, SE clustered by 150 km block. * unadjusted p < 0.05 (the litter coefficients of the within design are Holm-corrected in the litter family above).

## E4 — prediction at station scale

291 stations with at least 3 hauls; station means of target and features.

| Target | Model | A0 | A1 | A2 | A3 | A4 | P | R² A4 |
|---|---|---|---|---|---|---|---|---|
| Fish biomass | lgbm | 0.777 | 0.735 | 0.742 | 0.746 | 0.736 | 0.771 | -0.04 |
| Fish biomass | mean | 0.751 | 0.751 | 0.751 | 0.751 | 0.751 | 0.751 | -0.08 |
| Fish biomass | rf | 0.782 | 0.719 | 0.721 | 0.729 | 0.720 | 0.759 | 0.01 |
| Fish biomass | ridge | 0.757 | 0.760 | 0.759 | 0.760 | 0.756 | 0.755 | -0.09 |
| Demersal biomass | lgbm | 0.749 | 0.702 | 0.691 | 0.663 | 0.612 | 0.770 | 0.26 |
| Demersal biomass | mean | 0.751 | 0.751 | 0.751 | 0.751 | 0.751 | 0.751 | -0.10 |
| Demersal biomass | rf | 0.742 | 0.664 | 0.656 | 0.648 | 0.615 | 0.762 | 0.26 |
| Demersal biomass | ridge | 0.766 | 0.751 | 0.726 | 0.694 | 0.614 | 0.753 | 0.26 |

| Target | Family | a | b | gain | p (Holm) | better |
|---|---|---|---|---|---|---|
| Fish biomass | H1 | A4/lgbm | A0/lgbm | +5.3% | 0.00214 | no |
| Fish biomass | H1 | A4/lgbm | A1/lgbm | -0.1% | 0.812 | no |
| Fish biomass | H1 | A4/lgbm | P/lgbm | +4.6% | 0.00502 | no |
| Fish biomass | H2 | A4/rf | A4/ridge | +4.8% | 4.42e-05 | no |
| Fish biomass | H2 | A4/lgbm | A4/ridge | +2.7% | 0.0105 | no |
| Fish biomass | H3 | A2/lgbm | A1/lgbm | -0.9% | 0.0851 | no |
| Fish biomass | gate | A4/ridge | A4/mean | -0.7% | 0.442 | no |
| Fish biomass | gate | A4/rf | A4/mean | +4.1% | 0.000651 | no |
| Fish biomass | gate | A4/lgbm | A4/mean | +2.0% | 0.191 | no |
| Demersal biomass | H1 | A4/lgbm | A0/lgbm | +18.4% | 1.79e-07 | **yes** |
| Demersal biomass | H1 | A4/lgbm | A1/lgbm | +12.9% | 1.79e-07 | **yes** |
| Demersal biomass | H1 | A4/lgbm | P/lgbm | +20.6% | 1.79e-07 | **yes** |
| Demersal biomass | H2 | A4/rf | A4/ridge | -0.2% | 1 | no |
| Demersal biomass | H2 | A4/lgbm | A4/ridge | +0.4% | 1 | no |
| Demersal biomass | H3 | A2/lgbm | A1/lgbm | +1.6% | 0.0957 | no |
| Demersal biomass | gate | A4/ridge | A4/mean | +18.3% | 1.79e-07 | **yes** |
| Demersal biomass | gate | A4/rf | A4/mean | +18.1% | 1.79e-07 | **yes** |
| Demersal biomass | gate | A4/lgbm | A4/mean | +18.6% | 1.79e-07 | **yes** |

## E5 — the ORI at station level

281 stations with at least 3 hauls inside the AOA.

| Indicator | ρ W4 | ρ W1 | ρ W5 | p W4 (Holm) | \|ρ W4\| − \|ρ W5\| 95% CI | (a) | (b) | (c) |
|---|---|---|---|---|---|---|---|---|
| Large fish indicator | -0.101 | -0.016 | +0.157 | 0.15 | [-0.237, +0.155] | ✗ | ✗ | ✗ |
| Mean length | +0.311 | +0.360 | +0.489 | 3.1e-07 | [-0.263, -0.096] | ✓ | ✓ | ✗ |
| Mean maximum length | -0.107 | +0.023 | +0.200 | 0.15 | [-0.280, +0.115] | ✗ | ✗ | ✗ |

Min pairwise ρ of W1–W5 station rankings: 0.48.

Test–retest (station ORI from even vs odd years, Spearman): W1 0.61, W2 0.76, W3 0.60, W4 0.77, W5 0.51 (275 stations).

## E6 — negative controls for the plastic association

E3 within-station model on outcomes that share the sampling path. Four tests, Holm within E6. Rule (plastic on bottom-living invertebrates): supported if Holm p < 0.05 and coefficient > 0; not supported if Holm p ≥ 0.05 and upper 95% bound < +0.084, or significant and negative; else inconclusive.

| Outcome | Litter | Effect | 95% CI | p | p (Holm) | Shared-sampling explanation |
|---|---|---|---|---|---|---|
| Bottom-living invertebrates | plastic | +0.003 | [-0.042, +0.048] | 0.902 | 1 | not supported |
| Bottom-living invertebrates | non-plastic | +0.023 | [-0.023, +0.069] | 0.322 | 0.966 |  |
| Water-column fish | plastic | -0.011 | [-0.066, +0.044] | 0.687 | 1 |  |
| Water-column fish | non-plastic | -0.045 | [-0.093, +0.004] | 0.0706 | 0.283 |  |

1,879 hauls in 330 stations.

Gear geometry (descriptive): plastic coefficient of the within model without and with net opening and door spread (1,682 hauls with both).

| Outcome | Without gear | With gear | Net opening | Door spread |
|---|---|---|---|---|
| Demersal biomass | +0.093 [+0.038, +0.149] | +0.093 [+0.037, +0.148] | -0.113 | -0.151 |
| Bottom-living invertebrates | +0.012 [-0.035, +0.059] | +0.011 [-0.036, +0.059] | -0.130 | -0.251 |

## E6c — negative controls per survey

Plastic coefficient of the within model fitted in each survey (year fixed effects). The rule is applied only where plastic on demersal fish is positive with unadjusted p < 0.05, against that coefficient; Holm over the two invertebrate tests.

| Survey | Outcome | hauls (stations) | Effect | 95% CI | p | p (Holm) | Shared-sampling explanation |
|---|---|---|---|---|---|---|---|
| EVHOE | Demersal biomass | 1,073 (203) | +0.059 | [-0.020, +0.137] | 0.142 | – |  |
| EVHOE | Bottom-living invertebrates | 1,073 (203) | +0.045 | [-0.020, +0.111] | 0.175 | 0.35 | not applicable |
| EVHOE | Water-column fish | 1,073 (203) | -0.068 | [-0.140, +0.004] | 0.0638 | – |  |
| SP-NORTH | Demersal biomass | 806 (127) | +0.109 | [+0.054, +0.163] | 9.5e-05 | – |  |
| SP-NORTH | Bottom-living invertebrates | 806 (127) | -0.035 | [-0.097, +0.026] | 0.261 | 0.35 | not supported |
| SP-NORTH | Water-column fish | 806 (127) | +0.072 | [-0.011, +0.154] | 0.09 | – |  |

## E7 — fishing-related and other plastic

Within model for demersal fish biomass with plastic split into fishing-related (C-TS-REV A5, A6, A8, A16; 32% of plastic items, present in 957 of 1,879 hauls) and other plastic. Within-station correlation of the two terms: 0.19.

| Plastic | Effect | 95% CI | p | p (Holm) |
|---|---|---|---|---|
| fishing-related | +0.032 | [-0.010, +0.074] | 0.135 | 0.135 |
| other | +0.078 | [+0.033, +0.124] | 0.000817 | 0.00163 |

Difference fishing-related − other: -0.046 [-0.109, +0.016], p = 0.143. Lost-gear explanation: **not supported**.

## E8 — operational ORI (station scale, demersal community)

291 stations, 280 inside the area of applicability. C from demersal biomass and demersal Shannon; S from the station LightGBM A4 models (admitted pressures: log_trawl_h_3x3, log_fish_h_cell; ALE contrast negative in log_plastic_density 16/25, log_nonplastic_density 0/25, log_trawl_h_3x3 25/25, log_fish_h_cell 24/25); R as ORI v1.

Weights: W1 C 0.33 / S 0.33 / R 0.33; W4 C 0.20 / S 0.18 / R 0.62; W5 C 0.50 / S 0.25 / R 0.25.

| Indicator | stations | ρ W1 | ρ W4_op | ρ W5 | p W5 (Holm) | ρ W5 EVHOE / SP-NORTH | ρ ORI v1 W5 (E5) | \|ρ op\| − \|ρ v1\| 95% CI | met |
|---|---|---|---|---|---|---|---|---|---|
| Large fish indicator | 280 | +0.317 | +0.049 | +0.380 | 9.8e-11 | +0.44 / +0.49 | +0.144 | [+0.114, +0.337] | ✓ |
| Mean length | 280 | +0.442 | +0.303 | +0.519 | 3.4e-20 | +0.50 / +0.55 | +0.466 | [-0.051, +0.161] | ✓ |
| Mean maximum length | 280 | +0.125 | -0.097 | +0.198 | 0.00087 | +0.24 / +0.18 | +0.208 | [-0.136, +0.097] | ✓ |

- (v1) validity: met
- (v2) test–retest ρ (even vs odd years, 275 stations): 0.697 (threshold 0.70) — not met
- (v3) rank robustness: W1-W4 0.83, W1-W5 0.96, W4-W5 0.74 — met

**Verdict: not adequate: v2 reliability.**

## E9 — resistance from a common pressure window (descriptive)

1905 in-AOA hauls; pressures log_nonplastic_density, log_trawl_h_3x3. ICE slope of each of the five LightGBM A4 models over a common pressure window, other features at the haul's values.

| | S (C16) | S-a P25–P75 | S-a P10–P90 |
|---|---|---|---|
| Between-haul SD | 0.205 | 0.212 | – |
| Out-of-fold R² on the two pressure values | 0.61 | -0.01 | -0.02 |

ρ(S, S-a) = 0.46; ρ between the two windows = 0.71. Mean by quintile of trawler hours: S 0.69 / 0.56 / 0.79 / 0.82 / 0.84; S-a 0.63 / 0.61 / 0.65 / 0.70 / 0.73.

| Window | Pressure | share of slopes > 0 | mean slope | SD |
|---|---|---|---|---|
| p10_90 | log_nonplastic_density | 0.24 | -0.0091 | 0.0147 |
| p10_90 | log_trawl_h_3x3 | 0.07 | -0.0566 | 0.0506 |
| p25_75 | log_nonplastic_density | 0.20 | -0.0071 | 0.0137 |
| p25_75 | log_trawl_h_3x3 | 0.34 | -0.0174 | 0.0627 |

| Resistance | Indicator | ρ | ρ EVHOE | ρ SP-NORTH |
|---|---|---|---|---|
| S (C16, own pressure) | Large fish indicator | -0.169 | -0.100 | -0.188 |
| S (C16, own pressure) | Mean length | -0.076 | -0.090 | -0.081 |
| S (C16, own pressure) | Mean maximum length | -0.060 | +0.019 | -0.165 |
| S-a, P25–P75 | Large fish indicator | +0.029 | +0.103 | -0.076 |
| S-a, P25–P75 | Mean length | -0.037 | -0.013 | -0.063 |
| S-a, P25–P75 | Mean maximum length | +0.105 | +0.195 | -0.016 |
| S-a, P10–P90 | Large fish indicator | +0.048 | +0.112 | -0.095 |
| S-a, P10–P90 | Mean length | +0.053 | +0.115 | -0.020 |
| S-a, P10–P90 | Mean maximum length | +0.094 | +0.163 | -0.017 |

