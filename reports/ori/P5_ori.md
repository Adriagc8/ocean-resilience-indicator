# P5 — Ocean Resilience Indicator

Rules: PREREGISTRATION §8 and clarifications C2–C22. ORI per haul inside the area of applicability; maps by 0.1° cell.

## Components and weights

Hauls: 1993; inside the AOA: 1905 (DI threshold 0.536).

| Scheme | w_C | w_S | w_R |
|---|---|---|---|
| W1 | 0.333 | 0.333 | 0.333 |
| W2 | 0.005 | 0.496 | 0.499 |
| W3 | 0.314 | 0.387 | 0.299 |
| W4 | 0.280 | 0.129 | 0.591 |
| W5 | 0.500 | 0.250 | 0.250 |

Component correlations (Spearman): C–S +0.00, C–R -0.01, S–R -0.02. S from the SHAP-gradient route vs the ALE route: ORI (W4) ρ = 0.97.

## H6 — external validation (C9)

| Indicator | ρ W4 | p (Holm) | ρ EVHOE | ρ SP-NORTH | ρ W1 | ρ W5 | ρ W2 | ρ W3 | \|ρ W4\| − \|ρ W1\| 95% CI | \|ρ W4\| − \|ρ W5\| 95% CI | (a) | (b) | (c) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Large fish indicator | +0.053 | 0.029 | +0.196 | +0.235 | +0.098 | +0.203 | -0.174 | +0.083 | [-0.067, -0.024] | [-0.178, -0.123] | ✓ | ✓ | ✗ |
| Mean length | +0.359 | 1.1e-58 | +0.370 | +0.360 | +0.375 | +0.449 | +0.053 | +0.351 | [-0.036, +0.005] | [-0.115, -0.063] | ✓ | ✓ | ✗ |
| Mean maximum length | +0.056 | 0.029 | +0.079 | +0.133 | +0.139 | +0.243 | -0.138 | +0.130 | [-0.106, -0.061] | [-0.214, -0.158] | ✓ | ✓ | ✗ |

(a) positive and Holm p < 0.05; (b) and positive in each survey; (c) |ρ| above both W1 and W5, CI excluding 0. Supported if each holds for at least two indicators.

**H6: not supported.**

Regime chronology of Polo et al. (2022): not testable (C14). SP-NORTH median ORI by year: 2012 0.458, 2015 0.544, 2016 0.535, 2017 0.536, 2019 0.600, 2020 0.596, 2021 0.613, 2022 0.651 (Spearman with year +0.90).

## Rank robustness across weightings (C19)

458 cells. Spearman ρ of cell rankings:

| | W1 | W2 | W3 | W4 | W5 |
|---|---|---|---|---|---|
| W1 | – | 0.69 | 0.99 | 0.86 | 0.94 |
| W2 | 0.69 | – | 0.70 | 0.74 | 0.46 |
| W3 | 0.99 | 0.70 | – | 0.82 | 0.92 |
| W4 | 0.86 | 0.74 | 0.82 | – | 0.76 |
| W5 | 0.94 | 0.46 | 0.92 | 0.76 | – |

**Minimum pairwise ρ = 0.46 → not robust to the weighting (threshold 0.7).**

## Spatial resilience-loss proxy (C21)

Moran's I of condition residuals (after log depth) per survey-year; k nearest neighbours.

| Survey | Year | hauls | I (k=4) | I (k=8) | I (k=16) | residual variance |
|---|---|---|---|---|---|---|
| EVHOE | 2013 | 125 | +0.198 | +0.200 | +0.201 | 0.0217 |
| EVHOE | 2015 | 129 | +0.006 | +0.026 | +0.014 | 0.0198 |
| EVHOE | 2016 | 140 | +0.236 | +0.209 | +0.203 | 0.0222 |
| EVHOE | 2017 | 22 | +0.077 | -0.021 | -0.059 | 0.0118 |
| EVHOE | 2018 | 141 | +0.419 | +0.403 | +0.368 | 0.0306 |
| EVHOE | 2019 | 142 | +0.449 | +0.386 | +0.343 | 0.0277 |
| EVHOE | 2020 | 147 | +0.168 | +0.087 | +0.106 | 0.0299 |
| EVHOE | 2021 | 143 | +0.188 | +0.161 | +0.076 | 0.0174 |
| EVHOE | 2022 | 116 | +0.236 | +0.225 | +0.193 | 0.0258 |
| SP-NORTH | 2012 | 89 | +0.072 | +0.022 | +0.018 | 0.0277 |
| SP-NORTH | 2015 | 107 | +0.015 | +0.053 | +0.005 | 0.0158 |
| SP-NORTH | 2016 | 97 | +0.093 | +0.038 | -0.018 | 0.0274 |
| SP-NORTH | 2017 | 84 | +0.132 | +0.066 | +0.002 | 0.0311 |
| SP-NORTH | 2019 | 105 | -0.024 | -0.064 | -0.030 | 0.0274 |
| SP-NORTH | 2020 | 101 | +0.058 | +0.074 | +0.062 | 0.0229 |
| SP-NORTH | 2021 | 111 | +0.053 | +0.061 | -0.022 | 0.0254 |
| SP-NORTH | 2022 | 106 | +0.102 | +0.127 | +0.076 | 0.0188 |

Trend of I (k=8) with year, Spearman: EVHOE +0.25, SP-NORTH +0.64.

## Uncertainty and map (C13, C22)

Monte Carlo (1000 draws): median width of the 90% interval of the multi-year cell ORI 0.060 (ORI SD across cells 0.099).

![ORI map](ori_map.png)

