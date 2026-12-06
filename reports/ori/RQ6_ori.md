# RQ6 — ORI-level sensitivity

Rules: PREREGISTRATION §9, C24–C27. H6 criteria as in C9 (count of the three size indicators meeting each); rank robustness as in C19 (threshold 0.7); ρ with primary = Spearman ρ of the W4 cell ranking against the primary ranking on the same hauls.

| Variant | hauls | ρ W4 Large fish indicator | ρ W4 Mean length | ρ W4 Mean maximum length | (a) | (b) | (c) | H6 | min ρ W1–W5 | ρ with primary | SP-NORTH trend |
|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | 1905 | +0.053 | +0.359 | +0.056 | 3 | 3 | 0 | not supported | 0.46 | 1.00 | +0.90 |
| CSD 36 months, linear | 1905 | +0.116 | +0.344 | +0.080 | 3 | 3 | 0 | not supported | 0.52 | 0.92 | +0.74 |
| CSD 36 months, gaussian | 1905 | +0.111 | +0.344 | +0.078 | 3 | 3 | 0 | not supported | 0.51 | 0.92 | +0.71 |
| CSD 36 months, diff | 1905 | +0.214 | +0.420 | +0.174 | 3 | 3 | 0 | not supported | 0.43 | 0.79 | +0.76 |
| CSD 60 months, gaussian | 1905 | +0.072 | +0.366 | +0.067 | 3 | 3 | 0 | not supported | 0.47 | 0.99 | +0.98 |
| CSD 60 months, diff | 1905 | +0.186 | +0.426 | +0.162 | 3 | 3 | 0 | not supported | 0.42 | 0.84 | +0.90 |
| CSD 84 months, linear | 1691 | +0.033 | +0.369 | +0.040 | 1 | 1 | 0 | not supported | 0.77 | 0.96 | +0.86 |
| CSD 84 months, gaussian | 1691 | +0.038 | +0.369 | +0.050 | 1 | 1 | 0 | not supported | 0.50 | 0.95 | +0.89 |
| CSD 84 months, diff | 1691 | +0.163 | +0.447 | +0.159 | 3 | 3 | 0 | not supported | 0.53 | 0.84 | +0.64 |
| C with q0_cov | 1905 | +0.158 | +0.401 | +0.164 | 3 | 3 | 0 | not supported | 0.72 | 0.96 | +0.93 |
| without DataType C | 1764 | +0.046 | +0.354 | +0.053 | 1 | 1 | 0 | not supported | 0.47 | 1.00 | +0.90 |
| without depth mismatch | 1781 | +0.043 | +0.348 | +0.049 | 1 | 1 | 0 | not supported | 0.48 | 1.00 | +0.90 |

H6 verdict differs from the primary in: no variant. W4 cell ranking below ρ 0.7 against the primary in: no variant.

## Spatial proxy by survey × depth stratum (C26)

Moran's I (k = 8) of the condition residuals per stratum-year with at least 20 hauls; Spearman trend with year.

| Survey | Stratum | years | trend (C primary) | trend (C with q0_cov) |
|---|---|---|---|---|
| EVHOE | shelf | 9 | +0.25 | -0.03 |
| SP-NORTH | shelf | 8 | +0.81 | +0.71 |
| SP-NORTH | slope | 8 | -0.05 | -0.43 |
