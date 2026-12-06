# Gate 3 — exclusion audit, spread recovery, dataset freeze

Surveys: SP-NORTH, EVHOE · 2012–2022
Hauls: **3,019**

## 1. Validity and catch-type checks

_Two fields Gate 2 ignored. Both corrupt results silently if wrong._

**HaulVal**

| HaulVal   |   hauls |
|:----------|--------:|
| V         |    2788 |
| A         |     204 |
| I         |      27 |

Non-valid hauls: **231** (7.7%) — exclude these.

> Likely explains part of the SP-NORTH species join gap (84.4% vs EVHOE 96.7%): invalid hauls have no catch record.

**DataType**

| DataType   |   hauls |
|:-----------|--------:|
| R          |    2863 |
| C          |     155 |
| -9         |       1 |

> **WARNING — MIXED CATCH TYPES.** DataType 'C' is CPUE per hour; 'R'/'S' are raw counts per haul. Summing them together is meaningless. Either restrict to one type or convert explicitly using HaulDur before any aggregation.

## 2. Is the W1 exclusion informative?

_Gate 2 reported whole years with zero clean hauls (SP-NORTH 2013/2014/2018, EVHOE 2012/2014). That is systematic, not random. If included and excluded hauls differ, dropping 26.8% biases everything downstream — invisibly._

Included (W1): **2,211** · Excluded: **808** (26.8%)

### 2a. Denominator diagnostic — read this before the tests

- Median WingSpread: **20.3 m** · Median DoorSpread: **94.0 m** · ratio **4.63×**

> A haul measured by door spread yields a density **4.63× smaller** than the same haul measured by wing spread. If the observed included/excluded density gap is close to this ratio, the 'bias' is the denominator, not the data.

### 2b. Denominator-free comparisons

_Raw counts and community metrics cannot be confounded by the spread field. These are the trustworthy tests._

| variable                  |   n_included |   n_excluded |   median_incl |   median_excl |   cliffs_delta |   ci_low |   ci_high |     p_value | flag       | quotable   |
|:--------------------------|-------------:|-------------:|--------------:|--------------:|---------------:|---------:|----------:|------------:|:-----------|:-----------|
| Plastic items (raw count) |         2059 |          707 |        3      |        3      |          0.071 |    0.021 |     0.119 | 0.00463226  | negligible | True       |
| Litter items (raw count)  |         2059 |          707 |        3      |        4      |         -0.048 |   -0.098 |     0.001 | 0.0530697   | negligible | True       |
| Species richness          |         2160 |          801 |       27      |       28      |         -0.049 |   -0.099 |    -0.001 | 0.0388575   | negligible | True       |
| Shannon diversity         |         2160 |          801 |        1.472  |        1.4682 |         -0     |   -0.049 |     0.052 | 0.98917     | negligible | True       |
| Depth (m)                 |         2207 |          808 |      143      |      151      |         -0.064 |   -0.106 |    -0.019 | 0.0069406   | negligible | True       |
| Latitude                  |         2211 |          808 |       44.5609 |       43.8495 |          0.174 |    0.133 |     0.215 | 2.46539e-13 | SMALL      | True       |
| Tow distance (m)          |         2208 |          673 |     3265      |     2801      |          0.173 |    0.12  |     0.224 | 9.97761e-12 | SMALL      | True       |

### 2c. Density on a COMMON denominator

_Both groups divided by door-swept area, which most hauls carry. Same denominator on both sides, so the comparison is valid._

Hauls with a door-swept area on both sides: **2,395** (79.3%)

| variable                                            |   n_included |   n_excluded |   median_incl |   median_excl |   cliffs_delta |   ci_low |   ci_high |     p_value | flag       | quotable   |
|:----------------------------------------------------|-------------:|-------------:|--------------:|--------------:|---------------:|---------:|----------:|------------:|:-----------|:-----------|
| log1p plastic density — COMMON denominator          |         1882 |          513 |        2.4816 |        2.2573 |          0.073 |    0.013 |     0.12  | 0.0114464   | negligible | True       |
| log1p plastic density — mixed denominator (INVALID) |         2057 |          569 |        3.9387 |        2.4497 |          0.518 |    0.482 |     0.557 | 2.75378e-80 | LARGE      | True       |

> Mixed denominator: δ=0.518. Common denominator: δ=0.073. If the effect collapses, the density 'bias' was an artefact of comparing wing-swept against door-swept areas — **not evidence that excluded hauls are cleaner.**

### 2d. Year-matched comparison

_Exclusion is structured BY YEAR (whole years have zero W1 hauls), so ordinary between-group tests conflate an exclusion effect with ordinary between-year variation. Restricting to survey-years that contain both groups isolates the exclusion effect._

Survey-years with ≥20 hauls in BOTH groups: **2**
 · 264 hauls · years SP-NORTH 2012, SP-NORTH 2017

| variable                                         |   n_included |   n_excluded |   median_incl |   median_excl |   cliffs_delta |   ci_low |   ci_high |     p_value | flag                           | quotable   |
|:-------------------------------------------------|-------------:|-------------:|--------------:|--------------:|---------------:|---------:|----------:|------------:|:-------------------------------|:-----------|
| RESPONSE · Species richness                      |          206 |           55 |       32      |       31      |          0.076 |   -0.075 |     0.225 | 0.385387    | negligible                     | True       |
| RESPONSE · Shannon diversity                     |          206 |           55 |        1.697  |        1.6026 |          0.04  |   -0.128 |     0.219 | 0.645932    | negligible                     | True       |
| RESPONSE · Biomass per km towed                  |          204 |           55 |       10.7442 |       10.3748 |          0.203 |    0.011 |     0.374 | 0.0207147   | SMALL                          | True       |
| RESPONSE · Abundance per km towed                |          204 |           55 |        7.1248 |        6.5699 |          0.056 |   -0.12  |     0.221 | 0.523562    | negligible                     | True       |
| context · Biomass (raw, effort-confounded)       |          206 |           55 |   129548      |    89775      |          0.222 |    0.047 |     0.386 | 0.0115266   | SMALL                          | True       |
| PRESSURE · Plastic per km towed                  |          178 |           46 |        0.7366 |        0.3885 |          0.372 |    0.212 |     0.527 | 9.86962e-05 | MEDIUM                         | True       |
| PRESSURE · Plastic density (door area)           |           83 |           24 |        2.5635 |        1.6197 |          0.558 |    0.359 |     0.737 | 3.28918e-05 | LARGE (UNDERPOWERED n=24)      | False      |
| context · Plastic items (raw, effort-confounded) |          178 |           46 |        3      |        1.5    |          0.372 |    0.21  |     0.52  | 8.76595e-05 | MEDIUM                         | True       |
| EFFORT · Tow distance (m)                        |          206 |           55 |     2791.5    |     2779      |          0.052 |   -0.13  |     0.214 | 0.553087    | negligible                     | True       |
| EFFORT · Door-swept area (km²)                   |          101 |           28 |        0.2611 |        0.2686 |         -0.093 |   -0.328 |     0.156 | 0.455926    | negligible (UNDERPOWERED n=28) | False      |

#### Is the raw-count gap litter, or effort?

_Raw counts are free of the tier-dependent denominator but NOT free of effort: a haul sweeping more seabed catches more items at identical concentration. Three outcomes are possible, and **'cannot tell' is one of them** — an underpowered test is not a negative result._

- Plastic items (raw): δ=0.372 [0.21, 0.52] — MEDIUM → **differs**
- Plastic per km towed: δ=0.372 [0.212, 0.527] — MEDIUM → **differs**
- Plastic density (door area): δ=0.558 [0.359, 0.737] — LARGE (UNDERPOWERED n=24) → **unknown**
- Tow distance: δ=0.052 [-0.13, 0.214] — negligible → **same**
- Door-swept area: δ=-0.093 [-0.328, 0.156] — negligible (UNDERPOWERED n=28) → **unknown**

> **REAL PRESSURE DIFFERENCE.** Concentration differs too, so this is not mechanical. The analysis set is enriched at one end of the pressure range — a representativeness issue; see the verdict.

### Same tests, stratified by survey

_A pooled difference can be an artefact of survey composition. EVHOE has a higher W1 rate than SP-NORTH, so the W1 set is enriched in EVHOE — and since the surveys sit at different latitudes, that alone shifts the pooled latitude. If a difference vanishes within each survey, it is composition, not a spatial gradient, and the fix is stratification rather than exclusion._

| survey   | variable                        |   n_included |   n_excluded |   median_incl |   median_excl |   cliffs_delta |   ci_low |   ci_high | flag       | quotable   |
|:---------|:--------------------------------|-------------:|-------------:|--------------:|--------------:|---------------:|---------:|----------:|:-----------|:-----------|
| EVHOE    | Depth (m)                       |         1194 |          308 |      133      |      134.5    |          0.001 |   -0.077 |     0.08  | negligible | True       |
| EVHOE    | Latitude                        |         1198 |          308 |       47.641  |       47.4969 |          0.014 |   -0.054 |     0.075 | negligible | True       |
| EVHOE    | Plastic items (raw)             |         1186 |          280 |        4      |        3      |          0.139 |    0.069 |     0.214 | negligible | True       |
| EVHOE    | Plastic density (common denom.) |         1105 |          178 |        2.7109 |        2.2504 |          0.186 |    0.094 |     0.283 | SMALL      | True       |
| EVHOE    | Species richness                |         1180 |          306 |       26      |       22      |          0.376 |    0.314 |     0.437 | MEDIUM     | True       |
| SP-NORTH | Depth (m)                       |         1013 |          500 |      170      |      170      |          0.012 |   -0.045 |     0.07  | negligible | True       |
| SP-NORTH | Latitude                        |         1013 |          500 |       43.6222 |       43.5998 |          0.032 |   -0.033 |     0.093 | negligible | True       |
| SP-NORTH | Plastic items (raw)             |          873 |          427 |        2      |        2      |         -0.073 |   -0.148 |     0.001 | negligible | True       |
| SP-NORTH | Plastic density (common denom.) |          777 |          335 |        2.1526 |        2.2703 |         -0.104 |   -0.175 |    -0.033 | negligible | True       |
| SP-NORTH | Species richness                |          980 |          495 |       29      |       31      |         -0.196 |   -0.253 |    -0.141 | SMALL      | True       |

> **Latitude, Tow distance (m)**: flagged pooled but negligible within every survey → **composition artefact**, not real bias. Mitigation: survey as a covariate, spatial CV folds stratified by survey, headline results confirmed within each survey. No exclusion needed.

> **Plastic density (common denom.), Species richness**: still flagged within survey. Carry to §2d — only the year-matched test can tell a real difference from between-year variation.

### Verdict on the exclusion

_Not all tests carry equal weight. The verdict is computed from the trustworthy ones only._

| Tier | Evidence | Weight |
|---|---|---|
| **A** | Year-matched, adequately powered | Decisive — controls year AND denominator |
| **B** | Denominator-free (raw counts, richness, Shannon) | Strong |
| **C** | Common-denominator density | Supporting |
| — | Mixed-denominator density | **Excluded — invalid by construction** |
| — | Any comparison with n < 30 per group | **Excluded — underpowered** |

> **2 Tier A test(s) underpowered.** These are 'cannot tell', not 'no difference', and are excluded from the verdict in both directions. A clean verdict here means *no quotable difference was found*, not *no difference exists*.

> **Tier A — RESPONSE side: RESPONSE · Biomass per km towed.** The analysis set differs in the biological response itself. This threatens the validity of the biological inference and must be declared as a limitation.

> **Tier A — PRESSURE side: PRESSURE · Plastic per km towed.** The analysis set is enriched at one end of the pressure range. This is a REPRESENTATIVENESS issue, not a confounding one: it does not bias the fitted relationship, but it narrows where the model is observationally supported. Mitigation: report the pressure distribution of the analysis set against the full set, and mask predictions outside the training range using an area-of-applicability criterion (Meyer & Pebesma 2021).

> **Tier B (denominator-free): all negligible.** Raw counts and community metrics show no quotable difference.

> **CONCLUSION — exclusion is informative on the RESPONSE side.** Declare it as a limitation and run the primary/extended sensitivity analysis.

> **Caveat on separability.** If only a handful of survey-years contain both groups, exclusion and year effects are weakly separable. Include year as a covariate and do not claim the exclusion is unbiased with respect to community composition — say the data cannot distinguish the two.

### Year-level availability

|   year |   EVHOE |   SP-NORTH |
|-------:|--------:|-----------:|
|   2012 |     0   |       81.7 |
|   2013 |    95   |        0   |
|   2014 |     0   |        0   |
|   2015 |    90.7 |       96.4 |
|   2016 |    98.8 |       89.6 |
|   2017 |   100   |       76.1 |
|   2018 |   100   |        0   |
|   2019 |   100   |       96.2 |
|   2020 |   100   |       93.5 |
|   2021 |   100   |       99.5 |
|   2022 |   100   |       94.6 |

_Percentage of hauls with clean W1 swept area, per survey-year. Zero rows are the systematic gaps._

## 3. Recovering DoorSpread-only hauls

_WingSpread and DoorSpread are strongly related within a gear. ICES itself derives spread by regression (per-country/year algorithms). Fitting WingSpread ~ DoorSpread + log(Depth) on hauls where both exist lets the DoorSpread-only hauls be recovered — with an out-of-sample R² to justify it._

**Model performance (5-fold out-of-sample)**

| level       | key          |   n_train |   cv_r2 |   cv_rmse_m |   mean_wingspread_m |
|:------------|:-------------|----------:|--------:|------------:|--------------------:|
| survey|gear | SP-NORTH|BAK |       906 |   0.814 |       0.741 |               20.01 |
| survey      | SP-NORTH     |       906 |   0.814 |       0.741 |               20.01 |
| survey|gear | EVHOE|GOV    |      1124 |   0.252 |       1.663 |               20.51 |
| survey      | EVHOE        |      1124 |   0.252 |       1.663 |               20.51 |

**Per-group R² gate (threshold 0.5):**

- Accepted: 2 model(s)
- **Rejected: 2** — `EVHOE|GOV` (R²=0.252), `EVHOE` (R²=0.252)

> Hauls in rejected groups are NOT imputed. They stay excluded and are reported as such.

**Hauls recovered: 396** → analysis set 2,211 → **2,607** (+17.9%)

**Do the recovered hauls close the year gaps?**

| survey   |   year |   W1_only |   with_imputed | gap_closed   |
|:---------|-------:|----------:|---------------:|:-------------|
| EVHOE    |   2012 |         0 |              0 | False        |
| EVHOE    |   2013 |       133 |            133 | False        |
| EVHOE    |   2014 |         0 |              0 | False        |
| EVHOE    |   2015 |       136 |            136 | False        |
| EVHOE    |   2016 |       159 |            159 | False        |
| EVHOE    |   2017 |        26 |             26 | False        |
| EVHOE    |   2018 |       155 |            155 | False        |
| EVHOE    |   2019 |       151 |            151 | False        |
| EVHOE    |   2020 |       156 |            156 | False        |
| EVHOE    |   2021 |       157 |            157 | False        |
| EVHOE    |   2022 |       125 |            125 | False        |
| SP-NORTH |   2012 |       103 |            103 | False        |
| SP-NORTH |   2013 |         0 |            108 | True         |
| SP-NORTH |   2014 |         0 |            125 | True         |
| SP-NORTH |   2015 |       132 |            132 | False        |
| SP-NORTH |   2016 |       121 |            122 | False        |
| SP-NORTH |   2017 |       105 |            134 | False        |
| SP-NORTH |   2018 |         0 |            129 | True         |
| SP-NORTH |   2019 |       125 |            127 | False        |
| SP-NORTH |   2020 |       115 |            115 | False        |
| SP-NORTH |   2021 |       189 |            190 | False        |
| SP-NORTH |   2022 |       123 |            124 | False        |

**Year gaps closed: 3**

> This restores temporal continuity, which matters for the temporal hold-out validation and for any trend analysis. Flag imputed hauls and run the headline models both ways.

## 4. Frozen analysis set

- HaulVal codes accepted: V
  - excluded `A`: 204 hauls
  - excluded `I`: 27 hauls

- **DataType C hauls: 155** — converted to per-haul counts via HaulDur/60 in `check_hauls.py` (inverse of the ICES per-hour step). Richness and Shannon are unaffected by DataType; **abundance and biomass depend on this conversion**. Run the abundance/biomass models with and without these hauls as a sensitivity check.
- **Primary set** (W1 + litter + species + valid): **1,995** hauls
- **Extended set** (primary + imputed spread): **2,329** hauls

Recommendation: run headline results on the **primary** set; use the **extended** set as a sensitivity analysis. If they agree, that is itself evidence the exclusion did not bias anything.