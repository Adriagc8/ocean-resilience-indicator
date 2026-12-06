# P5 summary — Ocean Resilience Indicator (2026-11-01; RQ6 sensitivity 2026-11-02)

Rules: PREREGISTRATION §8 and clarifications C2–C22 (C14–C22 appended before any ORI computation). Full report: `reports/ori/P5_ori.md`.

## New external data

| Source | Use | Licence |
|---|---|---|
| FishBase v25.04 (`estimate`, `species`; HuggingFace mirror of rfishbase) | Species Lmax (MaxLengthTL) and length–weight a, b for the size indicators | CC BY-NC 4.0 |
| Polo et al. (2022), full text | Regime chronology for H6 | — |

- **FishBase match:** 235 of 235 species-level fish taxa, two by synonym. Species-level taxa carry ≈ 100% of fish biomass.
- **Length plausibility:** records above 1.1 × Lmax were dropped; that is 0.3% of measured individuals (4,358 records).
- **Polo et al. (2022):** abrupt community shift in 2010 (STARS) / 2012 (TGAM threshold), with 2011–2018 one regime. Our SP-NORTH overlap holds no transition, so the regime test is **not testable** (C14).
- **Demersales survey:** new vessel and heavier footrope in 2013, recalibrated from 2014. To be mentioned in the data chapter.

## The indicator

| Component | Built from | Notes |
|---|---|---|
| C condition | scaled log fish biomass density, Hill q1, Hill q2 | observed per haul |
| S modelled resistance (proxy) | 1 − scaled \|local SHAP gradient\| of predicted biomass to non-plastic litter and trawler hours | 5 spatial-CV LightGBM models per haul; ALE route gives ORI ρ = 0.97 |
| R recovery (temporal route) | 60-month lag-1 autocorrelation and SD of bottom temperature and oxygen | reanalysis series |

- **Area of applicability:** 1,905 of 1,993 hauls (95.6%) inside.
- **Components:** C, S and R are mutually uncorrelated (|ρ| ≤ 0.02).

| Weights | w_C | w_S | w_R |
|---|---|---|---|
| W1 equal | 0.33 | 0.33 | 0.33 |
| W2 PCA | 0.00 | 0.50 | 0.50 |
| W3 CRITIC | 0.31 | 0.39 | 0.30 |
| **W4 SHAP-derived** | 0.28 | 0.13 | 0.59 |
| W5 expert-style | 0.50 | 0.25 | 0.25 |

## Results

| Test | Result | Verdict |
|---|---|---|
| **H6 (a)** W4 ORI correlates positively with the size indicators, Holm p < 0.05 | LFI +0.05, mean length +0.36, MML +0.06 | ✓ 3 of 3 |
| **H6 (b)** same sign in each survey | all positive (EVHOE +0.08 to +0.37; SP-NORTH +0.13 to +0.36) | ✓ 3 of 3 |
| **H6 (c)** W4 above both fixed-weight versions | W5 correlates more strongly with all three (CIs of the difference below 0) | ✗ 0 of 3 |
| **H6** | | **not supported** |
| Rank robustness, min ρ over all W1–W5 pairs (≥ 0.7) | 0.46 (W2 vs W5); without W2, 0.76 | **not robust** (pre-registered) |
| Monte Carlo, median width of the 90% interval per cell | 0.060 (cell-to-cell SD 0.099) | — |

## Reading

1. **The ORI carries real information about the fish community.** It is positive and significant against three independent size indicators in both surveys.
2. **Data-derived weights are not better than fixed ones (RQ5).** W4 gives 59% of the weight to R, because oceanography explains most of the biomass model. But R describes the stability of the environment, not of the community. The condition-led fixed weights (W5) track the independent indicators best. "Explains the model" is not the same as "makes a better indicator".
3. **The robustness failure comes from the PCA scheme.** With uncorrelated components, the first principal component is arbitrary and gave condition a weight of 0.004. W1, W3, W4 and W5 agree with each other at ρ ≥ 0.76. The pre-registered verdict stays "not robust"; this is an explanation, not a rescue.
4. **SP-NORTH trends (descriptive, compared with Polo et al. 2022):**
   - The ORI rises over 2012–2022 (ρ = +0.90 with year), driven by R: oceanographic variability fell.
   - Spatial autocorrelation of condition (Moran's I) also rises (ρ = +0.64 with year), which is the pattern the early-warning literature associates with resilience loss.
   - The environment became more stable while the community became more spatially structured. This is consistent with Polo et al.'s "lower resilience" regime, but it is not a test.
5. **Operational recommendation, following from H6 (exploratory):** an operational ORI should use condition-led weights (W5), not the SHAP-derived ones. It can be recomputed every year from the survey, the reanalysis and AIS effort, inside the area of applicability.

## RQ6 — sensitivity analyses (§9, C12, C23–C27)

Clarifications C23–C27 were appended before any sensitivity computation. Full tables: `reports/models/sensitivity/RQ6_models.md` and `reports/ori/RQ6_ori.md`.

**Model level** (primary target; spatial block CV; random forest, LightGBM, global mean; all six feature sets):

| Setting | Hauls | Best A4 gain over the mean | H1 | H3 (plastic gain) | Gate |
|---|---|---|---|---|---|
| Primary (P3) | 1,993 | +5.3% | not supported | +0.2% | fail |
| Extended set | 2,327 | +5.4% | not supported | −0.1% | fail |
| Without DataType C | 1,840 | +5.0% | not supported | +0.2% | fail |
| Without depth mismatch | 1,862 | +5.4% | not supported | −0.1% | fail |
| Blocks 75 km | 1,993 | +6.6% | not supported | +0.5% (p 0.045) | fail |
| Blocks 225 km | 1,993 | +4.6% | not supported | +0.3% | fail |

- **No verdict changes.** H1, H3 and the spatial gate are robust to the analysis set, to the two data-quality exclusions and to ±50% block size. H2 is not testable here (ridge and GAM not rerun, C23).
- **Block size moves accuracy in the expected direction:** 75 km blocks give R² 0.11; 150 km and 225 km give 0.05–0.08. Smaller blocks sit closer to interpolation, consistent with NNDM.
- **H4 (path-dependent SHAP, descriptive):** the fall in plastic importance from A2 to A3 keeps its sign everywhere. Its CI includes 0 without DataType C, without depth mismatch, and with 225 km blocks. H4 should be reported as sensitive to the haul set.

**ORI level** (11 variants against the primary):

| Factor | H6 | W4 cell ranking vs primary, ρ | Min ρ W1–W5 (C19) | SP-NORTH ORI trend |
|---|---|---|---|---|
| CSD window 36/60/84 × detrending linear/Gaussian/differences (8 variants) | not supported in all | 0.79–0.99 | 0.42–0.77 | +0.64 to +0.98 |
| C with `q0_cov` | not supported | 0.96 | 0.72 | +0.93 |
| Without DataType C / depth mismatch | not supported | 1.00 | 0.47–0.48 | +0.90 |

- **H6 robust as "not supported".** Criterion (c) fails for all three indicators in every variant.
- **The ORI map is robust to how R and C are computed:** every W4 cell ranking has ρ ≥ 0.79 with the primary.
- **The weighting is the sensitive factor.** Min ρ W1–W5 is below 0.7 in 9 of 11 variants (exceptions: 84-month linear 0.77, `q0_cov` 0.72).
- **Smaller sets lose significance on the weak correlations.** On the subsets and the 84-month linear and Gaussian windows, H6 (a) falls from 3/3 to 1/3, because the LFI and MML correlations (ρ ≈ 0.05) lose significance; mean length (ρ ≈ 0.35) holds.
- **First differences raise W4's agreement with the size indicators** (LFI 0.05 → 0.19–0.21). This is exploratory; (c) still fails.
- **Spatial proxy by stratum (C26).** The rising Moran's I in SP-NORTH comes from the shelf (trend +0.81; +0.71 with `q0_cov`), not the slope (−0.05). EVHOE shelf: +0.25. EVHOE slope: fewer than 20 hauls per year.

**Answer to RQ6:**
- The hypothesis verdicts (H1–H3, H6) and the ORI cell map are robust to data-set choices, data-quality exclusions, block size, CSD window and detrending, and the richness metric.
- The choice of weighting scheme is what matters, which is why the operational recommendation fixes the weights (W5).
- H4 and the significance of the weak size-indicator correlations depend on the haul set.

## Other

- Shannon NNDM done (2026-11-02): the gate passes under NNDM (LightGBM +11.6%) and fails under spatial CV; H1–H3 are unchanged. Shannon stays out of S because of H5 (C3), not the gate.
