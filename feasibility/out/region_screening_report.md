# Region screening results

Source: `out/screening_raw.csv` — 249 survey-year-quarters

## Scores

| region            |   n_paired_hauls |   n_total_hauls |   year_min |   year_max |   year_span |   survey_year_quarters | surveys                                                                                                     |   total_litter_items |   plastic_items |   plastic_share | lat_range   | lon_range   | depth_range   | has_swept_area   |   score |
|:------------------|-----------------:|----------------:|-----------:|-----------:|------------:|-----------------------:|:------------------------------------------------------------------------------------------------------------|---------------------:|----------------:|----------------:|:------------|:------------|:--------------|:-----------------|--------:|
| european_shelf    |            27063 |           41332 |       2010 |       2023 |          14 |                    249 | BITS, BTS, EVHOE, FR-CGFS, IE-IGFS, NIGFS, NS-IBTS, PT-IBTS, SCOWCGFS, SP-ARSA, SP-NORTH, SP-PORC, SWC-IBTS |                73004 |           57722 |           0.791 | 36.0–61.9   | -14.9–22.2  | -9–1499       | True             |  77.256 |
| iberian_all       |             5073 |            7158 |       2010 |       2023 |          14 |                     80 | EVHOE, PT-IBTS, SP-ARSA, SP-NORTH, SP-PORC                                                                  |                24902 |           18054 |           0.725 | 36.0–54.0   | -14.9–-1.3  | -9–1499       | True             |  20.749 |
| north_sea         |            12434 |           19128 |       2010 |       2023 |          14 |                     59 | BTS, NS-IBTS                                                                                                |                36827 |           29962 |           0.814 | 48.0–61.9   | -9.9–12.9   | -9–415        | True             |  16.911 |
| cantabrian_biscay |             3777 |            5137 |       2010 |       2023 |          14 |                     43 | EVHOE, SP-NORTH, SP-PORC                                                                                    |                21314 |           16537 |           0.776 | 41.9–54.0   | -14.9–-1.3  | -9–1499       | True             |  10.767 |
| spanish_coast     |             2196 |            3069 |       2010 |       2023 |          14 |                     41 | SP-ARSA, SP-NORTH                                                                                           |                 9481 |            5969 |           0.63  | 36.0–44.1   | -9.6–-1.4   | 17–908        | True             |   9.59  |
| baltic            |             5853 |            8467 |       2010 |       2023 |          14 |                     28 | BITS                                                                                                        |                 5562 |            4782 |           0.86  | 54.1–58.6   | 9.6–22.2    | -9–149        | True             |   7.384 |
| biscay            |             2350 |            3190 |       2010 |       2023 |          14 |                     28 | EVHOE, SP-PORC                                                                                              |                15180 |           11864 |           0.782 | 43.4–54.0   | -14.9–-1.3  | -9–1499       | True             |   6.607 |
| west_scotland     |             1358 |            1600 |       2010 |       2023 |          14 |                     26 | SCOWCGFS, SWC-IBTS                                                                                          |                  724 |             555 |           0.767 | 54.2–60.2   | -10.6–-3.7  | -9–500        | True             |   5.702 |
| gulf_of_cadiz     |              769 |            1122 |       2010 |       2023 |          14 |                     26 | SP-ARSA                                                                                                     |                 3347 |            1296 |           0.387 | 36.0–37.0   | -7.3–-6.3   | 17–730        | True             |   5.252 |
| cantabrian        |             1427 |            1947 |       2010 |       2023 |          14 |                     15 | SP-NORTH                                                                                                    |                 6134 |            4673 |           0.762 | 41.9–44.1   | -9.6–-1.4   | 25–908        | True             |   3.312 |
| celtic_sea        |             1792 |            2231 |       2010 |       2023 |          14 |                     14 | IE-IGFS                                                                                                     |                 2048 |            1685 |           0.823 | 50.0–56.5   | -12.3–-5.3  | -9–582        | True             |   3.188 |
| channel           |              553 |            1110 |       2010 |       2023 |          14 |                     14 | FR-CGFS                                                                                                     |                 2941 |            2684 |           0.913 | 49.0–51.3   | -1.6–2.4    | -9–77         | True             |   2.688 |
| iberian_atlantic  |              527 |             899 |       2010 |       2023 |          14 |                     11 | PT-IBTS                                                                                                     |                  241 |             221 |           0.917 | 36.8–41.8   | -10.1–-7.4  | -9–478        | True             |   2.096 |
| irish_sea         |                0 |            1638 |       2010 |       2023 |          14 |                     28 | NIGFS                                                                                                       |                    0 |               0 |                 | 52.3–54.7   | -6.1–-3.6   | -9–191        | True             |   0     |

## Threshold verdicts

| Region | Strict | Relaxed | Failures (strict) |
|---|---|---|---|
| european_shelf | PASS | PASS | — |
| iberian_all | PASS | PASS | — |
| north_sea | PASS | PASS | — |
| cantabrian_biscay | PASS | PASS | — |
| spanish_coast | PASS | PASS | — |
| baltic | PASS | PASS | — |
| biscay | PASS | PASS | — |
| west_scotland | PASS | PASS | — |
| gulf_of_cadiz | PASS | PASS | — |
| cantabrian | fail | PASS | C3 coverage 15 < 20 |
| celtic_sea | fail | PASS | C3 coverage 14 < 20 |
| channel | fail | PASS | C3 coverage 14 < 20 |
| iberian_atlantic | fail | PASS | C3 coverage 11 < 20 |
| irish_sea | fail | fail | C1 paired hauls 0 < 500 |

## Recommendation

**Primary region: `cantabrian_biscay`** — highest-priority region passing all strict thresholds.

## Follow-up questions this does NOT answer

- Zero fraction per haul (needs haul-level litter joins, not counts)
- Whether species-level catch is retrievable for the same hauls (getHLdata)
- Licence terms for each survey series
- Whether swept area is populated or merely present as a column