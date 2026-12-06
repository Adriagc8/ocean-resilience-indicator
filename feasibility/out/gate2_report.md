# Gate 2 — haul-level validation

Surveys: SP-NORTH, EVHOE · Years 2012–2022
Total hauls retrieved: **3,019**

## Q1 — Swept area derivability

| Survey | Hauls | Clean (W1) | % | DoorSpread only | Unresolvable |
|---|---|---|---|---|---|
| EVHOE | 1,506 | 1,198 | 79.5% | 178 | 130 |
| SP-NORTH | 1,513 | 1,013 | 67.0% | 396 | 42 |

**Spread tier breakdown**

| _spread_tier        |   hauls |
|:--------------------|--------:|
| W1_wingspread       |    2211 |
| W2_doorspread       |     574 |
| W_FAIL              |     172 |
| W3_gear_year_median |      62 |

**Distance tier breakdown**

| _dist_tier     |   hauls |
|:---------------|--------:|
| D1_distance    |    2881 |
| D2_dur_x_speed |     138 |

**Clean swept area (km²):** n=2,211 · median=0.0634 · p05=0.0477 · p95=0.0809

Implausible values (≤0 or >1 km²): **2** (0.09%)

## Q2 — Species data join

| Survey | Hauls | With litter | With species | **Fully paired** | % |
|---|---|---|---|---|---|
| EVHOE | 1,506 | 1,466 | 1,486 | **1,457** | 96.7% |
| SP-NORTH | 1,513 | 1,300 | 1,475 | **1,277** | 84.4% |

### Analysis-ready hauls

litter + species + clean swept area: **2,032**

Years: 2012–2022 · Lat 41.9–51.8 · Depth 10–816 m

Per survey-year:

|   year |   EVHOE |   SP-NORTH |
|-------:|--------:|-----------:|
|   2012 |       0 |         93 |
|   2013 |     132 |          0 |
|   2015 |     135 |        110 |
|   2016 |     155 |        100 |
|   2017 |      25 |         85 |
|   2018 |     155 |          0 |
|   2019 |     149 |        120 |
|   2020 |     155 |        101 |
|   2021 |     149 |        121 |
|   2022 |     124 |        123 |

## Q3 — Litter zero fraction (hurdle model decision)

| Survey | Hauls | Zero plastic | % zero | Median dens. | p95 dens. |
|---|---|---|---|---|---|
| EVHOE | 1,186 | 138 | 11.6% | 57.0 | 322.8 |
| SP-NORTH | 873 | 191 | 21.9% | 37.2 | 189.6 |

**Overall zero fraction: 16.0%**

> Below 25% — a single-stage model on log1p(density) is adequate.

**Pressure gradient (p95/p05 of positive densities): 20.2x** — adequate

## Verdict

**PROCEED.** 73.2% of hauls yield a clean wing-swept area. Restrict the analysis set to these and report the excluded fraction in the thesis.