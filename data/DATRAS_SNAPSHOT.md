# DATRAS snapshot used by the thesis

The DATRAS web-service responses in `feasibility/cache/` were downloaded on 2026-08-16. On 2026-10-25 every HH, HL and litter file of the 20 analysis survey-years was downloaded again and compared record by record with the cached copy (ignoring `DateofCalculation`).

| File | Result | Decision |
|---|---|---|
| HH, all years except SP-NORTH 2021–2022 | Identical | Keep cache |
| HH SP-NORTH 2021, 2022 | 30 hauls removed (all `HaulVal` A or I, none in the analysis set); `-9` → `0` in fields not used; one 2022 haul now has `WingSpread` and `Netopening` swapped (1.7 m wing spread) | **Keep cache**; the live version introduces an error |
| HL, all years except SP-NORTH 2021–2022 | Identical | Keep cache |
| **HL SP-NORTH 2022** (`getHLdata__bc29217929bec48dba80.xml`) | The August file held only 25 fish taxa for the survey (assessed species only); DATRAS recalculated it on 2026-08-18 with 163 taxa | **Replaced by the live file on 2026-10-25.** Old SHA-256 `cbc1c57a97d72cd892db24059524e9043098abb5688dbb99783c2e79bd356868` (15,818,725 bytes), new `5653c518f226531ebc4cfa623dea402721ca0ae6e6cdd87f32ad85518d0ae14b` (24,482,302 bytes) |
| HL SP-NORTH 2021 | Same records; `LngtCode` flipped on 664 rows and `LenMeasType` filled in. Each version has unit errors the other does not (cache: *Capros aper* in cm, i.e. 95 cm; live: *Sardina pilchardus* and *Engraulis encrasicolus* in cm, i.e. 190 cm) | **Keep cache.** Counts, biomass and diversity do not use length. Size-based indicators (P5) need a length plausibility check against species maximum length |
| Litter SP-NORTH 2021, 2022 | 21 hauls removed (none in the analysis set); analysis-haul records identical | Keep cache |
| Litter, all other years | Identical | Keep cache |

`data/MANIFEST.csv` holds the hashes of the snapshot as used.
