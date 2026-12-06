# Feasibility screening

Two gates. Gate 1 asks whether enough paired hauls exist; Gate 2 asks whether they are usable.

| Gate | Script | Question | Status |
|---|---|---|---|
| 1 | `screen_regions.py` | How many hauls record both litter and biodiversity, per region, per year? | **DONE** — 27,063 paired hauls across European waters (broad screening, all candidate regions pooled). See `07_Screening_Results_and_Decisions.md` |
| 2 | `check_hauls.py` | Can swept area be derived? Does species data join? What is the zero fraction? | **DONE** — SP-NORTH + EVHOE, 2012–2022: 3,019 hauls retrieved, 73.2% clean wing-swept area. See `out/gate2_report.md` |
| 3 | `gate3_audit.py` | Is the exclusion from Gate 2 biased? What's the frozen analysis set? | **DONE** — Primary set 1,995 hauls, extended 2,329. See `out/gate3_report.md` |

> **Note on the 27,063 figure:** this is the Gate-1 total pooled across *all* candidate regions and the full 2010–2023 window (`european_shelf` row in `out/region_scores.csv`) — it answers "does the paired-haul approach have enough data anywhere in Europe?", not "how many hauls are in the locked region." The locked region (SP-NORTH + EVHOE, 2012–2022) has 3,019 hauls, 1,995 of which pass full quality screening (Gate 3). Don't conflate the two numbers — an earlier draft of the M1 deliverable did exactly that and has since been corrected.

## Gate 2 — run this

```bash
python check_hauls.py --surveys SP-NORTH EVHOE --start-year 2012 --end-year 2022
```

Produces `out/gate2_report.md`, `out/hauls_validated.csv`, `out/gate2_diagnostics.csv`.

Add `--skip-hl` for a fast swept-area-only check. Confirm the plastic category codes with
`inspect` first and pass them via `--plastic-codes` if they are not `A`.

### v2 changes to `screen_regions.py`

Three corrections from the Gate 1 run — re-run `report` (cached, no re-download) to pick them up:

1. **`Distance` removed from the swept-area aliases.** It is tow length in metres, not an
   area — it made `has_swept_area` a false positive for every survey. Swept-area
   derivability moved to Gate 2 entirely.
2. **SP-PORC re-mapped** from `biscay` to `porcupine`. It surveys the Porcupine Bank west
   of Ireland, not the Bay of Biscay; pooling it made `cantabrian_biscay` span 42°N–54°N.
3. **C3 now counts years with data, not survey-year-quarters.** The old criterion penalised
   single-season surveys: SP-NORTH samples only in Q4, so 12 good years scored 15 and
   "failed". Single-season is an advantage here — season drops out as a confounder.

---

## Gate 1 reference

Answers: **how many trawl hauls record both seafloor litter and biodiversity, per region, per year?**

## Setup

```bash
pip install requests pandas lxml
```

## Run in this order

```bash
# 1. What exists? Discovers surveys and tests whether litter data is reachable.
python screen_regions.py probe --dump-schema

# 2. Inspect one survey in detail — real column names, litter category codes.
#    Use a survey/year/quarter that step 1 showed has litter rows.
python screen_regions.py inspect --survey SP-NORTH --year 2019 --quarter 4

# 3. Full screening. Slow (many API calls) but cached, so re-runs are fast.
python screen_regions.py screen --start-year 2010 --end-year 2023

# 4. Re-generate the report without re-querying.
python screen_regions.py report
```

## Outputs

| File | Content |
|---|---|
| `out/surveys_discovered.csv` | Every survey in DATRAS, with its region mapping (or `UNMAPPED`) |
| `out/probe_summary.csv` | Haul and litter row counts per probed survey-year-quarter |
| `out/screening_raw.csv` | Full screening results, one row per survey-year-quarter |
| `out/region_scores.csv` | Aggregated scores per region and composite region |
| `out/region_screening_report.md` | **The deliverable** — scores, threshold verdicts, recommendation |

## Important (historical note — this has since been run for real)

This script was originally written without network access to data endpoints, before it had been run against the live DATRAS API. It has since actually been run (see Gate 1/2/3 status above and the 695MB of real cached API responses in `cache/`) — the notes below are kept for anyone re-running it against a schema that has since drifted:

- `probe` reports what actually exists and prints real column names.
- `COLUMN_ALIASES` near the top of the script maps logical fields to tolerated spellings. If `probe` shows a column name that is not listed, add it there rather than editing the logic.
- `PLASTIC_CODE_HINTS` needs confirming against the real litter category codes that `inspect` prints. Do not assume `A` means plastic until you have seen it.

If `probe` fails at the first step (no survey list returned), the base URL has moved and everything downstream needs updating.

## What to send back

Paste the output of steps 1 and 3, plus `out/region_screening_report.md`. That is enough to lock the region, choose the target variable, and decide whether a hurdle model is needed.

## What this does not answer

- Zero fraction of litter per individual haul — needs haul-level joins, not aggregate counts.
- Whether species-level catch (`getHLdata`) is retrievable for the same hauls.
- Whether the swept-area column is populated or merely present.
- Licence terms per survey series.

These are the follow-ups once the region is chosen.
