# Ocean Resilience Indicator

Code for the UOC Master's thesis *Machine Learning for Ocean Resilience Assessment Using Plastic Pollution, Biodiversity and Oceanographic Data*.

The work joins seafloor litter, demersal fish catch and oceanographic conditions at the level of the individual trawl haul. The hauls come from the ICES DATRAS surveys SP-NORTH and EVHOE (Cantabrian Sea and Bay of Biscay, 2012–2022). The pipeline then:
- compares machine-learning models under spatial cross-validation;
- explains them with SHAP and ALE;
- builds an Ocean Resilience Indicator, ORI = condition × resistance × recovery.

The analysis plan was pre-registered before modelling; see [PREREGISTRATION.md](PREREGISTRATION.md).

## Repository layout

| Path | Content |
|---|---|
| `feasibility/` | P0: region screening and quality gates on the DATRAS web services |
| `src/matching/`, `src/normalisation/` | P1: haul positions and extraction of the environmental layers (Copernicus Marine, Global Fishing Watch, EMODnet, Natural Earth) |
| `src/features/` | P2: targets, litter densities, oceanographic and effort features, frozen dataset |
| `src/models/`, `src/validation/` | P3: feature sets A0–A4 and P, models, nested spatial / random / temporal cross-validation, NNDM |
| `src/explain/` | P4: SHAP, ALE, permutation importance, explanation stability |
| `src/ori/` | P5: ORI components, weighting schemes, validation, map; RQ6 robustness |
| `src/explore/` | Exploratory analyses E1–E8, registered as dated additions to the pre-registration |
| `reports/` | Generated tables, figures and summaries for every phase |
| `data/` | Licences, DATRAS snapshot audit, hash manifest, frozen-dataset dictionary. Data files are not versioned |
| `tests/` | Unit tests |

## Setup

Python 3.12 (tested with 3.12.8). On macOS, LightGBM needs OpenMP (`brew install libomp`).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
make test                         # 67 tests
```

Credentials, needed only to download the raw data in P1: copy `.env.example` to `.env` and fill in
- a free Copernicus Marine account (`COPERNICUSMARINE_SERVICE_USERNAME`, `COPERNICUSMARINE_SERVICE_PASSWORD`);
- a free Global Fishing Watch API token (`GFW_API_TOKEN`).

`.env` is ignored by git.

## Reproducing the results

Raw and intermediate data are not stored in the repository (about 1.3 GB). The pipeline downloads them. Each phase reads only the outputs of the previous one, and every step is resumable.

| Phase | Command | Main outputs |
|---|---|---|
| P0 region screening | see [feasibility/README.md](feasibility/README.md) | `feasibility/out/`, DATRAS cache in `feasibility/cache/` |
| P1 environmental extraction | `make p1` | `data/raw/`, `data/interim/`, `data/MANIFEST.csv` |
| P2 features and frozen dataset | `make p2` | `data/processed/dataset_v1.parquet` (SHA-256 in `dataset_v1.sha256`) |
| P3 modelling | `make p3 JOBS=8` | `reports/models/`, `reports/P3_summary.md` |
| P4 explainability | `make p4 JOBS=8` | `reports/explain/`, `reports/P4_summary.md` |
| P5 ORI | `make p5 JOBS=8` | `data/processed/ori_v1.parquet`, `reports/ori/`, `reports/P5_summary.md` |
| RQ6 sensitivity | `make rq6 JOBS=8` | `reports/models/sensitivity/`, `reports/ori/RQ6_ori.md` |
| Exploratory E1–E8 | `make explore JOBS=8` | `reports/explore/Exploratory.md` |

Cross-validation results are cached per task in `data/results/` and skipped on a rerun.
- The full model comparison (P3, including NNDM) and the sensitivity runs take several hours on 8–9 cores.
- The other phases take minutes.

## Verifying and exploring the results

```bash
make verify          # ~5 min on 8 cores
make verify-quick    # ~1 min, one seed
```

`make verify` checks the hashes of the frozen pre-registration and of the frozen dataset. It then recomputes from scratch one headline result: LightGBM on the full feature set under spatial block cross-validation, with the pre-registered nested tuning (25 tasks, 50 configurations each). Nothing is read from or written to the P3 cache. The run must reproduce Table 4.1 of the thesis (RMSE 1.106, R² 0.05), and, if the P3 cache is present, every stored prediction exactly.

`notebooks/demo.ipynb` is an interactive tour of the results:
- the dataset;
- the model comparison under each validation scheme;
- a live refit of any cross-validation model, checked against its stored predictions;
- the SHAP and ALE explanation of a chosen haul;
- the ORI map and its external validation, recomputed as you move the weights of condition, resistance and recovery;
- each ORI component validated on its own (C28), and the resistance proxy against its common-window version (E9, exploratory).

It needs the outputs of `make p1 p2 p3 p4 p5 explore`.

```bash
.venv/bin/pip install -r requirements-demo.txt
make demo
```

The interactive part of the thesis is also published as a web page, with no installation: **https://adriagc8.github.io/ocean-resilience-indicator/**. It recomputes in the browser the ORI map and its external validation (H6) for any weights, shows the components, SHAP contributions and pressure effects of any haul, and the component validation (C28) and resistance diagnostic (E9). Only derived results are published (`docs/data.json`); fishing hours are shown by fifth only. `make web` regenerates the data and checks that the page reproduces the thesis numbers; `make web-serve` serves it locally on port 8000.

Integrity checks:

```bash
shasum -a 256 data/processed/dataset_v1.parquet            # compare with data/processed/dataset_v1.sha256
head -c 9635 PREREGISTRATION.md | shasum -a 256            # frozen pre-registration, see PREREGISTRATION.sha256
```

The pre-registration is append-only: the first 9,635 bytes were frozen with the dataset (tag `p2-freeze`), and every later clarification or exploratory analysis was added as a dated section before it was run.

## Data sources and licences

See [data/LICENCES.md](data/LICENCES.md) for the sources and their licences, and [data/DATRAS_SNAPSHOT.md](data/DATRAS_SNAPSHOT.md) for the audit of the DATRAS snapshot used. Global Fishing Watch, FishBase and SeaLifeBase data are licensed for non-commercial use only.

## Licence

Copyright © 2026 Adrià González Copado. Licensed under [CC BY-NC-ND 4.0](LICENSE), the same licence as the thesis. You may share it with attribution, for non-commercial purposes, without modifications. Third-party data keep their own licences.
