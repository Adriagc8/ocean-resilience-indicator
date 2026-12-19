.PHONY: test verify verify-quick demo web web-serve smoke p1 points cmems gfw emodnet coast manifest p2 features catch taxa litter targets env effort blocks p3 folds nndm cv evaluate p4 explain explain-report p5 size sensitivity ori ori-report rq6 rq6-cv rq6-report explore explore-cv

PY = PYTHONPATH=src .venv/bin/python -W ignore

test:
	.venv/bin/python -m pytest

# Integrity hashes + fresh recomputation of LightGBM A4 under spatial CV,
# compared with Table 4.1 and with the stored P3 run (needs `make p1 p2 folds`).
verify:
	$(PY) -m verify --jobs $(JOBS)

verify-quick:
	$(PY) -m verify --seeds 0 --jobs $(JOBS)

# Interactive demo (needs P1-P5 outputs and requirements-demo.txt)
demo:
	.venv/bin/jupyter lab notebooks/demo.ipynb

# Interactive results page (docs/, published with GitHub Pages): export the
# derived data, check that the page's JavaScript reproduces the thesis numbers.
web:
	$(PY) -m web.export
	node tests/web_check.mjs

web-serve:
	python3 -m http.server 8000 -d docs

# P1: raw environmental data at the 2,329 haul points, then the hash manifest.
# Copernicus needs COPERNICUSMARINE_SERVICE_* in .env; GFW needs GFW_API_TOKEN.
p1: points cmems gfw emodnet coast manifest

points:
	$(PY) -m matching.haul_points

cmems: points
	$(PY) -m matching.cmems_extract

gfw:
	$(PY) -m matching.gfw_extract

emodnet: points
	$(PY) -m matching.emodnet_extract

coast: points
	$(PY) -m matching.coast_extract

manifest:
	$(PY) -m matching.manifest

# One haul, one month, bottom-level fields (pre-P1 skeleton, superseded by cmems).
smoke:
	$(PY) -m matching.cmems --smoke

# P2: per-haul catch, litter, targets and covariates, then the frozen
# dataset (data/processed/dataset_v1.parquet + SHA-256). Nothing is fitted.
p2: features

features: catch taxa litter targets env effort
	$(PY) -m features.build

catch:
	$(PY) -m features.biology

taxa: catch
	$(PY) -m features.taxa

litter:
	$(PY) -m features.litter

targets: catch taxa litter
	$(PY) -m features.targets

env:
	$(PY) -m features.environment

effort:
	$(PY) -m features.effort

# Spatial block size from the residual variogram. Run only after
# PREREGISTRATION.md is frozen (its hash is in PREREGISTRATION.sha256).
blocks:
	@test -f PREREGISTRATION.sha256 || (echo "freeze PREREGISTRATION.md first" && exit 1)
	$(PY) -m validation.variogram

# --- P3: modelling (needs the frozen pre-registration and spatial_block.json)
p3: folds nndm cv evaluate

folds:
	$(PY) -m models.folds

nndm:
	$(PY) -m validation.nndm

JOBS ?= 8
TARGET ?= log_fish_biomass_density
cv:
	@test -f PREREGISTRATION.sha256 || (echo "freeze PREREGISTRATION.md first" && exit 1)
	$(PY) -m models.cv --target $(TARGET) --jobs $(JOBS)

evaluate:
	$(PY) -m models.evaluate --target $(TARGET)

# --- P4: explainability (needs the P3 spatial results)
p4: explain explain-report

explain:
	$(PY) -m explain.run --jobs $(JOBS)

explain-report:
	$(PY) -m explain.evaluate --target log_fish_biomass_density
	$(PY) -m explain.evaluate --target shannon

# --- P5: Ocean Resilience Indicator (needs P4)
p5: size sensitivity ori ori-report

size:
	$(PY) -m features.size

sensitivity:
	$(PY) -m ori.sensitivity --jobs $(JOBS)

ori:
	$(PY) -m ori.build

ori-report:
	$(PY) -m ori.validate
	$(PY) -m ori.components

# --- RQ6 sensitivity analyses (PREREGISTRATION §9, C12, C23-C27; needs P5)
RQ6_SETTINGS = extended no_datatype_c no_depth_mismatch block75 block225
rq6: rq6-cv rq6-report

rq6-cv:
	for s in $(RQ6_SETTINGS); do \
		$(PY) -m models.cv --setting $$s --schemes spatial --models rf lgbm mean --jobs $(JOBS) || exit 1; \
	done

rq6-report:
	$(PY) -m models.robustness
	$(PY) -m ori.robustness

# --- Exploratory analyses E1-E9 (PREREGISTRATION, 2026-11-25; after RQ6)
explore: explore-cv
	$(PY) -m explore.panel
	$(PY) -m explore.station_cv --jobs $(JOBS)
	$(PY) -m explore.station_ori
	$(PY) -m explore.controls
	$(PY) -m explore.ori_op
	$(PY) -m explore.resistance --jobs $(JOBS)
	$(PY) -m explore.circularity
	$(PY) -m explore.report

explore-cv:
	$(PY) -m models.cv --target log_fish_biomass_density --schemes spatial --models lgbm --variants A1S --jobs $(JOBS)
	$(PY) -m models.cv --target log_demersal_biomass_density --schemes spatial --models lgbm --variants A1S --jobs $(JOBS)
	$(PY) -m models.cv --target log_demersal_biomass_density --schemes spatial --models rf lgbm mean --jobs $(JOBS)
	$(PY) -m models.cv --target shannon_demersal --schemes spatial --models rf lgbm mean --jobs $(JOBS)
