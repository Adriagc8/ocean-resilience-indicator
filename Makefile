.PHONY: test smoke p1 points cmems gfw emodnet coast manifest p2 features catch taxa litter targets env effort blocks

PY = PYTHONPATH=src .venv/bin/python -W ignore

test:
	.venv/bin/python -m pytest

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
