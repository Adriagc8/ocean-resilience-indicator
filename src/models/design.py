"""Frozen dataset, feature sets of the ablation and design matrices (P3).

The dataset is read only if its SHA-256 matches the one bound in
PREREGISTRATION.md. Feature sets follow PREREGISTRATION §3: survey and year
enter every model; A0..A4 are nested; P (plastic only) is the single-block
model named in the H1 criterion. Survey is coded 1 for EVHOE; year is
numeric so that the temporal hold-out (2020-2022, unseen years) is defined.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from features.build import MODEL

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "dataset_v1.parquet"
FROZEN_SHA256 = "0a3e5e1b91e8c00372423cd5fa8b5d0b5da8dd9e23dd408e2601cea2679b90a6"

PRIMARY_TARGET = "log_fish_biomass_density"
SECONDARY_TARGET = "shannon"

DESIGN = ["survey", "year"]


def _block(name: str) -> list[str]:
    return [c for c, v in MODEL.items() if v[0] == name]


A0, A1, A2, A3, A4 = (_block(b) for b in
                      ("A0_geography", "A1_ocean", "A2_plastic", "A3_fishing", "A4_context"))

VARIANTS = {
    "A0": DESIGN + A0,
    "A1": DESIGN + A0 + A1,
    "A2": DESIGN + A0 + A1 + A2,
    "A3": DESIGN + A0 + A1 + A2 + A3,
    "A4": DESIGN + A0 + A1 + A2 + A3 + A4,
    "P": DESIGN + A2,
}
PLASTIC = A2
# exploratory feature sets (PREREGISTRATION E1), kept apart from the frozen ones
STATION_EXPOSURE = ["plastic_station", "nonplastic_station"]
EXPLORATORY_VARIANTS = {"A1S": DESIGN + A0 + A1 + STATION_EXPOSURE}


def load(analysis_set: str = "primary") -> pd.DataFrame:
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    if digest != FROZEN_SHA256:
        raise RuntimeError(f"{DATA.name} does not match the pre-registered hash ({digest})")
    d = pd.read_parquet(DATA)
    d = d[d[f"analysis_{analysis_set}"]].reset_index(drop=True)
    return d


def matrix(d: pd.DataFrame, variant: str) -> pd.DataFrame:
    X = d[(VARIANTS | EXPLORATORY_VARIANTS)[variant]].copy()
    X["survey"] = (X.survey == "EVHOE").astype(float)
    X["year"] = X.year.astype(float)
    return X.astype(float)


def target(d: pd.DataFrame, name: str) -> np.ndarray:
    return d[name].to_numpy(dtype=float)
