"""P5 ORI contracts: scaling, geometric aggregation, Moran's I."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ori.build import FLOOR, ori, scale
from ori.validate import morans_i


def test_scale_is_bounded_and_reversible():
    x = pd.Series(np.arange(101.0))
    s = scale(x)
    assert s.min() == FLOOR and s.max() == 1.0
    r = scale(x, reverse=True)
    assert r.iloc[0] == 1.0 and r.iloc[-1] == FLOOR


def test_ori_is_weighted_geometric_mean():
    comp = pd.DataFrame({"C": [0.5, 1.0], "S": [0.5, 0.25], "R": [0.5, 1.0]})
    v = ori(comp, {"C": 0.5, "S": 0.25, "R": 0.25})
    assert np.allclose(v, [0.5, 0.25 ** 0.25])


def test_morans_i_detects_clustering_and_randomness():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, size=(400, 2))
    clustered = xy[:, 0] + rng.normal(0, 5, 400)          # smooth gradient
    assert morans_i(xy, clustered, 8) > 0.7
    assert abs(morans_i(xy, rng.normal(size=400), 8)) < 0.1
