"""P3 validation contracts: whole blocks per fold, NNDM matching, nesting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from models.design import VARIANTS
from models.folds import assign_blocks
from validation.nndm import nndm, train_mask


def test_blocks_are_never_split_across_folds():
    rng = np.random.default_rng(0)
    block = rng.integers(0, 30, size=600)
    stratum = rng.integers(0, 4, size=600)
    fold = assign_blocks(block, stratum, 5, np.random.default_rng(1), restarts=50)
    per_block = pd.Series(fold).groupby(block).nunique()
    assert (per_block == 1).all()
    assert set(fold) == set(range(5))


def test_block_assignment_depends_on_seed_only():
    rng = np.random.default_rng(0)
    block, stratum = rng.integers(0, 20, 400), rng.integers(0, 2, 400)
    a = assign_blocks(block, stratum, 5, np.random.default_rng(3), restarts=20)
    b = assign_blocks(block, stratum, 5, np.random.default_rng(3), restarts=20)
    assert (a == b).all()


def test_nndm_excludes_nothing_when_prediction_is_as_close_as_loo():
    # training points on a 1 km lattice; prediction points on the same lattice
    g = np.arange(20.0)
    t = np.column_stack([a.ravel() for a in np.meshgrid(g, g)])
    r = nndm(t, t, phi=50.0)
    assert np.allclose(r, 1.0)


def test_nndm_matches_far_prediction_points():
    g = np.arange(20.0)
    t = np.column_stack([a.ravel() for a in np.meshgrid(g, g)])
    # every prediction point is ~5 km from the nearest training point
    p = np.column_stack([np.full(200, 25.0), np.linspace(0, 19, 200)])
    r = nndm(t, p, phi=50.0)
    assert np.median(r) > 3.0
    # at least half of the data stay in training
    j = 0
    assert train_mask(t, j, r[j]).sum() >= 0.5 * len(t) - 1


def test_train_mask_drops_the_point_and_its_neighbourhood():
    t = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])
    assert train_mask(t, 0, 2.0).tolist() == [False, False, True]


def test_ablation_is_nested_and_design_in_every_model():
    order = ["A0", "A1", "A2", "A3", "A4"]
    for a, b in zip(order, order[1:]):
        assert set(VARIANTS[a]) < set(VARIANTS[b])
    for v in VARIANTS.values():
        assert v[:2] == ["survey", "year"]
    assert set(VARIANTS["P"]) == {"survey", "year", "log_plastic_density", "log_nonplastic_density"}


def test_holm_matches_hand_computation():
    from models.evaluate import holm
    adj = holm(np.array([0.01, 0.04, 0.03]))
    # sorted 0.01*3, 0.03*2, 0.04*1 with monotonicity
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_base_setting_keeps_p3_paths():
    from models.cv import SETTINGS, task_path

    base = task_path("t", "spatial", 0, 1, "A4", "lgbm")
    assert base == task_path("t", "spatial", 0, 1, "A4", "lgbm", "base")
    assert base.parent.parent.name == "t"
    other = task_path("t", "spatial", 0, 1, "A4", "lgbm", "block75")
    assert other.parent.parent.name == "t__block75"
    assert SETTINGS["base"] == ("primary", None, None)


def test_block_side_changes_the_spatial_split():
    from models.folds import outer_splits

    rng = np.random.default_rng(0)
    d = pd.DataFrame({"lat": rng.uniform(43, 48, 500), "lon": rng.uniform(-9, -1, 500),
                      "depth_m": rng.uniform(20, 600, 500), "survey": "S", "year": 2015})
    small = outer_splits(d, "spatial", 0, 75.0)
    large = outer_splits(d, "spatial", 0, 225.0)
    assert sum(len(te) for _, te in small) == sum(len(te) for _, te in large) == 500
    assert any(not np.array_equal(a[1], b[1]) for a, b in zip(small, large))
