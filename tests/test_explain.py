"""P4 explanation contracts."""

from __future__ import annotations

import numpy as np

from explain.evaluate import component
from explain.run import ale, block_permutation


def test_ale_recovers_a_linear_effect_and_is_centred():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    f = lambda Z: 2.0 * Z[:, 0] - 1.0 * Z[:, 1]
    edges, a = ale(f, X, 0)
    assert np.allclose(np.diff(a) / np.diff(edges), 2.0)
    edges1, a1 = ale(f, X, 1)
    assert np.allclose(np.diff(a1) / np.diff(edges1), -1.0)
    # centred: count-weighted mean over bins is ~0
    k = np.clip(np.searchsorted(edges, X[:, 0], side="right") - 1, 0, len(edges) - 2)
    assert abs(np.mean((a[k] + a[k + 1]) / 2)) < 1e-9


def test_ale_ignores_correlated_unused_feature():
    rng = np.random.default_rng(1)
    x0 = rng.normal(size=800)
    X = np.column_stack([x0, x0 + 0.1 * rng.normal(size=800)])
    edges, a = ale(lambda Z: Z[:, 0] ** 2, X, 1)
    assert np.allclose(a, 0.0)


def test_block_permutation_flags_only_used_feature():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 2))
    y = 3.0 * X[:, 0]
    blocks = np.repeat(np.arange(8), 50)
    rise = block_permutation(lambda Z: 3.0 * Z[:, 0], X, y, blocks, rng)
    assert rise[0] > 1.0 and rise[1] == 0.0


def test_component_mapping_follows_c7():
    assert component("log_plastic_density") == "S"
    assert component("log_trawl_h_3x3") == "S"
    assert component("temp_bottom_anom") == "R"
    assert component("o2_bottom_ac1_60") == "R"
    assert component("depth_m") == "C" and component("slope_deg") == "C"
