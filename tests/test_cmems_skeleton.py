"""Smoke test is skipped until Copernicus login exists. No network in CI."""

from matching.cmems import SMOKE_HAUL, cache_key, credentials_ok, load_config


def test_smoke_haul_has_depth_for_bottom_extraction():
    assert SMOKE_HAUL["depth_m"] > 0
    assert SMOKE_HAUL["lat"] > 40


def test_cache_key_is_stable():
    a = cache_key("ds", "thetao", -9.0, 43.0, 100.0, "2019-09-15")
    b = cache_key("ds", "thetao", -9.0, 43.0, 100.0, "2019-09-15")
    assert a == b
    assert cache_key("ds", "o2", -9.0, 43.0, 100.0, "2019-09-15") != a


def test_config_lists_bottom_oxygen():
    from matching.cmems_extract import SPECS
    o2 = [s for s in SPECS if s.variable == "o2"]
    assert [s.level for s in o2] == ["bottom"]
    cfg = load_config()
    assert cfg["cmems"]["bottom_rule"] == "nearest_level_to_haul_depth_capped_at_model_floor"


def test_credentials_helper_does_not_raise():
    assert credentials_ok() in {True, False}
