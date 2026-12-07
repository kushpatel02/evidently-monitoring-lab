import numpy as np
import pytest

from src import config
from src.data import feature_names
from src.scenarios import SCENARIOS, TIMELINE, make_batch


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_scenario_returns_the_same_columns(name, splits, rng):
    batch = make_batch(name, splits.production_pool, rng)
    assert list(batch.columns) == feature_names() + [config.TARGET]


def test_unknown_scenario_is_rejected(splits, rng):
    with pytest.raises(ValueError, match="Unknown scenario"):
        make_batch("nope", splits.production_pool, rng)


def test_scanner_scales_lengths_by_k_and_areas_by_k_squared(splits):
    pool = splits.production_pool
    clean = make_batch("baseline", pool, np.random.default_rng(1))
    shifted = make_batch("scanner_recalibration", pool, np.random.default_rng(1), severity=1.0)
    k = 1.25
    np.testing.assert_allclose(shifted[config.LENGTH_FEATURES], clean[config.LENGTH_FEATURES] * k)
    np.testing.assert_allclose(shifted[config.AREA_FEATURES], clean[config.AREA_FEATURES] * k**2)
    untouched = [c for c in feature_names() if c not in config.LENGTH_FEATURES + config.AREA_FEATURES]
    np.testing.assert_allclose(shifted[untouched], clean[untouched])


@pytest.mark.parametrize("name", ["scanner_recalibration", "data_quality"])
def test_severity_zero_is_a_healthy_batch(name, splits):
    pool = splits.production_pool
    clean = make_batch("baseline", pool, np.random.default_rng(3))
    same = make_batch(name, pool, np.random.default_rng(3), severity=0.0)
    np.testing.assert_allclose(same[feature_names()], clean[feature_names()])


def test_population_shift_raises_malignant_rate(splits, rng):
    pool = splits.production_pool
    shifted = make_batch("population_shift", pool, rng, severity=1.0)
    assert pool[config.TARGET].mean() < 0.40
    assert shifted[config.TARGET].mean() == pytest.approx(0.65, abs=0.02)
    assert not shifted.duplicated().any()


def test_data_quality_injects_gaps_and_sentinels(splits, rng):
    batch = make_batch("data_quality", splits.production_pool, rng, severity=1.0)
    assert batch["worst concavity"].isna().any()
    assert (batch["mean concavity"] == -1.0).any()


def test_timeline_has_20_days_and_known_scenarios():
    assert len(TIMELINE) == 20
    assert {name for name, _ in TIMELINE} == set(SCENARIOS)
    assert all(0 <= sev <= 1 for _, sev in TIMELINE)
