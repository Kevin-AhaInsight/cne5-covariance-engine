"""Tests for Module 5: Specific risk estimation."""
import inspect
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml
from covariance_engine.specific_risk import (
    _vra_adjustment,
    bayesian_shrinkage,
    compute_specific_risk,
)


def test_specific_risk_production_half_life_is_21_days():
    default = inspect.signature(compute_specific_risk).parameters["vol_half_life"].default
    config_path = Path(__file__).parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert default == 21
    assert config["specific_risk"]["volatility_half_life"] == 21


def test_specific_vra_ignores_fully_missing_days_without_warning():
    returns = np.array([[np.nan, np.nan], [1.0, 1.0]])

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = _vra_adjustment(returns, np.ones(2), half_life=42)

    np.testing.assert_allclose(result, np.ones(2))


def test_specific_vra_applies_volatility_multiplier_directly():
    """A realized/predicted volatility ratio of two must double sigma."""
    returns = np.full((8, 3), 2.0)

    result = _vra_adjustment(returns, np.ones(3), half_life=42)

    np.testing.assert_allclose(result, np.full(3, 2.0))


def test_bayesian_shrinkage_extreme_outlier():
    """Stock far from group mean -> heavily shrunk toward mean."""
    raw = np.array([0.01, 0.01, 0.01, 0.01, 0.10])
    mcap = np.ones(5) * 1e10
    shrunk = bayesian_shrinkage(raw, mcap, q=0.25, n_groups=2)
    assert shrunk[4] < raw[4]  # pulled toward mean
    assert shrunk[4] > 0.01  # but not all the way


def test_bayesian_shrinkage_near_mean_unchanged():
    """Stock near group mean should barely change."""
    raw = np.array([0.02, 0.02, 0.0201, 0.0199, 0.02])
    mcap = np.ones(5) * 1e10
    shrunk = bayesian_shrinkage(raw, mcap, q=0.25)
    assert np.allclose(shrunk, raw, rtol=0.05)


def test_bayesian_shrinkage_preserves_length():
    """Output same length as input."""
    rng = np.random.default_rng(42)
    raw = rng.uniform(0.01, 0.1, 100)
    mcap = rng.uniform(1e9, 1e11, 100)
    shrunk = bayesian_shrinkage(raw, mcap, q=0.25)
    assert len(shrunk) == 100


def test_compute_specific_risk_output_shape():
    """Returns (N,) non-negative array."""
    rng = np.random.default_rng(42)
    T, N = 500, 50
    specific_returns = rng.normal(0, 0.02, (T, N))
    mcap = rng.uniform(1e9, 1e11, N)
    sigma = compute_specific_risk(specific_returns, mcap)
    assert sigma.shape == (N,)


def test_compute_specific_risk_skips_missing_returns():
    rng = np.random.default_rng(42)
    returns = rng.normal(0, 0.02, size=(100, 5))
    returns[10:20, 0] = np.nan
    returns[30, 2] = np.nan

    sigma = compute_specific_risk(returns, np.linspace(1e9, 5e9, 5))

    assert np.isfinite(sigma).all()
    assert np.all(sigma > 0)
    assert np.all(np.isfinite(sigma))


def test_specific_risk_higher_for_volatile_stocks():
    """Stocks with higher specific variance -> higher risk estimates."""
    rng = np.random.default_rng(42)
    T, N = 500, 20
    low_vol = rng.normal(0, 0.005, (T, N // 2))
    high_vol = rng.normal(0, 0.020, (T, N // 2))
    returns = np.hstack([low_vol, high_vol])
    mcap = np.ones(N) * 1e10
    sigma = compute_specific_risk(returns, mcap)
    assert np.median(sigma[N // 2:]) > np.median(sigma[:N // 2])
