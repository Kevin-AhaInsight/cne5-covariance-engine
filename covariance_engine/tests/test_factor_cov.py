# covariance_engine/tests/test_factor_cov.py
"""Tests for Module 4: Factor covariance matrix estimation."""
import numpy as np
import pytest
from covariance_engine.factor_cov import (
    compute_factor_covariance,
    compute_vra_multiplier,
)


def test_vra_multiplier_perfect_forecast():
    """VRA multiplier should be ~1 when standardized returns have unit RMS."""
    rng = np.random.default_rng(42)
    K, T = 10, 500
    factor_returns = rng.normal(0, 0.01, (T, K))
    vols = np.full(K, 0.01)
    m_t = compute_vra_multiplier(factor_returns, vols, half_life=42)
    assert 0.5 < m_t < 2.0


def test_vra_multiplier_increases_with_high_vol():
    """When realized vol >> predicted, multiplier should increase."""
    rng = np.random.default_rng(42)
    K = 10
    # Returns are much more volatile than predicted
    factor_returns = rng.normal(0, 0.05, (100, K))  # 5% daily vol
    vols = np.full(K, 0.01)  # predicted 1% -> big underprediction
    m_t = compute_vra_multiplier(factor_returns, vols, half_life=42)
    assert m_t > 1.5  # should be well above 1


def test_factor_covariance_shape_and_definiteness():
    """Output should be (K, K), symmetric, and positive definite."""
    rng = np.random.default_rng(42)
    K, T = 10, 600  # small K for fast test
    factor_returns = rng.normal(0, 0.01, (T, K))
    F = compute_factor_covariance(factor_returns)
    assert F.shape == (K, K)
    assert np.allclose(F, F.T)
    eigvals = np.linalg.eigvalsh(F)
    assert np.all(eigvals > 0)


def test_factor_cov_scale_increases_with_volatility():
    """Higher factor volatility -> higher trace of F."""
    rng = np.random.default_rng(42)
    T, K = 500, 8
    low_vol = rng.normal(0, 0.005, (T, K))
    high_vol = rng.normal(0, 0.015, (T, K))
    F_low = compute_factor_covariance(low_vol)
    F_high = compute_factor_covariance(high_vol)
    assert np.trace(F_high) > np.trace(F_low) * 2.0


def test_factor_cov_with_full_K():
    """Works with K=42 (production size)."""
    rng = np.random.default_rng(42)
    K, T = 42, 600
    factor_returns = rng.normal(0, 0.01, (T, K))
    F = compute_factor_covariance(factor_returns)
    assert F.shape == (42, 42)
    assert np.all(np.isfinite(F))
    assert np.all(np.linalg.eigvalsh(F) > 0)
