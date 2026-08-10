# covariance_engine/tests/test_ewma.py
import numpy as np
import pytest
from covariance_engine.utils.ewma import (
    ewma_volatility,
    nw_adjusted_covariance,
    compute_decay_factor,
)


def test_compute_decay_factor():
    lam = compute_decay_factor(84)
    expected = 0.5 ** (1 / 84)
    assert np.isclose(lam, expected)


def test_ewma_volatility_smoke():
    rng = np.random.default_rng(42)
    returns = rng.normal(0, 0.01, size=(500,))
    vol = ewma_volatility(returns, half_life=84, seed_window=252)
    assert vol.shape == returns.shape
    assert np.all(vol > 0)
    assert np.all(np.isfinite(vol))


def test_ewma_volatility_reverts_to_simple_std_with_few_points():
    rng = np.random.default_rng(42)
    returns = rng.normal(0, 0.02, size=(252,))
    vol = ewma_volatility(returns, half_life=84, seed_window=252)
    simple_std = np.std(returns)
    # Last value should be close to simple std
    assert np.isclose(vol[-1], simple_std, rtol=0.5)


def test_ewma_volatility_skips_missing_observations():
    complete = ewma_volatility(np.array([0.01, 0.02, 0.03]), half_life=10)
    with_gap = ewma_volatility(
        np.array([0.01, np.nan, 0.02, 0.03]), half_life=10,
    )

    assert np.isfinite(with_gap).all()
    assert np.isclose(with_gap[-1], complete[-1])


def test_nw_adjusted_covariance_shape():
    rng = np.random.default_rng(42)
    factor_returns = rng.normal(0, 0.01, size=(600, 10))
    cov_nw = nw_adjusted_covariance(factor_returns, half_life=84, nw_lags=5)
    assert cov_nw.shape == (10, 10)
    assert np.allclose(cov_nw, cov_nw.T)  # symmetric


def test_nw_adjusted_covariance_skips_missing_pairs():
    returns = np.array([
        [0.01, 0.02],
        [np.nan, 0.01],
        [0.02, np.nan],
        [0.03, 0.04],
        [0.01, 0.02],
    ])

    result = nw_adjusted_covariance(returns, half_life=10, nw_lags=1)

    assert np.isfinite(result).all()
    assert np.allclose(result, result.T)


def test_nw_covariance_positive_semidefinite():
    rng = np.random.default_rng(42)
    factor_returns = rng.normal(0, 0.01, size=(600, 10))
    cov_nw = nw_adjusted_covariance(factor_returns, half_life=84, nw_lags=5)
    eigvals = np.linalg.eigvalsh(cov_nw)
    assert np.all(eigvals >= 0)
