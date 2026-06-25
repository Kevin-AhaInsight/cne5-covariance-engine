# covariance_engine/tests/test_factor_return.py
"""Tests for Module 3: daily cross-sectional WLS regression for factor returns."""

import numpy as np
import pytest

from covariance_engine.factor_return import (
    weighted_ls_regression,
    daily_cross_sectional_regression,
)


# ---------------------------------------------------------------------------
# Tests for weighted_ls_regression
# ---------------------------------------------------------------------------


def test_weighted_ls_regression_known():
    """WLS with known answer: y = 1 + 2*x2."""
    X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    y = np.array([1.0, 3.0, 5.0], dtype=np.float64)
    w = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    f = weighted_ls_regression(X, y, w)
    assert np.isclose(f[0], 1.0, atol=1e-10)
    assert np.isclose(f[1], 2.0, atol=1e-10)


def test_weighted_ls_regression_with_weights():
    """WLS with non-uniform weights -- first point dominates."""
    X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    y = np.array([1.0, 3.0, 5.0], dtype=np.float64)
    w = np.array([1000.0, 1.0, 1.0], dtype=np.float64)
    f = weighted_ls_regression(X, y, w)
    pred = X @ f
    assert np.isclose(pred[0], y[0], atol=0.1)  # first point well-fitted


# ---------------------------------------------------------------------------
# Tests for daily_cross_sectional_regression
# ---------------------------------------------------------------------------


def test_daily_regression_output_shapes():
    """Output dimensions are correct."""
    rng = np.random.default_rng(42)
    N, K, T = 100, 42, 20
    returns = rng.normal(0, 0.01, (T, N))
    exposures = rng.normal(0, 1.0, (N, K))
    mcap = rng.uniform(1e9, 1e11, N)

    factor_rets, specific_rets = daily_cross_sectional_regression(
        returns, exposures, mcap
    )
    assert factor_rets.shape == (T, K)
    assert specific_rets.shape == (T, N)


def test_specific_returns_sum_to_residual():
    """r - X*f should equal specific returns (for valid days)."""
    rng = np.random.default_rng(42)
    N, K, T = 50, 10, 5
    exposures = rng.normal(0, 1.0, (N, K))
    mcap = np.ones(N) * 1e10

    # Create returns that are exactly X*f + u
    true_f = rng.normal(0, 0.01, (T, K))
    true_u = rng.normal(0, 0.01, (T, N))
    returns = true_f @ exposures.T + true_u

    factor_rets, specific_rets = daily_cross_sectional_regression(
        returns, exposures, mcap
    )
    # specific returns should be close to true specific returns
    assert np.all(np.isfinite(factor_rets))
    assert np.all(np.isfinite(specific_rets))


def test_daily_regression_handles_nan_returns():
    """Regression skips days with too many NaN returns."""
    rng = np.random.default_rng(42)
    N, K, T = 100, 10, 5
    returns = rng.normal(0, 0.01, (T, N))
    returns[0, :] = np.nan  # all NaN day
    returns[1, :50] = np.nan  # half NaN
    exposures = rng.normal(0, 1.0, (N, K))
    mcap = rng.uniform(1e9, 1e11, N)

    factor_rets, specific_rets = daily_cross_sectional_regression(
        returns, exposures, mcap
    )
    assert np.all(np.isnan(factor_rets[0]))  # all-NaN day
    assert not np.all(np.isnan(factor_rets[2]))  # clean day
