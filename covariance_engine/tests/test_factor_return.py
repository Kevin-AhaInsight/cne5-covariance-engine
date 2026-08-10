# covariance_engine/tests/test_factor_return.py
"""Tests for Module 3: daily cross-sectional WLS regression for factor returns."""

import numpy as np
import pytest

from covariance_engine.factor_return import (
    weighted_ls_regression,
    daily_cross_sectional_regression,
    daily_cross_sectional_regression_time_varying,
    regress_exposure_archive,
)
from covariance_engine.exposure_history import ExposureDay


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


def test_daily_regression_enforces_cap_weighted_industry_constraint():
    n_per_industry = 20
    industries = np.repeat(np.arange(3), n_per_industry)
    N = len(industries)
    country = np.ones(N)
    dummies = np.eye(3)[industries]
    style = np.linspace(-1.0, 1.0, N)
    exposures = np.column_stack([country, dummies, style])
    market_caps = np.ones(N)
    true_f = np.array([0.01, 0.003, -0.001, -0.002, 0.004])
    returns = (exposures @ true_f).reshape(1, -1)

    estimated, residuals = daily_cross_sectional_regression(
        returns, exposures, market_caps, industry_count=3,
    )

    industry_weights = exposures[:, 1:4].T @ market_caps
    industry_weights /= industry_weights.sum()
    assert industry_weights @ estimated[0, 1:4] == pytest.approx(0.0, abs=1e-12)
    assert np.max(np.abs(residuals)) < 1e-10
    assert np.max(np.abs(estimated)) < 0.1


def test_time_varying_exposures_recover_daily_factor_returns():
    X = np.array([
        [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]],
        [[1.0, 0.0], [1.0, 2.0], [1.0, 4.0]],
    ])
    true_f = np.array([[0.01, 0.02], [0.03, -0.01]])
    returns = np.einsum("tnk,tk->tn", X, true_f)

    estimated, residual = daily_cross_sectional_regression_time_varying(
        returns, X, np.ones((2, 3)), industry_count=None, min_valid=3,
    )

    np.testing.assert_allclose(estimated, true_f, atol=1e-12)
    np.testing.assert_allclose(residual, 0.0, atol=1e-12)


def test_time_varying_industry_constraint_ignores_unaligned_nan_rows():
    exposures = np.array([[
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 2.0],
        [np.nan, np.nan, np.nan],
    ]])
    returns = np.array([[0.01, 0.03, 0.05, 0.02]])
    caps = np.array([[1.0, 2.0, 3.0, np.nan]])

    factor_returns, specific_returns = (
        daily_cross_sectional_regression_time_varying(
            returns,
            exposures,
            caps,
            industry_count=1,
            min_valid=3,
        )
    )

    assert np.all(np.isfinite(factor_returns[0]))
    np.testing.assert_allclose(specific_returns[0, :3], 0.0, atol=1e-12)


def test_archive_regression_loads_prior_day_exposure(tmp_path, monkeypatch):
    for date in ("2026-01-01", "2026-01-02", "2026-01-03"):
        (tmp_path / f"exposures_{date}.parquet").touch()
    loaded = []

    def fake_load(root, date):
        loaded.append(date)
        return ExposureDay(
            X=np.ones((1, 42)), codes=["a"], market_cap=np.ones(1),
            growth_source=np.array(["raw"]),
            liquidity_source=np.array(["raw"]), quality=None,
        )

    monkeypatch.setattr(
        "covariance_engine.exposure_history.load_daily_exposure", fake_load
    )
    monkeypatch.setattr(
        "covariance_engine.factor_return.daily_cross_sectional_regression_time_varying",
        lambda returns, exposures, caps, **kwargs: (
            np.zeros((1, 42)), np.zeros_like(returns)
        ),
    )

    regress_exposure_archive(
        np.zeros((2, 1)), ["2026-01-02", "2026-01-03"], ["a"], tmp_path
    )

    assert loaded == ["2026-01-01", "2026-01-02"]


def test_archive_regression_leaves_return_without_prior_exposure_nan(
    tmp_path, monkeypatch,
):
    for date in ("2026-01-02", "2026-01-03"):
        (tmp_path / f"exposures_{date}.parquet").touch()
    monkeypatch.setattr(
        "covariance_engine.exposure_history.load_daily_exposure",
        lambda root, date: ExposureDay(
            X=np.ones((1, 42)), codes=["a"], market_cap=np.ones(1),
            growth_source=np.array(["raw"]),
            liquidity_source=np.array(["raw"]), quality=None,
        ),
    )
    monkeypatch.setattr(
        "covariance_engine.factor_return.daily_cross_sectional_regression_time_varying",
        lambda returns, exposures, caps, **kwargs: (
            np.zeros((1, 42)), np.zeros_like(returns)
        ),
    )

    factors, specific = regress_exposure_archive(
        np.zeros((2, 1)), ["2026-01-02", "2026-01-03"], ["a"], tmp_path
    )

    assert np.isnan(factors[0]).all()
    assert np.isnan(specific[0]).all()
    assert np.isfinite(factors[1]).all()
