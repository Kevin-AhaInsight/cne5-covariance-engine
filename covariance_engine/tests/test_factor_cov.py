# covariance_engine/tests/test_factor_cov.py
"""Tests for Module 4: Factor covariance matrix estimation."""
import numpy as np
import pytest
import covariance_engine.factor_cov as factor_cov
from covariance_engine.factor_cov import (
    compute_factor_covariance,
    compute_factor_covariance_methods,
    compute_vra_multiplier,
    monte_carlo_oba,
    _estimate_raw_factor_cov,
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


def test_factor_vra_multiplier_is_squared_on_covariance(monkeypatch):
    """A volatility multiplier of two must multiply covariance by four."""
    monkeypatch.setattr(
        factor_cov,
        "_estimate_raw_factor_cov",
        lambda *args, **kwargs: (np.eye(2), np.ones(2)),
    )
    monkeypatch.setattr(
        factor_cov, "compute_vra_multiplier", lambda *args, **kwargs: 2.0,
    )
    monkeypatch.setattr(
        factor_cov, "monte_carlo_oba", lambda covariance, *args, **kwargs: covariance,
    )

    result = factor_cov.compute_factor_covariance(np.ones((10, 2)))

    np.testing.assert_allclose(result, 4.0 * np.eye(2))


def test_factor_covariance_shape_and_definiteness():
    """Output should be (K, K), symmetric, and positive definite."""
    rng = np.random.default_rng(42)
    K, T = 10, 600  # small K for fast test
    factor_returns = rng.normal(0, 0.01, (T, K))
    F = compute_factor_covariance(
        factor_returns, oba_method="eigenvalue_flooring",
    )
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
    F_low = compute_factor_covariance(
        low_vol, oba_method="eigenvalue_flooring",
    )
    F_high = compute_factor_covariance(
        high_vol, oba_method="eigenvalue_flooring",
    )
    assert np.trace(F_high) > np.trace(F_low) * 2.0


def test_factor_cov_with_full_K():
    """Works with K=42 (production size)."""
    rng = np.random.default_rng(42)
    K, T = 42, 600
    factor_returns = rng.normal(0, 0.01, (T, K))
    F = compute_factor_covariance(
        factor_returns, oba_method="eigenvalue_flooring",
    )
    assert F.shape == (42, 42)
    assert np.all(np.isfinite(F))
    assert np.all(np.linalg.eigvalsh(F) > 0)


def test_factor_covariance_default_is_monte_carlo():
    """Default oba_method should be 'monte_carlo'."""
    rng = np.random.default_rng(42)
    K, T = 5, 200
    factor_returns = rng.normal(0, 0.01, (T, K))
    F = compute_factor_covariance(
        factor_returns, n_simulations=30, seed=42,
    )
    assert F.shape == (K, K)
    assert np.allclose(F, F.T)
    assert np.all(np.linalg.eigvalsh(F) > 0)


def test_monte_carlo_oba_adjusts_eigenvalue_structure():
    """MC OBA should change eigenvalues differently than a uniform scalar.

    Because MC OBA estimates per-eigenfactor bias, it must not simply
    multiply every eigenvalue by the same constant (which eigenvalue
    flooring or VRA would do).  We verify that the *relative* eigenvalue
    structure changes — i.e. the ratio of the smallest to largest
    eigenvalue is different after OBA.
    """
    rng = np.random.default_rng(42)
    K, T = 8, 500
    # Build a covariance with a wide eigenvalue spread
    true_eigvals = np.array([10.0, 3.0, 1.5, 0.8, 0.3, 0.1, 0.03, 0.01])
    Q = np.linalg.qr(rng.normal(0, 1, (K, K)))[0]
    F_true = Q @ np.diag(true_eigvals) @ Q.T
    factor_returns = rng.multivariate_normal(np.zeros(K), F_true, size=T)

    F_raw, vols = _estimate_raw_factor_cov(factor_returns)
    F_adj = monte_carlo_oba(
        F_raw, factor_returns, n_simulations=100, seed=42,
    )

    raw_ev = np.linalg.eigvalsh(F_raw)
    adj_ev = np.linalg.eigvalsh(F_adj)

    # Relative spread: min/max eigenvalue ratio
    raw_spread = np.min(raw_ev) / np.max(raw_ev)
    adj_spread = np.min(adj_ev) / np.max(adj_ev)

    # OBA adjusts the eigen-structure, so spreads should differ.
    # (A pure scalar multiplier would leave the ratio unchanged.)
    assert not np.isclose(raw_spread, adj_spread, rtol=1e-4), (
        f"OBA should change eigenvalue ratios (raw={raw_spread:.6f}, "
        f"adj={adj_spread:.6f})"
    )
    # The adjusted matrix should still be well-conditioned.
    assert adj_spread > 0


def test_monte_carlo_oba_preserves_positive_definiteness():
    """MC OBA output must be positive-definite."""
    rng = np.random.default_rng(42)
    K, T = 8, 500
    factor_returns = rng.normal(0, 0.01, (T, K))
    F_raw, vols = _estimate_raw_factor_cov(factor_returns)
    F_adj = monte_carlo_oba(
        F_raw, factor_returns, n_simulations=30, seed=42,
    )
    eigvals = np.linalg.eigvalsh(F_adj)
    assert np.all(eigvals > 0)


def test_monte_carlo_output_has_production_condition_number_cap(monkeypatch):
    monkeypatch.setattr(
        factor_cov, "_estimate_raw_factor_cov",
        lambda *args, **kwargs: (np.eye(2), np.ones(2)),
    )
    monkeypatch.setattr(
        factor_cov, "compute_vra_multiplier", lambda *args, **kwargs: 1.0,
    )
    monkeypatch.setattr(
        factor_cov, "monte_carlo_oba",
        lambda *args, **kwargs: np.diag([1e-12, 1.0]),
    )

    result = compute_factor_covariance(
        np.ones((20, 2)), max_condition_number=1e6,
    )

    assert np.linalg.cond(result) <= 1e6 * (1 + 1e-10)


def test_monte_carlo_oba_deterministic_with_seed():
    """Same seed should produce identical output."""
    rng = np.random.default_rng(42)
    K, T = 6, 200
    factor_returns = rng.normal(0, 0.01, (T, K))
    F_raw, vols = _estimate_raw_factor_cov(factor_returns)
    F1 = monte_carlo_oba(
        F_raw, factor_returns, n_simulations=20, seed=42,
    )
    F2 = monte_carlo_oba(
        F_raw, factor_returns, n_simulations=20, seed=42,
    )
    assert np.allclose(F1, F2)


def test_oba_method_invalid_raises():
    """Unknown oba_method should raise ValueError."""
    rng = np.random.default_rng(42)
    factor_returns = rng.normal(0, 0.01, (100, 5))
    with pytest.raises(ValueError, match="Unknown oba_method"):
        compute_factor_covariance(factor_returns, oba_method="nonexistent")


def test_no_oba_returns_vra_adjusted_raw_covariance(monkeypatch):
    monkeypatch.setattr(
        factor_cov, "_estimate_raw_factor_cov",
        lambda *args, **kwargs: (np.eye(2), np.ones(2)),
    )
    monkeypatch.setattr(factor_cov, "compute_vra_multiplier", lambda *a, **k: 2.0)

    result = compute_factor_covariance(np.ones((10, 2)), oba_method="none")

    np.testing.assert_allclose(result, 4.0 * np.eye(2))


def test_factor_covariance_methods_match_single_method_calls():
    rng = np.random.default_rng(20260811)
    factor_returns = rng.normal(0, 0.01, (80, 4))
    methods = ("none", "eigenvalue_flooring", "monte_carlo")

    combined = compute_factor_covariance_methods(
        factor_returns,
        methods=methods,
        n_simulations=5,
        seed=42,
    )

    for method in methods:
        separate = compute_factor_covariance(
            factor_returns,
            oba_method=method,
            n_simulations=5,
            seed=42,
        )
        np.testing.assert_array_equal(combined[method], separate)


def test_factor_covariance_methods_estimates_raw_covariance_once(monkeypatch):
    calls = 0

    def estimate_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        return np.eye(2), np.ones(2)

    monkeypatch.setattr(factor_cov, "_estimate_raw_factor_cov", estimate_once)
    monkeypatch.setattr(
        factor_cov, "compute_vra_multiplier", lambda *args, **kwargs: 1.0,
    )
    monkeypatch.setattr(
        factor_cov, "monte_carlo_oba", lambda covariance, *args, **kwargs: covariance,
    )

    result = compute_factor_covariance_methods(
        np.ones((10, 2)),
        methods=("none", "eigenvalue_flooring", "monte_carlo"),
    )

    assert set(result) == {"none", "eigenvalue_flooring", "monte_carlo"}
    assert calls == 1


def test_monte_carlo_workers_preserve_exact_result():
    rng = np.random.default_rng(20260811)
    factor_returns = rng.normal(0, 0.01, (80, 4))
    F_raw, _ = _estimate_raw_factor_cov(factor_returns)

    serial = monte_carlo_oba(
        F_raw, factor_returns, n_simulations=8, seed=42, n_workers=1,
    )
    parallel = monte_carlo_oba(
        F_raw, factor_returns, n_simulations=8, seed=42, n_workers=4,
    )

    np.testing.assert_array_equal(parallel, serial)


def test_monte_carlo_workers_must_be_positive():
    factor_returns = np.ones((20, 2))

    with pytest.raises(ValueError, match="n_workers must be positive"):
        monte_carlo_oba(
            np.eye(2), factor_returns, n_simulations=2, n_workers=0,
        )
