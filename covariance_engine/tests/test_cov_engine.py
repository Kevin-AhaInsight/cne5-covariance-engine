"""Tests for Module 6: Stock covariance synthesis and CovEngine API."""
import numpy as np
import pytest
from covariance_engine.cov_engine import CovEngine, synthesize_stock_covariance


def test_synthesize_stock_covariance():
    """Pure function: Σ = X·F·X^T + diag(σ²) should be symmetric PSD."""
    N, K = 100, 42
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (N, K))
    A = rng.normal(0, 0.5, (K, K))
    F = A @ A.T + np.eye(K) * 0.01
    sigma = rng.uniform(0.01, 0.05, N)
    Sigma = synthesize_stock_covariance(X, F, sigma)
    assert Sigma.shape == (N, N)
    assert np.allclose(Sigma, Sigma.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(Sigma) > 0)


def test_synthesize_stock_covariance_small():
    """Dimension mismatch raises ValueError."""
    X = np.array([[1.0, 0.5, 0.2], [0.8, 1.2, -0.1]])
    F = np.array([[0.04, 0.01], [0.01, 0.09]])
    # F is (2, 2) but X has 3 columns -- mismatch should crash
    with pytest.raises(ValueError):
        synthesize_stock_covariance(X, F, np.array([0.02, 0.02]))


def test_synthesize_stock_covariance_zero_specific():
    """Without specific risk, the matrix is purely systematic."""
    rng = np.random.default_rng(42)
    N, K = 20, 5
    X = rng.normal(0, 1, (N, K))
    A = rng.normal(0, 0.3, (K, K))
    F = A @ A.T
    sigma = np.zeros(N)
    Sigma = synthesize_stock_covariance(X, F, sigma)
    expected = X @ F @ X.T
    assert np.allclose(Sigma, expected, atol=1e-12)


def test_CovEngine_init():
    """CovEngine can be instantiated with default config."""
    engine = CovEngine()
    assert engine is not None
    assert hasattr(engine, "get_stock_cov")
    assert hasattr(engine, "get_factor_cov")
    assert hasattr(engine, "get_specific_risk")
    assert hasattr(engine, "get_exposures")
    assert hasattr(engine, "get_risk_decomp")
    assert hasattr(engine, "_run_pipeline")


def test_get_risk_decomp_method_exists():
    """get_risk_decomp raises when no data exists (method is wired up)."""
    engine = CovEngine()
    weights = np.ones(100) / 100
    with pytest.raises(Exception):
        engine.get_risk_decomp(weights)


def test_run_pipeline_accepts_codes_return_value(monkeypatch):
    engine = object.__new__(CovEngine)
    saved = []
    logged = []
    monkeypatch.setattr(engine, "_save_npy", lambda name, date, arr: saved.append(name))
    monkeypatch.setattr(engine, "_log_compute", lambda *args: logged.append(args))
    monkeypatch.setattr(
        "covariance_engine.pipeline.compute_covariance",
        lambda date: (
            np.eye(2), np.ones((2, 42)), np.eye(42), np.ones(2),
            ["sh.600000", "sz.000001"],
        ),
    )

    engine._run_pipeline("2024-01-02")

    assert saved == ["exposures", "factor_cov", "specific_risk", "stock_cov"]
    assert logged[-1][1] == "OK"
