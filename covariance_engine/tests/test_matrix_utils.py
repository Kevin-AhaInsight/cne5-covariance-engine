# covariance_engine/tests/test_matrix_utils.py
import numpy as np
from covariance_engine.utils.matrix_utils import (
    extract_volatility_diag,
    extract_correlation_matrix,
    combine_to_covariance,
    eigenvalue_flooring,
    winsorize_by_std,
    standardize_exposures,
)


def make_symmetric_cov(K, rng):
    A = rng.normal(0, 1, (K, K))
    C = A @ A.T + np.eye(K) * 0.1
    return C


def test_extract_volatility_diag():
    rng = np.random.default_rng(42)
    C = make_symmetric_cov(10, rng)
    sigma = extract_volatility_diag(C)
    assert sigma.shape == (10,)
    assert np.all(sigma > 0)


def test_extract_correlation_matrix():
    rng = np.random.default_rng(42)
    C = make_symmetric_cov(10, rng)
    corr = extract_correlation_matrix(C)
    assert corr.shape == (10, 10)
    assert np.allclose(np.diag(corr), 1.0)
    assert np.allclose(corr, corr.T)
    assert np.all(corr >= -1.01) and np.all(corr <= 1.01)


def test_combine_to_covariance():
    rng = np.random.default_rng(42)
    sigma = rng.uniform(0.01, 0.05, size=(10,))
    C_true = make_symmetric_cov(10, rng)
    diag_sqrt_inv = np.diag(1.0 / np.sqrt(np.diag(C_true)))
    corr = diag_sqrt_inv @ C_true @ diag_sqrt_inv
    F = combine_to_covariance(sigma, corr)
    for i in range(10):
        assert np.isclose(np.sqrt(F[i, i]), sigma[i])


def test_eigenvalue_flooring():
    rng = np.random.default_rng(42)
    F = make_symmetric_cov(5, rng)
    eigvals, eigvecs = np.linalg.eigh(F)
    eigvals[0] = -0.001
    F_bad = eigvecs @ np.diag(eigvals) @ eigvecs.T
    F_fixed = eigenvalue_flooring(F_bad, floor_ratio=0.01)
    eigvals_ok = np.linalg.eigvalsh(F_fixed)
    assert np.all(eigvals_ok > 0)


def test_eigenvalue_flooring_already_positive():
    rng = np.random.default_rng(42)
    F = make_symmetric_cov(5, rng)
    F_fixed = eigenvalue_flooring(F, floor_ratio=0.01)
    assert np.allclose(F, F_fixed, rtol=1e-10)


def test_winsorize_by_std():
    # Use n_std=1.0 so that the -100/100 outliers are clearly beyond 1 sigma.
    # (With only 7 points, symmetric outliers inflate the std enough that
    # 3-sigma clipping would not engage.)
    x = np.array([-100.0, -1.0, 0.0, 0.5, 1.0, 2.0, 100.0])
    y = winsorize_by_std(x, n_std=1.0)
    assert y[0] > -100   # clipped
    assert y[-1] < 100   # clipped
    assert y[2] == 0.0   # middle unchanged


def test_standardize_exposures():
    rng = np.random.default_rng(42)
    N, K = 100, 5
    X = rng.normal(0, 2.0, (N, K))
    weights = np.sqrt(rng.uniform(1e9, 1e11, N))
    X_std = standardize_exposures(X, weights)
    assert X_std.shape == (N, K)
    assert not np.any(np.isnan(X_std))
    # Cap-weighted mean should be approximately zero
    w_norm = weights / weights.sum()
    for k in range(K):
        w_mean = np.sum(w_norm * X_std[:, k])
        assert np.isclose(w_mean, 0.0, atol=1e-3)
    # Equal-weighted std should be approximately 1.0 (before winsorize)
    for k in range(K):
        ew_std = np.nanstd(X_std[:, k])
        assert 0.5 < ew_std < 1.5
