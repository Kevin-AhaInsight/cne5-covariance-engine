"""End-to-end integration smoke tests for the CNE5 covariance matrix pipeline.

Exercises Modules 3-6 with synthetic data to verify the full pipeline works
correctly end-to-end without relying on external data sources (baostock).
"""

import numpy as np
from covariance_engine.factor_cov import compute_factor_covariance
from covariance_engine.specific_risk import compute_specific_risk
from covariance_engine.cov_engine import synthesize_stock_covariance
from covariance_engine.factor_return import daily_cross_sectional_regression


def test_full_pipeline_with_synthetic_data():
    """Run all 6 modules with randomly generated data and verify outputs."""
    rng = np.random.default_rng(42)
    N, K, T = 200, 42, 504  # production-like dimensions

    # ------------------------------------------------------------------
    # Synthetic data generation (analogous to Module 1 + Module 2)
    # ------------------------------------------------------------------
    mcap = rng.uniform(1e9, 1e11, N)
    exposures = rng.normal(0, 1, (N, K))
    exposures[:, 0] = 1.0  # Country factor

    # Generate factor returns with realistic correlation structure
    factor_vols = rng.uniform(0.005, 0.03, K)
    factor_ret_true = rng.normal(0, 1, (T, K)) * factor_vols[np.newaxis, :]

    # Generate specific returns
    specific_vols = rng.uniform(0.01, 0.05, N)
    specific_ret_true = rng.normal(0, 1, (T, N)) * specific_vols[np.newaxis, :]

    # Daily stock returns = X * f + u
    daily_ret = factor_ret_true @ exposures.T + specific_ret_true

    # ------------------------------------------------------------------
    # Module 3: Cross-sectional regression (use last 252 days)
    # ------------------------------------------------------------------
    fac_ret_est, spec_ret_est = daily_cross_sectional_regression(
        daily_ret[-252:], exposures, mcap
    )
    assert fac_ret_est.shape == (252, K), (
        f"Expected (252, {K}), got {fac_ret_est.shape}"
    )
    assert not np.all(np.isnan(fac_ret_est)), "All factor return estimates are NaN"

    # ------------------------------------------------------------------
    # Module 4: Factor covariance matrix
    # ------------------------------------------------------------------
    F = compute_factor_covariance(factor_ret_true)
    assert F.shape == (K, K), f"Expected ({K}, {K}), got {F.shape}"
    assert np.all(np.linalg.eigvalsh(F) > 0), (
        "Factor covariance matrix is not positive-definite"
    )

    # ------------------------------------------------------------------
    # Module 5: Specific (idiosyncratic) risk
    # ------------------------------------------------------------------
    sigma = compute_specific_risk(spec_ret_est, mcap)
    assert sigma.shape == (N,), f"Expected ({N},), got {sigma.shape}"
    assert np.mean(sigma) > 0, "Mean specific risk is zero or negative"

    # ------------------------------------------------------------------
    # Module 6: Stock covariance synthesis
    # ------------------------------------------------------------------
    Sigma = synthesize_stock_covariance(exposures, F, sigma)
    assert Sigma.shape == (N, N), f"Expected ({N}, {N}), got {Sigma.shape}"
    assert np.all(np.linalg.eigvalsh(Sigma) > 0), (
        "Stock covariance matrix is not positive-definite"
    )

    # ------------------------------------------------------------------
    # Risk decomposition: equal-weight portfolio
    # ------------------------------------------------------------------
    w = np.ones(N) / N
    port_var = w @ Sigma @ w
    systematic_var = w @ exposures @ F @ exposures.T @ w
    specific_contrib = np.sum((w * sigma) ** 2)

    # The sum of factor + specific contributions should equal total
    # within numerical error
    assert np.isclose(port_var, systematic_var + specific_contrib, rtol=1e-10), (
        f"Risk decomposition mismatch: {port_var} != "
        f"{systematic_var} + {specific_contrib}"
    )
    assert systematic_var / port_var > 0.05, (
        f"Factor-driven risk ({systematic_var / port_var:.4f}) "
        f"is below 5% threshold"
    )


def test_pipeline_with_extreme_returns():
    """Fat-tailed returns should not produce NaN covariance matrices."""
    rng = np.random.default_rng(42)
    N, K, T = 50, 10, 300
    mcap = np.ones(N) * 1e10
    exposures = rng.normal(0, 1, (N, K))

    # t-distributed returns (fat tails, df=3)
    factor_ret = rng.standard_t(3, (T, K)) * 0.05
    specific_ret = rng.standard_t(3, (T, N)) * 0.05

    # Module 4: Factor covariance
    F = compute_factor_covariance(factor_ret)
    assert not np.any(np.isnan(F)), "Factor covariance contains NaN"
    assert np.all(np.linalg.eigvalsh(F) > 0), (
        "Factor covariance matrix is not positive-definite"
    )

    # Module 5: Specific risk
    sigma = compute_specific_risk(specific_ret, mcap)
    valid = ~np.isnan(sigma)
    assert valid.sum() > N * 0.8, (
        f"Only {valid.sum()}/{N} specific risk estimates are valid "
        f"(expected > {N * 0.8:.0f})"
    )

    # Module 6: Stock covariance
    Sigma = synthesize_stock_covariance(exposures, F, sigma)
    assert np.all(np.isfinite(Sigma)), "Stock covariance contains non-finite values"
