# covariance_engine/factor_cov.py
"""Module 4: Factor covariance matrix estimation (Two-pass NW-EWMA + VRA + OBA)."""
import numpy as np
from covariance_engine.utils.ewma import nw_adjusted_covariance, compute_decay_factor
from covariance_engine.utils.matrix_utils import (
    extract_volatility_diag,
    extract_correlation_matrix,
    combine_to_covariance,
    eigenvalue_flooring,
)


def compute_vra_multiplier(
    factor_returns: np.ndarray,
    predicted_vols: np.ndarray,
    half_life: int = 42,
) -> float:
    """Compute VRA scalar multiplier m_t.

    B_t = sqrt(mean_k (r_{k,t} / sigma_k)^2)  -- cross-sectional RMS each day.
    m_t = EWMA(B_t, half_life=half_life)       -- final smoothed value.

    Args:
        factor_returns: (T, K) array of daily factor returns.
        predicted_vols: (K,) array of predicted volatilities per factor.
        half_life: EWMA half-life for smoothing B_t.

    Returns:
        Scalar multiplier m_t.
    """
    lam = compute_decay_factor(half_life)
    T = factor_returns.shape[0]
    vols = np.asarray(predicted_vols, dtype=np.float64)

    # Guard against zero / near-zero vols
    inv_vols = np.where(vols > 1e-12, 1.0 / vols, 0.0)

    # Compute B_t for each day
    B = np.empty(T, dtype=np.float64)
    for t in range(T):
        standardized = factor_returns[t, :] * inv_vols
        B[t] = np.sqrt(np.mean(standardized ** 2))

    # EWMA of B_t
    m_t = B[0]
    for t in range(1, T):
        m_t = lam * m_t + (1.0 - lam) * B[t]

    return float(m_t)


def compute_factor_covariance(
    factor_returns: np.ndarray,
    vol_half_life: int = 84,
    vol_nw_lags: int = 5,
    corr_half_life: int = 504,
    corr_nw_lags: int = 2,
    vra_half_life: int = 42,
    floor_ratio: float = 0.01,
) -> np.ndarray:
    """Compute the factor covariance matrix F (K x K).

    Two-pass NW-EWMA:
      1. Short half-life (84) + NW lags (5)  -> extract volatilities.
      2. Long half-life  (504) + NW lags (2) -> extract correlations.
      Combine: F_raw = diag(sigma) @ corr @ diag(sigma).
    VRA (Volatility Regime Adjustment):
      Scalar multiplier m_t via cross-sectional RMS of standardized returns,
      smoothed with EWMA (half_life=42).
    OBA (simplified):
      Eigenvalue flooring (floor_ratio=0.01).

    Args:
        factor_returns: (T, K) array of daily factor returns.
        vol_half_life: Half-life for the volatility pass.
        vol_nw_lags: Newey-West lags for the volatility pass.
        corr_half_life: Half-life for the correlation pass.
        corr_nw_lags: Newey-West lags for the correlation pass.
        vra_half_life: Half-life for VRA EWMA smoothing.
        floor_ratio: Minimum eigenvalue as fraction of max eigenvalue.

    Returns:
        (K, K) positive-definite factor covariance matrix.
    """
    # --- Pass 1: Extract factor volatilities (short half-life) ---
    C_vol = nw_adjusted_covariance(factor_returns, half_life=vol_half_life, nw_lags=vol_nw_lags)
    vols = extract_volatility_diag(C_vol)

    # --- Pass 2: Extract factor correlations (long half-life) ---
    C_corr = nw_adjusted_covariance(factor_returns, half_life=corr_half_life, nw_lags=corr_nw_lags)
    corr = extract_correlation_matrix(C_corr)

    # --- Combine into raw covariance ---
    F_raw = combine_to_covariance(vols, corr)

    # --- VRA: scalar multiplier ---
    m_t = compute_vra_multiplier(factor_returns, vols, half_life=vra_half_life)
    F_vra = m_t * F_raw

    # --- OBA (simplified): eigenvalue flooring ---
    F_final = eigenvalue_flooring(F_vra, floor_ratio=floor_ratio)

    return F_final
