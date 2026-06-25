"""Module 3: Daily cross-sectional WLS regression for factor returns.

Decomposes daily stock returns into factor returns + specific returns.

    r_n = sum_k X_{nk} * f_k + u_n

where:
    r_n  = stock n's daily return
    X_{nk} = stock n's exposure to factor k (from Module 2)
    f_k  = factor k's return (estimated)
    u_n  = stock n's specific return (residual)
"""

import numpy as np
from numba import njit


# ---------------------------------------------------------------------------
# Core WLS solver (Numba JIT)
# ---------------------------------------------------------------------------


@njit(cache=True)
def weighted_ls_regression(
    X: np.ndarray, y: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """Weighted least squares: min ||W^{1/2}(y - X f)||^2.

    Transforms the problem by scaling both X and y by sqrt(w), then
    solves via ordinary least squares (np.linalg.lstsq).

    Args:
        X: (N, K) exposure matrix.
        y: (N,) return vector.
        w: (N,) weight vector. The effective observation weight in the
           sum-of-squares is w_n (i.e. sqrt(w_n) is applied to each
           observation). Pass sqrt(market_cap) for CNE5 cap-weighted
           regression.

    Returns:
        f: (K,) factor return vector.
    """
    W_sqrt = np.sqrt(w)
    X_w = X * W_sqrt.reshape(-1, 1)
    y_w = y * W_sqrt
    # np.linalg.lstsq returns (solution, residuals, rank, singular_values)
    f, _, _, _ = np.linalg.lstsq(X_w, y_w)
    return f


# ---------------------------------------------------------------------------
# Daily cross-sectional regression
# ---------------------------------------------------------------------------


def daily_cross_sectional_regression(
    daily_returns: np.ndarray,
    exposures: np.ndarray,
    market_caps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run daily cross-sectional regressions for all days.

    For each day t:
        r_t = X @ f_t + u_t

    solved via WLS with sqrt(market_cap) weights.

    Args:
        daily_returns: (T, N) daily stock returns.
        exposures: (N, K) factor exposure matrix (same across all days).
        market_caps: (N,) market capitalizations.

    Returns:
        factor_returns: (T, K) daily factor returns. NaN for days where
            too few valid observations exist.
        specific_returns: (T, N) daily specific returns. NaN for stocks
            with NaN return on that day; NaN for entire days where
            regression was skipped.
    """
    T, N = daily_returns.shape
    K = exposures.shape[1]
    min_valid = K + 10  # minimum stocks needed for the regression

    weights = np.sqrt(np.maximum(market_caps, 0.0))

    factor_returns = np.full((T, K), np.nan, dtype=np.float64)
    specific_returns = np.full((T, N), np.nan, dtype=np.float64)

    for t in range(T):
        y_t = daily_returns[t, :]

        # Filter out NaN returns
        valid = np.isfinite(y_t) & (weights > 0)
        n_valid = np.sum(valid)

        if n_valid < min_valid:
            # Not enough valid observations; factor_returns[t] stays NaN,
            # specific_returns[t] stays NaN
            continue

        X_valid = exposures[valid, :]
        y_valid = y_t[valid]
        w_valid = weights[valid]

        f_t = weighted_ls_regression(X_valid, y_valid, w_valid)
        factor_returns[t, :] = f_t

        # Specific returns for ALL stocks (NaN returns produce NaN specific)
        u_t = y_t - exposures @ f_t
        specific_returns[t, :] = u_t

    return factor_returns, specific_returns
