# covariance_engine/utils/ewma.py
"""Exponentially-weighted moving average and Newey-West covariance estimation."""
import numpy as np


def compute_decay_factor(half_life: int) -> float:
    """Compute EWMA decay factor from half-life: lambda = 0.5^(1/half_life)."""
    return 0.5 ** (1.0 / half_life)


def ewma_volatility(
    returns: np.ndarray,
    half_life: int,
    seed_window: int | None = None,
) -> np.ndarray:
    """Compute EWMA volatility for a 1-d return series.

    sigma^2_t = lambda * sigma^2_{t-1} + (1-lambda) * r^2_t

    Args:
        returns: (T,) array of daily returns.
        half_life: EWMA half-life in days.
        seed_window: Number of initial observations used to seed the variance.
                     If None, starts from the first observation.

    Returns:
        (T,) array of daily volatility estimates.
    """
    lam = compute_decay_factor(half_life)
    T = len(returns)
    var = np.empty(T, dtype=np.float64)

    if seed_window is None or seed_window <= 0:
        seed_window = 0

    if seed_window > 0 and seed_window < T:
        var[seed_window - 1] = np.var(returns[:seed_window], ddof=0)
        for t in range(seed_window, T):
            var[t] = lam * var[t - 1] + (1.0 - lam) * returns[t] ** 2
        for t in range(seed_window - 1):
            var[t] = var[seed_window - 1]
    else:
        var[0] = returns[0] ** 2
        for t in range(1, T):
            var[t] = lam * var[t - 1] + (1.0 - lam) * returns[t] ** 2

    return np.sqrt(np.maximum(var, 0.0))


def nw_adjusted_covariance(
    factor_returns: np.ndarray,
    half_life: int,
    nw_lags: int,
) -> np.ndarray:
    """Compute Newey-West adjusted covariance matrix with EWMA weights.

    C(tau, L) = C_0 + sum_{k=1}^{L} w_k * (C_k + C_k^T)
    where w_k = (L+1-k)/(L+1) are Bartlett weights.

    Args:
        factor_returns: (T, K) array of factor returns over time.
        half_life: EWMA half-life for decay weights.
        nw_lags: Number of Newey-West lags.

    Returns:
        (K, K) covariance matrix, guaranteed symmetric.
    """
    T, K = factor_returns.shape
    delta = compute_decay_factor(half_life)

    # Compute EWMA-de-meaned returns
    demeaned = np.empty_like(factor_returns, dtype=np.float64)
    for k in range(K):
        col = factor_returns[:, k].astype(np.float64)
        # EWMA mean
        mean_k = 0.0
        w_total = 0.0
        for t in range(T):
            w = delta ** (T - 1 - t)
            mean_k += w * col[t]
            w_total += w
        mean_k /= w_total
        demeaned[:, k] = col - mean_k

    # Compute lag-0 covariance with EWMA weights
    cov = np.zeros((K, K), dtype=np.float64)
    w_sum = 0.0
    for t in range(T):
        w = delta ** (T - 1 - t)
        w_sum += w
        for i in range(K):
            for j in range(K):
                cov[i, j] += w * demeaned[t, i] * demeaned[t, j]
    cov /= w_sum

    # Add lagged terms with Bartlett weights
    if nw_lags > 0:
        for lag in range(1, nw_lags + 1):
            n_obs = T - lag
            if n_obs <= 0:
                continue
            w_bartlett = (nw_lags + 1 - lag) / (nw_lags + 1)

            lag_cov = np.zeros((K, K), dtype=np.float64)
            w_lag_sum = 0.0
            for t in range(n_obs):
                w = delta ** (n_obs - 1 - t)
                w_lag_sum += w
                for i in range(K):
                    for j in range(K):
                        lag_cov[i, j] += w * demeaned[t, i] * demeaned[t + lag, j]
            if w_lag_sum > 0:
                lag_cov /= w_lag_sum
            cov += w_bartlett * (lag_cov + lag_cov.T)

    # Ensure symmetry
    cov = (cov + cov.T) / 2.0
    return cov
