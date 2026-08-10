"""Module 3: Daily cross-sectional WLS regression for factor returns.

Decomposes daily stock returns into factor returns + specific returns.

    r_n = sum_k X_{nk} * f_k + u_n

where:
    r_n  = stock n's daily return
    X_{nk} = stock n's exposure to factor k (from Module 2)
    f_k  = factor k's return (estimated)
    u_n  = stock n's specific return (residual)
"""

from bisect import bisect_left
from pathlib import Path

import numpy as np
from numba import njit
from scipy.linalg import null_space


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
    industry_count: int | None = None,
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

    constraint_basis = None
    if industry_count is not None:
        if industry_count < 1 or industry_count >= K:
            raise ValueError("industry_count is incompatible with exposures")
        clean_caps = np.where(np.isfinite(market_caps) & (market_caps > 0), market_caps, 0.0)
        industry_caps = exposures[:, 1:1 + industry_count].T @ clean_caps
        total_industry_cap = industry_caps.sum()
        if total_industry_cap <= 0:
            raise ValueError("industry constraint requires positive market caps")
        constraint = np.zeros(K, dtype=np.float64)
        constraint[1:1 + industry_count] = industry_caps / total_industry_cap
        constraint_basis = null_space(constraint.reshape(1, -1))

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

        if constraint_basis is None:
            f_t = weighted_ls_regression(X_valid, y_valid, w_valid)
        else:
            reduced_X = X_valid @ constraint_basis
            reduced_f = weighted_ls_regression(reduced_X, y_valid, w_valid)
            f_t = constraint_basis @ reduced_f
        factor_returns[t, :] = f_t

        # Specific returns for ALL stocks (NaN returns produce NaN specific)
        u_t = y_t - exposures @ f_t
        specific_returns[t, :] = u_t

    return factor_returns, specific_returns


def daily_cross_sectional_regression_time_varying(
    daily_returns: np.ndarray,
    exposures: np.ndarray,
    market_caps: np.ndarray,
    industry_count: int | None = None,
    min_valid: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run WLS using the contemporaneous exposure matrix for every day."""
    daily_returns = np.asarray(daily_returns, dtype=np.float64)
    exposures = np.asarray(exposures, dtype=np.float64)
    market_caps = np.asarray(market_caps, dtype=np.float64)
    if exposures.ndim != 3:
        raise ValueError("exposures must have shape (T, N, K)")
    T, N, K = exposures.shape
    if daily_returns.shape != (T, N):
        raise ValueError("daily_returns must have shape (T, N)")
    if market_caps.shape == (N,):
        market_caps = np.broadcast_to(market_caps, (T, N))
    if market_caps.shape != (T, N):
        raise ValueError("market_caps must have shape (N,) or (T, N)")
    required = K + 10 if min_valid is None else min_valid

    factor_returns = np.full((T, K), np.nan, dtype=np.float64)
    specific_returns = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        X_t = exposures[t]
        y_t = daily_returns[t]
        caps_t = market_caps[t]
        weights = np.sqrt(np.maximum(caps_t, 0.0))
        valid = (
            np.isfinite(y_t)
            & np.isfinite(weights)
            & (weights > 0)
            & np.all(np.isfinite(X_t), axis=1)
        )
        if np.sum(valid) < required:
            continue

        basis = None
        if industry_count is not None:
            if industry_count < 1 or industry_count >= K:
                raise ValueError("industry_count is incompatible with exposures")
            valid_caps = caps_t[valid]
            industry_caps = (
                X_t[valid, 1:1 + industry_count].T @ valid_caps
            )
            total_industry_cap = industry_caps.sum()
            if total_industry_cap <= 0:
                continue
            constraint = np.zeros(K, dtype=np.float64)
            constraint[1:1 + industry_count] = industry_caps / total_industry_cap
            basis = null_space(constraint.reshape(1, -1))

        X_valid = X_t[valid]
        if basis is None:
            f_t = weighted_ls_regression(X_valid, y_t[valid], weights[valid])
        else:
            reduced_f = weighted_ls_regression(
                X_valid @ basis, y_t[valid], weights[valid]
            )
            f_t = basis @ reduced_f
        factor_returns[t] = f_t
        specific_returns[t] = y_t - X_t @ f_t
    return factor_returns, specific_returns


def regress_exposure_archive(
    daily_returns,
    dates: list[str],
    codes: list[str],
    archive_root,
    industry_count: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream archived daily exposures without materializing a T×N×K cube."""
    from covariance_engine.exposure_history import load_daily_exposure

    returns = np.asarray(daily_returns, dtype=np.float64)
    if returns.shape != (len(dates), len(codes)):
        raise ValueError("daily_returns must align with dates and codes")
    factor_returns = np.full((len(dates), 42), np.nan, dtype=np.float64)
    specific_returns = np.full_like(returns, np.nan)
    target_index = {code: index for index, code in enumerate(codes)}
    archive_dates = sorted(
        path.stem.removeprefix("exposures_")
        for path in Path(archive_root).glob("exposures_*.parquet")
    )
    for t, return_date in enumerate(dates):
        prior_index = bisect_left(archive_dates, return_date) - 1
        if prior_index < 0:
            continue
        exposure_date = archive_dates[prior_index]
        day = load_daily_exposure(archive_root, exposure_date)
        X_t = np.full((len(codes), day.X.shape[1]), np.nan)
        caps_t = np.full(len(codes), np.nan)
        for source_index, code in enumerate(day.codes):
            target = target_index.get(code)
            if target is not None:
                X_t[target] = day.X[source_index]
                caps_t[target] = day.market_cap[source_index]
        f_t, u_t = daily_cross_sectional_regression_time_varying(
            returns[t:t + 1], X_t[np.newaxis, :, :], caps_t[np.newaxis, :],
            industry_count=industry_count,
        )
        factor_returns[t] = f_t[0]
        specific_returns[t] = u_t[0]
    return factor_returns, specific_returns
