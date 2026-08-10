# covariance_engine/exposure.py
"""Module 2: Factor exposure computation.

Computes 10 simplified CNE5 style factor exposures from price and fundamental data.
Each function operates on a full Polars DataFrame (all stocks, all dates) and
returns the DataFrame with one or more factor columns added.

The full exposure matrix (including industry dummies, Country factor, and
standardization) is assembled by compute_exposures (completed in Task 5).
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit
from concurrent.futures import ThreadPoolExecutor

from covariance_engine.utils.matrix_utils import (
    winsorize_by_std,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _pivot_returns(df: pl.DataFrame, value_col: str = "daily_return"):
    """Pivot returns to (T, N) numpy matrix + aligned code list.

    Returns (ret_matrix, codes_list, dates_list) where ret_matrix[i, j] is
    the return of stock codes[j] on dates[i].
    """
    pivot = (
        df.sort(["date", "code"])
        .unique(subset=["date", "code"])
        .pivot(index="date", on="code", values=value_col)
        .sort("date")
    )
    # Polars pivot columns follow hash/encounter order and are not stable
    # across calls.  Sort explicitly so row i always identifies the same stock.
    codes = sorted(c for c in pivot.columns if c != "date")
    dates = pivot["date"].to_list()
    ret_matrix = pivot.select(codes).to_numpy().T.copy()  # (N, T)
    return np.asarray(ret_matrix, dtype=np.float64), codes, dates


def _pivot_market_returns(
    market_returns: pl.DataFrame, dates: list[str],
) -> np.ndarray:
    """Align market returns to *dates*, return (T,) float64 array."""
    mkt_col = [c for c in market_returns.columns if c != "date"][0]
    mkt_map = dict(
        zip(market_returns["date"].to_list(), market_returns[mkt_col].to_list())
    )
    arr = np.array([mkt_map.get(d, np.nan) for d in dates], dtype=np.float64)
    return arr


def _ewma_weights(length: int, half_life: int) -> np.ndarray:
    """Compute EWMA decay weights for a trailing window, most-recent-last."""
    delta = 0.5 ** (1.0 / half_life)
    return delta ** np.arange(length - 1, -1, -1)


@njit(cache=True)
def _rolling_beta_numba(
    y: np.ndarray, x: np.ndarray, window: int, weights: np.ndarray,
) -> np.ndarray:
    """Numba JIT: rolling EWMA regression for a single stock."""
    T = len(y)
    beta = np.full(T, np.nan)
    if T < window:
        return beta

    for t in range(window - 1, T):
        start = t - window + 1
        end = t + 1
        valid = ~(np.isnan(y[start:end]) | np.isnan(x[start:end]))
        if valid.sum() < window // 2:
            continue
        y_v = y[start:end][valid]
        x_v = x[start:end][valid]
        w = weights[valid]
        w_sum = 0.0
        for i_w in range(len(w)):
            w_sum += w[i_w]
        w = w / w_sum

        y_bar = 0.0
        x_bar = 0.0
        for i_w in range(len(w)):
            y_bar += w[i_w] * y_v[i_w]
            x_bar += w[i_w] * x_v[i_w]

        cov = 0.0
        var = 0.0
        for i_w in range(len(w)):
            dy = y_v[i_w] - y_bar
            dx = x_v[i_w] - x_bar
            cov += w[i_w] * dy * dx
            var += w[i_w] * dx * dx

        if var > 1e-12:
            beta[t] = cov / var

    return beta


@njit(cache=True)
def _beta_latest(
    ret_matrix: np.ndarray, mkt_ret: np.ndarray, window: int, half_life: int,
) -> np.ndarray:
    """Compute beta at latest date only for ALL stocks. Returns (N,) array."""
    N, T = ret_matrix.shape
    beta = np.full(N, np.nan)
    if T < window:
        return beta

    weights = np.empty(window, dtype=np.float64)
    delta = 0.5 ** (1.0 / half_life)
    for k in range(window):
        weights[k] = delta ** (window - 1 - k)

    # Only compute the last window (t = T-1)
    y_slice = ret_matrix[:, T - window:T]
    x_slice = mkt_ret[T - window:T]
    valid = ~(np.isnan(y_slice) | np.isnan(x_slice[np.newaxis, :]))

    for i in range(N):
        v = valid[i]
        if v.sum() < window // 2:
            continue
        y_v = y_slice[i][v]
        x_v = x_slice[v]
        w = weights[v]
        w_sum = 0.0
        for i_w in range(len(w)):
            w_sum += w[i_w]
        w = w / w_sum

        y_bar = 0.0
        x_bar = 0.0
        for i_w in range(len(w)):
            y_bar += w[i_w] * y_v[i_w]
            x_bar += w[i_w] * x_v[i_w]

        cov = 0.0
        var = 0.0
        for i_w in range(len(w)):
            dy = y_v[i_w] - y_bar
            dx = x_v[i_w] - x_bar
            cov += w[i_w] * dy * dx
            var += w[i_w] * dx * dx

        if var > 1e-12:
            beta[i] = cov / var

    return beta


@njit(cache=True)
def _rolling_hsigma_numba(
    y: np.ndarray, x: np.ndarray, window: int, half_life: int, weights: np.ndarray,
) -> np.ndarray:
    """Numba JIT: rolling residual volatility for a single stock."""
    T = len(y)
    lam = 0.5 ** (1.0 / half_life)
    hsigma = np.full(T, np.nan)
    if T < window:
        return hsigma

    for t in range(window - 1, T):
        start = t - window + 1
        end = t + 1
        y_slice = y[start:end]
        x_slice = x[start:end]
        valid = ~(np.isnan(y_slice) | np.isnan(x_slice))
        if valid.sum() < window // 2:
            continue

        y_v = y_slice[valid]
        x_v = x_slice[valid]
        w = weights[valid]
        w_sum = 0.0
        for i_w in range(len(w)):
            w_sum += w[i_w]
        w = w / w_sum

        y_bar = 0.0
        x_bar = 0.0
        for i_w in range(len(w)):
            y_bar += w[i_w] * y_v[i_w]
            x_bar += w[i_w] * x_v[i_w]

        cov = 0.0
        var_x = 0.0
        for i_w in range(len(w)):
            dy = y_v[i_w] - y_bar
            dx = x_v[i_w] - x_bar
            cov += w[i_w] * dy * dx
            var_x += w[i_w] * dx * dx

        if var_x > 1e-12:
            beta_est = cov / var_x
            resid = (y_v - y_bar) - beta_est * (x_v - x_bar)
            resid_var = np.empty(len(resid), dtype=np.float64)
            resid_var[0] = resid[0] * resid[0]
            for j in range(1, len(resid)):
                resid_var[j] = lam * resid_var[j - 1] + (1.0 - lam) * resid[j] * resid[j]
            last = resid_var[-1]
            hsigma[t] = np.sqrt(last) if last > 0.0 else 0.0

    return hsigma


@njit(cache=True)
def _hsigma_latest(
    ret_matrix: np.ndarray, mkt_ret: np.ndarray, window: int, half_life: int,
) -> np.ndarray:
    """Compute HSIGMA at latest date only for ALL stocks. Returns (N,) array."""
    N, T = ret_matrix.shape
    lam = 0.5 ** (1.0 / half_life)
    hsigma = np.full(N, np.nan)
    if T < window:
        return hsigma

    weights = np.empty(window, dtype=np.float64)
    delta = 0.5 ** (1.0 / half_life)
    for k in range(window):
        weights[k] = delta ** (window - 1 - k)

    y_slice = ret_matrix[:, T - window:T]
    x_slice = mkt_ret[T - window:T]
    valid = ~(np.isnan(y_slice) | np.isnan(x_slice[np.newaxis, :]))

    for i in range(N):
        v = valid[i]
        if v.sum() < window // 2:
            continue
        y_v = y_slice[i][v]
        x_v = x_slice[v]
        w = weights[v]
        w_sum = 0.0
        for i_w in range(len(w)):
            w_sum += w[i_w]
        w = w / w_sum

        y_bar = 0.0
        x_bar = 0.0
        for i_w in range(len(w)):
            y_bar += w[i_w] * y_v[i_w]
            x_bar += w[i_w] * x_v[i_w]

        cov = 0.0
        var_x = 0.0
        for i_w in range(len(w)):
            dy = y_v[i_w] - y_bar
            dx = x_v[i_w] - x_bar
            cov += w[i_w] * dy * dx
            var_x += w[i_w] * dx * dx

        if var_x > 1e-12:
            beta_est = cov / var_x
            resid = (y_v - y_bar) - beta_est * (x_v - x_bar)
            resid_var = np.empty(len(resid), dtype=np.float64)
            resid_var[0] = resid[0] * resid[0]
            for j in range(1, len(resid)):
                resid_var[j] = lam * resid_var[j - 1] + (1.0 - lam) * resid[j] * resid[j]
            last = resid_var[-1]
            hsigma[i] = np.sqrt(last) if last > 0.0 else 0.0

    return hsigma


@njit(cache=True)
def _rolling_ewma_vol_numba(
    returns: np.ndarray, window: int, lam: float,
) -> np.ndarray:
    """Numba JIT: rolling EWMA volatility over a trailing window."""
    T = len(returns)
    vol = np.full(T, np.nan)
    if T < window:
        return vol

    for t in range(window - 1, T):
        r_slice = returns[t - window + 1 : t + 1]
        valid = ~np.isnan(r_slice)
        if valid.sum() < 20:
            continue
        r_v = r_slice[valid]
        n_v = len(r_v)
        var = np.empty(n_v, dtype=np.float64)
        var[0] = r_v[0] * r_v[0]
        for j in range(1, n_v):
            var[j] = lam * var[j - 1] + (1.0 - lam) * r_v[j] * r_v[j]
        last = var[-1]
        vol[t] = np.sqrt(last) if last > 0.0 else 0.0

    return vol


@njit(cache=True)
def _dastd_latest(
    ret_matrix: np.ndarray, window: int, half_life: int,
) -> np.ndarray:
    """Compute DASTD at latest date only for ALL stocks. Returns (N,) array."""
    N, T = ret_matrix.shape
    lam = 0.5 ** (1.0 / half_life)
    dastd = np.full(N, np.nan)
    if T < window:
        return dastd

    r_slice = ret_matrix[:, T - window:T]
    for i in range(N):
        r = r_slice[i]
        valid = ~np.isnan(r)
        if valid.sum() < 20:
            continue
        r_v = r[valid]
        n_v = len(r_v)
        var = np.empty(n_v, dtype=np.float64)
        var[0] = r_v[0] * r_v[0]
        for j in range(1, n_v):
            var[j] = lam * var[j - 1] + (1.0 - lam) * r_v[j] * r_v[j]
        last = var[-1]
        dastd[i] = np.sqrt(last) if last > 0.0 else 0.0

    return dastd


# ---------------------------------------------------------------------------
# 1. Size
# ---------------------------------------------------------------------------


def compute_size(df: pl.DataFrame) -> pl.DataFrame:
    """SIZE factor: ``ln(total_market_cap)``.

    Parameters
    ----------
    df : pl.DataFrame
        Must contain columns ``code`` and ``总市值``.

    Returns
    -------
    pl.DataFrame
        Same as *df* with a ``SIZE`` column added.
    """
    return df.with_columns(pl.col("总市值").log().alias("SIZE"))


# ---------------------------------------------------------------------------
# 2. Beta
# ---------------------------------------------------------------------------


def compute_beta(
    df: pl.DataFrame,
    market_returns: pl.DataFrame,
    window: int = 252,
    half_life: int = 63,
) -> pl.DataFrame:
    """BETA factor: EWMA-weighted time-series regression against market.

    Optimised: pivots returns to (N, T) numpy, uses Numba JIT batch compute.
    """
    ret_matrix, codes, dates = _pivot_returns(df)
    mkt_ret = _pivot_market_returns(market_returns, dates)

    beta_batch = _beta_batch(ret_matrix, mkt_ret, window, half_life)  # (N, T)

    # Build result DataFrame
    code_to_idx = {c: i for i, c in enumerate(codes)}
    date_to_col = {d: j for j, d in enumerate(dates)}

    def _lookup_beta(code_series, date_series):
        result = np.full(len(code_series), np.nan)
        for k in range(len(code_series)):
            ri = code_to_idx.get(code_series[k])
            cj = date_to_col.get(date_series[k])
            if ri is not None and cj is not None:
                result[k] = beta_batch[ri, cj]
        return result

    df_sorted = df.sort(["code", "date"])
    code_arr = df_sorted["code"].to_numpy()
    date_arr = df_sorted["date"].to_numpy()
    beta_vals = _lookup_beta(code_arr, date_arr)

    return df_sorted.with_columns(pl.Series("BETA", beta_vals, dtype=pl.Float64))


# ---------------------------------------------------------------------------
# 3. Momentum
# ---------------------------------------------------------------------------


@njit(cache=True)
def _rolling_rstr_numba(
    log_excess_ret: np.ndarray, total: int, skip: int, weights: np.ndarray,
) -> np.ndarray:
    """Numba JIT: RSTR computation for a single stock."""
    n = len(log_excess_ret)
    rstr = np.full(n, np.nan)
    if n < total:
        return rstr

    T = total - skip  # lookback period (e.g. 504)
    for t in range(total - 1, n):
        r_slice = log_excess_ret[t - total + 1 : t - skip + 1]
        valid = ~np.isnan(r_slice)
        if valid.sum() < T // 2:
            continue

        r_v = r_slice[valid]
        w = weights[valid]
        w_sum = 0.0
        for i_w in range(len(w)):
            w_sum += w[i_w]
        w = w / w_sum

        s = 0.0
        for i_w in range(len(w)):
            s += w[i_w] * r_v[i_w]
        rstr[t] = s

    return rstr


@njit(cache=True)
def _rstr_latest(
    log_excess_matrix: np.ndarray, total: int = 525, skip: int = 21,
    half_life: int = 126,
) -> np.ndarray:
    """Compute RSTR at latest date only for ALL stocks. Returns (N,) array."""
    N, T_len = log_excess_matrix.shape
    T_lookback = total - skip  # 504
    rstr = np.full(N, np.nan)
    if T_len < total:
        return rstr

    weights = np.empty(T_lookback, dtype=np.float64)
    delta = 0.5 ** (1.0 / half_life)
    for k in range(T_lookback):
        weights[k] = delta ** (T_lookback - 1 - k)

    # Only the last window
    r_slice = log_excess_matrix[:, T_len - total:T_len - skip]
    valid = ~np.isnan(r_slice)
    for i in range(N):
        v = valid[i]
        if v.sum() < T_lookback // 2:
            continue
        r_v = r_slice[i][v]
        w = weights[v]
        w_sum = 0.0
        for i_w in range(len(w)):
            w_sum += w[i_w]
        w = w / w_sum
        s = 0.0
        for i_w in range(len(w)):
            s += w[i_w] * r_v[i_w]
        rstr[i] = s

    return rstr


def compute_momentum(
    df: pl.DataFrame,
    market_returns: pl.DataFrame,
    T: int = 504,
    L: int = 21,
    half_life: int = 126,
) -> pl.DataFrame:
    """MOMENTUM factor (RSTR): EWMA-weighted excess log-return sum.

    Optimised: pivots returns to (N, T) numpy, uses Numba JIT batch compute.
    """
    ret_matrix, codes, dates = _pivot_returns(df)
    mkt_ret = _pivot_market_returns(market_returns, dates)

    # Log excess returns: ln(1+r) - ln(1+R)
    log_excess = np.log1p(ret_matrix) - np.log1p(mkt_ret[np.newaxis, :])  # (N, T)
    total = T + L  # 525

    rstr_batch = _rstr_batch(log_excess, total=total, skip=L, half_life=half_life)

    code_to_idx = {c: i for i, c in enumerate(codes)}
    date_to_col = {d: j for j, d in enumerate(dates)}
    df_sorted = df.sort(["code", "date"])
    code_arr = df_sorted["code"].to_numpy()
    date_arr = df_sorted["date"].to_numpy()
    rstr_vals = np.full(len(code_arr), np.nan)
    for k in range(len(code_arr)):
        ri = code_to_idx.get(code_arr[k])
        cj = date_to_col.get(date_arr[k])
        if ri is not None and cj is not None:
            rstr_vals[k] = rstr_batch[ri, cj]

    return df_sorted.with_columns(pl.Series("RSTR", rstr_vals, dtype=pl.Float64))


# ---------------------------------------------------------------------------
# 4. Residual Volatility (sub-descriptors + composite)
# ---------------------------------------------------------------------------


def compute_dastd(
    df: pl.DataFrame,
    window: int = 252,
    half_life: int = 42,
) -> pl.DataFrame:
    """DASTD: EWMA daily return volatility over trailing *window* days.

    Optimised: pivots returns to (N, T) numpy, uses Numba JIT batch compute.
    """
    ret_matrix, codes, dates = _pivot_returns(df)
    dastd_batch = _dastd_batch(ret_matrix, window, half_life)  # (N, T)

    code_to_idx = {c: i for i, c in enumerate(codes)}
    date_to_col = {d: j for j, d in enumerate(dates)}
    df_sorted = df.sort(["code", "date"])
    code_arr = df_sorted["code"].to_numpy()
    date_arr = df_sorted["date"].to_numpy()
    vals = np.full(len(code_arr), np.nan)
    for k in range(len(code_arr)):
        ri = code_to_idx.get(code_arr[k])
        cj = date_to_col.get(date_arr[k])
        if ri is not None and cj is not None:
            vals[k] = dastd_batch[ri, cj]

    return df_sorted.with_columns(pl.Series("DASTD", vals, dtype=pl.Float64))


def compute_cmra(
    df: pl.DataFrame,
    n_months: int = 12,
) -> pl.DataFrame:
    """CMRA: cumulative range of monthly cumulative log returns.

    Optimised: pivots returns to (N, T) numpy, processes all stocks via Numba.
    """
    ret_matrix, codes, dates = _pivot_returns(df)

    # Pre-compute (year, month) for each date index
    ym_pairs = []
    for d in dates:
        parts = d.split("-")
        ym_pairs.append((int(parts[0]), int(parts[1])))

    unique_ym = sorted(set(ym_pairs))
    ym_to_idx = {ym: i for i, ym in enumerate(unique_ym)}

    # Map each date to its year-month index
    date_ym_idx = np.array([ym_to_idx[ym] for ym in ym_pairs], dtype=np.int32)

    cmra_batch = _cmra_legacy(ret_matrix, date_ym_idx, len(unique_ym), n_months)

    code_to_idx = {c: i for i, c in enumerate(codes)}
    date_to_col = {d: j for j, d in enumerate(dates)}
    df_sorted = df.sort(["code", "date"])
    code_arr = df_sorted["code"].to_numpy()
    date_arr = df_sorted["date"].to_numpy()
    vals = np.full(len(code_arr), np.nan)
    for k in range(len(code_arr)):
        ri = code_to_idx.get(code_arr[k])
        cj = date_to_col.get(date_arr[k])
        if ri is not None and cj is not None:
            vals[k] = cmra_batch[ri, cj]

    return df_sorted.with_columns(pl.Series("CMRA", vals, dtype=pl.Float64))


@njit(cache=True)
def _cmra_latest(
    ret_matrix: np.ndarray, date_ym_idx: np.ndarray, n_ym: int, n_months: int,
) -> np.ndarray:
    """Compute CMRA at latest date only for ALL stocks. Returns (N,) array."""
    N, T = ret_matrix.shape
    cmra = np.full(N, np.nan)

    for i in range(N):
        monthly_logret = np.full(n_ym, np.nan)
        for ym in range(n_ym):
            mask = date_ym_idx == ym
            n_in_month = np.sum(mask)
            if n_in_month == 0:
                continue
            s = 0.0
            for t in range(T):
                if mask[t] and not np.isnan(ret_matrix[i, t]):
                    s += np.log1p(ret_matrix[i, t])
            monthly_logret[ym] = s

        current = date_ym_idx[-1]
        if current >= n_months - 1:
            start = current - n_months + 1
            vals = monthly_logret[start:current + 1]
            valid = vals[~np.isnan(vals)]
            if len(valid) >= n_months // 2:
                cumulative = np.cumsum(valid[::-1])
                cmra[i] = np.max(cumulative) - np.min(cumulative)

    return cmra


@njit(cache=True)
def _cmra_batch_point_in_time(
    ret_matrix: np.ndarray,
    date_ym_idx: np.ndarray,
    n_months: int,
) -> np.ndarray:
    """Compute daily CMRA panels without using later days in the same month."""
    N, T = ret_matrix.shape
    n_ym = int(date_ym_idx[-1]) + 1
    result = np.full((N, T), np.nan)
    for stock in range(N):
        monthly = np.zeros(n_ym)
        counts = np.zeros(n_ym, dtype=np.int64)
        for t in range(T):
            month = date_ym_idx[t]
            value = ret_matrix[stock, t]
            if np.isfinite(value):
                monthly[month] += np.log1p(value)
                counts[month] += 1
            if month < n_months - 1:
                continue
            cumulative = 0.0
            minimum = 0.0
            maximum = 0.0
            valid_months = 0
            for offset in range(n_months):
                current = month - offset
                if counts[current] > 0:
                    cumulative += monthly[current]
                    if cumulative < minimum:
                        minimum = cumulative
                    if cumulative > maximum:
                        maximum = cumulative
                    valid_months += 1
            if valid_months >= n_months // 2:
                result[stock, t] = maximum - minimum
    return result


def _beta_batch(ret_matrix, mkt_ret, window, half_life):
    """Legacy (N, T) BETA — used by compute_beta for backward compat."""
    N, T = ret_matrix.shape
    beta = np.full((N, T), np.nan)
    if T >= window:
        weights = np.empty(window, dtype=np.float64)
        delta = 0.5 ** (1.0 / half_life)
        for k in range(window):
            weights[k] = delta ** (window - 1 - k)
        for i in range(N):
            beta[i] = _rolling_beta_numba(ret_matrix[i], mkt_ret, window, weights)
    return beta


def _dastd_batch(ret_matrix, window, half_life):
    """Legacy (N, T) DASTD — used by compute_dastd for backward compat."""
    N, T = ret_matrix.shape
    lam = 0.5 ** (1.0 / half_life)
    dastd = np.full((N, T), np.nan)
    if T >= window:
        for i in range(N):
            dastd[i] = _rolling_ewma_vol_numba(ret_matrix[i], window, lam)
    return dastd


def _hsigma_batch(ret_matrix, mkt_ret, window, half_life):
    """Legacy (N, T) HSIGMA — used by compute_hsigma for backward compat."""
    N, T = ret_matrix.shape
    hsigma = np.full((N, T), np.nan)
    if T >= window:
        weights = np.empty(window, dtype=np.float64)
        delta = 0.5 ** (1.0 / half_life)
        for k in range(window):
            weights[k] = delta ** (window - 1 - k)
        for i in range(N):
            hsigma[i] = _rolling_hsigma_numba(ret_matrix[i], mkt_ret, window, half_life, weights)
    return hsigma


def _rstr_batch(log_excess_matrix, total=525, skip=21, half_life=126):
    """Legacy (N, T) RSTR — used by compute_momentum for backward compat."""
    N, T_len = log_excess_matrix.shape
    T_lookback = total - skip
    rstr = np.full((N, T_len), np.nan)
    weights = np.empty(T_lookback, dtype=np.float64)
    delta = 0.5 ** (1.0 / half_life)
    for k in range(T_lookback):
        weights[k] = delta ** (T_lookback - 1 - k)
    for i in range(N):
        rstr[i] = _rolling_rstr_numba(log_excess_matrix[i], total, skip, weights)
    return rstr


def _cmra_legacy(
    ret_matrix, date_ym_idx, n_ym, n_months,
) -> np.ndarray:
    """Full (N, T) CMRA — used by compute_cmra for backward compat tests."""
    N, T = ret_matrix.shape
    cmra = np.full((N, T), np.nan)
    for i in range(N):
        monthly_logret = np.full(n_ym, np.nan)
        for ym in range(n_ym):
            mask = date_ym_idx == ym
            n_in_month = np.sum(mask)
            if n_in_month == 0:
                continue
            s = 0.0
            for t in range(T):
                if mask[t] and not np.isnan(ret_matrix[i, t]):
                    s += np.log1p(ret_matrix[i, t])
            monthly_logret[ym] = s
        for t in range(T):
            current = date_ym_idx[t]
            if current < n_months - 1:
                continue
            start = current - n_months + 1
            vals = monthly_logret[start:current + 1]
            valid = vals[~np.isnan(vals)]
            if len(valid) >= n_months // 2:
                cumulative = np.cumsum(valid[::-1])
                cmra[i, t] = np.max(cumulative) - np.min(cumulative)
    return cmra


def _compute_cmra_series(
    returns: np.ndarray,
    dates: list[str],
    n_months: int = 12,
) -> np.ndarray:
    """Compute CMRA for each date using monthly bins."""
    T = len(returns)
    cmra = np.full(T, np.nan)
    if T < 20:
        return cmra

    # Build (year, month) keys for each row
    ym_pairs = []
    for d in dates:
        parts = d.split("-")
        ym_pairs.append((int(parts[0]), int(parts[1])))

    # Unique year-month keys in order
    unique_ym = sorted(set(ym_pairs))

    # Pre-compute monthly cumulative log returns
    monthly_ret = {}
    for ym in unique_ym:
        idx = [i for i, p in enumerate(ym_pairs) if p == ym]
        month_rets = returns[idx]
        valid = month_rets[~np.isnan(month_rets)]
        if len(valid) > 0:
            monthly_ret[ym] = np.sum(np.log1p(valid))
        else:
            monthly_ret[ym] = np.nan

    ym_list = sorted(monthly_ret.keys())

    for t in range(T):
        current_ym = ym_pairs[t]
        try:
            ci = ym_list.index(current_ym)
        except ValueError:
            continue

        if ci < n_months - 1:
            continue

        window_yms = ym_list[ci - n_months + 1 : ci + 1]
        monthly_vals = [monthly_ret[ym] for ym in window_yms]
        valid_vals = [v for v in monthly_vals if not np.isnan(v)]

        if len(valid_vals) >= n_months // 2:
            cumulative = np.cumsum(np.asarray(valid_vals)[::-1])
            cmra[t] = np.max(cumulative) - np.min(cumulative)

    return cmra


def compute_hsigma(
    df: pl.DataFrame,
    market_returns: pl.DataFrame,
    window: int = 252,
    half_life: int = 63,
) -> pl.DataFrame:
    """HSIGMA: residual volatility from the Beta regression.

    Optimised: pivots returns to (N, T) numpy, uses Numba JIT batch compute.
    """
    ret_matrix, codes, dates = _pivot_returns(df)
    mkt_ret = _pivot_market_returns(market_returns, dates)

    hsigma_batch = _hsigma_batch(ret_matrix, mkt_ret, window, half_life)

    code_to_idx = {c: i for i, c in enumerate(codes)}
    date_to_col = {d: j for j, d in enumerate(dates)}
    df_sorted = df.sort(["code", "date"])
    code_arr = df_sorted["code"].to_numpy()
    date_arr = df_sorted["date"].to_numpy()
    vals = np.full(len(code_arr), np.nan)
    for k in range(len(code_arr)):
        ri = code_to_idx.get(code_arr[k])
        cj = date_to_col.get(date_arr[k])
        if ri is not None and cj is not None:
            vals[k] = hsigma_batch[ri, cj]

    return df_sorted.with_columns(pl.Series("HSIGMA", vals, dtype=pl.Float64))


def compute_residual_volatility(
    df: pl.DataFrame,
    market_returns: pl.DataFrame,
    da_window: int = 252,
    da_hl: int = 42,
    hs_window: int = 252,
    hs_hl: int = 63,
) -> pl.DataFrame:
    """RESVOL factor: composite of DASTD, CMRA, HSIGMA.

    RESVOL = 0.74 * DASTD + 0.16 * CMRA + 0.10 * HSIGMA

    All three sub-descriptors are standardised to unit variance before
    combining (cross-sectional z-score at each date).  Standardisation uses
    the full cross-section available at that date.

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``code``, ``date``, ``daily_return``.
    market_returns : pl.DataFrame
        Market return series.
    da_window, da_hl : int
        Window and half-life for DASTD.
    hs_window, hs_hl : int
        Window and half-life for HSIGMA.

    Returns
    -------
    pl.DataFrame
        Same as *df* with ``DASTD``, ``CMRA``, ``HSIGMA``, and ``RESVOL``
        columns added.
    """
    dastd_df = compute_dastd(df, da_window, da_hl)
    cmra_df = compute_cmra(df)
    hsigma_df = compute_hsigma(df, market_returns, hs_window, hs_hl)

    # Combine all three sub-descriptors
    combined = (
        dastd_df.select(["code", "date", "DASTD"])
        .join(cmra_df.select(["code", "date", "CMRA"]), on=["code", "date"])
        .join(hsigma_df.select(["code", "date", "HSIGMA"]), on=["code", "date"])
    )

    def _zscore_series(s: pl.Series) -> pl.Series:
        arr = s.to_numpy()
        mean = np.nanmean(arr)
        std = np.nanstd(arr)
        if std > 1e-12:
            return pl.Series((arr - mean) / std)
        return pl.Series(np.zeros_like(arr))

    combined = combined.with_columns(
        pl.col("DASTD")
        .map_batches(_zscore_series, return_dtype=pl.Float64)
        .alias("_dastd_z"),
        pl.col("CMRA")
        .map_batches(_zscore_series, return_dtype=pl.Float64)
        .alias("_cmra_z"),
        pl.col("HSIGMA")
        .map_batches(_zscore_series, return_dtype=pl.Float64)
        .alias("_hsigma_z"),
    ).with_columns(
        (
            0.74 * pl.col("_dastd_z")
            + 0.16 * pl.col("_cmra_z")
            + 0.10 * pl.col("_hsigma_z")
        ).alias("RESVOL")
    ).drop("_dastd_z", "_cmra_z", "_hsigma_z")

    # Merge sub-descriptors and RESVOL back onto original df
    result = df.join(
        combined.select(["code", "date", "DASTD", "CMRA", "HSIGMA", "RESVOL"]),
        on=["code", "date"],
        how="left",
    )
    return result


# ---------------------------------------------------------------------------
# 5. Non-linear Size
# ---------------------------------------------------------------------------


def compute_nonlinear_size(df: pl.DataFrame) -> pl.DataFrame:
    """NLSIZE factor: ``(SIZE)^3`` (raw cubic of log market cap).

    The raw cubic will be standardised and orthogonalised to Size in Task 5.

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``code`` and ``总市值``.

    Returns
    -------
    pl.DataFrame
        Same as *df* with an ``NLSIZE`` column added.
    """
    with_size = compute_size(df)
    return with_size.with_columns(
        (pl.col("SIZE") ** 3).alias("NLSIZE")
    )


# ---------------------------------------------------------------------------
# 6. Book-to-Price
# ---------------------------------------------------------------------------


def compute_book_to_price(
    df: pl.DataFrame,
    fundamental_df: pl.DataFrame,
) -> pl.DataFrame:
    """BTOP factor: book_value / total_market_cap.

    Book value = 股东权益 (shareholders' equity) from the balance sheet.

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``code``, ``总市值``.
    fundamental_df : pl.DataFrame
        Must contain ``code`` and ``股东权益``.

    Returns
    -------
    pl.DataFrame
        Same as *df* with a ``BTOP`` column added.
    """
    fund = fundamental_df.select(["code", "股东权益"])
    temp = df.join(fund, on="code", how="left")
    return temp.with_columns(
        (pl.col("股东权益") / pl.col("总市值")).alias("BTOP")
    ).drop("股东权益")


# ---------------------------------------------------------------------------
# 7. Earnings Yield (simplified)
# ---------------------------------------------------------------------------


def compute_earnings_yield(
    df: pl.DataFrame,
    fundamental_df: pl.DataFrame,
) -> pl.DataFrame:
    """EarningsYield factor: 0.60 * CETOP + 0.40 * ETOP.

    CETOP = operating_cashflow / total_market_cap
    ETOP  = net_income / total_market_cap

    Simplified from CNE5 (no EPFWD since baostock has no analyst forecasts).

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``code``, ``总市值``.
    fundamental_df : pl.DataFrame
        Must contain ``code``, ``净利润``, ``经营活动现金流``.

    Returns
    -------
    pl.DataFrame
        Same as *df* with an ``EarningsYield`` column added.
    """
    fund = fundamental_df.select(["code", "净利润", "经营活动现金流"])
    temp = df.join(fund, on="code", how="left")
    return temp.with_columns(
        (
            0.60 * (pl.col("经营活动现金流") / pl.col("总市值"))
            + 0.40 * (pl.col("净利润") / pl.col("总市值"))
        ).alias("EarningsYield")
    ).drop("净利润", "经营活动现金流")


# ---------------------------------------------------------------------------
# 8. Growth (simplified)
# ---------------------------------------------------------------------------


def compute_growth(fundamental_df: pl.DataFrame) -> pl.DataFrame:
    """GROWTH factor using CNE5 historical descriptor weights.

    Without analyst-forecast descriptors, renormalize SGRO/EGRO from the
    published 0.47/0.24 weights to 0.47/0.71 and 0.24/0.71.

    SGRO: Sales growth -- slope of revenue regressed on time / mean(revenue)
    EGRO: Earnings growth -- slope of net income regressed on time / mean(net income)

    Uses annual data (5 years required).  Returns NaN for stocks with
    fewer than 5 years of data.

    Parameters
    ----------
    fundamental_df : pl.DataFrame
        Must contain ``code``, ``year``, ``营收``, ``净利润``.
        Should have multiple rows per stock (one per year).

    Returns
    -------
    pl.DataFrame
        DataFrame with columns ``code`` and ``GROWTH`` (one row per stock).
    """
    results = []
    for code in fundamental_df["code"].unique():
        stock = fundamental_df.filter(pl.col("code") == code).sort("year")
        revenue = stock["营收"].to_numpy()
        net_income = stock["净利润"].to_numpy()

        if len(revenue) < 5:
            results.append(
                pl.DataFrame({"code": [code], "GROWTH": [np.nan]})
            )
            continue

        # SGRO: slope / mean of revenue
        x = np.arange(len(revenue))
        rev_slope = np.polyfit(x, revenue, 1)[0]
        sgro = rev_slope / np.mean(revenue)

        # EGRO: slope / mean of net income
        ni_slope = np.polyfit(x, net_income, 1)[0]
        egro = ni_slope / np.mean(net_income)

        growth = (0.47 / 0.71) * sgro + (0.24 / 0.71) * egro
        results.append(pl.DataFrame({"code": [code], "GROWTH": [growth]}))

    if not results:
        return pl.DataFrame(
            {"code": [], "GROWTH": []},
            schema={"code": pl.Utf8, "GROWTH": pl.Float64},
        )
    return pl.concat(results)


# ---------------------------------------------------------------------------
# 9. Leverage
# ---------------------------------------------------------------------------


def compute_leverage(
    df: pl.DataFrame,
    fundamental_df: pl.DataFrame,
) -> pl.DataFrame:
    """LEVERAGE factor: 0.38 * MLEV + 0.35 * DTOA + 0.27 * BLEV.

    MLEV = (total_market_cap + preferred_stock + long_term_debt) / total_market_cap
    DTOA = total_liabilities / total_assets
    BLEV = (shareholders_equity + preferred_stock + long_term_debt) / shareholders_equity

    Preferred stock is set to 0 if missing.

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``code``, ``总市值``.
    fundamental_df : pl.DataFrame
        Must contain ``code``, ``股东权益``, ``总资产``, ``总负债``, ``长期借款``.

    Returns
    -------
    pl.DataFrame
        Same as *df* with a ``LEVERAGE`` column added.
    """
    fund = fundamental_df.select(
        ["code", "股东权益", "总资产", "总负债", "长期借款"]
    )
    temp = df.join(fund, on="code", how="left")

    return (
        temp.with_columns(
            ((pl.col("总市值") + pl.col("长期借款")) / pl.col("总市值")).alias("_mlev"),
            (pl.col("总负债") / pl.col("总资产")).alias("_dtoa"),
            ((pl.col("股东权益") + pl.col("长期借款")) / pl.col("股东权益")).alias("_blev"),
        )
        .with_columns(
            (
                0.38 * pl.col("_mlev")
                + 0.35 * pl.col("_dtoa")
                + 0.27 * pl.col("_blev")
            ).alias("LEVERAGE")
        )
        .drop("_mlev", "_dtoa", "_blev", "股东权益", "总资产", "总负债", "长期借款")
    )


# ---------------------------------------------------------------------------
# 10. Liquidity
# ---------------------------------------------------------------------------


def compute_liquidity(df: pl.DataFrame) -> pl.DataFrame:
    """LIQUIDITY factor: 0.35 * STOM + 0.35 * STOQ + 0.30 * STOA.

    STOM: ln(sum of daily turnover over 21 days)
    STOQ: ln(average of 3 monthly STOM values)
    STOA: ln(average of 12 monthly STOM values)

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``code`` and ``date``, plus either ``volume`` and
        ``total_shares`` or a precomputed ``turn`` ratio.

    Returns
    -------
    pl.DataFrame
        Same as *df* with a ``LIQUIDITY`` column added.
    """
    result_parts = []
    for code in df["code"].unique():
        stock = df.filter(pl.col("code") == code).sort("date")
        if {"volume", "total_shares"}.issubset(stock.columns):
            volume = stock["volume"].to_numpy()
            shares = stock["total_shares"].to_numpy()
            turn = np.divide(
                volume,
                shares,
                out=np.full(len(stock), np.nan, dtype=np.float64),
                where=np.isfinite(shares) & (shares > 0),
            )
        elif "turn" in stock.columns:
            turn = stock["turn"].to_numpy()
        else:
            raise ValueError(
                "liquidity requires volume/total_shares or a turn column"
            )
        dates = stock["date"].to_list()
        liquidity = _compute_liquidity_series(turn, dates)
        result_parts.append(
            stock.with_columns(pl.Series("LIQUIDITY", liquidity, dtype=pl.Float64))
        )
    return pl.concat(result_parts)


def _compute_liquidity_series(turn: np.ndarray, dates: list[str]) -> np.ndarray:
    """Compute LIQUIDITY for each date."""
    T = len(turn)
    liq = np.full(T, np.nan)

    ym_pairs = []
    for d in dates:
        parts = d.split("-")
        ym_pairs.append((int(parts[0]), int(parts[1])))

    unique_ym = sorted(set(ym_pairs))
    ym_to_idx = {ym: i for i, ym in enumerate(unique_ym)}
    n_months = len(unique_ym)

    monthly_turn_sum = np.zeros(n_months)
    monthly_count = np.zeros(n_months)
    for d_idx, ym in enumerate(ym_pairs):
        mi = ym_to_idx[ym]
        if not np.isnan(turn[d_idx]):
            monthly_turn_sum[mi] += turn[d_idx]
            monthly_count[mi] += 1.0

    monthly_avg_turn = np.where(
        monthly_count > 0, monthly_turn_sum / monthly_count, 0.0
    )

    # STOM: rolling 21-day sum of turnover, log-transformed
    stom = np.full(T, np.nan)
    for t in range(20, T):
        s = np.nansum(turn[t - 20 : t + 1])
        if s > 1e-12:
            stom[t] = np.log(s)

    for t in range(T):
        current_ym = ym_pairs[t]
        ci = ym_to_idx[current_ym]

        stoq = np.nan
        if ci >= 2:
            three_month_avg = np.mean(monthly_avg_turn[ci - 2 : ci + 1])
            if three_month_avg > 1e-12:
                stoq = np.log(three_month_avg * 21)

        stoa = np.nan
        if ci >= 11:
            twelve_month_avg = np.mean(monthly_avg_turn[ci - 11 : ci + 1])
            if twelve_month_avg > 1e-12:
                stoa = np.log(twelve_month_avg * 21)

        stom_val = stom[t] if not np.isnan(stom[t]) else np.nan

        if not (np.isnan(stom_val) and np.isnan(stoq) and np.isnan(stoa)):
            w_stom = 0.35 if not np.isnan(stom_val) else 0.0
            w_stoq = 0.35 if not np.isnan(stoq) else 0.0
            w_stoa = 0.30 if not np.isnan(stoa) else 0.0
            w_total = w_stom + w_stoq + w_stoa
            if w_total > 0:
                weighted_sum = 0.0
                if w_stom > 0:
                    weighted_sum += w_stom * stom_val
                if w_stoq > 0:
                    weighted_sum += w_stoq * stoq
                if w_stoa > 0:
                    weighted_sum += w_stoa * stoa
                liq[t] = weighted_sum / w_total

    return liq


@njit(cache=True)
def _liquidity_batch_point_in_time(
    turnover: np.ndarray,
    date_ym_idx: np.ndarray,
) -> np.ndarray:
    """Compute daily Liquidity panels without using future monthly turnover."""
    N, T = turnover.shape
    n_ym = int(date_ym_idx[-1]) + 1
    result = np.full((N, T), np.nan)
    for stock in range(N):
        monthly_sum = np.zeros(n_ym)
        monthly_count = np.zeros(n_ym, dtype=np.int64)
        for t in range(T):
            month = date_ym_idx[t]
            value = turnover[stock, t]
            if np.isfinite(value):
                monthly_sum[month] += value
                monthly_count[month] += 1
            stom = np.nan
            if t >= 20:
                total = 0.0
                valid_days = 0
                for day in range(t - 20, t + 1):
                    daily = turnover[stock, day]
                    if np.isfinite(daily):
                        total += daily
                        valid_days += 1
                if valid_days > 0 and total > 1e-12:
                    stom = np.log(total)
            stoq = np.nan
            if month >= 2:
                average = 0.0
                valid_months = 0
                for current in range(month - 2, month + 1):
                    if monthly_count[current] > 0:
                        average += monthly_sum[current] / monthly_count[current]
                        valid_months += 1
                if valid_months > 0:
                    average /= valid_months
                    if average > 1e-12:
                        stoq = np.log(average * 21.0)
            stoa = np.nan
            if month >= 11:
                average = 0.0
                valid_months = 0
                for current in range(month - 11, month + 1):
                    if monthly_count[current] > 0:
                        average += monthly_sum[current] / monthly_count[current]
                        valid_months += 1
                if valid_months > 0:
                    average /= valid_months
                    if average > 1e-12:
                        stoa = np.log(average * 21.0)
            weighted = 0.0
            weight = 0.0
            if np.isfinite(stom):
                weighted += 0.35 * stom; weight += 0.35
            if np.isfinite(stoq):
                weighted += 0.35 * stoq; weight += 0.35
            if np.isfinite(stoa):
                weighted += 0.30 * stoa; weight += 0.30
            if weight > 0:
                result[stock, t] = weighted / weight
    return result


@njit(cache=True)
def _amihud_liquidity_batch_point_in_time(
    returns: np.ndarray,
    amounts: np.ndarray,
) -> np.ndarray:
    """Compute trailing amount-based liquidity without future observations."""
    n_stocks, n_dates = returns.shape
    result = np.full((n_stocks, n_dates), np.nan)
    horizons = (21, 63, 252)
    weights = (0.35, 0.35, 0.30)
    for stock in range(n_stocks):
        for date_index in range(n_dates):
            combined = 0.0
            used_weight = 0.0
            for horizon_index in range(3):
                horizon = horizons[horizon_index]
                start = max(0, date_index - horizon + 1)
                values = np.empty(horizon)
                count = 0
                for day in range(start, date_index + 1):
                    daily_return = returns[stock, day]
                    amount = amounts[stock, day]
                    if (
                        np.isfinite(daily_return)
                        and np.isfinite(amount)
                        and amount > 0.0
                    ):
                        values[count] = abs(daily_return) / amount
                        count += 1
                if count >= min(10, horizon):
                    weight = weights[horizon_index]
                    liquidity = -np.log(np.median(values[:count]) + 1e-18)
                    combined += weight * liquidity
                    used_weight += weight
            if used_weight > 0.0:
                result[stock, date_index] = combined / used_weight
    return result


# ---------------------------------------------------------------------------
# Industry exposures
# ---------------------------------------------------------------------------


def compute_industry_exposures(
    price_df: pl.DataFrame,
    industry_df: pl.DataFrame,
) -> pl.DataFrame:
    """Create Shenwan industry dummy variables.

    Each stock is assigned to exactly one industry (single-industry allocation
    per CNE5).  The industry identifier is taken from the ``industry`` column
    of *industry_df*.  All unique industries present in *industry_df* produce
    a column, even if no stock in *price_df* belongs to that industry.

    Parameters
    ----------
    price_df : pl.DataFrame
        Daily price data; used solely to discover the current stock universe
        (latest date).  Must contain ``code`` and ``date``.
    industry_df : pl.DataFrame
        Industry classification.  Must contain ``code`` and ``industry``.

    Returns
    -------
    pl.DataFrame
        Columns: ``code``, ``Industry_<name1>``, ``Industry_<name2>``, ...
    """
    latest_date = price_df["date"].max()
    latest_stocks = (
        price_df.filter(pl.col("date") == latest_date)
        .select("code")
        .unique()
    )

    stock_industry = latest_stocks.join(
        industry_df.select(["code", "industry"]),
        on="code",
        how="left",
    )

    # All unique industries present in the classification data
    industry_names = sorted(
        industry_df["industry"].drop_nulls().unique().to_list()
    )

    result = stock_industry.select("code", "industry")
    for name in industry_names:
        result = result.with_columns(
            pl.when(pl.col("industry") == name)
            .then(pl.lit(1.0))
            .otherwise(pl.lit(0.0))
            .alias(f"Industry_{name}")
        )

    return result.drop("industry")


# ---------------------------------------------------------------------------
# Orthogonalization helper
# ---------------------------------------------------------------------------


def orthogonalize(
    target: np.ndarray,
    references: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Orthogonalize *target* against *references* using WLS regression.

    Returns the residuals of the weighted least-squares regression of
    *target* on *references* (with intercept).  After orthogonalization,
    regressing the result on *references* yields near-zero coefficients.

    Parameters
    ----------
    target : np.ndarray
        (N,) factor vector to orthogonalize.
    references : np.ndarray
        (N, K) array of reference factors to regress against.
    weights : np.ndarray
        (N,) positive regression weights (e.g. market cap).

    Returns
    -------
    np.ndarray
        (N,) residual vector; NaN where data are insufficient.
    """
    target = np.asarray(target, dtype=np.float64)
    references = np.asarray(references, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    if references.ndim == 1:
        references = references.reshape(-1, 1)

    # Identify valid observations
    valid = (
        ~np.isnan(target)
        & ~np.any(np.isnan(references), axis=1)
        & (weights > 0)
        & np.isfinite(weights)
    )

    N = len(target)
    residual = np.full(N, np.nan)
    n_valid = valid.sum()
    n_params = references.shape[1] + 1  # +1 for the intercept

    if n_valid < n_params + 1:
        return residual

    y = target[valid]
    X = np.column_stack([np.ones(n_valid), references[valid]])
    w = weights[valid]

    # WLS via sqrt-weight transform: (sqrt(W) @ X) @ beta = sqrt(W) @ y
    sqrt_w = np.sqrt(w)
    X_w = X * sqrt_w[:, None]
    y_w = y * sqrt_w

    try:
        beta, *_ = np.linalg.lstsq(X_w, y_w, rcond=None)
        residual[valid] = y - X @ beta
    except np.linalg.LinAlgError:
        pass

    return residual


# ---------------------------------------------------------------------------
# Internal: compute market returns
# ---------------------------------------------------------------------------


def _compute_market_returns(price_df: pl.DataFrame) -> pl.DataFrame:
    """Cap-weighted market return from *price_df*.

    Returns a DataFrame with columns ``date``, ``market_return``.
    """
    valid = (
        pl.col("daily_return").is_finite()
        & pl.col("总市值").is_finite()
        & (pl.col("总市值") > 0)
    )
    return (
        price_df.group_by("date")
        .agg(
            pl.when(valid)
            .then(pl.col("daily_return") * pl.col("总市值"))
            .otherwise(0.0)
            .sum()
            .alias("_ws"),
            pl.when(valid)
            .then(pl.col("总市值"))
            .otherwise(0.0)
            .sum()
            .alias("_ms"),
        )
        .with_columns((pl.col("_ws") / pl.col("_ms")).alias("market_return"))
        .select("date", "market_return")
        .sort("date")
    )


def build_industry_dummy_matrix(
    codes: list[str], industry_df: pl.DataFrame,
) -> np.ndarray:
    """Build industry dummies in the public CNE5 factor-name order."""
    from covariance_engine.pipeline import INDUSTRY_FACTOR_NAMES

    observed = set(industry_df["industry"].unique().to_list())
    expected = set(INDUSTRY_FACTOR_NAMES)
    if not observed.issubset(expected):
        raise ValueError(
            "industry universe does not match the 31 public factors; "
            f"extra={sorted(observed - expected)}"
        )
    industry_by_code = dict(zip(
        industry_df["code"].to_list(), industry_df["industry"].to_list()
    ))
    column_by_name = {
        name: index for index, name in enumerate(INDUSTRY_FACTOR_NAMES)
    }
    matrix = np.zeros((len(codes), len(INDUSTRY_FACTOR_NAMES)), dtype=float)
    for row, code in enumerate(codes):
        name = industry_by_code.get(code)
        if name is not None:
            matrix[row, column_by_name[name]] = 1.0
    return matrix


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

# Order of the 10 style factors in the output matrix
_STYLE_FACTOR_NAMES: list[str] = [
    "SIZE",
    "BETA",
    "RSTR",
    "RESVOL",
    "NLSIZE",
    "BTOP",
    "EarningsYield",
    "GROWTH",
    "LEVERAGE",
    "LIQUIDITY",
]


def finalize_style_exposures(
    X: np.ndarray,
    market_caps: np.ndarray,
    first_style: int,
) -> np.ndarray:
    """Winsorize and enforce final CNE5 cross-sectional normalization."""
    result = np.asarray(X, dtype=np.float64).copy()
    caps = np.asarray(market_caps, dtype=np.float64)
    valid_caps = np.isfinite(caps) & (caps > 0)

    for k in range(first_style, result.shape[1]):
        col = result[:, k]
        valid = np.isfinite(col) & valid_caps
        if valid.sum() < 2:
            result[:, k] = 0.0
            continue

        def _normalize(values: np.ndarray) -> np.ndarray:
            normalized = values.copy()
            weighted_mean = np.average(values[valid], weights=caps[valid])
            normalized[valid] = values[valid] - weighted_mean
            ew_std = np.std(normalized[valid])
            if ew_std <= 1e-12:
                return np.zeros_like(values)
            normalized[valid] /= ew_std
            normalized[~valid] = np.nan
            return normalized

        col = _normalize(col)
        col[valid] = winsorize_by_std(col[valid], n_std=3.0)
        result[:, k] = _normalize(col)

    return result


def _compute_growth_from_history(
    history: pl.DataFrame,
    codes: list[str],
    exposure_date: str,
) -> np.ndarray:
    """Compute five-year historical Growth using only reports available then."""
    result = np.full(len(codes), np.nan, dtype=np.float64)
    available = history.filter(pl.col("available_date") <= exposure_date)
    for index, code in enumerate(codes):
        stock = available.filter(pl.col("code") == code).sort("year").tail(5)
        if len(stock) < 5:
            continue
        revenue = stock["revenue"].to_numpy().astype(float)
        earnings = stock["net_income"].to_numpy().astype(float)
        if not (np.isfinite(revenue).all() and np.isfinite(earnings).all()):
            continue
        x = np.arange(5, dtype=float)
        revenue_mean = np.mean(revenue)
        earnings_mean = np.mean(earnings)
        if abs(revenue_mean) <= 1e-12 or abs(earnings_mean) <= 1e-12:
            continue
        sgro = np.polyfit(x, revenue, 1)[0] / revenue_mean
        egro = np.polyfit(x, earnings, 1)[0] / earnings_mean
        result[index] = (0.47 / 0.71) * sgro + (0.24 / 0.71) * egro
    return result


def _compute_liquidity_latest(
    price_df: pl.DataFrame,
    total_shares: pl.DataFrame,
    codes: list[str],
    exposure_date: str,
) -> np.ndarray:
    """Compute latest Liquidity with point-in-time total-share observations."""
    result = np.full(len(codes), np.nan, dtype=np.float64)
    dated_shares = "date" in total_shares.columns
    for index, code in enumerate(codes):
        stock = price_df.filter(
            (pl.col("code") == code) & (pl.col("date") <= exposure_date)
        ).sort("date")
        share_rows = total_shares.filter(pl.col("code") == code)
        if stock.is_empty() or share_rows.is_empty():
            continue
        dates = stock["date"].to_list()
        if dated_shares:
            share_rows = share_rows.filter(pl.col("date") <= exposure_date).sort("date")
            if share_rows.is_empty():
                continue
            share_dates = np.asarray(share_rows["date"].to_list())
            share_values = share_rows["total_shares"].to_numpy().astype(float)
            positions = np.searchsorted(share_dates, np.asarray(dates), side="right") - 1
            shares = np.full(len(dates), np.nan, dtype=float)
            valid = positions >= 0
            shares[valid] = share_values[positions[valid]]
        else:
            shares = np.full(len(dates), float(share_rows["total_shares"][-1]))
        volume = stock["volume"].to_numpy().astype(float)
        turnover = np.divide(
            volume, shares, out=np.full(len(dates), np.nan),
            where=np.isfinite(shares) & (shares > 0),
        )
        series = _compute_liquidity_series(turnover, dates)
        if series.size:
            result[index] = series[-1]
    return result


def compute_exposures(
    price_df: pl.DataFrame,
    fundamental_df: pl.DataFrame,
    industry_df: pl.DataFrame,
    market_returns: pl.DataFrame | None = None,
    config_path: str | None = None,
    stock_codes: list[str] | None = None,
    fundamental_history: pl.DataFrame | None = None,
    total_shares: pl.DataFrame | None = None,
    exposure_date: str | None = None,
    _return_quality: bool = False,
) -> np.ndarray:
    """Compute the full (N, 42) exposure matrix.

    Optimised: pivots returns once, computes all style factors via Numba
    batch functions directly on (N, T) numpy matrix, assembles (N, 42)
    without intermediate Polars conversions.
    """
    # ---- pre-compute shared data -----------------------------------------
    if market_returns is None:
        market_returns = _compute_market_returns(price_df)

    ret_matrix, codes, dates = _pivot_returns(price_df)          # (N, T)
    if stock_codes is not None:
        if len(stock_codes) != len(codes) or set(stock_codes) != set(codes):
            raise ValueError("stock_codes must match the price-data universe")
        code_index = {code: i for i, code in enumerate(codes)}
        ret_matrix = ret_matrix[[code_index[code] for code in stock_codes], :]
        codes = list(stock_codes)
    mkt_ret = _pivot_market_returns(market_returns, dates)       # (T,)
    N, T = ret_matrix.shape

    # Date indices
    date_to_idx = {d: j for j, d in enumerate(dates)}
    code_to_idx = {c: i for i, c in enumerate(codes)}

    latest_date = price_df["date"].max()
    t_latest = date_to_idx[latest_date]

    # Market cap at latest date
    mcap_df = (
        price_df.filter(pl.col("date") == latest_date)
        .select("code", "总市值")
        .unique(subset=["code"])
    )
    mcap_map = dict(zip(mcap_df["code"].to_list(), mcap_df["总市值"].to_list()))
    mcap = np.array([mcap_map.get(c, np.nan) for c in codes], dtype=np.float64)
    log_mcap = np.log(np.maximum(mcap, 1.0))

    # ---- style factors (parallel via threads — Numba releases GIL) ------
    # RSTR: excess log-return over risk-free rate (rf≈0.008%/day ≈ 0, so ln(1+r_ft)→0)
    log_excess = np.log1p(ret_matrix)

    with ThreadPoolExecutor(max_workers=4) as ex:
        f_beta = ex.submit(_beta_latest, ret_matrix, mkt_ret, 252, 63)
        f_rstr = ex.submit(_rstr_latest, log_excess, 525, 21, 126)
        f_dastd = ex.submit(_dastd_latest, ret_matrix, 252, 42)
        f_hsigma = ex.submit(_hsigma_latest, ret_matrix, mkt_ret, 252, 63)
        beta = f_beta.result()
        rstr = f_rstr.result()
        dastd = f_dastd.result()
        hsigma = f_hsigma.result()

    # CMRA needs year-month mapping
    ym_pairs = [(int(d[:4]), int(d[5:7])) for d in dates]
    unique_ym = sorted(set(ym_pairs))
    ym_to_idx_map = {ym: i for i, ym in enumerate(unique_ym)}
    date_ym_idx_arr = np.array([ym_to_idx_map[ym] for ym in ym_pairs], dtype=np.int32)
    cmra = _cmra_latest(ret_matrix, date_ym_idx_arr, len(unique_ym), 12)

    # Z-score each sub-descriptor cross-sectionally
    def _zscore(arr):
        mu = np.nanmean(arr)
        sd = np.nanstd(arr)
        if sd > 1e-12:
            return (arr - mu) / sd
        return np.zeros_like(arr)

    da = _zscore(dastd)
    cm = _zscore(cmra)
    hs = _zscore(hsigma)
    resvol = 0.74 * da + 0.16 * cm + 0.10 * hs

    # SIZE and NLSIZE
    # NLSIZE per CNE5: cube of *standardised* Size (cap-weighted mean 0, ew std 1)
    size = log_mcap.copy()
    cap_w = mcap / np.nansum(mcap)
    w_mean = np.nansum(cap_w * size)
    ew_std = np.nanstd(size - w_mean)
    nlsize = ((size - w_mean) / ew_std) ** 3 if ew_std > 1e-12 else np.zeros_like(size)

    # BTOP, Earnings Yield, Leverage — from real fundamental data
    fund_map = {}
    for row in fundamental_df.iter_rows(named=True):
        fund_map[row["code"]] = row

    btop = np.full(N, np.nan)
    cetop = np.full(N, np.nan)   # cash earnings to price
    etop = np.full(N, np.nan)    # earnings to price
    dtoa_arr = np.full(N, np.nan)
    mlev_arr = np.full(N, np.nan)
    blev_arr = np.full(N, np.nan)

    for i, code in enumerate(codes):
        f = fund_map.get(code)
        if f is None:
            continue
        eq = f.get("股东权益", np.nan)
        ni = f.get("净利润", np.nan)
        ta = f.get("总资产", np.nan)
        td = f.get("总负债", np.nan)
        ld = f.get("长期借款", np.nan)
        cf = f.get("经营活动现金流", np.nan)

        m = mcap[i]
        if np.isfinite(m) and m > 0:
            # BTOP = latest book value / market cap
            if np.isfinite(eq) and eq > 0:
                btop[i] = eq / m
            # CETOP = trailing 12-month operating cash flow / market cap
            #     Using latest period as proxy (no trailing 12-month available)
            if np.isfinite(cf):
                cetop[i] = cf / m
            # ETOP = trailing 12-month net profit / market cap
            #     Using latest period as proxy
            if np.isfinite(ni):
                etop[i] = ni / m

        if np.isfinite(ta) and ta > 0:
            # DTOA = total liabilities / total assets
            if np.isfinite(td):
                dtoa_arr[i] = td / ta
            # MLEV = (market cap + preferred_stock + long-term debt) / market cap
            if np.isfinite(m) and m > 0:
                ld_i = ld if np.isfinite(ld) else 0.0
                mlev_arr[i] = (m + ld_i) / m
            # BLEV = (equity + preferred_stock + long-term debt) / equity
            if np.isfinite(eq) and eq > 0:
                ld_i = ld if np.isfinite(ld) else 0.0
                blev_arr[i] = (eq + ld_i) / eq

    # Earnings Yield = 0.60 * CETOP + 0.40 * ETOP  (CNE5 simplified)
    ey = np.where(
        np.isfinite(cetop) & np.isfinite(etop),
        0.60 * cetop + 0.40 * etop,
        np.where(np.isfinite(etop), etop, cetop),  # fallback to whichever exists
    )

    # Leverage = 0.38 * MLEV + 0.35 * DTOA + 0.27 * BLEV
    leverage = np.full(N, np.nan)
    for i in range(N):
        comps = []
        wts = []
        if np.isfinite(mlev_arr[i]):
            comps.append(mlev_arr[i]); wts.append(0.38)
        if np.isfinite(dtoa_arr[i]):
            comps.append(dtoa_arr[i]); wts.append(0.35)
        if np.isfinite(blev_arr[i]):
            comps.append(blev_arr[i]); wts.append(0.27)
        if comps:
            w = np.array(wts) / sum(wts)
            leverage[i] = sum(c * w for c, w in zip(comps, w))

    # GROWTH — requires multi-year revenue/profit growth (not available from
    # single-period AKShare abstract, would need 5 years of annual data)
    growth = np.full(N, np.nan)
    if fundamental_history is not None and exposure_date is not None:
        growth = _compute_growth_from_history(
            fundamental_history, codes, exposure_date
        )

    # LIQUIDITY — requires daily turnover data (not available from Sina K-line,
    # would need SH/SZ exchange turnover data)
    liquidity = np.full(N, np.nan)
    if total_shares is not None and exposure_date is not None:
        liquidity = _compute_liquidity_latest(
            price_df, total_shares, codes, exposure_date
        )

    # ---- industry dummies -----------------------------------------------
    from covariance_engine.pipeline import INDUSTRY_FACTOR_NAMES
    ind_list = list(INDUSTRY_FACTOR_NAMES)
    ind_dummies = build_industry_dummy_matrix(codes, industry_df)

    growth_source = np.full(N, "unavailable", dtype=object)
    liquidity_source = np.full(N, "unavailable", dtype=object)
    quality_rows = []
    if exposure_date is not None:
        from covariance_engine.exposure_history import (
            coverage_status,
            impute_factor,
            size_buckets,
        )

        ind_code_map = dict(zip(
            industry_df["code"].to_list(), industry_df["industry"].to_list(),
        ))
        industries = np.array(
            [ind_code_map.get(code, "UNKNOWN") for code in codes], dtype=object
        )
        buckets = size_buckets(mcap)
        for factor_name, raw_values in (
            ("Growth", growth), ("Liquidity", liquidity),
        ):
            raw_mask = np.isfinite(raw_values)
            raw_coverage = float(np.mean(raw_mask)) if N else 0.0
            filled, sources = impute_factor(raw_values, industries, buckets)
            if factor_name == "Growth":
                growth = filled
                growth_source = sources
                growth_source[growth_source == "raw"] = "level_fallback"
            else:
                liquidity = filled
                liquidity_source = sources
                if total_shares is not None and "date" not in total_shares.columns:
                    liquidity_source[liquidity_source == "raw"] = "estimated_shares"
            quality_rows.append({
                "date": exposure_date,
                "factor": factor_name,
                "raw_coverage": raw_coverage,
                "imputation_rate": 1.0 - raw_coverage,
                "status": coverage_status(raw_coverage),
            })

    # ---- assemble (N, 42) -----------------------------------------------
    # Column order: Country + 31 Industry + 10 Style
    country = np.ones(N, dtype=np.float64)
    style_cols = np.column_stack([
        size, beta, rstr, resvol, nlsize, btop, ey, growth, leverage, liquidity,
    ])

    X = np.column_stack([country, ind_dummies, style_cols])  # (N, 42)
    n_ind = len(ind_list)

    # ---- standardise + orthogonalise + winsorize -------------------------
    cap_weights = np.where(
        np.isfinite(mcap) & (mcap > 0), mcap, 0.0,
    )
    regression_weights = cap_weights
    w_sum = np.nansum(cap_weights)

    K = X.shape[1]
    X_std = np.empty_like(X)
    for k in range(K):
        if k <= n_ind:
            # Country remains 1 and industries remain one-hot.  Their return
            # identification is handled by the cap-weighted industry constraint.
            X_std[:, k] = X[:, k]
            continue
        col = X[:, k]
        w_mean = np.nansum(cap_weights * col) / w_sum if w_sum > 0 else 0.0
        centered = col - w_mean
        ew_std = np.nanstd(centered)
        if ew_std > 1e-12:
            X_std[:, k] = centered / ew_std
        else:
            X_std[:, k] = np.zeros_like(centered)

    # 8. Orthogonalise -----------------------------------------------------
    # Column indices:
    #   0            = Country
    #   1..n_ind     = Industries
    #   n_ind+1      = SIZE
    #   n_ind+2      = BETA
    #   n_ind+3      = RSTR (Momentum)
    #   n_ind+4      = RESVOL
    #   n_ind+5      = NLSIZE
    #   n_ind+6      = BTOP
    #   n_ind+7      = EarningsYield
    #   n_ind+8      = GROWTH
    #   n_ind+9      = LEVERAGE
    #   n_ind+10     = LIQUIDITY

    idx_size = n_ind + 1
    idx_beta = n_ind + 2
    idx_resvol = n_ind + 4
    idx_nlsize = n_ind + 5
    idx_liquidity = n_ind + 10

    # ResidualVolatility orthogonal to Beta + Size
    X_std[:, idx_resvol] = orthogonalize(
        X_std[:, idx_resvol],
        X_std[:, [idx_beta, idx_size]],
        regression_weights,
    )

    # NonLinearSize orthogonal to Size
    X_std[:, idx_nlsize] = orthogonalize(
        X_std[:, idx_nlsize],
        X_std[:, [idx_size]],
        regression_weights,
    )

    # Liquidity orthogonal to Size
    X_std[:, idx_liquidity] = orthogonalize(
        X_std[:, idx_liquidity],
        X_std[:, [idx_size]],
        regression_weights,
    )

    # 9. Winsorize and re-standardize after orthogonalization --------------
    result = finalize_style_exposures(X_std, mcap, first_style=n_ind + 1)
    if _return_quality:
        return (
            result,
            mcap,
            growth_source,
            liquidity_source,
            pl.DataFrame(quality_rows),
            codes,
        )
    return result


def compute_exposures_with_quality(
    *,
    exposure_date: str,
    price_df: pl.DataFrame,
    fundamental_df: pl.DataFrame,
    industry_df: pl.DataFrame,
    fundamental_history: pl.DataFrame,
    total_shares: pl.DataFrame,
    market_returns: pl.DataFrame | None = None,
    stock_codes: list[str] | None = None,
):
    """Compute one point-in-time cross section and its provenance metadata."""
    from covariance_engine.exposure_history import ExposureDay

    available_dates = sorted(
        price_df.filter(pl.col("date") <= exposure_date)["date"].unique().to_list()
    )
    if not available_dates:
        raise ValueError(f"no price observations on or before {exposure_date}")
    first_required = available_dates[max(0, len(available_dates) - 525)]
    prices_asof = price_df.filter(
        (pl.col("date") >= first_required) & (pl.col("date") <= exposure_date)
    )
    result = compute_exposures(
        prices_asof,
        fundamental_df,
        industry_df,
        market_returns=market_returns,
        stock_codes=stock_codes,
        fundamental_history=fundamental_history,
        total_shares=total_shares,
        exposure_date=exposure_date,
        _return_quality=True,
    )
    X, market_cap, growth_source, liquidity_source, quality, codes = result
    return ExposureDay(
        X=X,
        codes=codes,
        market_cap=market_cap,
        growth_source=growth_source,
        liquidity_source=liquidity_source,
        quality=quality,
    )
