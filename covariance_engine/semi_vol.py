"""Semi-variance (up / down volatility) over a trailing window.

CNE5-style: per stock, half-variance = mean of squared deviations above/below
the window mean.  Uses cached price Parquet — no additional network fetch.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _semi_vol_stock(returns: np.ndarray) -> tuple[float, float]:
    """Compute up/down half-variance for a single stock over the full window.

    Args:
        returns: (T,) daily returns for one stock.

    Returns:
        (up_vol, down_vol) — daily semi-deviations.  NaN if < 20 valid obs.
    """
    valid = returns[~np.isnan(returns)]
    if len(valid) < 20:
        return np.nan, np.nan

    mu = 0.0
    for v in valid:
        mu += v
    mu /= len(valid)

    up_sq = 0.0
    up_n = 0
    dn_sq = 0.0
    dn_n = 0
    for v in valid:
        d = v - mu
        if d > 0:
            up_sq += d * d
            up_n += 1
        elif d < 0:
            dn_sq += d * d
            dn_n += 1

    up = np.sqrt(up_sq / up_n) if up_n > 0 else 0.0
    dn = np.sqrt(dn_sq / dn_n) if dn_n > 0 else 0.0
    return up, dn


def compute_semi_volatility(
    ret_matrix: np.ndarray, stock_codes: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute half-variance up/down volatility for all stocks.

    Args:
        ret_matrix: (N, T) daily returns, rows = stocks, cols = trading days.
        stock_codes: (N,) stock code list.

    Returns:
        (up_vol, down_vol) — each (N,) np.ndarray, daily semi-deviations.
    """
    N = ret_matrix.shape[0]
    up_vol = np.empty(N, dtype=np.float64)
    down_vol = np.empty(N, dtype=np.float64)

    for i in range(N):
        up_vol[i], down_vol[i] = _semi_vol_stock(ret_matrix[i])

    return up_vol, down_vol
