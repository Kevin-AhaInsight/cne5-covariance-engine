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

from covariance_engine.utils.matrix_utils import (
    winsorize_by_std,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _ewma_weights(length: int, half_life: int) -> np.ndarray:
    """Compute EWMA decay weights for a trailing window of *length* days.

    The most recent observation gets weight 1.0, each preceding day decays by
    ``delta = 0.5**(1/half_life)``.

    Returns
    -------
    np.ndarray
        (length,) array of weights, most recent last.
    """
    delta = 0.5 ** (1.0 / half_life)
    return delta ** np.arange(length - 1, -1, -1)


def _rolling_ewma_regression(
    y: np.ndarray,
    x: np.ndarray,
    window: int,
    half_life: int,
) -> np.ndarray:
    """Rolling univariate EWMA-weighted regression ``y = alpha + beta * x``.

    For each time step ``t >= window - 1``, uses observations
    ``[t - window + 1, t]`` with EWMA weights.

    Parameters
    ----------
    y : np.ndarray
        (T,) dependent variable.
    x : np.ndarray
        (T,) independent variable.
    window : int
        Trailing window length.
    half_life : int
        EWMA half-life in days.

    Returns
    -------
    np.ndarray
        (T,) beta estimates; NaN where insufficient data.
    """
    T = len(y)
    beta = np.full(T, np.nan)
    if T < window:
        return beta

    weights = _ewma_weights(window, half_life)

    for t in range(window - 1, T):
        y_slice = y[t - window + 1 : t + 1]
        x_slice = x[t - window + 1 : t + 1]

        valid = ~(np.isnan(y_slice) | np.isnan(x_slice))
        if valid.sum() < window // 2:
            continue

        y_v = y_slice[valid]
        x_v = x_slice[valid]
        w = weights[valid]
        w /= w.sum()

        y_bar = np.sum(w * y_v)
        x_bar = np.sum(w * x_v)

        cov = np.sum(w * (y_v - y_bar) * (x_v - x_bar))
        var = np.sum(w * (x_v - x_bar) ** 2)

        if var > 1e-12:
            beta[t] = cov / var

    return beta


def _rolling_residual_vol(
    y: np.ndarray,
    x: np.ndarray,
    window: int,
    half_life: int,
) -> np.ndarray:
    """Rolling EWMA-weighted residual standard deviation from regression.

    Same regression as ``_rolling_ewma_regression`` but returns the
    residual volatility rather than the beta coefficient.
    """
    T = len(y)
    hsigma = np.full(T, np.nan)
    if T < window:
        return hsigma

    weights = _ewma_weights(window, half_life)

    for t in range(window - 1, T):
        y_slice = y[t - window + 1 : t + 1]
        x_slice = x[t - window + 1 : t + 1]

        valid = ~(np.isnan(y_slice) | np.isnan(x_slice))
        if valid.sum() < window // 2:
            continue

        y_v = y_slice[valid]
        x_v = x_slice[valid]
        w = weights[valid]
        w /= w.sum()

        y_bar = np.sum(w * y_v)
        x_bar = np.sum(w * x_v)

        cov = np.sum(w * (y_v - y_bar) * (x_v - x_bar))
        var_x = np.sum(w * (x_v - x_bar) ** 2)

        if var_x > 1e-12:
            beta_est = cov / var_x
            resid = y_v - beta_est * x_v
            # EWMA residual volatility
            lam = 0.5 ** (1.0 / half_life)
            resid_var = np.empty(len(resid))
            resid_var[0] = resid[0] ** 2
            for j in range(1, len(resid)):
                resid_var[j] = lam * resid_var[j - 1] + (1.0 - lam) * resid[j] ** 2
            hsigma[t] = np.sqrt(max(resid_var[-1], 0.0))

    return hsigma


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

    For each stock, runs a rolling univariate regression:

        r_t = alpha + beta * R_t + epsilon_t

    over a trailing *window* days using EWMA weights with half-life *half_life*.

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``code``, ``date``, ``daily_return``.
    market_returns : pl.DataFrame
        Must contain ``date`` and a column with market returns
        (cap-weighted average).
    window : int
        Trailing window length (default 252).
    half_life : int
        EWMA half-life in days (default 63).

    Returns
    -------
    pl.DataFrame
        Same as *df* with a ``BETA`` column added.
    """
    # Align market returns and join
    mkt = market_returns.sort("date")
    mkt_col = [c for c in mkt.columns if c != "date"][0]
    mkt = mkt.rename({mkt_col: "_mkt_ret"}).select(["date", "_mkt_ret"])

    df_sorted = df.sort(["code", "date"])
    enhanced = df_sorted.join(mkt, on="date", how="left")

    result_parts = []
    for code in enhanced["code"].unique():
        stock = enhanced.filter(pl.col("code") == code).sort("date")
        sr = stock["daily_return"].to_numpy()
        mr = stock["_mkt_ret"].to_numpy()
        beta_arr = _rolling_ewma_regression(sr, mr, window, half_life)
        result_parts.append(
            stock.with_columns(pl.Series("BETA", beta_arr, dtype=pl.Float64))
        )

    out = pl.concat(result_parts)
    return out.drop("_mkt_ret")


# ---------------------------------------------------------------------------
# 3. Momentum
# ---------------------------------------------------------------------------


def _rolling_rstr(
    log_excess_ret: np.ndarray,
    T: int = 504,
    L: int = 21,
    half_life: int = 126,
) -> np.ndarray:
    """Compute RSTR (relative strength) for a single stock.

    RSTR = sum_{s = t-T-L+1}^{t-L} w_s * log_excess_ret_s

    Skips the most recent *L* days (short-term reversal) and uses the preceding
    *T* days with EWMA weights (half-life *half_life*).
    """
    total = T + L
    n = len(log_excess_ret)
    rstr = np.full(n, np.nan)
    if n < total:
        return rstr

    weights = _ewma_weights(T, half_life)

    for t in range(total - 1, n):
        r_slice = log_excess_ret[t - total + 1 : t - L + 1]
        valid = ~np.isnan(r_slice)
        if valid.sum() < T // 2:
            continue

        r_v = r_slice[valid]
        w = weights[valid]
        w /= w.sum()
        rstr[t] = np.sum(w * r_v)

    return rstr


def compute_momentum(
    df: pl.DataFrame,
    market_returns: pl.DataFrame,
    T: int = 504,
    L: int = 21,
    half_life: int = 126,
) -> pl.DataFrame:
    """MOMENTUM factor (RSTR): EWMA-weighted excess log-return sum.

    For each stock at each date, computes:

        RSTR = sum_{s = t-T-L+1}^{t-L} w_s * [ln(1+r_s) - ln(1+R_s)]

    where *w_s* are EWMA weights (half-life *half_life*).

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``code``, ``date``, ``daily_return``.
    market_returns : pl.DataFrame
        Market return series (cap-weighted).
    T : int
        Look-back window (default 504).
    L : int
        Skip window for short-term reversal (default 21).
    half_life : int
        EWMA half-life (default 126).

    Returns
    -------
    pl.DataFrame
        Same as *df* with an ``RSTR`` column added.
    """
    # Prepare market returns
    mkt = market_returns.sort("date")
    mkt_col = [c for c in mkt.columns if c != "date"][0]
    mkt = mkt.rename({mkt_col: "_mkt_ret"}).select(["date", "_mkt_ret"])

    df_sorted = df.sort(["code", "date"])
    enhanced = df_sorted.join(mkt, on="date", how="left")

    # Compute log excess returns
    enhanced = enhanced.with_columns(
        (
            pl.col("daily_return").map_batches(
                lambda s: np.log1p(s.to_numpy()),
                return_dtype=pl.Float64,
            )
            - pl.col("_mkt_ret").map_batches(
                lambda s: np.log1p(s.to_numpy()),
                return_dtype=pl.Float64,
            )
        ).alias("_log_excess")
    )

    result_parts = []
    for code in enhanced["code"].unique():
        stock = enhanced.filter(pl.col("code") == code).sort("date")
        lex = stock["_log_excess"].to_numpy()
        rstr_arr = _rolling_rstr(lex, T=T, L=L, half_life=half_life)
        result_parts.append(
            stock.with_columns(pl.Series("RSTR", rstr_arr, dtype=pl.Float64))
        )

    out = pl.concat(result_parts).drop("_log_excess", "_mkt_ret")
    return out


# ---------------------------------------------------------------------------
# 4. Residual Volatility (sub-descriptors + composite)
# ---------------------------------------------------------------------------


def compute_dastd(
    df: pl.DataFrame,
    window: int = 252,
    half_life: int = 42,
) -> pl.DataFrame:
    """DASTD: EWMA daily return volatility over trailing *window* days.

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``code``, ``date``, ``daily_return``.
    window : int
        Trailing window (default 252).
    half_life : int
        EWMA half-life (default 42).

    Returns
    -------
    pl.DataFrame
        Same as *df* with a ``DASTD`` column added.
    """
    result_parts = []
    for code in df["code"].unique():
        stock = df.filter(pl.col("code") == code).sort("date")
        ret = stock["daily_return"].to_numpy()
        dastd = _rolling_ewma_vol(ret, window, half_life)
        result_parts.append(
            stock.with_columns(pl.Series("DASTD", dastd, dtype=pl.Float64))
        )
    return pl.concat(result_parts)


def _rolling_ewma_vol(
    returns: np.ndarray,
    window: int,
    half_life: int,
) -> np.ndarray:
    """Rolling EWMA volatility over a trailing window."""
    T = len(returns)
    vol = np.full(T, np.nan)
    if T < window:
        return vol

    lam = 0.5 ** (1.0 / half_life)

    for t in range(window - 1, T):
        r_slice = returns[t - window + 1 : t + 1]
        valid = ~np.isnan(r_slice)
        if valid.sum() < 20:
            continue
        r_v = r_slice[valid]
        # EWMA recursion on the window
        var = np.empty(len(r_v))
        var[0] = r_v[0] ** 2
        for j in range(1, len(r_v)):
            var[j] = lam * var[j - 1] + (1.0 - lam) * r_v[j] ** 2
        vol[t] = np.sqrt(max(var[-1], 0.0))

    return vol


def compute_cmra(
    df: pl.DataFrame,
    n_months: int = 12,
) -> pl.DataFrame:
    """CMRA: cumulative range of monthly cumulative log returns.

    For each stock, splits the trailing *n_months* into calendar months,
    computes the cumulative log return within each month, then:

        CMRA = max(R_1, ..., R_12) - min(R_1, ..., R_12)

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``code``, ``date``, ``daily_return``.
    n_months : int
        Number of trailing months (default 12).

    Returns
    -------
    pl.DataFrame
        Same as *df* with a ``CMRA`` column added.
    """
    result_parts = []
    for code in df["code"].unique():
        stock = df.filter(pl.col("code") == code).sort("date")
        ret = stock["daily_return"].to_numpy()
        dates = stock["date"].to_list()
        cmra = _compute_cmra_series(ret, dates, n_months)
        result_parts.append(
            stock.with_columns(pl.Series("CMRA", cmra, dtype=pl.Float64))
        )
    return pl.concat(result_parts)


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
            cmra[t] = max(valid_vals) - min(valid_vals)

    return cmra


def compute_hsigma(
    df: pl.DataFrame,
    market_returns: pl.DataFrame,
    window: int = 252,
    half_life: int = 63,
) -> pl.DataFrame:
    """HSIGMA: residual volatility from the Beta regression.

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``code``, ``date``, ``daily_return``.
    market_returns : pl.DataFrame
        Market return series.
    window : int
        Trailing window (default 252).
    half_life : int
        EWMA half-life (default 63).

    Returns
    -------
    pl.DataFrame
        Same as *df* with an ``HSIGMA`` column added.
    """
    mkt = market_returns.sort("date")
    mkt_col = [c for c in mkt.columns if c != "date"][0]
    mkt = mkt.rename({mkt_col: "_mkt_ret"}).select(["date", "_mkt_ret"])

    df_sorted = df.sort(["code", "date"])
    enhanced = df_sorted.join(mkt, on="date", how="left")

    result_parts = []
    for code in enhanced["code"].unique():
        stock = enhanced.filter(pl.col("code") == code).sort("date")
        sr = stock["daily_return"].to_numpy()
        mr = stock["_mkt_ret"].to_numpy()
        hsigma_arr = _rolling_residual_vol(sr, mr, window, half_life)
        result_parts.append(
            stock.with_columns(pl.Series("HSIGMA", hsigma_arr, dtype=pl.Float64))
        )

    out = pl.concat(result_parts)
    return out.drop("_mkt_ret")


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
    """GROWTH factor: 0.65 * SGRO + 0.35 * EGRO.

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

        growth = 0.65 * sgro + 0.35 * egro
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
        Must contain ``code``, ``date``, ``turn``.

    Returns
    -------
    pl.DataFrame
        Same as *df* with a ``LIQUIDITY`` column added.
    """
    result_parts = []
    for code in df["code"].unique():
        stock = df.filter(pl.col("code") == code).sort("date")
        turn = stock["turn"].to_numpy()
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
    if T < 252:
        return liq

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
                liq[t] = (
                    w_stom * stom_val + w_stoq * stoq + w_stoa * stoa
                ) / w_total

    return liq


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
        (N,) positive regression weights (e.g. sqrt(market cap)).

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
    return (
        price_df.group_by("date")
        .agg(
            (pl.col("daily_return") * pl.col("总市值")).sum().alias("_ws"),
            pl.col("总市值").sum().alias("_ms"),
        )
        .with_columns((pl.col("_ws") / pl.col("_ms")).alias("market_return"))
        .select("date", "market_return")
        .sort("date")
    )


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


def compute_exposures(
    price_df: pl.DataFrame,
    fundamental_df: pl.DataFrame,
    industry_df: pl.DataFrame,
    market_returns: pl.DataFrame | None = None,
    config_path: str | None = None,
) -> np.ndarray:
    """Compute the full (N, 42) exposure matrix.

    Pipeline
    --------
    1. Compute all 10 style factor descriptors.
    2. Compute industry dummy matrix.
    3. Add Country factor (= 1.0 for all stocks).
    4. Merge all columns into a single (N, 42) matrix.
    5. Cap-weighted mean = 0, equal-weighted std = 1.
    6. Orthogonalise: ResidualVol vs Beta+Size, Liquidity vs Size,
       NLSIZE vs Size.
    7. Winsorize at +/- 3 sigma.

    Parameters
    ----------
    price_df : pl.DataFrame
        Daily price data with ``daily_return``, ``总市值``.
    fundamental_df : pl.DataFrame
        Fundamental data (股东权益, 净利润, etc.).
    industry_df : pl.DataFrame
        Industry classification per stock (``code``, ``industry``).
    market_returns : pl.DataFrame or None
        Pre-computed market returns.  If ``None``, computed internally.
    config_path : str or None
        Not yet used; reserved for YAML configuration.

    Returns
    -------
    np.ndarray
        (N, 42) exposure matrix.  Column order:

        ``[Country, Ind_1..Ind_31, Size, Beta, Momentum, ResVol,
        NLSIZE, BTOP, EarnYield, Growth, Leverage, Liquidity]``.
    """
    # 1. Market returns ----------------------------------------------------
    if market_returns is None:
        market_returns = _compute_market_returns(price_df)

    # 2. Style factors (each returns the full DataFrame with extra columns) -
    size_plus = compute_size(price_df)
    beta_plus = compute_beta(price_df, market_returns)
    momentum_plus = compute_momentum(price_df, market_returns)
    resvol_plus = compute_residual_volatility(price_df, market_returns)
    nlsize_plus = compute_nonlinear_size(price_df)
    btop_plus = compute_book_to_price(price_df, fundamental_df)
    ey_plus = compute_earnings_yield(price_df, fundamental_df)

    # Growth requires multi-year fundamental data (year, 营收, 净利润 columns).
    # If the provided fundamental_df does not have these, produce NaN growth.
    _GROWTH_COLS = {"year", "营收", "净利润"}
    if _GROWTH_COLS.issubset(set(fundamental_df.columns)):
        growth_plus = compute_growth(fundamental_df)
    else:
        codes_at_latest = (
            price_df.filter(pl.col("date") == price_df["date"].max())
            .select("code").unique()
        )
        growth_plus = codes_at_latest.with_columns(
            pl.lit(np.float64(np.nan)).alias("GROWTH")
        )

    leverage_plus = compute_leverage(price_df, fundamental_df)
    liq_plus = compute_liquidity(price_df)

    # 3. Latest date -------------------------------------------------------
    latest_date = price_df["date"].max()

    # 4. Build the merged per-stock factor DataFrame -----------------------
    base = (
        price_df.filter(pl.col("date") == latest_date)
        .select("code", "总市值")
        .unique(subset=["code"])
    )

    def _latest_of(df: pl.DataFrame, col: str) -> pl.DataFrame:
        """Helper: filter *df* to latest date, keep code + *col*."""
        return (
            df.filter(pl.col("date") == latest_date)
            .select("code", col)
            .unique(subset=["code"])
        )

    merged = base

    merged = merged.join(_latest_of(size_plus, "SIZE"), on="code", how="left")
    merged = merged.join(_latest_of(beta_plus, "BETA"), on="code", how="left")
    merged = merged.join(_latest_of(momentum_plus, "RSTR"), on="code", how="left")
    merged = merged.join(_latest_of(resvol_plus, "RESVOL"), on="code", how="left")
    merged = merged.join(_latest_of(nlsize_plus, "NLSIZE"), on="code", how="left")
    merged = merged.join(_latest_of(btop_plus, "BTOP"), on="code", how="left")
    merged = merged.join(
        _latest_of(ey_plus, "EarningsYield"), on="code", how="left"
    )
    merged = merged.join(
        growth_plus.select(["code", "GROWTH"]), on="code", how="left"
    )
    merged = merged.join(_latest_of(leverage_plus, "LEVERAGE"), on="code", how="left")
    merged = merged.join(_latest_of(liq_plus, "LIQUIDITY"), on="code", how="left")

    # Industry exposures
    ind_exp = compute_industry_exposures(price_df, industry_df)
    merged = merged.join(ind_exp, on="code", how="left")

    # 5. Assemble the raw (N, 42) matrix ----------------------------------
    N = len(merged)
    industry_cols = sorted(
        [c for c in merged.columns if c.startswith("Industry_")]
    )
    n_ind = len(industry_cols)

    # Country (col 0)
    X_parts = [np.ones((N, 1), dtype=np.float64)]

    # Industry columns (cols 1..n_ind)
    for col in industry_cols:
        X_parts.append(
            merged[col].to_numpy().reshape(-1, 1)
        )

    # Style factors (cols n_ind+1 .. n_ind+10)
    for col in _STYLE_FACTOR_NAMES:
        X_parts.append(
            merged[col].to_numpy().reshape(-1, 1)
        )

    X_raw = np.column_stack(X_parts)  # (N, 42)

    # 6. Weights = sqrt(market cap) for regression weighting ---------------
    mcap = merged["总市值"].to_numpy()
    weights = np.sqrt(np.maximum(mcap, 0.0))
    weights[~np.isfinite(weights)] = 0.0

    # 7. Standardise: cap-weighted mean = 0, equal-weighted std = 1 --------
    K = X_raw.shape[1]
    w_sum = np.nansum(weights)
    X_std = np.empty_like(X_raw)
    for k in range(K):
        col = X_raw[:, k]
        w_mean = np.nansum(weights * col) / w_sum if w_sum > 0 else 0.0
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
        weights,
    )

    # NonLinearSize orthogonal to Size
    X_std[:, idx_nlsize] = orthogonalize(
        X_std[:, idx_nlsize],
        X_std[:, [idx_size]],
        weights,
    )

    # Liquidity orthogonal to Size
    X_std[:, idx_liquidity] = orthogonalize(
        X_std[:, idx_liquidity],
        X_std[:, [idx_size]],
        weights,
    )

    # 9. Winsorize +/- 3 sigma (column-wise) -------------------------------
    for k in range(K):
        X_std[:, k] = winsorize_by_std(X_std[:, k], n_std=3.0)

    return X_std
