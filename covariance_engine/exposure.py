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
# Orchestrator (partial -- completed in Task 5)
# ---------------------------------------------------------------------------


def compute_exposures(
    price_df: pl.DataFrame,
    fundamental_df: pl.DataFrame,
    industry_df: pl.DataFrame,
    market_returns: pl.DataFrame | None = None,
) -> np.ndarray:
    """Compute the full (N, 42) exposure matrix.

    .. warning::
        This function will be fully implemented in Task 5.
        Currently it only raises NotImplementedError.

    Parameters
    ----------
    price_df : pl.DataFrame
        Daily price data with ``daily_return``.
    fundamental_df : pl.DataFrame
        Fundamental data (股东权益, 净利润, etc.).
    industry_df : pl.DataFrame
        Industry classification per stock.
    market_returns : pl.DataFrame or None
        Pre-computed market returns.  If None, computed internally.

    Returns
    -------
    np.ndarray
        (N, 42) exposure matrix.
    """
    raise NotImplementedError(
        "compute_exposures will be completed in Task 5"
        " (industry + standardisation)."
    )
