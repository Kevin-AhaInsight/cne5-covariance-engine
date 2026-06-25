# covariance_engine/tests/test_exposure.py
"""Tests for Module 2: style factor exposure computations (10 CNE5 style factors)."""

import numpy as np
import polars as pl
import pytest

from covariance_engine.exposure import (
    compute_size,
    compute_beta,
    compute_momentum,
    compute_dastd,
    compute_cmra,
    compute_residual_volatility,
    compute_nonlinear_size,
    compute_book_to_price,
    compute_earnings_yield,
    compute_growth,
    compute_leverage,
    compute_liquidity,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def n_days():
    return 600


@pytest.fixture(scope="module")
def codes():
    return ["000001", "000002", "000003"]


@pytest.fixture(scope="module")
def dates(n_days):
    rng = np.random.default_rng(42)
    base = np.datetime64("2022-01-01")
    # Generate ~600 business days (skip weekends for realism)
    dts = []
    i = 0
    while len(dts) < n_days:
        dt = base + np.timedelta64(i, "D")
        if dt.astype(object).weekday() < 5:
            dts.append(str(dt))
        i += 1
    return dts


@pytest.fixture(scope="module")
def price_df(dates, codes):
    """Synthetic daily price data for 3 stocks, ~600 trading days."""
    rng = np.random.default_rng(42)
    n_days = len(dates)
    rows = []
    for code in codes:
        price = 10.0 + np.cumsum(rng.normal(0, 0.2, n_days))
        for i, date in enumerate(dates):
            pi = max(price[i], 0.5)
            pp = price[max(i - 1, 0)]
            rows.append(
                {
                    "date": date,
                    "code": code,
                    "close": pi,
                    "preclose": pp,
                    "volume": rng.uniform(1e5, 1e7),
                    "turn": rng.uniform(0.001, 0.05),
                    "amount": rng.uniform(1e6, 1e8),
                    "daily_return": pi / pp - 1.0,
                    "总市值": 1e10 + rng.uniform(0, 1e10),
                    "流通市值": 5e9 + rng.uniform(0, 5e9),
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col("总市值").cast(pl.Float64))


@pytest.fixture(scope="module")
def market_returns_df(price_df):
    """Cap-weighted market return for each date."""
    return (
        price_df.group_by("date")
        .agg(
            (pl.col("daily_return") * pl.col("总市值")).sum().alias("_weighted_sum"),
            pl.col("总市值").sum().alias("_mcap_sum"),
        )
        .with_columns(
            (pl.col("_weighted_sum") / pl.col("_mcap_sum")).alias("market_return")
        )
        .select("date", "market_return")
        .sort("date")
    )


@pytest.fixture(scope="module")
def fundamental_df(codes):
    """Fundamental data: one row per stock (latest values)."""
    return pl.DataFrame(
        {
            "code": codes,
            "股东权益": [5e9, 3e9, 1e9],
            "净利润": [1e9, 5e8, 2e8],
            "经营活动现金流": [1.2e9, 6e8, 2.5e8],
            "总资产": [1e11, 5e10, 2e10],
            "总负债": [6e10, 3e10, 1.2e10],
            "长期借款": [1e10, 5e9, 2e9],
        }
    )


@pytest.fixture(scope="module")
def annual_fundamental_df(codes):
    """Annual fundamental data for growth computation (5 years)."""
    rng = np.random.default_rng(42)
    years = list(range(2019, 2024))
    rows = []
    for code in codes:
        base_rev = 1e10 * (1 + rng.uniform(-0.1, 0.1))
        base_ni = 1e9 * (1 + rng.uniform(-0.1, 0.1))
        for i, year in enumerate(years):
            rev = base_rev * (1.10 + rng.uniform(-0.03, 0.03)) ** i
            ni = base_ni * (1.08 + rng.uniform(-0.03, 0.03)) ** i
            rows.append({"code": code, "year": year, "营收": rev, "净利润": ni})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests for Size
# ---------------------------------------------------------------------------


class TestSize:
    def test_compute_size_adds_column(self, price_df):
        result = compute_size(price_df)
        assert "SIZE" in result.columns
        assert len(result) == len(price_df)

    def test_size_is_positive(self, price_df):
        result = compute_size(price_df)
        sizes = result["SIZE"].to_numpy()
        assert np.all(sizes > 0)
        assert np.all(np.isfinite(sizes))

    def test_size_value(self):
        """Size = ln(total_market_cap)."""
        df = pl.DataFrame({"code": ["A"], "date": ["2024-01-01"], "总市值": [1e10]})
        result = compute_size(df)
        assert np.isclose(result["SIZE"][0], np.log(1e10))


# ---------------------------------------------------------------------------
# Tests for Beta
# ---------------------------------------------------------------------------


class TestBeta:
    def test_compute_beta_adds_column(self, price_df, market_returns_df):
        result = compute_beta(price_df, market_returns_df)
        assert "BETA" in result.columns
        assert len(result) == len(price_df)

    def test_beta_finite_for_later_dates(self, price_df, market_returns_df):
        result = compute_beta(price_df, market_returns_df)
        last = result.filter(pl.col("code") == "000001").sort("date")
        beta_arr = last["BETA"].to_numpy()
        # Last value should be finite (252+ days of history)
        assert np.isfinite(beta_arr[-1])

    def test_beta_nan_for_early_dates(self, price_df, market_returns_df):
        result = compute_beta(price_df, market_returns_df)
        first = result.filter(pl.col("code") == "000001").sort("date")
        beta_arr = first["BETA"].to_numpy()
        # First few values should be NaN (not enough history)
        assert np.isnan(beta_arr[0])

    def test_beta_approximately_one_for_market_stock(self, market_returns_df):
        """A stock that tracks the market perfectly should have beta ~1."""
        dates = market_returns_df["date"].to_list()
        mkt_rets = market_returns_df["market_return"].to_numpy()
        rows = []
        for i, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "code": "MIMIC",
                    "close": 100.0 * (1 + mkt_rets[i]),
                    "preclose": 100.0,
                    "volume": 1e6,
                    "turn": 0.01,
                    "amount": 1e7,
                    "daily_return": mkt_rets[i],
                    "总市值": 1e10,
                    "流通市值": 5e9,
                }
            )
        df = pl.DataFrame(rows)
        result = compute_beta(df, market_returns_df)
        beta_arr = result["BETA"].to_numpy()
        valid = beta_arr[~np.isnan(beta_arr)]
        assert np.isclose(np.mean(valid[-50:]), 1.0, atol=0.15)


# ---------------------------------------------------------------------------
# Tests for Momentum
# ---------------------------------------------------------------------------


class TestMomentum:
    def test_compute_momentum_adds_column(self, price_df, market_returns_df):
        result = compute_momentum(price_df, market_returns_df)
        assert "RSTR" in result.columns
        assert len(result) == len(price_df)

    def test_momentum_finite_for_later_dates(self, price_df, market_returns_df):
        result = compute_momentum(price_df, market_returns_df)
        last = result.filter(pl.col("code") == "000001").sort("date")
        rstr = last["RSTR"].to_numpy()
        assert np.isfinite(rstr[-1])

    def test_momentum_nan_for_early_dates(self, price_df, market_returns_df):
        result = compute_momentum(price_df, market_returns_df)
        first = result.filter(pl.col("code") == "000001").sort("date")
        rstr = first["RSTR"].to_numpy()
        assert np.isnan(rstr[0])


# ---------------------------------------------------------------------------
# Tests for Residual Volatility (sub-descriptors + composite)
# ---------------------------------------------------------------------------


class TestResidualVolatility:
    def test_compute_dastd_adds_column(self, price_df, market_returns_df):
        result = compute_dastd(price_df)
        assert "DASTD" in result.columns

    def test_dastd_finite_for_later_dates(self, price_df, market_returns_df):
        result = compute_dastd(price_df)
        last = result.filter(pl.col("code") == "000001").sort("date")
        dastd = last["DASTD"].to_numpy()
        assert np.isfinite(dastd[-1])
        assert dastd[-1] > 0

    def test_compute_cmra_adds_column(self, price_df):
        result = compute_cmra(price_df)
        assert "CMRA" in result.columns

    def test_cmra_finite_for_later_dates(self, price_df):
        result = compute_cmra(price_df)
        last = result.filter(pl.col("code") == "000001").sort("date")
        cmra = last["CMRA"].to_numpy()
        assert np.isfinite(cmra[-1])

    def test_compute_residual_volatility_adds_column(
        self, price_df, market_returns_df
    ):
        result = compute_residual_volatility(price_df, market_returns_df)
        assert "RESVOL" in result.columns

    def test_resvol_finite_for_later_dates(self, price_df, market_returns_df):
        result = compute_residual_volatility(price_df, market_returns_df)
        last = result.filter(pl.col("code") == "000001").sort("date")
        resvol = last["RESVOL"].to_numpy()
        assert np.isfinite(resvol[-1])


# ---------------------------------------------------------------------------
# Tests for Non-linear Size
# ---------------------------------------------------------------------------


class TestNonLinearSize:
    def test_compute_nonlinear_size_adds_column(self, price_df):
        result = compute_nonlinear_size(price_df)
        assert "NLSIZE" in result.columns
        assert len(result) == len(price_df)

    def test_nonlinear_size_is_finite(self, price_df):
        result = compute_nonlinear_size(price_df)
        nlsize = result["NLSIZE"].to_numpy()
        # SIZE values ~23 (ln(mcap ~ 1e10)), cubed ~12000
        assert np.all(np.isfinite(nlsize))


# ---------------------------------------------------------------------------
# Tests for Book-to-Price
# ---------------------------------------------------------------------------


class TestBookToPrice:
    def test_compute_book_to_price_adds_column(self, price_df, fundamental_df):
        result = compute_book_to_price(price_df, fundamental_df)
        assert "BTOP" in result.columns
        assert len(result) == len(price_df)

    def test_btop_is_positive(self, price_df, fundamental_df):
        result = compute_book_to_price(price_df, fundamental_df)
        btop = result["BTOP"].to_numpy()
        assert np.all(btop > 0)
        assert np.all(np.isfinite(btop))

    def test_btop_known_value(self, fundamental_df):
        df = pl.DataFrame(
            {"code": ["000001"], "总市值": [1e11], "date": ["2024-01-02"]}
        )
        result = compute_book_to_price(df, fundamental_df)
        expected = 5e9 / 1e11
        assert np.isclose(result["BTOP"][0], expected)

    def test_btop_missing_code_returns_null(self, fundamental_df):
        df = pl.DataFrame(
            {"code": ["MISSING"], "总市值": [1e11], "date": ["2024-01-02"]}
        )
        result = compute_book_to_price(df, fundamental_df)
        # Left join produces null when code not in fundamental_df
        assert result["BTOP"][0] is None


# ---------------------------------------------------------------------------
# Tests for Earnings Yield
# ---------------------------------------------------------------------------


class TestEarningsYield:
    def test_compute_earnings_yield_adds_column(self, price_df, fundamental_df):
        result = compute_earnings_yield(price_df, fundamental_df)
        assert "EarningsYield" in result.columns
        assert len(result) == len(price_df)

    def test_earnings_yield_finite(self, price_df, fundamental_df):
        result = compute_earnings_yield(price_df, fundamental_df)
        ey = result["EarningsYield"].to_numpy()
        # Should have all finite values for known codes
        valid = ~np.isnan(ey)
        assert valid.sum() > 0
        assert np.all(np.isfinite(ey[valid]))


# ---------------------------------------------------------------------------
# Tests for Growth
# ---------------------------------------------------------------------------


class TestGrowth:
    def test_compute_growth_returns_dataframe(self, annual_fundamental_df):
        result = compute_growth(annual_fundamental_df)
        assert isinstance(result, pl.DataFrame)
        assert "GROWTH" in result.columns
        assert len(result) == 3

    def test_growth_finite_for_5_years(self, annual_fundamental_df):
        result = compute_growth(annual_fundamental_df)
        growth = result["GROWTH"].to_numpy()
        assert np.all(np.isfinite(growth))

    def test_growth_insufficient_data_returns_nan(self):
        df = pl.DataFrame(
            {
                "code": ["A", "A"],
                "year": [2023, 2024],
                "营收": [1e10, 1.1e10],
                "净利润": [1e9, 1.05e9],
            }
        )
        result = compute_growth(df)
        assert np.isnan(result["GROWTH"][0])


# ---------------------------------------------------------------------------
# Tests for Leverage
# ---------------------------------------------------------------------------


class TestLeverage:
    def test_compute_leverage_adds_column(self, price_df, fundamental_df):
        result = compute_leverage(price_df, fundamental_df)
        assert "LEVERAGE" in result.columns
        assert len(result) == len(price_df)

    def test_leverage_finite(self, price_df, fundamental_df):
        result = compute_leverage(price_df, fundamental_df)
        lev = result["LEVERAGE"].to_numpy()
        valid = ~np.isnan(lev)
        assert valid.sum() > 0
        assert np.all(lev[valid] > 0)  # Leverage should be positive


# ---------------------------------------------------------------------------
# Tests for Liquidity
# ---------------------------------------------------------------------------


class TestLiquidity:
    def test_compute_liquidity_adds_column(self, price_df):
        result = compute_liquidity(price_df)
        assert "LIQUIDITY" in result.columns
        assert len(result) == len(price_df)

    def test_liquidity_finite_for_later_dates(self, price_df):
        result = compute_liquidity(price_df)
        last = result.filter(pl.col("code") == "000001").sort("date")
        liq = last["LIQUIDITY"].to_numpy()
        assert np.isfinite(liq[-1])

    def test_liquidity_nan_for_early_dates(self, price_df):
        result = compute_liquidity(price_df)
        first = result.filter(pl.col("code") == "000001").sort("date")
        liq = first["LIQUIDITY"].to_numpy()
        assert np.isnan(liq[0])
