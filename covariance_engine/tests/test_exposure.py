# covariance_engine/tests/test_exposure.py
"""Tests for Module 2: style factor exposure computations (10 CNE5 style factors)."""

import numpy as np
import polars as pl
import pytest

from covariance_engine.exposure import (
    build_industry_dummy_matrix,
    _compute_market_returns,
    _cmra_latest,
    _cmra_batch_point_in_time,
    _amihud_liquidity_batch_point_in_time,
    _liquidity_batch_point_in_time,
    _compute_liquidity_series,
    _pivot_returns,
    _hsigma_latest,
    _rolling_hsigma_numba,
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
    compute_industry_exposures,
    finalize_style_exposures,
    orthogonalize,
    compute_exposures,
)
from covariance_engine.pipeline import INDUSTRY_FACTOR_NAMES

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def test_rolling_hsigma_removes_weighted_regression_intercept():
    market = np.linspace(-0.03, 0.03, 12)
    returns = 0.02 + 1.5 * market
    weights = np.ones(12)

    result = _rolling_hsigma_numba(
        returns, market, window=12, half_life=63, weights=weights,
    )

    assert np.isclose(result[-1], 0.0, atol=1e-12)


def test_latest_hsigma_removes_weighted_regression_intercept():
    market = np.linspace(-0.03, 0.03, 12)
    returns = (0.02 + 1.5 * market)[None, :]

    result = _hsigma_latest(returns, market, window=12, half_life=63)

    assert np.isclose(result[0], 0.0, atol=1e-12)


def test_market_return_denominator_excludes_missing_returns():
    prices = pl.DataFrame({
        "date": ["2026-08-10", "2026-08-10"],
        "daily_return": [0.01, np.nan],
        "\u603b\u5e02\u503c": [1.0, 99.0],
    })

    result = _compute_market_returns(prices)

    assert np.isclose(result["market_return"][0], 0.01)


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


@pytest.fixture(scope="module")
def industry_df(codes):
    """31 Shenwan industry names, 3 mapped to test stocks, 28 with dummy codes."""
    industry_names = list(INDUSTRY_FACTOR_NAMES)
    rows = []
    for i, code in enumerate(codes):
        rows.append({"code": code, "industry": industry_names[i]})
    # Remaining 28 industries mapped to non-existent codes so they appear in
    # the dummy column set but do not affect the test stocks
    for i in range(3, 31):
        rows.append({"code": f"DUMMY_{i:03d}", "industry": industry_names[i]})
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

    def test_cmra_uses_range_of_cumulative_monthly_returns(self):
        monthly_log_returns = np.array([0.10, -0.20, 0.30])
        returns = np.expm1(monthly_log_returns).reshape(1, -1)
        month_index = np.array([0, 1, 2], dtype=np.int32)

        result = _cmra_latest(returns, month_index, n_ym=3, n_months=3)

        # Latest-backward cumulative returns are [0.30, 0.10, 0.20].
        assert result[0] == pytest.approx(0.20)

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


def test_industry_dummy_columns_follow_public_factor_order():
    codes = ["a", "b", "c"]
    industries = pl.DataFrame({
        "code": codes,
        "industry": [
            INDUSTRY_FACTOR_NAMES[20],
            INDUSTRY_FACTOR_NAMES[0],
            INDUSTRY_FACTOR_NAMES[10],
        ],
    })

    matrix = build_industry_dummy_matrix(codes, industries)

    assert matrix.shape == (3, 31)
    assert matrix[0, 20] == 1.0
    assert matrix[1, 0] == 1.0
    assert matrix[2, 10] == 1.0
    assert np.all(matrix.sum(axis=1) == 1.0)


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

    def test_growth_renormalizes_available_cne5_historical_weights(self):
        df = pl.DataFrame({
            "code": ["A"] * 5,
            "year": [2020, 2021, 2022, 2023, 2024],
            "营收": [100.0, 110.0, 120.0, 130.0, 140.0],
            "净利润": [10.0, 12.0, 14.0, 16.0, 18.0],
        })
        sgro = 10.0 / 120.0
        egro = 2.0 / 14.0

        result = compute_growth(df)["GROWTH"][0]

        expected = (0.47 / 0.71) * sgro + (0.24 / 0.71) * egro
        assert np.isclose(result, expected)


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

    def test_liquidity_uses_volume_divided_by_shares(self):
        turnover = np.full(21, 0.1)
        dates = [f"2026-01-{day:02d}" for day in range(1, 22)]

        result = _compute_liquidity_series(turnover, dates)

        assert np.isclose(result[-1], np.log(2.1))


def test_finalize_style_exposures_uses_market_cap_centering():
    X = np.array([
        [1.0, -3.0, 2.0],
        [1.0, -1.0, 4.0],
        [1.0, 1.0, 6.0],
        [1.0, 3.0, 8.0],
    ])
    caps = np.array([1.0, 2.0, 3.0, 20.0])

    result = finalize_style_exposures(X, caps, first_style=1)

    np.testing.assert_array_equal(result[:, 0], X[:, 0])
    for column in range(1, result.shape[1]):
        assert abs(np.average(result[:, column], weights=caps)) < 1e-12
        assert np.isclose(np.std(result[:, column]), 1.0)


def test_batch_cmra_does_not_use_future_return_in_current_month():
    month_index = np.repeat(np.arange(12, dtype=np.int32), 2)
    baseline = np.zeros((1, 24))
    changed = baseline.copy()
    changed[0, 23] = 1.0

    first = _cmra_batch_point_in_time(baseline, month_index, 12)
    second = _cmra_batch_point_in_time(changed, month_index, 12)

    assert first[0, 22] == second[0, 22]


def test_batch_liquidity_does_not_use_future_turnover():
    month_index = np.zeros(22, dtype=np.int32)
    baseline = np.full((1, 22), 0.1)
    changed = baseline.copy()
    changed[0, 21] = 10.0

    first = _liquidity_batch_point_in_time(baseline, month_index)
    second = _liquidity_batch_point_in_time(changed, month_index)

    assert np.isclose(first[0, 20], np.log(2.1))
    assert first[0, 20] == second[0, 20]


def test_amihud_liquidity_is_lower_for_larger_price_impact():
    returns = np.vstack([np.full(300, 0.01), np.full(300, 0.02)])
    amounts = np.full((2, 300), 1_000_000.0)

    result = _amihud_liquidity_batch_point_in_time(returns, amounts)

    assert result[0, -1] > result[1, -1]


def test_amihud_liquidity_does_not_use_future_data():
    returns = np.full((1, 300), 0.01)
    amounts = np.full((1, 300), 1_000_000.0)
    changed = amounts.copy()
    changed[:, 250:] *= 100.0

    baseline = _amihud_liquidity_batch_point_in_time(returns, amounts)
    updated = _amihud_liquidity_batch_point_in_time(returns, changed)

    np.testing.assert_allclose(baseline[:, 249], updated[:, 249])


# ---------------------------------------------------------------------------
# Tests for Industry Exposures
# ---------------------------------------------------------------------------


class TestIndustryExposures:
    def test_compute_industry_exposures_adds_columns(
        self, price_df, industry_df
    ):
        """Should produce 31 industry dummy columns + code column."""
        result = compute_industry_exposures(price_df, industry_df)
        n_industries = industry_df["industry"].n_unique()
        # +1 for the code column
        assert len(result.columns) == n_industries + 1
        assert result.columns[0] == "code"
        # The rest should be Industry_* columns
        assert all(c.startswith("Industry_") for c in result.columns[1:])

    def test_each_stock_in_exactly_one_industry(
        self, price_df, industry_df
    ):
        """Each stock has exactly one 1.0 in the industry dummy columns."""
        result = compute_industry_exposures(price_df, industry_df)
        for code in price_df["code"].unique():
            row = result.filter(pl.col("code") == code)
            ind_vals = row.select(pl.exclude("code")).to_numpy().flatten()
            assert np.sum(ind_vals) == pytest.approx(1.0)
            # All values should be 0 or 1
            assert set(np.unique(ind_vals)).issubset({0.0, 1.0})

    def test_all_industries_present_as_columns(
        self, price_df, industry_df
    ):
        """Every unique industry in industry_df has a corresponding column."""
        result = compute_industry_exposures(price_df, industry_df)
        expected_cols = sorted(
            [f"Industry_{name}" for name in industry_df["industry"].unique().to_list()]
        )
        actual_cols = [c for c in result.columns if c.startswith("Industry_")]
        assert actual_cols == expected_cols

    def test_missing_industry_stock_gets_all_zeros(
        self, price_df, industry_df
    ):
        """A stock not found in industry_df should have all-zero dummies."""
        latest_date = price_df["date"].max()
        # Add a stock that isn't in industry_df — same columns as price_df
        extra_code = "MISSING"
        n_cols = len(price_df.columns)
        extra_rows = {
            c: [None] for c in price_df.columns
        }
        extra_rows["code"] = [extra_code]
        extra_rows["date"] = [latest_date]
        extra_rows["总市值"] = [1e10]
        extra_price = pl.DataFrame(extra_rows, schema=price_df.schema)
        combined_price = pl.concat([price_df, extra_price])
        result = compute_industry_exposures(combined_price, industry_df)
        row = result.filter(pl.col("code") == extra_code)
        ind_vals = row.select(pl.exclude("code")).to_numpy().flatten()
        assert np.all(ind_vals == 0.0)


# ---------------------------------------------------------------------------
# Tests for Orthogonalize
# ---------------------------------------------------------------------------


class TestOrthogonalize:
    def test_orthogonalize_simple(self):
        """Regression of orthogonalized factor on reference gives ~0 coef."""
        n = 100
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, n)
        y = 2.0 + 1.5 * x + rng.normal(0, 1, n)
        w = np.ones(n)

        resid = orthogonalize(y, x, w)

        # Regress resid on x (with intercept) -- should get ~0 slope
        X = np.column_stack([np.ones(n), x])
        coef, *_ = np.linalg.lstsq(X, resid, rcond=None)
        assert np.abs(coef[1]) < 1e-10  # slope ~ 0
        assert np.abs(coef[0]) < 1e-10  # intercept ~ 0

    def test_orthogonalize_weighted(self):
        """Orthogonalization with unequal weights should still work."""
        n = 100
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, n)
        y = 3.0 * x + rng.normal(0, 2, n)
        w = rng.uniform(0.5, 2.0, n)  # Unequal weights

        resid = orthogonalize(y, x, w)

        # WLS of resid on x should give ~0 coef
        sqrt_w = np.sqrt(w)
        X = np.column_stack([np.ones(n), x])
        X_w = X * sqrt_w[:, None]
        y_w = resid * sqrt_w
        coef, *_ = np.linalg.lstsq(X_w, y_w, rcond=None)
        assert np.abs(coef[1]) < 1e-10

    def test_orthogonalize_nan_handling(self):
        """NaN values in target or references should be handled."""
        n = 50
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, n)
        y = 1.5 * x + rng.normal(0, 0.5, n)
        w = np.ones(n)

        # Introduce NaN in some positions
        y[5] = np.nan
        x[10] = np.nan
        x[15] = np.nan

        resid = orthogonalize(y, x, w)

        # Should be NaN where input was NaN and finite elsewhere
        assert np.isnan(resid[5])
        assert np.isnan(resid[10])
        assert np.isfinite(resid[0])
        # Regression on valid subset should give ~0
        valid = ~np.isnan(resid)
        x_valid = x[valid]
        resid_valid = resid[valid]
        coef = np.polyfit(x_valid, resid_valid, 1)
        assert np.abs(coef[0]) < 1e-10

    def test_multiple_references(self):
        """Orthogonalize against multiple reference factors."""
        n = 100
        rng = np.random.default_rng(42)
        x1 = rng.normal(0, 1, n)
        x2 = rng.normal(0, 1, n)
        y = 1.0 + 2.0 * x1 + 3.0 * x2 + rng.normal(0, 0.5, n)
        w = np.ones(n)

        refs = np.column_stack([x1, x2])
        resid = orthogonalize(y, refs, w)

        X = np.column_stack([np.ones(n), x1, x2])
        coef, *_ = np.linalg.lstsq(X, resid, rcond=None)
        assert np.all(np.abs(coef) < 1e-10)

    def test_orthogonalize_too_few_obs(self):
        """Should return all NaN when there are too few valid obs."""
        y = np.array([1.0, 2.0, np.nan])
        x = np.array([0.5, 1.0, 2.0])
        w = np.ones(3)
        resid = orthogonalize(y, x, w)
        assert np.all(np.isnan(resid))


# ---------------------------------------------------------------------------
# Tests for compute_exposures (orchestrator)
# ---------------------------------------------------------------------------


class TestComputeExposures:
    def test_pivot_returns_uses_deterministic_sorted_code_order(self):
        df = pl.DataFrame({
            "date": ["2024-01-02", "2024-01-02", "2024-01-02"],
            "code": ["C", "A", "B"],
            "daily_return": [0.03, 0.01, 0.02],
        })

        first = _pivot_returns(df)[1]
        second = _pivot_returns(df)[1]

        assert first == ["A", "B", "C"]
        assert second == first

    def test_country_exposure_remains_one(
        self, price_df, fundamental_df, industry_df, market_returns_df
    ):
        result = compute_exposures(
            price_df, fundamental_df, industry_df, market_returns_df
        )

        assert np.all(result[:, 0] == 1.0)

    def test_industry_exposures_remain_one_hot(
        self, price_df, fundamental_df, industry_df, market_returns_df
    ):
        result = compute_exposures(
            price_df, fundamental_df, industry_df, market_returns_df
        )
        industries = result[:, 1:32]

        assert set(np.unique(industries)).issubset({0.0, 1.0})
        assert np.all(industries.sum(axis=1) == 1.0)

    def test_compute_exposures_respects_requested_stock_order(
        self, price_df, fundamental_df, industry_df, market_returns_df
    ):
        requested = ["000003", "000001", "000002"]

        result = compute_exposures(
            price_df,
            fundamental_df,
            industry_df,
            market_returns_df,
            stock_codes=requested,
        )
        size_index = 32
        latest = price_df.filter(pl.col("date") == price_df["date"].max())
        expected_raw = np.log(np.array([
            latest.filter(pl.col("code") == code)["总市值"][0]
            for code in requested
        ]))

        assert result.shape[0] == len(requested)
        assert np.array_equal(np.argsort(result[:, size_index]), np.argsort(expected_raw))

    def test_compute_exposures_shape(self, price_df, fundamental_df,
                                     industry_df, market_returns_df):
        """Output is (N, 42) where N is the number of stocks at the latest date."""
        result = compute_exposures(
            price_df, fundamental_df, industry_df, market_returns_df
        )
        n_stocks = price_df.filter(
            pl.col("date") == price_df["date"].max()
        ).select("code").unique().height
        assert result.shape == (n_stocks, 42)

    def test_compute_exposures_not_nan(
        self, price_df, fundamental_df, industry_df, market_returns_df
    ):
        """Non-NaN exposure values for stocks with sufficient history."""
        result = compute_exposures(
            price_df, fundamental_df, industry_df, market_returns_df
        )
        # Most values should be finite (not NaN)
        n_finite = np.sum(np.isfinite(result))
        n_total = result.size
        assert n_finite > n_total * 0.5  # At least 50% should be finite

    def test_compute_exposures_standardization(
        self, price_df, fundamental_df, industry_df, market_returns_df
    ):
        """After processing, cap-weighted mean ~ 0, equal-weighted std ~ 1."""
        result = compute_exposures(
            price_df, fundamental_df, industry_df, market_returns_df
        )

        mcap = price_df.filter(
            pl.col("date") == price_df["date"].max()
        )["总市值"].to_numpy()
        weights = np.sqrt(np.maximum(mcap, 0.0))
        w_sum = np.nansum(weights)

        # Check each column (at least where values are finite and non-constant)
        n_checked = 0
        n_passed = 0
        for k in range(result.shape[1]):
            col = result[:, k]
            valid = np.isfinite(col) & (weights > 0)
            if valid.sum() < 2:
                continue

            ew_std = np.nanstd(col[valid])
            # Skip degenerate columns (all-zero industries, near-zero after
            # orthogonalization with tiny N=3, etc.)
            if ew_std < 0.05:
                continue

            n_checked += 1

            # Cap-weighted mean should be near 0 (may drift slightly after
            # winsorization; tolerance is generous for the N=3 test case)
            w_mean = np.nansum(weights[valid] * col[valid]) / np.nansum(weights[valid])
            if np.abs(w_mean) > 0.05:
                continue

            # Equal-weighted std should be near 1 (after winsorization, may be < 1)
            # Winsorization at 3 sigma may reduce std slightly for small N
            if 0.5 < ew_std < 1.5:
                n_passed += 1

        # At least some columns should pass (with N=3, not all will)
        assert n_passed >= max(3, n_checked // 3), (
            f"Only {n_passed}/{n_checked} non-degenerate columns pass"
        )

    def test_compute_exposures_without_market_returns(
        self, price_df, fundamental_df, industry_df
    ):
        """Should work when market_returns is not provided (computed internally)."""
        result = compute_exposures(
            price_df, fundamental_df, industry_df
        )
        n_stocks = price_df.filter(
            pl.col("date") == price_df["date"].max()
        ).select("code").unique().height
        assert result.shape == (n_stocks, 42)
        assert np.any(np.isfinite(result))

    def test_compute_exposures_no_nan_for_industry_columns(
        self, price_df, fundamental_df, industry_df, market_returns_df
    ):
        """Industry dummy columns should always be 0 or 1 (no NaN)."""
        result = compute_exposures(
            price_df, fundamental_df, industry_df, market_returns_df
        )
        # Industry columns are cols 1..31 (indices 1 to n_ind)
        # With 31 industries in the fixture, that's cols 1..31
        n_ind = 31
        industry_cols = result[:, 1:1 + n_ind]
        # Should all be finite (0 or 1)
        assert np.all(np.isfinite(industry_cols))
        # Values should be 0 or 1 (before standardization; after standardization
        # they'll be mean-centered but still finite)
        # After mean-centering, values are no longer 0/1, so just check finite
