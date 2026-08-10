# covariance_engine/tests/test_data_loader.py
"""Tests for the data loader module (Module 1)."""
from unittest.mock import patch
import os

import numpy as np
import polars as pl
import pytest

import covariance_engine.fundamental_loader as fundamental_loader
from covariance_engine.data_loader import (
    DataLoader, clean_suspend_returns, merge_incremental_prices,
)
from covariance_engine.fundamental_loader import ensure_fundamental_cache


# ---------------------------------------------------------------------------
# Tests for clean_suspend_returns
# ---------------------------------------------------------------------------

class TestCleanSuspendReturns:
    """Tests for the clean_suspend_returns helper function."""

    def test_zero_volume_yields_nan(self):
        df = pl.DataFrame({
            "code": ["000001.SZ"],
            "date": ["2024-01-02"],
            "close": [10.0],
            "preclose": [9.9],
            "volume": [0],
        })
        result = clean_suspend_returns(df)
        val = result["daily_return"][0]
        assert val is None or (isinstance(val, float) and np.isnan(val))

    def test_positive_volume_yields_correct_return(self):
        df = pl.DataFrame({
            "code": ["000001.SZ"],
            "date": ["2024-01-02"],
            "close": [10.0],
            "preclose": [9.9],
            "volume": [1_000_000],
        })
        result = clean_suspend_returns(df)
        expected = 10.0 / 9.9 - 1.0
        assert np.isclose(result["daily_return"][0], expected)

    def test_mixed_volume_dataframe(self):
        df = pl.DataFrame({
            "code": ["A", "A", "B", "B"],
            "date": ["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-03"],
            "close": [10.0, 11.0, 20.0, 19.0],
            "preclose": [9.9, 10.0, 20.5, 20.0],
            "volume": [1_000_000, 0, 500_000, 800_000],
        })
        result = clean_suspend_returns(df)
        assert "daily_return" in result.columns
        assert np.isclose(result["daily_return"][0], 10.0 / 9.9 - 1)
        val_1 = result["daily_return"][1]
        assert val_1 is None or np.isnan(val_1)
        assert np.isclose(result["daily_return"][2], 20.0 / 20.5 - 1)
        assert np.isclose(result["daily_return"][3], 19.0 / 20.0 - 1)


# ---------------------------------------------------------------------------
# Tests for DataLoader init
# ---------------------------------------------------------------------------

class TestDataLoaderInit:
    """Tests for DataLoader construction and config loading."""

    def test_init_loads_config_defaults(self):
        dl = DataLoader()
        assert dl.history_days == 1281
        assert dl.min_listed_days == 252
        assert dl.exclude_st is True

    def test_init_loads_config_from_custom_path(self):
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "config.yaml"
        )
        dl = DataLoader(config_path=config_path)
        assert dl.history_days == 1281
        assert dl.min_listed_days == 252


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

MOCK_STOCK_CODES = ["sh.600000", "sh.600004", "sz.000001"]

MOCK_KLINE_ROWS = [
    {"code": "sh.600000", "date": "2024-06-24", "open": 10.0, "high": 10.5,
     "low": 9.8, "close": 10.2, "preclose": 10.0, "volume": 1_000_000.0,
     "amount": 10_200_000.0},
    {"code": "sh.600000", "date": "2024-06-21", "open": 10.1, "high": 10.3,
     "low": 9.9, "close": 10.0, "preclose": 10.05, "volume": 800_000.0,
     "amount": 8_000_000.0},
    {"code": "sh.600000", "date": "2024-06-20", "open": 9.9, "high": 10.2,
     "low": 9.8, "close": 10.05, "preclose": 10.0, "volume": 900_000.0,
     "amount": 9_045_000.0},
    {"code": "sh.600004", "date": "2024-06-24", "open": 15.0, "high": 15.5,
     "low": 14.8, "close": 15.2, "preclose": 15.0, "volume": 500_000.0,
     "amount": 7_600_000.0},
    {"code": "sh.600004", "date": "2024-06-21", "open": 14.8, "high": 15.2,
     "low": 14.6, "close": 15.0, "preclose": 14.9, "volume": 600_000.0,
     "amount": 9_000_000.0},
    {"code": "sh.600004", "date": "2024-06-20", "open": 15.1, "high": 15.3,
     "low": 14.7, "close": 14.8, "preclose": 15.0, "volume": 0.0,
     "amount": 0.0},
    {"code": "sz.000001", "date": "2024-06-24", "open": 8.0, "high": 8.2,
     "low": 7.9, "close": 8.1, "preclose": 8.0, "volume": 2_000_000.0,
     "amount": 16_200_000.0},
]


def _make_mock_sina_df():
    """Build a Polars DataFrame mimicking fetch_sina_klines output."""
    return pl.DataFrame(MOCK_KLINE_ROWS).with_columns(
        pl.lit(None).cast(pl.Float64).alias("turn"),
    )


def _setup_sw_cache(project_root, codes=MOCK_STOCK_CODES):
    """Write a cached SW industry Parquet so _load_industry returns known codes."""
    ref_dir = os.path.join(project_root, "data", "reference")
    os.makedirs(ref_dir, exist_ok=True)
    cache_path = os.path.join(ref_dir, "sw_industry.parquet")
    industry_df = pl.DataFrame(
        data=[(c, "银行") for c in codes],
        schema={"code": pl.Utf8, "industry": pl.Utf8},
        orient="row",
    )
    industry_df.write_parquet(cache_path, compression="zstd")
    market_cap_df = pl.DataFrame({
        "code": codes,
        "close": [10.0] * len(codes),
        "total_market_cap": [1.0e10] * len(codes),
    })
    market_cap_df.write_parquet(
        os.path.join(ref_dir, "market_cap_snapshot.parquet"),
        compression="zstd",
    )


# ---------------------------------------------------------------------------
# Integration tests with mocked Sina loader
# ---------------------------------------------------------------------------

class TestDataLoaderLoadAllMocked:
    """Integration tests mocking fetch_sina_klines instead of baostock."""

    @patch("covariance_engine.sina_loader.fetch_sina_klines")
    def test_load_all_returns_three_keys(
        self, mock_fetch, tmp_path, monkeypatch,
    ):
        mock_fetch.return_value = _make_mock_sina_df()
        _setup_sw_cache(str(tmp_path))

        dl = DataLoader()
        dl.min_listed_days = 1
        monkeypatch.setattr(dl, "_project_root", str(tmp_path))
        result = dl.load_all("2024-06-24")

        assert set(result.keys()) == {"price", "fundamental", "industry"}

    @patch("covariance_engine.sina_loader.fetch_sina_klines")
    def test_load_all_price_structure(
        self, mock_fetch, tmp_path, monkeypatch,
    ):
        mock_fetch.return_value = _make_mock_sina_df()
        _setup_sw_cache(str(tmp_path))

        dl = DataLoader()
        dl.min_listed_days = 1
        monkeypatch.setattr(dl, "_project_root", str(tmp_path))
        result = dl.load_all("2024-06-24")
        price = result["price"]

        assert isinstance(price, pl.DataFrame)
        assert len(price) > 0

        expected_cols = {"date", "code", "open", "high", "low", "close",
                         "preclose", "volume", "amount", "turn",
                         "daily_return"}
        assert set(price.columns) == expected_cols

        assert price.schema["date"] == pl.Utf8
        assert price.schema["code"] == pl.Utf8
        assert price.schema["close"] == pl.Float64
        assert price.schema["volume"] == pl.Float64
        assert price.schema["daily_return"] == pl.Float64

    @patch("covariance_engine.sina_loader.fetch_sina_klines")
    def test_load_all_industry_structure(
        self, mock_fetch, tmp_path, monkeypatch,
    ):
        mock_fetch.return_value = _make_mock_sina_df()
        _setup_sw_cache(str(tmp_path))

        dl = DataLoader()
        dl.min_listed_days = 1
        monkeypatch.setattr(dl, "_project_root", str(tmp_path))
        result = dl.load_all("2024-06-24")
        industry = result["industry"]

        assert isinstance(industry, pl.DataFrame)
        assert set(industry.columns) == {"code", "industry"}
        assert len(industry) > 0
        assert "银行" in industry["industry"].to_list()

    @patch("covariance_engine.sina_loader.fetch_sina_klines")
    def test_load_all_fundamental_structure(
        self, mock_fetch, tmp_path, monkeypatch,
    ):
        mock_fetch.return_value = _make_mock_sina_df()
        _setup_sw_cache(str(tmp_path))

        dl = DataLoader()
        monkeypatch.setattr(dl, "_project_root", str(tmp_path))
        result = dl.load_all("2024-06-24")
        fundamental = result["fundamental"]

        assert isinstance(fundamental, pl.DataFrame)
        expected_cols = {"date", "code", "circulating_market_cap",
                         "total_market_cap"}
        assert set(fundamental.columns) == expected_cols

    @patch("covariance_engine.sina_loader.fetch_sina_klines")
    def test_load_all_filters_min_listed(
        self, mock_fetch, tmp_path, monkeypatch,
    ):
        """Stocks with < min_listed_days observations are excluded.

        Mock data: sh.600000 (3 rows), sh.600004 (3 rows), sz.000001 (1 row).
        With min_listed_days=3, sz.000001 (1 obs) should be filtered out.
        """
        mock_fetch.return_value = _make_mock_sina_df()
        _setup_sw_cache(str(tmp_path))

        dl = DataLoader()
        dl.min_listed_days = 3
        monkeypatch.setattr(dl, "_project_root", str(tmp_path))
        result = dl.load_all("2024-06-24")
        price = result["price"]
        codes = price["code"].unique().to_list()

        assert "sz.000001" not in codes
        assert "sh.600000" in codes
        assert "sh.600004" in codes

    @patch("covariance_engine.sina_loader.fetch_sina_klines")
    def test_load_all_saves_parquet(
        self, mock_fetch, tmp_path, monkeypatch,
    ):
        mock_fetch.return_value = _make_mock_sina_df()
        _setup_sw_cache(str(tmp_path))

        dl = DataLoader()
        dl.min_listed_days = 1
        monkeypatch.setattr(dl, "_project_root", str(tmp_path))

        dl.load_all("2024-06-24")

        raw_dir = tmp_path / "data" / "raw"
        files = os.listdir(str(raw_dir))
        parquet_files = [f for f in files if f.endswith(".parquet")]
        assert len(parquet_files) > 0
        assert any("price" in f for f in parquet_files)

    @patch("covariance_engine.sina_loader.fetch_sina_klines")
    def test_load_all_handles_empty_kline_gracefully(
        self, mock_fetch, tmp_path, monkeypatch,
    ):
        """Empty K-line result should not crash."""
        mock_fetch.return_value = pl.DataFrame(
            schema={
                "code": pl.Utf8, "date": pl.Utf8,
                "open": pl.Float64, "high": pl.Float64, "low": pl.Float64,
                "close": pl.Float64, "preclose": pl.Float64,
                "volume": pl.Float64, "amount": pl.Float64, "turn": pl.Float64,
            },
        )
        _setup_sw_cache(str(tmp_path))

        dl = DataLoader()
        monkeypatch.setattr(dl, "_project_root", str(tmp_path))
        result = dl.load_all("2024-06-24")
        assert result["price"].shape == (0, 0) or len(result["price"]) == 0


def test_fundamental_cache_matches_numeric_requests_to_prefixed_codes(
    tmp_path, monkeypatch,
):
    cache_dir = tmp_path / "data" / "reference"
    cache_dir.mkdir(parents=True)
    cached = pl.DataFrame({
        "code": ["sh.600519", "sz.000001"],
        "股东权益": [1.0, 2.0],
        "净利润": [1.0, 2.0],
        "营业总收入": [1.0, 2.0],
        "经营活动现金流": [1.0, 2.0],
        "资产负债率": [10.0, 20.0],
    })
    cached.write_parquet(cache_dir / "fundamentals.parquet")
    monkeypatch.setattr(
        "covariance_engine.fundamental_loader.ak.stock_financial_abstract",
        lambda symbol: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    result = ensure_fundamental_cache(
        ["600519", "000001"], str(tmp_path)
    )

    assert result["code"].to_list() == ["sh.600519", "sz.000001"]


def test_build_market_cap_history_uses_stable_share_count():
    price = pl.DataFrame({
        "code": ["sh.600000", "sh.600000"],
        "date": ["2024-01-02", "2024-01-03"],
        "close": [10.0, 11.0],
        "volume": [100.0, 10_000.0],
    })
    snapshot = pl.DataFrame({
        "code": ["sh.600000"],
        "close": [10.0],
        "total_market_cap": [1_000.0],
    })

    result = fundamental_loader.build_market_cap_history(price, snapshot)

    assert result["total_market_cap"].to_list() == pytest.approx([1_000.0, 1_100.0])


def test_load_market_cap_snapshot_uses_existing_cache(tmp_path, monkeypatch):
    cache_dir = tmp_path / "data" / "reference"
    cache_dir.mkdir(parents=True)
    expected = pl.DataFrame({
        "code": ["sh.600000"],
        "close": [10.0],
        "total_market_cap": [1_000.0],
    })
    expected.write_parquet(cache_dir / "market_cap_snapshot.parquet")
    monkeypatch.setattr(
        "covariance_engine.fundamental_loader.ak.stock_zh_a_spot_em",
        lambda: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    result = fundamental_loader.load_market_cap_snapshot(str(tmp_path))

    assert result.to_dict(as_series=False) == expected.to_dict(as_series=False)


def test_data_loader_fundamental_does_not_treat_volume_as_shares(
    tmp_path, monkeypatch,
):
    price = pl.DataFrame({
        "code": ["sh.600000", "sh.600000"],
        "date": ["2024-01-02", "2024-01-03"],
        "close": [10.0, 10.0],
        "volume": [100.0, 10_000.0],
        "turn": [None, None],
    })
    snapshot = pl.DataFrame({
        "code": ["sh.600000"],
        "close": [10.0],
        "total_market_cap": [1_000.0],
    })
    monkeypatch.setattr(
        fundamental_loader, "load_market_cap_snapshot", lambda root: snapshot
    )
    loader = DataLoader()
    monkeypatch.setattr(loader, "_project_root", str(tmp_path))

    result = loader._load_fundamental(price)

    assert result["total_market_cap"].to_list() == pytest.approx([1_000.0, 1_000.0])


def test_sina_market_cap_rows_are_converted_from_ten_thousand_yuan():
    rows = [{"symbol": "sh600000", "trade": "10.0", "mktcap": 123.45}]

    result = fundamental_loader._sina_rows_to_market_cap_snapshot(rows)

    assert result["code"].to_list() == ["sh.600000"]
    assert result["close"].to_list() == pytest.approx([10.0])
    assert result["total_market_cap"].to_list() == pytest.approx([1_234_500.0])


def test_market_cap_snapshot_falls_back_to_sina(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "covariance_engine.fundamental_loader.ak.stock_zh_a_spot_em",
        lambda: (_ for _ in ()).throw(RuntimeError("eastmoney unavailable")),
    )
    expected = pl.DataFrame({
        "code": ["sh.600000"],
        "close": [10.0],
        "total_market_cap": [1_000.0],
    })
    monkeypatch.setattr(
        fundamental_loader, "_fetch_sina_market_cap_snapshot", lambda: expected
    )

    result = fundamental_loader.load_market_cap_snapshot(
        str(tmp_path), force_refresh=True
    )

    assert result.to_dict(as_series=False) == expected.to_dict(as_series=False)


def test_update_price_preserves_long_history_and_prefers_daily_cache(
    tmp_path, monkeypatch,
):
    raw_dir = tmp_path / "data" / "raw"
    ref_dir = tmp_path / "data" / "reference"
    raw_dir.mkdir(parents=True)
    ref_dir.mkdir(parents=True)
    columns = {
        "code": ["sh.600000", "sh.600000"],
        "date": ["2024-01-02", "2026-07-30"],
        "open": [10.0, 20.0], "high": [10.0, 20.0],
        "low": [10.0, 20.0], "close": [10.0, 20.0],
        "preclose": [9.0, 19.0], "volume": [100.0, 200.0],
        "amount": [1_000.0, 4_000.0], "turn": [1.0, 2.0],
        "daily_return": [1 / 9, 1 / 19],
    }
    pl.DataFrame({key: [values[1]] for key, values in columns.items()}).write_parquet(
        raw_dir / "price_2026-07-30.parquet"
    )
    pl.DataFrame(columns).write_parquet(ref_dir / "price_history.parquet")

    loader = DataLoader()
    loader.min_listed_days = 1
    loader.history_days = 1
    monkeypatch.setattr(loader, "_project_root", str(tmp_path))

    result = loader.update_price("2026-07-30")

    assert result["date"].to_list() == ["2024-01-02", "2026-07-30"]
    assert result.filter(pl.col("date") == "2026-07-30")["close"][0] == 20.0


def test_incremental_merge_fills_missing_code_on_existing_date():
    existing = pl.DataFrame({
        "date": ["2026-07-30"], "code": ["sh.600000"], "close": [10.0],
    })
    fetched = pl.DataFrame({
        "date": ["2026-07-30", "2026-07-30"],
        "code": ["sh.600000", "sz.000001"], "close": [99.0, 20.0],
    })

    result = merge_incremental_prices(existing, fetched)

    assert result.sort("code")["code"].to_list() == ["sh.600000", "sz.000001"]
    assert result.filter(pl.col("code") == "sh.600000")["close"][0] == 10.0


def _price_cache_frame(dates):
    count = len(dates)
    return pl.DataFrame({
        "code": ["sh.600000"] * count,
        "date": dates,
        "open": [10.0] * count,
        "high": [10.2] * count,
        "low": [9.8] * count,
        "close": [10.1] * count,
        "preclose": [10.0] * count,
        "volume": [100.0] * count,
        "amount": [1_000.0] * count,
        "turn": [None] * count,
        "daily_return": [0.01] * count,
    })


def _marker_finalizer(frame):
    return frame.with_columns(pl.lit(True).alias("_return_quality_applied"))


@patch("covariance_engine.sina_loader.fetch_sina_klines")
def test_load_all_applies_return_quality_finalizer(
    mock_fetch, tmp_path, monkeypatch,
):
    mock_fetch.return_value = _make_mock_sina_df()
    _setup_sw_cache(str(tmp_path))
    loader = DataLoader()
    loader.min_listed_days = 1
    monkeypatch.setattr(loader, "_project_root", str(tmp_path))
    monkeypatch.setattr(
        loader, "_finalize_price_returns", _marker_finalizer, raising=False,
    )

    result = loader.load_all("2024-06-24")["price"]

    assert result["_return_quality_applied"].all()


def test_update_price_cached_path_applies_return_quality_finalizer(
    tmp_path, monkeypatch,
):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    _price_cache_frame(["2026-07-30"]).write_parquet(
        raw_dir / "price_2026-07-30.parquet"
    )
    loader = DataLoader()
    loader.min_listed_days = 1
    monkeypatch.setattr(loader, "_project_root", str(tmp_path))
    monkeypatch.setattr(
        loader, "_finalize_price_returns", _marker_finalizer, raising=False,
    )

    result = loader.update_price("2026-07-30")

    assert result["_return_quality_applied"].all()


@patch("covariance_engine.sina_loader.fetch_sina_klines")
def test_update_price_probe_skip_applies_return_quality_finalizer(
    mock_fetch, tmp_path, monkeypatch,
):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    cached = _price_cache_frame(["2026-07-29"])
    cached.write_parquet(raw_dir / "price_2026-07-29.parquet")
    mock_fetch.return_value = cached.drop("daily_return")
    loader = DataLoader()
    loader.min_listed_days = 1
    monkeypatch.setattr(loader, "_project_root", str(tmp_path))
    monkeypatch.setattr(
        loader, "_finalize_price_returns", _marker_finalizer, raising=False,
    )

    result = loader.update_price("2026-07-30")

    assert result["_return_quality_applied"].all()


@patch("covariance_engine.sina_loader.fetch_sina_klines")
def test_update_price_incremental_merge_applies_return_quality_finalizer(
    mock_fetch, tmp_path, monkeypatch,
):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    _price_cache_frame(["2026-07-29"]).write_parquet(
        raw_dir / "price_2026-07-29.parquet"
    )
    _setup_sw_cache(str(tmp_path), codes=["sh.600000"])
    fetched = _price_cache_frame(["2026-07-29", "2026-07-30"]).drop(
        "daily_return"
    )
    mock_fetch.return_value = fetched
    loader = DataLoader()
    loader.min_listed_days = 1
    monkeypatch.setattr(loader, "_project_root", str(tmp_path))
    monkeypatch.setattr(
        loader, "_finalize_price_returns", _marker_finalizer, raising=False,
    )

    result = loader.update_price("2026-07-30")

    assert result["_return_quality_applied"].all()
    assert result["date"].max() == "2026-07-30"


@patch("covariance_engine.sina_loader.fetch_sina_klines")
def test_update_price_zero_new_rows_applies_return_quality_finalizer(
    mock_fetch, tmp_path, monkeypatch,
):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    cached = _price_cache_frame(["2026-07-29"])
    cached.write_parquet(raw_dir / "price_2026-07-29.parquet")
    _setup_sw_cache(str(tmp_path), codes=["sh.600000"])
    probe = _price_cache_frame(["2026-07-30"]).drop("daily_return")
    full = cached.drop("daily_return")
    mock_fetch.side_effect = [probe, full]
    loader = DataLoader()
    loader.min_listed_days = 1
    monkeypatch.setattr(loader, "_project_root", str(tmp_path))
    monkeypatch.setattr(
        loader, "_finalize_price_returns", _marker_finalizer, raising=False,
    )

    result = loader.update_price("2026-07-30")

    assert result["_return_quality_applied"].all()
