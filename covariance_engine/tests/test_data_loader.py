# covariance_engine/tests/test_data_loader.py
"""Tests for the data loader module (Module 1)."""
from unittest.mock import MagicMock, patch
import pytest
import polars as pl
import numpy as np
import os

from covariance_engine.data_loader import DataLoader, clean_suspend_returns


# ---------------------------------------------------------------------------
# Helper: MockResultData mimics baostock's ResultData for unit testing
# ---------------------------------------------------------------------------

class MockResultData:
    """Mimics baostock.data.resultset.ResultData for mocking."""

    def __init__(self, rows, error_code="0", error_msg="", fields=None):
        self.data = rows
        self._index = -1
        self.error_code = error_code
        self.error_msg = error_msg
        self.fields = fields or []
        self.cur_row_num = 0

    def next(self):
        """Advance to next row; return True if available, else False."""
        self._index += 1
        if self._index < len(self.data):
            self.cur_row_num = self._index + 1
            return True
        return False

    def get_row_data(self):
        """Return current row as list."""
        if 0 <= self._index < len(self.data):
            row = self.data[self._index]
            self.cur_row_num = self._index + 1
            return row
        return []


# ---------------------------------------------------------------------------
# Tests for clean_suspend_returns
# ---------------------------------------------------------------------------

class TestCleanSuspendReturns:
    """Tests for the clean_suspend_returns helper function."""

    def test_zero_volume_yields_nan(self):
        """Zero volume → daily_return is NaN."""
        df = pl.DataFrame({
            "code": ["000001.SZ"],
            "date": ["2024-01-02"],
            "close": [10.0],
            "preclose": [9.9],
            "volume": [0],
        })
        result = clean_suspend_returns(df)
        val = result["daily_return"][0]
        assert val is None or (isinstance(val, float) and np.isnan(val)), (
            f"Expected NaN for zero volume, got {val!r}"
        )

    def test_positive_volume_yields_correct_return(self):
        """Positive volume → daily_return = close/preclose - 1."""
        df = pl.DataFrame({
            "code": ["000001.SZ"],
            "date": ["2024-01-02"],
            "close": [10.0],
            "preclose": [9.9],
            "volume": [1_000_000],
        })
        result = clean_suspend_returns(df)
        expected = 10.0 / 9.9 - 1.0
        assert np.isclose(result["daily_return"][0], expected), (
            f"Expected {expected}, got {result['daily_return'][0]}"
        )

    def test_mixed_volume_dataframe(self):
        """Mixed zero/non-zero volumes handled correctly in one DataFrame."""
        df = pl.DataFrame({
            "code": ["A", "A", "B", "B"],
            "date": ["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-03"],
            "close": [10.0, 11.0, 20.0, 19.0],
            "preclose": [9.9, 10.0, 20.5, 20.0],
            "volume": [1_000_000, 0, 500_000, 800_000],
        })
        result = clean_suspend_returns(df)

        assert "daily_return" in result.columns
        # Row 0: volume>0 → 10/9.9 - 1
        assert np.isclose(result["daily_return"][0], 10.0 / 9.9 - 1)
        # Row 1: volume=0 → NaN
        val_1 = result["daily_return"][1]
        assert val_1 is None or np.isnan(val_1)
        # Row 2: volume>0 → 20/20.5 - 1
        assert np.isclose(result["daily_return"][2], 20.0 / 20.5 - 1)
        # Row 3: volume>0 → 19/20 - 1
        assert np.isclose(result["daily_return"][3], 19.0 / 20.0 - 1)


# ---------------------------------------------------------------------------
# Tests for DataLoader init
# ---------------------------------------------------------------------------

class TestDataLoaderInit:
    """Tests for DataLoader construction and config loading."""

    def test_init_loads_config_defaults(self):
        """Default config path loads correct parameters."""
        dl = DataLoader()
        assert dl.history_days == 756
        assert dl.min_listed_days == 252
        assert dl.exclude_st is True

    def test_init_loads_config_from_custom_path(self):
        """Custom config path works correctly."""
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "config.yaml"
        )
        dl = DataLoader(config_path=config_path)
        assert dl.history_days == 756
        assert dl.min_listed_days == 252


# ---------------------------------------------------------------------------
# Integration test with mocked baostock
# ---------------------------------------------------------------------------

class TestDataLoaderLoadAllMocked:
    """Integration test: mock all baostock calls, verify output structure."""

    MOCK_STOCK_CODES = ["sh.600000", "sh.600004", "sz.000001"]

    MOCK_KLINE_DATA = {
        "sh.600000": [
            ["2024-06-24", "sh.600000", "10.0", "10.5", "9.8", "10.2",
             "10.0", "1000000", "10200000", "0.5", "1"],
            ["2024-06-21", "sh.600000", "10.1", "10.3", "9.9", "10.0",
             "10.05", "800000", "8000000", "0.4", "1"],
            ["2024-06-20", "sh.600000", "9.9", "10.2", "9.8", "10.05",
             "10.0", "900000", "9045000", "0.45", "1"],
        ],
        "sh.600004": [
            ["2024-06-24", "sh.600004", "15.0", "15.5", "14.8", "15.2",
             "15.0", "500000", "7600000", "0.3", "1"],
            ["2024-06-21", "sh.600004", "14.8", "15.2", "14.6", "15.0",
             "14.9", "600000", "9000000", "0.35", "1"],
            ["2024-06-20", "sh.600004", "15.1", "15.3", "14.7", "14.8",
             "15.0", "0", "0", "0.0", "1"],
        ],
        "sz.000001": [
            # Only 2 rows — will be filtered by min_listed_days=252
            ["2024-06-24", "sz.000001", "8.0", "8.2", "7.9", "8.1",
             "8.0", "2000000", "16200000", "0.8", "1"],
        ],
    }

    MOCK_INDUSTRY_DATA = {
        "sh.600000": ["sh.600000", "银行", "SW"],
        "sh.600004": ["sh.600004", "交通运输", "SW"],
        "sz.000001": ["sz.000001", "银行", "SW"],
    }

    MOCK_STOCK_BASIC = {
        "sh.600000": ["sh.600000", "浦发银行", "1999-11-10", "", "1", "1"],
        "sh.600004": ["sh.600004", "白云机场", "2003-04-28", "", "1", "1"],
        "sz.000001": ["sz.000001", "平安银行", "1991-04-03", "", "1", "1"],
    }

    def _make_mock_bs(self):
        """Build a mocked baostock module."""
        mock_bs = MagicMock()

        # Mock login
        mock_login_result = MockResultData(rows=[])
        mock_login_result.error_code = "0"
        mock_bs.login.return_value = mock_login_result

        # Mock query_all_stock: return all stock codes
        all_stock_rows = [
            [code, "1", f"Stock_{i}"]
            for i, code in enumerate(self.MOCK_STOCK_CODES)
        ]
        mock_bs.query_all_stock.return_value = MockResultData(
            rows=all_stock_rows,
            fields=["code", "tradeStatus", "codeName"],
        )

        # Mock query_stock_basic: return basic info per code
        def _query_stock_basic(code="", code_name=""):
            row = self.MOCK_STOCK_BASIC.get(code)
            if row:
                return MockResultData(
                    rows=[row],
                    fields=["code", "codeName", "ipoDate", "outDate",
                            "type", "status"],
                )
            return MockResultData(rows=[], error_code="1", error_msg="not found")

        mock_bs.query_stock_basic.side_effect = _query_stock_basic

        # Mock query_history_k_data_plus: return K-line per code
        def _query_kline(code, fields, start_date=None, end_date=None,
                         frequency="d", adjustflag="3"):
            rows = self.MOCK_KLINE_DATA.get(code, [])
            return MockResultData(
                rows=rows,
                fields=["date", "code", "open", "high", "low", "close",
                        "preclose", "volume", "amount", "turn", "tradestatus"],
            )

        mock_bs.query_history_k_data_plus.side_effect = _query_kline

        # Mock query_stock_industry
        def _query_industry(code, date=""):
            row = self.MOCK_INDUSTRY_DATA.get(code)
            if row:
                return MockResultData(
                    rows=[row],
                    fields=["code", "industry", "industryClassification"],
                )
            return MockResultData(rows=[], error_code="1", error_msg="not found")

        mock_bs.query_stock_industry.side_effect = _query_industry

        mock_bs.logout = MagicMock()
        return mock_bs

    @patch("covariance_engine.data_loader.bs")
    def test_load_all_returns_three_keys(self, mock_bs):
        """Result dict has keys 'price', 'fundamental', 'industry'."""
        mock_bs.configure_mock(**self._make_mock_bs().__dict__)

        dl = DataLoader()
        result = dl.load_all("2024-06-24")

        assert isinstance(result, dict)
        assert set(result.keys()) == {"price", "fundamental", "industry"}

    @patch("covariance_engine.data_loader.bs")
    def test_load_all_price_structure(self, mock_bs):
        """Price DataFrame has expected columns and correct types."""
        mock_bs.configure_mock(**self._make_mock_bs().__dict__)

        dl = DataLoader()
        # Lower threshold so mock data (2–3 rows/stock) passes the filter
        dl.min_listed_days = 1
        result = dl.load_all("2024-06-24")
        price = result["price"]

        assert isinstance(price, pl.DataFrame)
        assert len(price) > 0

        expected_cols = {"date", "code", "open", "high", "low", "close",
                         "preclose", "volume", "amount", "turn",
                         "daily_return"}
        assert set(price.columns) == expected_cols, (
            f"Missing cols: {expected_cols - set(price.columns)}"
        )

        # Check types
        assert price.schema["date"] == pl.Utf8
        assert price.schema["code"] == pl.Utf8
        assert price.schema["close"] == pl.Float64
        assert price.schema["volume"] == pl.Float64
        assert price.schema["daily_return"] == pl.Float64

    @patch("covariance_engine.data_loader.bs")
    def test_load_all_industry_structure(self, mock_bs):
        """Industry DataFrame has code and industry columns."""
        mock_bs.configure_mock(**self._make_mock_bs().__dict__)

        dl = DataLoader()
        result = dl.load_all("2024-06-24")
        industry = result["industry"]

        assert isinstance(industry, pl.DataFrame)
        assert set(industry.columns) == {"code", "industry"}
        assert len(industry) > 0

    @patch("covariance_engine.data_loader.bs")
    def test_load_all_fundamental_structure(self, mock_bs):
        """Fundamental DataFrame has market cap columns."""
        mock_bs.configure_mock(**self._make_mock_bs().__dict__)

        dl = DataLoader()
        result = dl.load_all("2024-06-24")
        fundamental = result["fundamental"]

        assert isinstance(fundamental, pl.DataFrame)
        expected_cols = {"date", "code", "circulating_market_cap",
                         "total_market_cap"}
        assert set(fundamental.columns) == expected_cols

    @patch("covariance_engine.data_loader.bs")
    def test_load_all_filters_min_listed(self, mock_bs):
        """Stocks with < min_listed_days observations are excluded from price.

        Mock data: sh.600000 (3 rows), sh.600004 (3 rows), sz.000001 (2 rows).
        With min_listed_days=3, sz.000001 (2 obs) should be filtered out.
        """
        mock_bs.configure_mock(**self._make_mock_bs().__dict__)

        dl = DataLoader()
        dl.min_listed_days = 3
        result = dl.load_all("2024-06-24")
        price = result["price"]
        codes = price["code"].unique().to_list()

        # sz.000001 has 2 rows (< 3), should be filtered
        assert "sz.000001" not in codes, (
            f"sz.000001 should be filtered (2 obs < 3), got: {codes}"
        )
        # sh.600000 and sh.600004 have 3 rows each (>= 3), should remain
        assert "sh.600000" in codes
        assert "sh.600004" in codes

    @patch("covariance_engine.data_loader.bs")
    def test_load_all_saves_parquet(self, mock_bs, tmp_path, monkeypatch):
        """Parquet files are written to data/raw/."""
        mock_bs.configure_mock(**self._make_mock_bs().__dict__)

        # Override project root to temp dir for save
        dl = DataLoader()
        dl.min_listed_days = 1  # mock data has only 2–3 rows/stock
        monkeypatch.setattr(dl, "_project_root", str(tmp_path))

        dl.load_all("2024-06-24")

        raw_dir = tmp_path / "data" / "raw"
        files = os.listdir(str(raw_dir))
        parquet_files = [f for f in files if f.endswith(".parquet")]
        assert len(parquet_files) > 0
        # Check at least price is saved
        assert any("price" in f for f in parquet_files)

    @patch("covariance_engine.data_loader.bs")
    def test_load_all_handles_empty_kline_gracefully(self, mock_bs):
        """No K-line data returned should not crash."""
        mock_bs_obj = self._make_mock_bs()
        # Return empty for all stocks
        mock_bs_obj.query_history_k_data_plus.return_value = MockResultData(
            rows=[],
        )
        mock_bs.configure_mock(**mock_bs_obj.__dict__)

        dl = DataLoader()
        result = dl.load_all("2024-06-24")
        assert result["price"].shape == (0, 0) or len(result["price"]) == 0

    @patch("covariance_engine.data_loader.bs")
    def test_load_all_excludes_st_stocks(self, mock_bs):
        """ST stocks are excluded from all outputs."""
        mock_bs_obj = self._make_mock_bs()
        # Add an ST stock
        st_code = "sh.600666"
        mock_bs_obj.query_all_stock.return_value = MockResultData(
            rows=[
                ["sh.600000", "1", "浦发银行"],
                ["sh.600666", "1", "ST奥康"],
            ],
            fields=["code", "tradeStatus", "codeName"],
        )
        # Add basic info showing ST
        def _basic_with_st(code="", code_name=""):
            if code == st_code:
                return MockResultData(
                    rows=[[st_code, "ST奥康", "2010-01-01", "", "1", "1"]],
                    fields=["code", "codeName", "ipoDate", "outDate",
                            "type", "status"],
                )
            row = self.MOCK_STOCK_BASIC.get(code)
            if row:
                return MockResultData(
                    rows=[row],
                    fields=["code", "codeName", "ipoDate", "outDate",
                            "type", "status"],
                )
            return MockResultData(rows=[], error_code="1", error_msg="not found")

        mock_bs_obj.query_stock_basic.side_effect = _basic_with_st

        # Add some K-line for the ST stock too
        def _kline_with_st(code, fields, **kwargs):
            if code == st_code:
                return MockResultData(
                    rows=[["2024-06-24", st_code, "5.0", "5.2", "4.9", "5.1",
                           "5.0", "100000", "510000", "0.1", "1"]],
                )
            rows = self.MOCK_KLINE_DATA.get(code)
            if rows:
                return MockResultData(rows=rows)
            return MockResultData(rows=[])

        mock_bs_obj.query_history_k_data_plus.side_effect = _kline_with_st

        mock_bs.configure_mock(**mock_bs_obj.__dict__)

        dl = DataLoader()
        result = dl.load_all("2024-06-24")
        codes = result["price"]["code"].unique().to_list()
        assert st_code not in codes, f"ST stock {st_code} should be excluded"
