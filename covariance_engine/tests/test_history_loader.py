from __future__ import annotations

import pandas as pd
import polars as pl
import pytest
from covariance_engine.fundamental_loader import (
    build_market_cap_history,
    build_point_in_time_market_cap_history,
)

from covariance_engine.history_loader import (
    _parse_eastmoney_klines,
    parse_income_statement_year,
    fetch_price_history_one,
    merge_price_history,
    parse_financial_abstract_history,
    parse_balance_sheet_year,
    parse_cashflow_statement_year,
    combine_financial_statement_frames,
)


def test_merge_price_history_prefers_validated_local_overlap():
    local = pl.DataFrame({
        "date": ["2020-01-02"],
        "code": ["sh.600000"],
        "close": [10.0],
    })
    remote = pl.DataFrame({
        "date": ["2020-01-02", "2020-01-03"],
        "code": ["sh.600000", "sh.600000"],
        "close": [99.0, 11.0],
    })

    result = merge_price_history(local, remote)

    assert result.filter(pl.col("date") == "2020-01-02")["close"][0] == 10.0
    assert result.filter(pl.col("date") == "2020-01-03")["close"][0] == 11.0


def test_merge_price_history_fills_null_turnover_from_remote_overlap():
    local = pl.DataFrame({
        "date": ["2020-01-02"], "code": ["sh.600000"],
        "close": [10.0], "turn": [None],
    })
    remote = pl.DataFrame({
        "date": ["2020-01-02"], "code": ["sh.600000"],
        "close": [99.0], "turn": [2.5],
    })

    result = merge_price_history(local, remote)

    assert result["close"][0] == 10.0
    assert result["turn"][0] == 2.5


def test_parse_financial_history_uses_conservative_availability_date():
    raw = pd.DataFrame({
        "indicator": ["EPS", "Revenue", "unused", "Net Income"],
        "description": ["", "", "", ""],
        "2023-12-31": [1.2, 100.0, 0.0, 12.0],
        "2022-12-31": [1.0, 90.0, 0.0, 10.0],
    })

    result = parse_financial_abstract_history("600000", raw)

    assert result["code"].to_list() == ["sh.600000", "sh.600000"]
    assert result["report_date"].to_list() == ["2022-12-31", "2023-12-31"]
    assert result["available_date"].to_list() == ["2023-05-01", "2024-05-01"]
    assert result["revenue"].to_list() == [90.0, 100.0]
    assert result["net_income"].to_list() == [10.0, 12.0]
    assert result["eps"].to_list() == [1.0, 1.2]


def test_price_history_uses_akshare_without_calling_baostock(monkeypatch):
    expected = pl.DataFrame({"code": ["bj.430047"], "date": ["2024-01-02"]})
    monkeypatch.setattr(
        "covariance_engine.history_loader._fetch_baostock_history",
        lambda *args: (_ for _ in ()).throw(AssertionError("must not be called")),
    )
    monkeypatch.setattr(
        "covariance_engine.history_loader._fetch_akshare_history",
        lambda *args: expected,
    )

    result = fetch_price_history_one("bj.430047", "2024-01-01", "2024-01-31")

    assert result.to_dict(as_series=False) == expected.to_dict(as_series=False)


def test_parse_eastmoney_history_normalizes_columns():
    payload = {"data": {"klines": [
        "2024-01-02,10,11,12,9,100,1100,0,10,1,2.5"
    ]}}

    result = _parse_eastmoney_klines("sh.600000", payload)

    assert result["code"].to_list() == ["sh.600000"]
    assert result["close"].to_list() == [11.0]
    assert result["preclose"].to_list() == pytest.approx([10.0])
    assert result["turn"].to_list() == [2.5]


def test_parse_income_statement_year_uses_actual_announcement_date():
    raw = pd.DataFrame({
        "股票代码": ["600000"], "营业总收入": [100.0],
        "净利润": [10.0], "公告日期": [pd.Timestamp("2024-03-29")],
    })

    result = parse_income_statement_year(raw, 2023)

    assert result["report_date"].to_list() == ["2023-12-31"]
    assert result["available_date"].to_list() == ["2024-03-29"]
    assert result["revenue"].to_list() == [100.0]


def test_balance_and_cashflow_parsers_preserve_announcement_dates():
    balance = pd.DataFrame({
        "股票代码": ["600000"], "公告日期": [pd.Timestamp("2024-04-02")],
        "股东权益合计": [60.0], "资产-总资产": [100.0],
        "负债-总负债": [40.0],
    })
    cashflow = pd.DataFrame({
        "股票代码": ["600000"], "公告日期": [pd.Timestamp("2024-03-30")],
        "经营性现金流-现金流量净额": [12.0],
    })

    balance_result = parse_balance_sheet_year(balance, 2023)
    cashflow_result = parse_cashflow_statement_year(cashflow, 2023)

    assert balance_result["available_date"].to_list() == ["2024-04-02"]
    assert balance_result["equity"].to_list() == [60.0]
    assert balance_result["total_assets"].to_list() == [100.0]
    assert balance_result["total_liabilities"].to_list() == [40.0]
    assert cashflow_result["available_date"].to_list() == ["2024-03-30"]
    assert cashflow_result["operating_cashflow"].to_list() == [12.0]


def test_statement_merge_waits_until_all_inputs_are_public():
    income = parse_income_statement_year(pd.DataFrame({
        "股票代码": ["600000"], "营业总收入": [100.0],
        "净利润": [10.0], "公告日期": [pd.Timestamp("2024-03-29")],
    }), 2023)
    balance = parse_balance_sheet_year(pd.DataFrame({
        "股票代码": ["600000"], "公告日期": [pd.Timestamp("2024-04-02")],
        "股东权益合计": [60.0], "资产-总资产": [100.0],
        "负债-总负债": [40.0],
    }), 2023)
    cashflow = parse_cashflow_statement_year(pd.DataFrame({
        "股票代码": ["600000"], "公告日期": [pd.Timestamp("2024-03-30")],
        "经营性现金流-现金流量净额": [12.0],
    }), 2023)

    result = combine_financial_statement_frames(income, balance, cashflow)

    assert result["available_date"].to_list() == ["2024-04-02"]
    assert result["net_income"].to_list() == [10.0]
    assert result["equity"].to_list() == [60.0]
    assert result["operating_cashflow"].to_list() == [12.0]


def test_market_cap_history_does_not_backcast_current_share_snapshot():
    prices = pl.DataFrame({
        "code": ["a", "a", "b", "b"],
        "date": ["2024-01-01", "2024-01-02"] * 2,
        "close": [2.0, 2.0, 3.0, 3.0],
        "volume": [100.0, 100.0, 100.0, 100.0],
        "turn": [1.0, None, None, None],
    })
    dated = pl.DataFrame({
        "code": ["b"], "date": ["2024-01-02"], "total_shares": [50.0],
    })

    result = build_point_in_time_market_cap_history(prices, dated)

    assert result.filter(
        (pl.col("code") == "a") & (pl.col("date") == "2024-01-02")
    )["total_market_cap"][0] == 20000.0
    assert result.filter(
        (pl.col("code") == "b") & (pl.col("date") == "2024-01-01")
    )["total_market_cap"].is_null()[0]
    assert result.filter(
        (pl.col("code") == "b") & (pl.col("date") == "2024-01-02")
    )["total_market_cap"][0] == 150.0


def test_market_cap_history_revalues_current_shares_at_historical_closes():
    prices = pl.DataFrame({
        "code": ["a", "a"],
        "date": ["2024-01-01", "2024-01-02"],
        "close": [10.0, 12.0],
    })
    snapshot = pl.DataFrame({
        "code": ["a"], "close": [20.0], "total_market_cap": [2000.0],
    })

    result = build_market_cap_history(prices, snapshot)

    assert result["total_market_cap"].to_list() == [1000.0, 1200.0]


def test_market_cap_history_does_not_invent_missing_snapshot_shares():
    prices = pl.DataFrame({
        "code": ["a", "b"],
        "date": ["2024-01-02", "2024-01-02"],
        "close": [12.0, 8.0],
    })
    snapshot = pl.DataFrame({
        "code": ["a"], "close": [20.0], "total_market_cap": [2000.0],
    })

    result = build_market_cap_history(prices, snapshot)

    missing_cap = result.filter(pl.col("code") == "b")["total_market_cap"]
    assert missing_cap.is_null()[0]
