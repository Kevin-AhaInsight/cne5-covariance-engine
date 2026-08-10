"""Tests for historical return quality controls."""
from datetime import date, timedelta

import numpy as np
import polars as pl

from covariance_engine.return_quality import (
    CORRECTION_SCHEMA,
    apply_return_corrections,
    detect_suspicious_returns,
)


def _history_with_event(
    *,
    event_return: float = -0.6694,
    event_open: float = 112.01,
    event_close: float = 111.42,
    prior_rows: int = 60,
) -> pl.DataFrame:
    event_date = date(2025, 7, 29)
    dates = [
        (event_date - timedelta(days=prior_rows - index)).isoformat()
        for index in range(prior_rows)
    ] + [event_date.isoformat()]
    ordinary = [100.0] * prior_rows
    return pl.DataFrame({
        "code": ["sz.002594"] * (prior_rows + 1),
        "date": dates,
        "open": ordinary + [event_open],
        "high": ordinary + [112.50],
        "low": ordinary + [109.77],
        "close": ordinary + [event_close],
        "preclose": ordinary + [337.00],
        "volume": [1_000_000.0] * (prior_rows + 1),
        "amount": [100_000_000.0] * (prior_rows + 1),
        "daily_return": [0.0] * prior_rows + [event_return],
    })


def test_detects_mature_negative_gap_with_normal_intraday_move():
    result = detect_suspicious_returns(_history_with_event())

    assert result.select("code", "date").rows() == [
        ("sz.002594", "2025-07-29"),
    ]
    assert result["original_return"].to_list() == [-0.6694]


def test_does_not_flag_ipo_or_normal_twenty_percent_limit():
    assert detect_suspicious_returns(
        _history_with_event(prior_rows=0)
    ).is_empty()
    assert detect_suspicious_returns(
        _history_with_event(event_return=-0.20)
    ).is_empty()


def test_does_not_flag_large_intraday_collapse_as_ex_rights_candidate():
    frame = _history_with_event(event_open=150.0, event_close=111.42)

    assert detect_suspicious_returns(frame).is_empty()


def test_verified_correction_updates_return_and_implied_preclose():
    prices = _history_with_event()
    corrections = pl.DataFrame({
        "code": ["sz.002594"],
        "date": ["2025-07-29"],
        "original_return": [-0.6694],
        "corrected_return": [0.00369336],
        "status": ["verified"],
        "source": ["akshare_eastmoney"],
        "checked_at": ["2026-08-10T00:00:00+00:00"],
    }, schema=CORRECTION_SCHEMA)

    result = apply_return_corrections(prices, corrections)
    row = result.filter(pl.col("date") == "2025-07-29").row(0, named=True)

    assert np.isclose(row["daily_return"], 0.00369336)
    assert np.isclose(row["preclose"], row["close"] / 1.00369336)


def test_unresolved_correction_sets_only_daily_return_missing():
    prices = _history_with_event()
    corrections = pl.DataFrame({
        "code": ["sz.002594"],
        "date": ["2025-07-29"],
        "original_return": [-0.6694],
        "corrected_return": [None],
        "status": ["unresolved"],
        "source": ["unresolved"],
        "checked_at": ["2026-08-10T00:00:00+00:00"],
    }, schema=CORRECTION_SCHEMA)

    result = apply_return_corrections(prices, corrections)
    row = result.filter(pl.col("date") == "2025-07-29").row(0, named=True)

    assert row["daily_return"] is None
    assert row["preclose"] == 337.0
    assert row["close"] == 111.42
