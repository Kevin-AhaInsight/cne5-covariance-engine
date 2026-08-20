"""Tests for local stock-return coverage gates."""
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from covariance_engine.errors import RiskModelInputError
from covariance_engine.return_quality import evaluate_return_quality


def _coverage_frame(*, valid: int, total: int) -> pl.DataFrame:
    return pl.DataFrame({
        "code": [f"sh.{index:06d}" for index in range(total)],
        "date": ["2026-07-30"] * total,
        "open": [10.0] * total,
        "close": [10.1] * total,
        "volume": [100.0] * total,
        "daily_return": [0.01] * valid + [None] * (total - valid),
    })


def _latest_day_missing_rows(
    *, prior_count: int, latest_count: int,
) -> pl.DataFrame:
    rows = []
    for day in range(1, 21):
        for stock in range(prior_count):
            rows.append({
                "code": f"sh.{stock:06d}",
                "date": f"2026-07-{day:02d}",
                "open": 10.0,
                "close": 10.1,
                "volume": 100.0,
                "daily_return": 0.01,
            })
    for stock in range(latest_count):
        rows.append({
            "code": f"sh.{stock:06d}",
            "date": "2026-07-30",
            "open": 10.0,
            "close": 10.1,
            "volume": 100.0,
            "daily_return": 0.01,
        })
    return pl.DataFrame(rows)


def test_return_coverage_at_least_ninety_percent_is_ok():
    metrics = evaluate_return_quality(_coverage_frame(valid=95, total=100))

    assert metrics["status"] == "ok"
    assert np.isclose(metrics["minimum_valid_return_ratio"], 0.95)


def test_return_coverage_between_eighty_and_ninety_warns():
    metrics = evaluate_return_quality(_coverage_frame(valid=85, total=100))

    assert metrics["status"] == "warning"
    assert np.isclose(metrics["minimum_valid_return_ratio"], 0.85)


def test_return_coverage_below_eighty_fails_closed():
    with pytest.raises(RiskModelInputError, match="return coverage"):
        evaluate_return_quality(_coverage_frame(valid=79, total=100))


def test_latest_row_coverage_below_ninety_fails_closed():
    frame = _latest_day_missing_rows(prior_count=100, latest_count=89)

    with pytest.raises(
        RiskModelInputError, match="latest price row coverage",
    ):
        evaluate_return_quality(frame)


def test_config_declares_only_local_return_quality_thresholds():
    config_path = Path(__file__).parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["return_quality"] == {
        "risk_lookback_days": 504,
        "valid_coverage_warning": 0.90,
        "valid_coverage_severe": 0.80,
        "latest_row_coverage_severe": 0.90,
        "latest_row_baseline_days": 20,
    }
