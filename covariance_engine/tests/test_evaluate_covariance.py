from __future__ import annotations

import numpy as np
import pytest

from covariance_engine.tests.evaluate_covariance import (
    CNE5D_BIAS_WINDOW,
    _latest_archive_root,
    compare_models,
    has_strict_history,
    weighted_mean_bias,
    rolling_bias_stats,
    STRICT_ARCHIVE_DAYS,
)


def test_latest_archive_prefers_more_complete_namespace_on_same_end_date(
    tmp_path,
):
    versioned = tmp_path / "v2_proxy"
    versioned.mkdir()
    for date in ("2024-01-01", "2024-01-02", "2024-01-03"):
        (versioned / f"exposures_{date}.parquet").touch()
    for date in ("2024-01-02", "2024-01-03"):
        (tmp_path / f"exposures_{date}.parquet").touch()

    assert _latest_archive_root(tmp_path) == versioned


def test_cne5d_bias_uses_twelve_month_window_in_daily_observations():
    assert CNE5D_BIAS_WINDOW == 252


def test_weighted_bias_mean_uses_market_caps():
    assert np.isclose(
        weighted_mean_bias(np.array([0.5, 1.0]), np.array([1.0, 9.0])),
        0.95,
    )


def test_common_sample_requires_same_dates_and_portfolios():
    old = {"dates": ["a"], "portfolio_ids": [1, 2]}
    new = {"dates": ["b"], "portfolio_ids": [1, 2]}
    with pytest.raises(ValueError):
        compare_models(old, new)


def test_strict_history_gate_includes_exposure_risk_and_bias_windows():
    assert not has_strict_history(525 + 504 + 252 - 1)
    assert has_strict_history(525 + 504 + 252)
    assert STRICT_ARCHIVE_DAYS == 504 + 252 + 1


def test_bias_statistic_detects_over_and_under_scaled_forecasts():
    rng = np.random.default_rng(42)
    realized = rng.normal(size=(120, 20))
    correct = rolling_bias_stats(realized, np.ones_like(realized), window=60)
    over = rolling_bias_stats(realized, np.full_like(realized, 2.0), window=60)
    under = rolling_bias_stats(realized, np.full_like(realized, 0.5), window=60)

    assert np.mean(over["mean_bias"]) < np.mean(correct["mean_bias"])
    assert np.mean(under["mean_bias"]) > np.mean(correct["mean_bias"])
