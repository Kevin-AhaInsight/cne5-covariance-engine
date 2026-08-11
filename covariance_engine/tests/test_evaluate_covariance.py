from __future__ import annotations

import json

import numpy as np
import pytest

from covariance_engine.exposure_history import MODEL_VERSION
from covariance_engine.tests import evaluate_covariance as evaluator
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


def test_latest_archive_prefers_current_model_version(tmp_path):
    old = tmp_path / "v2_000_old"
    current = tmp_path / "v2_zzz_current"
    old.mkdir()
    current.mkdir()
    for root in (old, current):
        (root / "exposures_2024-01-03.parquet").touch()
    (old / "manifest.json").write_text(json.dumps({
        "model_version": "2026.08.06.1",
    }), encoding="utf-8")
    (current / "manifest.json").write_text(json.dumps({
        "model_version": MODEL_VERSION,
    }), encoding="utf-8")

    assert _latest_archive_root(tmp_path) == current


def test_cne5d_bias_uses_twelve_trading_day_window():
    assert CNE5D_BIAS_WINDOW == 12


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
    assert not has_strict_history(525 + 504 + 12 - 1)
    assert has_strict_history(525 + 504 + 12)
    assert STRICT_ARCHIVE_DAYS == 504 + 12 + 1


def test_trailing_mean_requires_complete_sixty_three_day_window():
    values = np.arange(1.0, 65.0)

    result = evaluator.trailing_mean(values, window=63)

    assert len(result) == len(values)
    assert np.isnan(result[:62]).all()
    assert np.isclose(result[62], np.mean(values[:63]))
    assert np.isclose(result[63], np.mean(values[1:64]))


def test_summary_uses_smoothed_cne5d_statistic_series():
    values = np.ones(64)
    values[-1] = 100.0
    stats = {
        name: values.copy()
        for name in ("mean_bias", "mrad", "p5_bias", "p95_bias")
    }

    result = evaluator._summarize(stats)

    expected = np.mean([1.0, np.mean(values[1:64])])
    assert np.isclose(result["mean_bias"], expected)


def test_fixed_weight_portfolio_returns_treat_missing_stock_return_as_zero():
    returns = np.array([[0.01, np.nan], [np.inf, -0.02]])
    portfolios = np.array([[0.5, 0.5]])

    result = evaluator.fixed_weight_portfolio_returns(returns, portfolios)

    np.testing.assert_allclose(result[:, 0], [0.005, -0.01])


def test_bias_statistic_detects_over_and_under_scaled_forecasts():
    rng = np.random.default_rng(42)
    realized = rng.normal(size=(120, 20))
    correct = rolling_bias_stats(realized, np.ones_like(realized), window=60)
    over = rolling_bias_stats(realized, np.full_like(realized, 2.0), window=60)
    under = rolling_bias_stats(realized, np.full_like(realized, 0.5), window=60)

    assert np.mean(over["mean_bias"]) < np.mean(correct["mean_bias"])
    assert np.mean(under["mean_bias"]) > np.mean(correct["mean_bias"])


def test_progress_message_reports_elapsed_and_eta():
    assert evaluator._progress_message("daily_exposure", 10, 25, 120.0) == (
        "daily_exposure: 10/25 (40.0%) elapsed=2.0m ETA=3.0m"
    )


def test_evaluate_model_uses_one_multi_method_call_per_forecast(
    monkeypatch, tmp_path,
):
    import covariance_engine.factor_cov as factor_cov
    import covariance_engine.specific_risk as specific_risk

    batch_calls = 0

    def batch(factor_returns, methods, **kwargs):
        nonlocal batch_calls
        batch_calls += 1
        return {method: np.eye(2) for method in methods}

    monkeypatch.setattr(evaluator, "RISK_LOOKBACK", 2)
    monkeypatch.setattr(factor_cov, "compute_factor_covariance_methods", batch)
    monkeypatch.setattr(
        factor_cov,
        "compute_factor_covariance",
        lambda *args, **kwargs: pytest.fail("single-method estimator was called"),
    )
    monkeypatch.setattr(
        specific_risk,
        "compute_specific_risk",
        lambda returns, caps: np.full(3, 0.1),
    )

    evaluator._evaluate_model(
        "test",
        returns=np.full((4, 3), 0.01),
        factor_returns=np.full((4, 2), 0.01),
        specific_returns=np.full((4, 3), 0.01),
        dates=["d0", "d1", "d2", "d3"],
        codes=["a", "b", "c"],
        archive_root=tmp_path,
        portfolios=np.array([[0.2, 0.3, 0.5]]),
        fixed_X=np.ones((3, 2)),
        fixed_caps=np.ones(3),
    )

    assert batch_calls == 2
