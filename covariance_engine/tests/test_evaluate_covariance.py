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


def test_evaluation_modes_separate_default_quick_from_strict_and_compare():
    assert evaluator.DEFAULT_EVALUATION_MODE == "quick"
    assert evaluator.EVALUATION_MODES == {
        "quick": {"models": ("daily_exposure",), "stride": 20},
        "strict": {"models": ("daily_exposure",), "stride": 1},
        "compare": {
            "models": ("daily_exposure", "terminal_exposure"),
            "stride": 20,
        },
    }


def test_evaluate_model_reuses_risk_forecast_between_stride_boundaries(
    monkeypatch, tmp_path,
):
    import covariance_engine.factor_cov as factor_cov
    import covariance_engine.specific_risk as specific_risk

    factor_calls = 0
    specific_calls = 0

    def batch(factor_returns, methods, **kwargs):
        nonlocal factor_calls
        factor_calls += 1
        return {method: np.eye(2) for method in methods}

    def specific(returns, caps):
        nonlocal specific_calls
        specific_calls += 1
        return np.full(3, 0.1)

    monkeypatch.setattr(evaluator, "RISK_LOOKBACK", 2)
    monkeypatch.setattr(factor_cov, "compute_factor_covariance_methods", batch)
    monkeypatch.setattr(specific_risk, "compute_specific_risk", specific)

    evaluator._evaluate_model(
        "test",
        returns=np.full((6, 3), 0.01),
        factor_returns=np.full((6, 2), 0.01),
        specific_returns=np.full((6, 3), 0.01),
        dates=["d0", "d1", "d2", "d3", "d4", "d5"],
        codes=["a", "b", "c"],
        archive_root=tmp_path,
        portfolios=np.array([[0.2, 0.3, 0.5]]),
        fixed_X=np.ones((3, 2)),
        fixed_caps=np.ones(3),
        forecast_stride=2,
    )

    assert factor_calls == 2
    assert specific_calls == 2


def test_evaluation_checkpoint_round_trip_preserves_predictions(tmp_path):
    path = tmp_path / "strict_checkpoint.npz"
    predicted_factor = {
        method: np.full((3, 2), index, dtype=float)
        for index, method in enumerate(evaluator.OBA_METHODS)
    }
    predicted_portfolio = {
        method: np.full((3, 1), index + 10, dtype=float)
        for index, method in enumerate(evaluator.OBA_METHODS)
    }
    predicted_specific = np.arange(9.0).reshape(3, 3)

    evaluator._save_evaluation_checkpoint(
        path,
        fingerprint="same-input",
        completed=2,
        predicted_factor=predicted_factor,
        predicted_portfolio=predicted_portfolio,
        predicted_specific=predicted_specific,
    )
    restored = evaluator._load_evaluation_checkpoint(path, "same-input")

    assert restored is not None
    assert restored["completed"] == 2
    np.testing.assert_array_equal(
        restored["predicted_specific"], predicted_specific,
    )
    for method in evaluator.OBA_METHODS:
        np.testing.assert_array_equal(
            restored["predicted_factor"][method], predicted_factor[method],
        )
        np.testing.assert_array_equal(
            restored["predicted_portfolio"][method], predicted_portfolio[method],
        )
    assert not path.with_suffix(".npz.tmp").exists()


def test_evaluation_checkpoint_rejects_mismatched_fingerprint(tmp_path):
    path = tmp_path / "strict_checkpoint.npz"
    empty_factor = {
        method: np.empty((0, 1)) for method in evaluator.OBA_METHODS
    }
    empty_portfolio = {
        method: np.empty((0, 1)) for method in evaluator.OBA_METHODS
    }
    evaluator._save_evaluation_checkpoint(
        path,
        fingerprint="old-input",
        completed=0,
        predicted_factor=empty_factor,
        predicted_portfolio=empty_portfolio,
        predicted_specific=np.empty((0, 1)),
    )

    assert evaluator._load_evaluation_checkpoint(path, "new-input") is None


def test_evaluate_model_resumes_completed_checkpoint(monkeypatch, tmp_path):
    import covariance_engine.factor_cov as factor_cov
    import covariance_engine.specific_risk as specific_risk

    calls = {"factor": 0, "specific": 0}

    def batch(factor_returns, methods, **kwargs):
        calls["factor"] += 1
        return {method: np.eye(2) for method in methods}

    def specific(returns, caps):
        calls["specific"] += 1
        return np.full(3, 0.1)

    monkeypatch.setattr(evaluator, "RISK_LOOKBACK", 2)
    monkeypatch.setattr(factor_cov, "compute_factor_covariance_methods", batch)
    monkeypatch.setattr(specific_risk, "compute_specific_risk", specific)
    checkpoint = tmp_path / "checkpoint.npz"
    kwargs = {
        "name": "test",
        "returns": np.full((6, 3), 0.01),
        "factor_returns": np.full((6, 2), 0.01),
        "specific_returns": np.full((6, 3), 0.01),
        "dates": ["d0", "d1", "d2", "d3", "d4", "d5"],
        "codes": ["a", "b", "c"],
        "archive_root": tmp_path,
        "portfolios": np.array([[0.2, 0.3, 0.5]]),
        "fixed_X": np.ones((3, 2)),
        "fixed_caps": np.ones(3),
        "checkpoint_path": checkpoint,
        "checkpoint_fingerprint": "same-input",
    }

    first = evaluator._evaluate_model(**kwargs)
    first_calls = calls.copy()
    second = evaluator._evaluate_model(**kwargs)

    assert checkpoint.exists()
    assert first_calls == {"factor": 4, "specific": 4}
    assert calls == first_calls
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_evaluation_fingerprint_changes_with_returns():
    inputs = {
        "mode": "strict",
        "dates": ["d0", "d1"],
        "codes": ["a", "b"],
        "factor_returns": np.ones((2, 2)),
        "specific_returns": np.ones((2, 2)),
        "portfolios": np.ones((1, 2)),
    }

    original = evaluator._evaluation_fingerprint(**inputs)
    changed = dict(inputs)
    changed["specific_returns"] = np.array([[1.0, 1.0], [1.0, 2.0]])

    assert evaluator._evaluation_fingerprint(**changed) != original


def test_evaluation_cli_defaults_to_quick_and_accepts_explicit_modes():
    parser = evaluator._build_parser()

    assert parser.parse_args([]).mode == "quick"
    assert parser.parse_args(["--mode", "strict"]).mode == "strict"
    assert parser.parse_args(["--mode", "compare"]).mode == "compare"


def test_evaluation_modes_write_separate_report_paths(tmp_path):
    assert evaluator._report_path(tmp_path, "quick").name == (
        "quick_evaluation.json"
    )
    assert evaluator._report_path(tmp_path, "strict").name == (
        "strict_evaluation.json"
    )
    assert evaluator._report_path(tmp_path, "compare").name == (
        "comparison_evaluation.json"
    )


def test_stride_mode_retries_until_first_valid_risk_forecast(
    monkeypatch, tmp_path,
):
    import covariance_engine.factor_cov as factor_cov
    import covariance_engine.specific_risk as specific_risk

    factor_calls = 0

    def batch(factor_returns, methods, **kwargs):
        nonlocal factor_calls
        factor_calls += 1
        return {method: np.eye(2) for method in methods}

    monkeypatch.setattr(evaluator, "RISK_LOOKBACK", 2)
    monkeypatch.setattr(factor_cov, "compute_factor_covariance_methods", batch)
    monkeypatch.setattr(
        specific_risk,
        "compute_specific_risk",
        lambda returns, caps: np.full(3, 0.1),
    )
    factor_returns = np.array([
        [np.nan, np.nan],
        [np.nan, np.nan],
        [0.01, 0.01],
        [0.01, 0.01],
        [0.01, 0.01],
        [0.01, 0.01],
    ])

    evaluator._evaluate_model(
        "test",
        returns=np.full((6, 3), 0.01),
        factor_returns=factor_returns,
        specific_returns=np.full((6, 3), 0.01),
        dates=["d0", "d1", "d2", "d3", "d4", "d5"],
        codes=["a", "b", "c"],
        archive_root=tmp_path,
        portfolios=np.array([[0.2, 0.3, 0.5]]),
        fixed_X=np.ones((3, 2)),
        fixed_caps=np.ones(3),
        forecast_stride=20,
    )

    assert factor_calls == 1
