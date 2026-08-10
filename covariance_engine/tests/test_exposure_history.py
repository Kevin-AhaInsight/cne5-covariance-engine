from __future__ import annotations

import inspect

import numpy as np
import polars as pl

import covariance_engine.exposure_history as exposure_history
from covariance_engine.errors import RiskModelInputError
from covariance_engine.exposure import (
    _compute_growth_from_history,
    _compute_liquidity_latest,
)
from covariance_engine.exposure_history import (
    _fundamental_panels,
    _share_panel,
    ExposureDay,
    build_exposure_archive,
    coverage_status,
    fundamentals_asof,
    filter_complete_exposure_rows,
    impute_factor,
    load_daily_exposure,
    resolve_archive_root,
    save_daily_exposure,
)


def test_model_version_invalidates_pre_return_quality_archives():
    assert exposure_history.MODEL_VERSION == "2026.08.10.2"


def test_fundamentals_asof_never_uses_future_report():
    history = pl.DataFrame({
        "code": ["a", "a"],
        "report_date": ["2022-12-31", "2023-12-31"],
        "available_date": ["2023-05-01", "2024-05-01"],
        "year": [2022, 2023],
    })

    result = fundamentals_asof(history, "2024-04-30")

    assert result["report_date"].to_list() == ["2022-12-31"]


def test_impute_factor_uses_industry_size_before_market_median():
    values = np.array([1.0, 3.0, np.nan, 100.0])
    industries = np.array(["A", "A", "A", "B"])
    buckets = np.array([0, 0, 0, 1])

    filled, source = impute_factor(values, industries, buckets)

    assert filled[2] == 2.0
    assert source[2] == "industry_size"


def test_quality_status_is_severe_below_half_raw_coverage():
    assert coverage_status(0.49) == "severe"
    assert coverage_status(0.50) == "warning"
    assert coverage_status(0.80) == "ok"


def test_point_in_time_growth_uses_five_available_annual_reports():
    history = pl.DataFrame({
        "code": ["a"] * 6,
        "year": [2018, 2019, 2020, 2021, 2022, 2023],
        "available_date": [f"{year + 1}-05-01" for year in range(2018, 2024)],
        "revenue": [100.0, 110.0, 120.0, 130.0, 140.0, 1000.0],
        "net_income": [10.0, 12.0, 14.0, 16.0, 18.0, 100.0],
    })

    result = _compute_growth_from_history(history, ["a"], "2024-04-30")

    expected = (0.47 / 0.71) * (10.0 / 120.0) + (0.24 / 0.71) * (2.0 / 14.0)
    assert np.isclose(result[0], expected)


def test_liquidity_latest_uses_point_in_time_share_history():
    dates = [f"2024-01-{day:02d}" for day in range(1, 22)]
    prices = pl.DataFrame({
        "code": ["a"] * 21, "date": dates,
        "volume": [100.0] * 21,
    })
    shares = pl.DataFrame({
        "code": ["a"], "date": ["2023-12-31"], "total_shares": [1000.0],
    })

    result = _compute_liquidity_latest(prices, shares, ["a"], dates[-1])

    assert np.isclose(result[0], np.log(2.1))


def test_daily_exposure_archive_round_trip(tmp_path):
    X = np.arange(84, dtype=float).reshape(2, 42)
    quality = pl.DataFrame({
        "date": ["2026-07-30"], "factor": ["Growth"],
        "raw_coverage": [1.0], "imputation_rate": [0.0], "status": ["ok"],
    })
    save_daily_exposure(
        tmp_path, "2026-07-30", ["a", "b"], X,
        np.array([1e9, 2e9]), quality,
        growth_source=np.array(["raw", "raw"]),
        liquidity_source=np.array(["raw", "raw"]),
    )

    loaded = load_daily_exposure(tmp_path, "2026-07-30", ["b", "a"])

    np.testing.assert_array_equal(loaded.X, X[[1, 0]])
    np.testing.assert_array_equal(loaded.market_cap, [2e9, 1e9])


def test_build_archive_only_computes_missing_dates(tmp_path, monkeypatch):
    X = np.ones((2, 42))
    day = ExposureDay(
        X=X, codes=["a", "b"], market_cap=np.array([1.0, 2.0]),
        growth_source=np.array(["raw", "raw"]),
        liquidity_source=np.array(["raw", "raw"]),
        quality=pl.DataFrame({
            "date": ["2026-07-29"], "factor": ["Growth"],
            "raw_coverage": [1.0], "imputation_rate": [0.0], "status": ["ok"],
        }),
    )
    calls = []
    monkeypatch.setattr(
        exposure_history, "compute_one_date",
        lambda date, **kwargs: calls.append(date) or day,
    )

    build_exposure_archive(
        ["2026-07-29"], archive_root=tmp_path, inputs={}
    )
    calls.clear()
    build_exposure_archive(
        ["2026-07-29", "2026-07-30"], archive_root=tmp_path, inputs={}
    )

    assert calls == ["2026-07-30"]


def test_build_archive_dispatches_complete_inputs_to_batch_builder(
    tmp_path, monkeypatch,
):
    calls = []
    inputs = {
        "price_df": object(),
        "fundamental_df": object(),
        "industry_df": object(),
        "fundamental_history": object(),
        "total_shares": object(),
        "market_returns": object(),
    }
    monkeypatch.setattr(
        exposure_history,
        "build_exposure_archive_batch",
        lambda dates, **kwargs: calls.append((dates, kwargs)) or dates,
    )

    result = build_exposure_archive(
        ["2026-07-29", "2026-07-30"],
        archive_root=tmp_path,
        inputs=inputs,
    )

    assert result == ["2026-07-29", "2026-07-30"]
    assert calls[0][0] == ["2026-07-29", "2026-07-30"]
    assert calls[0][1]["price_df"] is inputs["price_df"]


def test_archive_namespace_changes_when_reference_input_changes(tmp_path):
    base = {
        "industry_df": pl.DataFrame({"code": ["a"], "industry": ["A"]}),
        "fundamental_history": pl.DataFrame({
            "code": ["a"], "available_date": ["2025-01-01"],
            "equity": [1.0],
        }),
        "total_shares": pl.DataFrame({"code": ["a"], "total_shares": [10.0]}),
    }
    changed = dict(base)
    changed["total_shares"] = pl.DataFrame({
        "code": ["a"], "total_shares": [11.0],
    })

    first = resolve_archive_root(tmp_path, base)
    repeated = resolve_archive_root(tmp_path, base)
    second = resolve_archive_root(tmp_path, changed)

    assert first == repeated
    assert first != second
    assert first.parent == tmp_path


def test_archive_namespace_changes_with_data_mode(tmp_path):
    inputs = {
        "industry_df": pl.DataFrame({"code": ["a"], "industry": ["银行"]}),
        "fundamental_history": pl.DataFrame({
            "code": ["a"], "available_date": ["2025-05-01"], "equity": [1.0],
        }),
        "total_shares": pl.DataFrame({"code": ["a"], "total_shares": [10.0]}),
    }

    proxy = resolve_archive_root(tmp_path, {**inputs, "data_mode": "proxy"})
    strict = resolve_archive_root(tmp_path, {**inputs, "data_mode": "strict"})

    assert proxy != strict


def test_archive_has_separate_proxy_and_strict_liquidity_paths():
    source = inspect.getsource(exposure_history.build_exposure_archive_batch)

    assert 'data_mode == "proxy"' in source
    assert '_aligned_panel(price_df, "amount"' in source
    assert "_amihud_liquidity_batch_point_in_time(" in source
    assert "_liquidity_batch_point_in_time(" in source


def test_proxy_archive_builds_without_turnover_column(tmp_path):
    dates = np.busday_offset(
        np.datetime64("2023-01-02"), np.arange(525)
    ).astype(str).tolist()
    codes = ["a", "b", "c"]
    rows = []
    market_rows = []
    for day, date in enumerate(dates):
        day_returns = []
        for stock, code in enumerate(codes):
            daily_return = 0.001 * (stock + 1) + 0.0005 * np.sin(day / 17 + stock)
            close = (10.0 + stock) * (1.0 + daily_return) ** day
            rows.append({
                "code": code,
                "date": date,
                "daily_return": daily_return,
                "close": close,
                "amount": 1_000_000.0 * (stock + 1) * (1.0 + day / 1000.0),
                "total_market_cap": close * 100_000_000.0 * (stock + 1),
            })
            day_returns.append(daily_return)
        market_rows.append({"date": date, "market_return": np.mean(day_returns)})
    financial_rows = []
    for stock, code in enumerate(codes):
        for year in range(2018, 2023):
            scale = float(stock + 1)
            financial_rows.append({
                "code": code,
                "report_date": f"{year}-12-31",
                "available_date": f"{year + 1}-05-01",
                "revenue": scale * (100.0 + 10.0 * (year - 2018)),
                "net_income": scale * (10.0 + year - 2018),
                "equity": scale * 60.0,
                "operating_cashflow": scale * 12.0,
                "total_assets": scale * 100.0,
                "total_liabilities": scale * 40.0,
                "long_term_debt": scale * 5.0,
            })

    completed = exposure_history.build_exposure_archive_batch(
        [dates[-1]],
        archive_root=tmp_path,
        price_df=pl.DataFrame(rows),
        fundamental_df=pl.DataFrame(),
        industry_df=pl.DataFrame({
            "code": codes,
            "industry": ["银行", "电子", "基础化工"],
        }),
        fundamental_history=pl.DataFrame(financial_rows),
        total_shares=pl.DataFrame({
            "code": codes, "total_shares": [1e8, 2e8, 3e8],
        }),
        market_returns=pl.DataFrame(market_rows),
        data_mode="proxy",
    )

    assert completed == [dates[-1]]
    day = load_daily_exposure(tmp_path, dates[-1])
    assert day.X.shape == (3, 42)
    assert set(day.liquidity_source) == {"amihud_amount_proxy"}


def test_manifest_mismatch_forces_existing_date_to_rebuild(tmp_path, monkeypatch):
    X = np.ones((1, 42))
    day = ExposureDay(
        X=X, codes=["a"], market_cap=np.array([1.0]),
        growth_source=np.array(["raw"]),
        liquidity_source=np.array(["raw"]), quality=pl.DataFrame(),
    )
    calls = []
    monkeypatch.setattr(
        exposure_history, "compute_one_date",
        lambda date, **kwargs: calls.append(date) or day,
    )
    build_exposure_archive(
        ["2026-07-29"], archive_root=tmp_path, inputs={}
    )
    manifest = tmp_path / "manifest.json"
    payload = __import__("json").loads(manifest.read_text(encoding="utf-8"))
    payload["factor_names"] = list(reversed(payload["factor_names"]))
    manifest.write_text(__import__("json").dumps(payload), encoding="utf-8")

    build_exposure_archive(
        ["2026-07-29"], archive_root=tmp_path, inputs={}
    )

    assert calls == ["2026-07-29", "2026-07-29"]


def test_incomplete_style_rows_are_excluded_from_daily_estimation_universe():
    X = np.ones((3, 42))
    X[1, 34] = np.nan
    day = ExposureDay(
        X=X, codes=["a", "b", "c"], market_cap=np.array([1.0, 2.0, 3.0]),
        growth_source=np.array(["raw"] * 3),
        liquidity_source=np.array(["raw"] * 3),
        quality=pl.DataFrame(),
    )

    filtered = filter_complete_exposure_rows(day, "2024-01-02")

    assert filtered.codes == ["a", "c"]
    assert filtered.X.shape == (2, 42)
    universe = filtered.quality.filter(pl.col("factor") == "Universe")
    assert universe["raw_coverage"][0] == 2 / 3


def test_severe_complete_row_coverage_fails_closed():
    X = np.ones((4, 42))
    X[:3, 34] = np.nan
    day = ExposureDay(
        X=X, codes=["a", "b", "c", "d"],
        market_cap=np.ones(4),
        growth_source=np.array(["raw"] * 4),
        liquidity_source=np.array(["raw"] * 4), quality=pl.DataFrame(),
    )

    with __import__("pytest").raises(
        RiskModelInputError, match="complete exposure coverage"
    ):
        filter_complete_exposure_rows(day, "2024-01-02")


def test_financial_panel_uses_latest_report_available_on_each_date():
    history = pl.DataFrame({
        "code": ["a", "a"],
        "available_date": ["2024-03-30", "2025-03-30"],
        "equity": [10.0, 99.0], "net_income": [1.0, 9.0],
        "operating_cashflow": [2.0, 8.0], "total_assets": [20.0, 120.0],
        "total_liabilities": [10.0, 21.0], "long_term_debt": [3.0, 4.0],
    })

    panels = _fundamental_panels(
        history, ["a"], ["2024-03-29", "2024-03-30", "2025-03-29"]
    )

    assert np.isnan(panels["equity"][0, 0])
    np.testing.assert_array_equal(panels["equity"][0, 1:], [10.0, 10.0])


def test_growth_panel_preserves_null_financial_value_as_missing():
    history = pl.DataFrame({
        "code": ["a"] * 5,
        "available_date": [f"{year + 1}-05-01" for year in range(2019, 2024)],
        "revenue": [100.0, 110.0, None, 130.0, 140.0],
        "net_income": [10.0, 11.0, 12.0, 13.0, 14.0],
    })

    result = exposure_history._growth_panel(
        history, ["a"], ["2024-05-01"]
    )

    assert np.isnan(result[0, 0])


def test_share_panel_uses_only_turnover_evidence_available_by_that_date():
    prices = pl.DataFrame({
        "code": ["a"] * 3, "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "volume": [100.0, 220.0, 300.0], "turn": [None, 2.0, None],
    })

    shares = _share_panel(
        prices, ["a"], ["2024-01-01", "2024-01-02", "2024-01-03"]
    )

    assert np.isnan(shares[0, 0])
    np.testing.assert_array_equal(shares[0, 1:], [11000.0, 11000.0])


def test_future_share_snapshot_is_ignored_without_empty_panel_crash():
    prices = pl.DataFrame({
        "code": ["a"], "date": ["2024-01-01"],
        "volume": [100.0], "turn": [None],
    })
    future = pl.DataFrame({
        "code": ["a"], "date": ["2024-01-02"], "total_shares": [1000.0],
    })

    shares = _share_panel(prices, ["a"], ["2024-01-01"], future)

    assert np.isnan(shares[0, 0])
