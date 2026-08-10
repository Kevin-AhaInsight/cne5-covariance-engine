"""Tests for historical return quality controls."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml

from covariance_engine.errors import RiskModelInputError
from covariance_engine.return_quality import (
    CORRECTION_SCHEMA,
    apply_return_corrections,
    detect_suspicious_returns,
    evaluate_return_quality,
    fetch_akshare_daily_returns,
    load_return_corrections,
    pending_candidates,
    repair_project_price_caches,
    resolve_candidates_with_checkpoints,
    resolve_candidates,
    sanitize_price_returns,
    save_return_corrections,
)


NOW = datetime(2026, 8, 10, tzinfo=timezone.utc)

RETURN_QUALITY_CONFIG = {
    "min_prior_observations": 60,
    "suspicious_return_floor": -0.21,
    "max_intraday_abs_return": 0.20,
    "unresolved_retry_days": 7,
    "max_workers": 2,
    "max_attempts": 2,
    "request_interval_seconds": 0.0,
    "sina_adjusted_concurrency": 15,
    "sina_adjusted_min_proxies": 5,
    "risk_lookback_days": 504,
    "valid_coverage_warning": 0.90,
    "valid_coverage_severe": 0.80,
    "latest_row_coverage_severe": 0.90,
    "latest_row_baseline_days": 20,
}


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


def _audit_row(
    *,
    status: str,
    corrected_return: float | None,
    checked_at: str = "2026-08-10T00:00:00+00:00",
) -> pl.DataFrame:
    return pl.DataFrame({
        "code": ["sz.002594"],
        "date": ["2025-07-29"],
        "original_return": [-0.6694],
        "corrected_return": [corrected_return],
        "status": [status],
        "source": [
            "akshare_eastmoney" if status == "verified" else "unresolved"
        ],
        "checked_at": [checked_at],
    }, schema=CORRECTION_SCHEMA)


def _empty_correction_cache() -> pl.DataFrame:
    return pl.DataFrame(schema=CORRECTION_SCHEMA)


def _one_candidate() -> pl.DataFrame:
    return pl.DataFrame({
        "code": ["sz.002594"],
        "date": ["2025-07-29"],
        "original_return": [-0.6694],
    })


def _two_dates_same_code() -> pl.DataFrame:
    return pl.DataFrame({
        "code": ["sz.002594", "sz.002594"],
        "date": ["2025-07-29", "2025-08-01"],
        "original_return": [-0.6694, -0.30],
    })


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


def test_correction_cache_is_unique_and_verified_wins(tmp_path):
    path = tmp_path / "return_corrections.parquet"
    unresolved = _audit_row(status="unresolved", corrected_return=None)
    verified = _audit_row(status="verified", corrected_return=0.0037)

    save_return_corrections(path, pl.concat([unresolved, verified]))
    loaded = load_return_corrections(path)

    assert loaded.height == 1
    assert loaded["status"][0] == "verified"
    assert loaded.schema == CORRECTION_SCHEMA


def test_missing_correction_cache_returns_typed_empty_frame(tmp_path):
    loaded = load_return_corrections(tmp_path / "missing.parquet")

    assert loaded.is_empty()
    assert loaded.schema == CORRECTION_SCHEMA


def test_verified_and_recent_unresolved_are_not_pending():
    candidates = detect_suspicious_returns(_history_with_event())
    verified = _audit_row(status="verified", corrected_return=0.0037)
    recent_unresolved = _audit_row(status="unresolved", corrected_return=None)

    assert pending_candidates(candidates, verified, now=NOW).is_empty()
    assert pending_candidates(candidates, recent_unresolved, now=NOW).is_empty()


def test_expired_unresolved_is_pending_again():
    candidates = detect_suspicious_returns(_history_with_event())
    expired = _audit_row(
        status="unresolved",
        corrected_return=None,
        checked_at="2026-08-01T00:00:00+00:00",
    )

    pending = pending_candidates(
        candidates, expired, now=NOW, retry_days=7,
    )

    assert pending.select("code", "date").rows() == [
        ("sz.002594", "2025-07-29"),
    ]


def test_multiple_dates_for_one_code_use_one_fetch_call():
    calls = []

    def fetcher(code, start_date, end_date):
        calls.append((code, start_date, end_date))
        return pl.DataFrame({
            "date": [start_date, end_date],
            "daily_return": [0.01, -0.02],
        })

    result = resolve_candidates(
        _two_dates_same_code(),
        _empty_correction_cache(),
        fetcher=fetcher,
        now=NOW,
        request_interval_seconds=0.0,
        sleeper=lambda _: None,
    )

    assert calls == [("sz.002594", "2025-07-29", "2025-08-01")]
    assert result.filter(pl.col("status") == "verified").height == 2


def test_fetch_failure_retries_once_then_records_unresolved():
    calls = []

    def fetcher(*_):
        calls.append(1)
        raise RuntimeError("network unavailable")

    result = resolve_candidates(
        _one_candidate(),
        _empty_correction_cache(),
        fetcher=fetcher,
        now=NOW,
        request_interval_seconds=0.0,
        sleeper=lambda _: None,
    )

    assert len(calls) == 2
    assert result["status"].to_list() == ["unresolved"]
    assert result["corrected_return"].null_count() == 1


def test_transient_failure_retries_once_then_uses_result():
    calls = []

    def fetcher(code, start_date, end_date):
        calls.append((code, start_date, end_date))
        if len(calls) == 1:
            raise RuntimeError("temporary failure")
        return pl.DataFrame({
            "date": ["2025-07-29"],
            "daily_return": [0.0037],
        })

    result = resolve_candidates(
        _one_candidate(),
        _empty_correction_cache(),
        fetcher=fetcher,
        now=NOW,
        request_interval_seconds=0.0,
        sleeper=lambda _: None,
    )

    assert len(calls) == 2
    assert result["status"].to_list() == ["verified"]
    assert np.isclose(result["corrected_return"][0], 0.0037)


def test_akshare_fetcher_uses_exact_range_and_converts_percent(monkeypatch):
    import akshare as ak

    calls = []

    def fake_history(**kwargs):
        calls.append(kwargs)
        return pd.DataFrame({
            "日期": ["2025-07-29"],
            "涨跌幅": [0.37],
        })

    monkeypatch.setattr(ak, "stock_zh_a_hist", fake_history)

    result = fetch_akshare_daily_returns(
        "sz.002594", "2025-07-29", "2025-07-29",
    )

    assert calls == [{
        "symbol": "002594",
        "period": "daily",
        "start_date": "20250729",
        "end_date": "20250729",
        "adjust": "",
    }]
    assert result["date"].to_list() == ["2025-07-29"]
    assert np.isclose(result["daily_return"][0], 0.0037)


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


def test_config_declares_return_quality_thresholds():
    config_path = Path(__file__).parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["return_quality"] == {
        "min_prior_observations": 60,
        "suspicious_return_floor": -0.21,
        "max_intraday_abs_return": 0.20,
        "unresolved_retry_days": 7,
        "max_workers": 2,
        "max_attempts": 2,
        "request_interval_seconds": 0.35,
        "sina_adjusted_concurrency": 15,
        "sina_adjusted_min_proxies": 5,
        "risk_lookback_days": 504,
        "valid_coverage_warning": 0.90,
        "valid_coverage_severe": 0.80,
        "latest_row_coverage_severe": 0.90,
        "latest_row_baseline_days": 20,
    }


def test_sanitize_uses_verified_cache_without_fetching(tmp_path):
    path = tmp_path / "return_corrections.parquet"
    save_return_corrections(
        path, _audit_row(status="verified", corrected_return=0.0037),
    )

    def forbidden_fetcher(*_):
        raise AssertionError("verified cache must avoid network")

    corrected, metrics = sanitize_price_returns(
        _history_with_event(),
        corrections_path=path,
        config=RETURN_QUALITY_CONFIG,
        fetcher=forbidden_fetcher,
        now=NOW,
    )

    event = corrected.filter(pl.col("date") == "2025-07-29").row(
        0, named=True,
    )
    assert np.isclose(event["daily_return"], 0.0037)
    assert metrics == {
        "suspected": 1,
        "cache_hits": 1,
        "verified": 1,
        "unresolved": 0,
        "status": "ok",
        "minimum_valid_return_ratio": 1.0,
        "latest_row_coverage": 1.0,
    }
    assert load_return_corrections(path).height == 1


def test_sanitize_defaults_to_sina_adjusted_returns(
    tmp_path, monkeypatch,
):
    import covariance_engine.return_quality as return_quality

    path = tmp_path / "data" / "reference" / "return_corrections.parquet"
    prepared = []

    def prepare(*_args, **_kwargs):
        prepared.append(1)

        def fetcher(_code, _start, _end):
            return pl.DataFrame({
                "date": ["2025-07-29"],
                "daily_return": [0.0036619706419369624],
            })

        return fetcher

    monkeypatch.setattr(
        return_quality, "prepare_sina_adjusted_fetcher", prepare,
    )

    corrected, _ = sanitize_price_returns(
        _history_with_event(),
        corrections_path=path,
        config=RETURN_QUALITY_CONFIG,
        now=NOW,
    )

    assert prepared == [1]
    event = corrected.filter(pl.col("date") == "2025-07-29").row(
        0, named=True,
    )
    assert np.isclose(event["daily_return"], 0.0036619706419369624)
    audit = load_return_corrections(path).row(0, named=True)
    assert audit["source"] == "sina_qianfuquan"


def _repair_project(tmp_path: Path) -> tuple[Path, Path, Path]:
    history_path = tmp_path / "data" / "reference" / "price_history.parquet"
    raw_path = tmp_path / "data" / "raw" / "price_2026-07-30.parquet"
    manifest_path = (
        tmp_path / "data" / "exposure_history" / "v2_old" / "manifest.json"
    )
    history_path.parent.mkdir(parents=True)
    raw_path.parent.mkdir(parents=True)
    manifest_path.parent.mkdir(parents=True)
    companions = pl.DataFrame({
        "code": [f"sh.{index:06d}" for index in range(9)],
        "date": ["2025-07-29"] * 9,
        "open": [10.0] * 9,
        "high": [10.2] * 9,
        "low": [9.9] * 9,
        "close": [10.1] * 9,
        "preclose": [10.0] * 9,
        "volume": [1_000_000.0] * 9,
        "amount": [10_000_000.0] * 9,
        "daily_return": [0.01] * 9,
    })
    prices = pl.concat([_history_with_event(), companions])
    prices.write_parquet(history_path)
    prices.write_parquet(raw_path)
    manifest_path.write_text('{"model_version": "old"}', encoding="utf-8")
    config_path = tmp_path / "covariance_engine" / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        yaml.safe_dump({"return_quality": RETURN_QUALITY_CONFIG}),
        encoding="utf-8",
    )
    return history_path, raw_path, manifest_path


def test_repair_backs_up_then_materializes_verified_return(tmp_path):
    history_path, raw_path, manifest_path = _repair_project(tmp_path)

    def fetcher(code, start_date, end_date):
        backup_root = (
            tmp_path / "data" / "_backups"
            / "20260810T000000Z-return-quality"
        )
        assert (backup_root / history_path.relative_to(tmp_path)).exists()
        assert (backup_root / raw_path.relative_to(tmp_path)).exists()
        assert (backup_root / manifest_path.relative_to(tmp_path)).exists()
        original = pl.read_parquet(history_path).filter(
            (pl.col("code") == "sz.002594")
            & (pl.col("date") == "2025-07-29")
        )
        assert original["daily_return"][0] == -0.6694
        return pl.DataFrame({
            "date": ["2025-07-29"],
            "daily_return": [0.0037],
        })

    metrics = repair_project_price_caches(
        tmp_path, fetcher=fetcher, now=NOW,
    )

    assert metrics["backup_path"].endswith(
        "data\\_backups\\20260810T000000Z-return-quality"
    )
    assert metrics["changed_rows"] == {
        "data/reference/price_history.parquet": 1,
        "data/raw/price_2026-07-30.parquet": 1,
    }
    for path in (history_path, raw_path):
        event = pl.read_parquet(path).filter(
            pl.col("date") == "2025-07-29"
        ).row(0, named=True)
        assert np.isclose(event["daily_return"], 0.0037)
        assert np.isclose(event["preclose"], event["close"] / 1.0037)
    assert not list(tmp_path.rglob("*.tmp"))


def test_repair_materializes_unresolved_as_missing_in_both_caches(tmp_path):
    history_path, raw_path, _ = _repair_project(tmp_path)

    def unavailable(*_):
        raise RuntimeError("network unavailable")

    repair_project_price_caches(
        tmp_path, fetcher=unavailable, now=NOW,
    )

    for path in (history_path, raw_path):
        event = pl.read_parquet(path).filter(
            pl.col("date") == "2025-07-29"
        ).row(0, named=True)
        assert event["daily_return"] is None
        assert event["preclose"] == 337.0
        assert path.exists()


def test_checkpointed_resolution_saves_each_batch_and_reports_progress(
    tmp_path, monkeypatch, capsys,
):
    import covariance_engine.return_quality as return_quality

    candidates = pl.DataFrame({
        "code": ["sh.600000", "sh.600001", "sh.600002"],
        "date": ["2025-07-29"] * 3,
        "original_return": [-0.30, -0.31, -0.32],
    })
    path = tmp_path / "return_corrections.parquet"
    writes = []
    original_save = return_quality.save_return_corrections

    def recording_save(target, corrections):
        writes.append(corrections.height)
        original_save(target, corrections)

    monkeypatch.setattr(
        return_quality, "save_return_corrections", recording_save,
    )

    result = resolve_candidates_with_checkpoints(
        candidates,
        path,
        fetcher=lambda _code, start, _end: pl.DataFrame({
            "date": [start], "daily_return": [0.01],
        }),
        now=NOW,
        retry_days=7,
        max_workers=1,
        max_attempts=1,
        request_interval_seconds=0.0,
        batch_codes=1,
    )

    output = capsys.readouterr().out
    assert writes == [1, 2, 3]
    assert "1/3 codes" in output
    assert "3/3 codes" in output
    assert result.height == 3
    assert load_return_corrections(path).height == 3


def test_checkpointed_resolution_resumes_without_refetching_cached_codes(
    tmp_path,
):
    candidates = pl.DataFrame({
        "code": ["sh.600000", "sh.600001", "sh.600002"],
        "date": ["2025-07-29"] * 3,
        "original_return": [-0.30, -0.31, -0.32],
    })
    path = tmp_path / "return_corrections.parquet"
    cached = pl.DataFrame({
        "code": ["sh.600000"],
        "date": ["2025-07-29"],
        "original_return": [-0.30],
        "corrected_return": [0.01],
        "status": ["verified"],
        "source": ["akshare_eastmoney"],
        "checked_at": [NOW.isoformat()],
    }, schema=CORRECTION_SCHEMA)
    save_return_corrections(path, cached)
    calls = []

    def fetcher(code, start, _end):
        calls.append(code)
        return pl.DataFrame({"date": [start], "daily_return": [0.01]})

    result = resolve_candidates_with_checkpoints(
        candidates,
        path,
        fetcher=fetcher,
        now=NOW,
        retry_days=7,
        max_workers=1,
        max_attempts=1,
        request_interval_seconds=0.0,
        batch_codes=1,
    )

    assert calls == ["sh.600001", "sh.600002"]
    assert result.height == 3
