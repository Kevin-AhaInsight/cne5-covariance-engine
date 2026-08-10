# Historical Return Quality Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Detect and correct unadjusted ex-rights returns before they enter the risk model, degrade unresolved records to missing values, enforce return-coverage gates, rebuild versioned caches, and produce a clean 84-day baseline.

**Architecture:** Add a focused `return_quality.py` layer between raw Sina OHLCV and model inputs. It owns pure detection/application functions, a sparse atomic Parquet audit cache, bounded AKShare/EastMoney verification, and coverage gates; `DataLoader` invokes it on every full, cached, probe-skip, and incremental path. Repair the real caches with backups, bump `MODEL_VERSION`, then rebuild and evaluate without changing the 84-day production half-life.

**Tech Stack:** Python 3.11+, Polars, NumPy, AKShare, pytest, Parquet, existing `RiskModelInputError` and exposure archive versioning.

---

## File map

- Create `covariance_engine/return_quality.py`: detection, correction cache, verifier, application, quality gates, repair CLI.
- Create `covariance_engine/tests/test_return_quality.py`: unit and integration tests for the new layer.
- Modify `covariance_engine/data_loader.py`: route every price-return path through the quality layer.
- Modify `covariance_engine/config.yaml`: explicit thresholds, TTL and request limits.
- Modify `covariance_engine/exposure_history.py`: invalidate archives after the return algorithm changes.
- Modify `covariance_engine/tests/test_data_loader.py`: prove all DataLoader paths invoke correction.
- Modify `covariance_engine/tests/test_exposure_history.py`: pin the new model version.
- Modify `README.md`, `AGENTS.md`, `CLAUDE.md`: describe the implemented behavior only after verification.
- Generate `_backups/<timestamp>-return-quality/`: recoverable copies of real price caches and manifest.
- Generate `data/reference/return_corrections.parquet`: sparse correction audit.
- Generate a new `data/exposure_history/<versioned-namespace>/`: rebuilt exposures.

## Task 1: Pure suspicious-return detection and correction application

**Files:**
- Create: `covariance_engine/return_quality.py`
- Create: `covariance_engine/tests/test_return_quality.py`

- [ ] **Step 1: Write failing detector tests**

Create tests with a shared frame builder. The test data must contain 60 ordinary prior rows before the event row.

```python
import numpy as np
import polars as pl

from covariance_engine.return_quality import (
    detect_suspicious_returns,
)


def _history_with_event(
    *, event_return=-0.6694, event_open=112.01, event_close=111.42,
    prior_rows=60,
):
    dates = pl.date_range(
        pl.date(2025, 5, 1), pl.date(2025, 7, 29),
        interval="1d", eager=True,
    ).cast(pl.Utf8).head(prior_rows + 1)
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
        ("sz.002594", result["date"][0])
    ]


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
```

- [ ] **Step 2: Run detector tests and verify RED**

Run:

```powershell
python -m pytest covariance_engine/tests/test_return_quality.py -v
```

Expected: collection fails because `covariance_engine.return_quality` does not exist.

- [ ] **Step 3: Implement the minimal pure detector**

Create `return_quality.py` with constants and a per-stock cumulative valid-observation count. Return the original suspicious rows plus `original_return`.

```python
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl

from covariance_engine.errors import RiskModelInputError

CORRECTION_SCHEMA = {
    "code": pl.Utf8,
    "date": pl.Utf8,
    "original_return": pl.Float64,
    "corrected_return": pl.Float64,
    "status": pl.Utf8,
    "source": pl.Utf8,
    "checked_at": pl.Utf8,
}


def detect_suspicious_returns(
    prices: pl.DataFrame,
    *,
    min_prior_observations: int = 60,
    return_floor: float = -0.21,
    max_intraday_abs_return: float = 0.20,
) -> pl.DataFrame:
    ordered = prices.sort(["code", "date"]).with_columns(
        pl.col("daily_return")
        .is_finite()
        .cast(pl.Int64)
        .cum_sum()
        .over("code")
        .shift(1)
        .over("code")
        .fill_null(0)
        .alias("_prior_valid")
    )
    return (
        ordered.filter(
            (pl.col("_prior_valid") >= min_prior_observations)
            & (pl.col("daily_return") < return_floor)
            & pl.col("open").is_finite()
            & pl.col("close").is_finite()
            & pl.col("volume").is_finite()
            & (pl.col("volume") > 0)
            & ((pl.col("close") / pl.col("open") - 1.0).abs()
               <= max_intraday_abs_return)
        )
        .with_columns(pl.col("daily_return").alias("original_return"))
        .drop("_prior_valid")
    )
```

- [ ] **Step 4: Run detector tests and verify GREEN**

Run the focused module. Expected: detector tests pass; correction import may still fail until the next step, so temporarily keep correction tests out of the file until Step 5.

- [ ] **Step 5: Add failing application tests**

```python
from covariance_engine.return_quality import (
    CORRECTION_SCHEMA,
    apply_return_corrections,
)


def test_verified_correction_updates_return_and_implied_preclose():
    prices = _history_with_event()
    event_date = prices["date"][-1]
    corrections = pl.DataFrame({
        "code": ["sz.002594"], "date": [event_date],
        "original_return": [-0.6694],
        "corrected_return": [0.00369336],
        "status": ["verified"], "source": ["akshare_eastmoney"],
        "checked_at": ["2026-08-10T00:00:00+00:00"],
    })
    result = apply_return_corrections(prices, corrections)
    row = result.filter(pl.col("date") == event_date).row(0, named=True)
    assert np.isclose(row["daily_return"], 0.00369336)
    assert np.isclose(row["preclose"], row["close"] / 1.00369336)


def test_unresolved_correction_sets_only_daily_return_missing():
    prices = _history_with_event()
    event_date = prices["date"][-1]
    corrections = pl.DataFrame({
        "code": ["sz.002594"], "date": [event_date],
        "original_return": [-0.6694], "corrected_return": [None],
        "status": ["unresolved"], "source": ["unresolved"],
        "checked_at": ["2026-08-10T00:00:00+00:00"],
    }, schema=CORRECTION_SCHEMA)
    result = apply_return_corrections(prices, corrections)
    row = result.filter(pl.col("date") == event_date).row(0, named=True)
    assert row["daily_return"] is None
    assert row["preclose"] == 337.0
    assert row["close"] == 111.42
```

- [ ] **Step 6: Verify application tests fail, then implement minimal application**

Use a left join on `code,date`, replace `daily_return` for both statuses, replace `preclose` only for verified finite corrections, and drop audit columns. Preserve original row order by sorting `code,date` at the end.

- [ ] **Step 7: Run the complete new test module**

Expected: all Task 1 tests pass.

- [ ] **Step 8: Commit Task 1**

```powershell
git add covariance_engine/return_quality.py covariance_engine/tests/test_return_quality.py
git commit -m "fix: detect and isolate suspicious ex-rights returns"
```

## Task 2: Sparse correction cache and bounded AKShare verification

**Files:**
- Modify: `covariance_engine/return_quality.py`
- Modify: `covariance_engine/tests/test_return_quality.py`

- [ ] **Step 1: Add failing cache tests**

Test these public helpers:

```python
from datetime import datetime, timezone

from covariance_engine.return_quality import (
    CORRECTION_SCHEMA,
    load_return_corrections,
    pending_candidates,
    save_return_corrections,
)


_NOW = datetime(2026, 8, 10, tzinfo=timezone.utc)


def _audit_row(
    *, status, corrected_return, checked_at="2026-08-10T00:00:00+00:00",
):
    return pl.DataFrame({
        "code": ["sz.002594"], "date": ["2025-07-29"],
        "original_return": [-0.6694],
        "corrected_return": [corrected_return],
        "status": [status],
        "source": ["akshare_eastmoney" if status == "verified"
                   else "unresolved"],
        "checked_at": [checked_at],
    }, schema=CORRECTION_SCHEMA)


def _empty_cache():
    return pl.DataFrame(schema=CORRECTION_SCHEMA)


def _verified_cache():
    return _audit_row(status="verified", corrected_return=0.0037)


def _recent_unresolved():
    return _audit_row(status="unresolved", corrected_return=None)


def _unresolved_checked_at(value):
    return _audit_row(
        status="unresolved", corrected_return=None, checked_at=value,
    )


def test_correction_cache_is_unique_and_verified_wins(tmp_path):
    path = tmp_path / "return_corrections.parquet"
    unresolved = _audit_row(status="unresolved", corrected_return=None)
    verified = _audit_row(status="verified", corrected_return=0.0037)
    save_return_corrections(path, pl.concat([unresolved, verified]))
    loaded = load_return_corrections(path)
    assert loaded.height == 1
    assert loaded["status"][0] == "verified"


def test_verified_and_recent_unresolved_are_not_pending():
    now = datetime(2026, 8, 10, tzinfo=timezone.utc)
    candidates = detect_suspicious_returns(_history_with_event())
    assert pending_candidates(candidates, _verified_cache(), now=now).is_empty()
    assert pending_candidates(candidates, _recent_unresolved(), now=now).is_empty()


def test_expired_unresolved_is_pending_again():
    now = datetime(2026, 8, 10, tzinfo=timezone.utc)
    candidates = detect_suspicious_returns(_history_with_event())
    pending = pending_candidates(
        candidates, _unresolved_checked_at("2026-08-01T00:00:00+00:00"),
        now=now, retry_days=7,
    )
    assert pending.height == 1
```

- [ ] **Step 2: Run focused tests and verify RED**

Expected: missing cache helper imports.

- [ ] **Step 3: Implement cache helpers**

Requirements:

- Missing cache returns `pl.DataFrame(schema=CORRECTION_SCHEMA)`.
- Save via `path.with_suffix(path.suffix + ".tmp")`, then `os.replace`.
- Normalize to schema before saving.
- Sort so `verified` has priority, then keep one row per `code,date`.
- Parse `checked_at` as timezone-aware Python datetime for TTL comparison.

- [ ] **Step 4: Run cache tests and verify GREEN**

- [ ] **Step 5: Add failing resolver orchestration tests**

Expose:

```python
resolve_candidates(
    candidates,
    existing_corrections,
    *,
    fetcher,
    now,
    retry_days=7,
    max_workers=2,
    max_attempts=2,
    request_interval_seconds=0.35,
    sleeper=time.sleep,
)
```

The injected `fetcher(code, start_date, end_date)` returns a frame with `date,daily_return`.

Tests must assert:

```python
def _one_candidate():
    return pl.DataFrame({
        "code": ["sz.002594"], "date": ["2025-07-29"],
        "original_return": [-0.6694],
    })


def _two_dates_same_code():
    return pl.DataFrame({
        "code": ["sz.002594", "sz.002594"],
        "date": ["2025-07-29", "2025-08-01"],
        "original_return": [-0.6694, -0.30],
    })


def test_multiple_dates_for_one_code_use_one_fetch_call():
    calls = []
    def fetcher(code, start_date, end_date):
        calls.append((code, start_date, end_date))
        return pl.DataFrame({
            "date": [start_date, end_date],
            "daily_return": [0.01, -0.02],
        })
    result = resolve_candidates(_two_dates_same_code(), _empty_cache(),
                                fetcher=fetcher, now=_NOW)
    assert len(calls) == 1
    assert result.filter(pl.col("status") == "verified").height == 2


def test_fetch_failure_records_unresolved_without_raising():
    calls = []
    def fetcher(*_):
        calls.append(1)
        raise RuntimeError("network unavailable")
    result = resolve_candidates(_one_candidate(), _empty_cache(),
                                fetcher=fetcher, now=_NOW)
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
            "date": ["2025-07-29"], "daily_return": [0.0037],
        })
    result = resolve_candidates(
        _one_candidate(), _empty_cache(), fetcher=fetcher, now=_NOW,
        request_interval_seconds=0.0,
    )
    assert len(calls) == 2
    assert result["status"].to_list() == ["verified"]
```

- [ ] **Step 6: Verify resolver tests RED, then implement orchestration**

Use `ThreadPoolExecutor(max_workers=min(max_workers, number_of_codes))`. Submit one task per code with the minimum and maximum candidate date. Each worker attempts at most `max_attempts`; call `sleeper(request_interval_seconds)` only between attempts and after successful requests when another code remains queued. Catch final exceptions per future and create unresolved rows for every candidate date of that code. Exact date absence in a successful response is also unresolved. Tests pass `request_interval_seconds=0.0` or `sleeper=lambda _: None` and never actually wait.

- [ ] **Step 7: Implement the real AKShare fetcher behind the injected interface**

```python
def fetch_akshare_daily_returns(
    code: str, start_date: str, end_date: str,
) -> pl.DataFrame:
    import akshare as ak
    raw = ak.stock_zh_a_hist(
        symbol=code.split(".")[-1], period="daily",
        start_date=start_date.replace("-", ""),
        end_date=end_date.replace("-", ""), adjust="",
    )
    if raw is None or raw.empty:
        return pl.DataFrame(schema={"date": pl.Utf8,
                                    "daily_return": pl.Float64})
    if "日期" not in raw.columns or "涨跌幅" not in raw.columns:
        raise ValueError("AKShare history response lacks 日期/涨跌幅")
    return pl.DataFrame({
        "date": raw["日期"].astype(str).str[:10],
        "daily_return": raw["涨跌幅"].astype(float) / 100.0,
    })
```

Do not call this function in unit tests; patch or inject the fetcher.

- [ ] **Step 8: Run Task 2 tests and the full new module**

- [ ] **Step 9: Commit Task 2**

```powershell
git add covariance_engine/return_quality.py covariance_engine/tests/test_return_quality.py
git commit -m "feat: cache and verify sparse return corrections"
```

## Task 3: Return coverage quality gates

**Files:**
- Modify: `covariance_engine/return_quality.py`
- Modify: `covariance_engine/tests/test_return_quality.py`
- Modify: `covariance_engine/config.yaml`

- [ ] **Step 1: Add explicit configuration**

```yaml
return_quality:
  min_prior_observations: 60
  suspicious_return_floor: -0.21
  max_intraday_abs_return: 0.20
  unresolved_retry_days: 7
  max_workers: 2
  request_interval_seconds: 0.35
  risk_lookback_days: 504
  valid_coverage_warning: 0.90
  valid_coverage_severe: 0.80
  latest_row_coverage_severe: 0.90
  latest_row_baseline_days: 20
```

- [ ] **Step 2: Write failing quality-gate tests**

Expose `evaluate_return_quality(prices, *, lookback_days=504, warning_ratio=0.90, severe_ratio=0.80, latest_row_ratio=0.90, baseline_days=20) -> dict`.

Tests:

```python
import pytest

from covariance_engine.errors import RiskModelInputError


def _coverage_frame(*, valid, total):
    returns = [0.01] * valid + [None] * (total - valid)
    return pl.DataFrame({
        "code": [f"sh.{index:06d}" for index in range(total)],
        "date": ["2026-07-30"] * total,
        "open": [10.0] * total, "close": [10.1] * total,
        "volume": [100.0] * total, "daily_return": returns,
    })


def _latest_day_missing_rows(*, previous_count, latest_count):
    rows = []
    for day in range(1, 21):
        for stock in range(previous_count):
            rows.append({
                "code": f"sh.{stock:06d}", "date": f"2026-07-{day:02d}",
                "open": 10.0, "close": 10.1, "volume": 100.0,
                "daily_return": 0.01,
            })
    for stock in range(latest_count):
        rows.append({
            "code": f"sh.{stock:06d}", "date": "2026-07-30",
            "open": 10.0, "close": 10.1, "volume": 100.0,
            "daily_return": 0.01,
        })
    return pl.DataFrame(rows)


def test_return_coverage_at_least_ninety_percent_is_ok():
    metrics = evaluate_return_quality(_coverage_frame(valid=95, total=100))
    assert metrics["status"] == "ok"


def test_return_coverage_between_eighty_and_ninety_warns():
    metrics = evaluate_return_quality(_coverage_frame(valid=85, total=100))
    assert metrics["status"] == "warning"


def test_return_coverage_below_eighty_fails_closed():
    with pytest.raises(RiskModelInputError, match="return coverage"):
        evaluate_return_quality(_coverage_frame(valid=79, total=100))


def test_latest_row_coverage_below_ninety_fails_closed():
    frame = _latest_day_missing_rows(previous_count=100, latest_count=89)
    with pytest.raises(RiskModelInputError, match="latest price row coverage"):
        evaluate_return_quality(frame)
```

- [ ] **Step 3: Run focused tests and verify RED**

- [ ] **Step 4: Implement the minimal quality evaluator**

Rules:

- Denominator for return coverage: `volume > 0` and finite `open,close`.
- Numerator: denominator rows with finite `daily_return`.
- Restrict per-date return gate to the latest `lookback_days` distinct dates.
- Any date below severe threshold raises `RiskModelInputError` including date and ratio.
- A date below warning threshold sets overall status to `warning` and returns the minimum ratio.
- Latest row coverage uses row counts for the latest date divided by the median counts of the preceding `baseline_days`; no baseline means `1.0`.
- Latest row coverage below threshold raises `RiskModelInputError`.

- [ ] **Step 5: Run Task 3 tests and full return-quality tests**

- [ ] **Step 6: Commit Task 3**

```powershell
git add covariance_engine/return_quality.py covariance_engine/tests/test_return_quality.py covariance_engine/config.yaml
git commit -m "feat: fail closed on severe return coverage gaps"
```

## Task 4: End-to-end sanitation function and DataLoader integration

**Files:**
- Modify: `covariance_engine/return_quality.py`
- Modify: `covariance_engine/data_loader.py`
- Modify: `covariance_engine/tests/test_return_quality.py`
- Modify: `covariance_engine/tests/test_data_loader.py`

- [ ] **Step 1: Add a failing orchestration test**

Define the production entry point:

```python
sanitize_price_returns(
    prices: pl.DataFrame,
    *,
    corrections_path: Path,
    config: dict,
    fetcher: Callable | None = None,
    now: datetime | None = None,
) -> tuple[pl.DataFrame, dict]
```

Test that it detects candidates, uses existing verified cache without calling the fetcher, applies corrections, saves merged audit rows, runs quality gates, and returns metrics containing `suspected`, `cache_hits`, `verified`, `unresolved`, `minimum_valid_return_ratio`, and `latest_row_coverage`.

- [ ] **Step 2: Verify orchestration test RED, then implement the entry point**

The default fetcher is `fetch_akshare_daily_returns`; tests always inject one. Print nothing inside pure helpers; `sanitize_price_returns` may return metrics and let DataLoader format logs.

- [ ] **Step 3: Add a private DataLoader finalizer**

```python
def _finalize_price_returns(self, frame: pl.DataFrame) -> pl.DataFrame:
    from covariance_engine.return_quality import sanitize_price_returns
    cfg = self.config["return_quality"]
    path = Path(self._project_root) / "data" / "reference" / \
        "return_corrections.parquet"
    corrected, metrics = sanitize_price_returns(
        frame, corrections_path=path, config=cfg,
    )
    print(
        "  Return quality: "
        f"suspected={metrics['suspected']}, "
        f"verified={metrics['verified']}, "
        f"unresolved={metrics['unresolved']}, "
        f"min_coverage={metrics['minimum_valid_return_ratio']:.1%}, "
        f"latest_rows={metrics['latest_row_coverage']:.1%}"
    )
    return corrected
```

Import `Path` in `data_loader.py`.

- [ ] **Step 4: Write failing tests for every DataLoader return path**

Patch `DataLoader._finalize_price_returns` with a spy that adds a marker column. Assert the marker exists for:

- `load_all` full fetch.
- `update_price` cache already covers `end_date`.
- `update_price` probe shows no new date.
- `update_price` new rows merged.
- `update_price` full fetch returns no missing new rows (`n_new_rows == 0`).

The last path currently returns `existing` before finalization and must fail before the fix.

- [ ] **Step 5: Modify every return path minimally**

Call `_finalize_price_returns` after `clean_suspend_returns` and after full frame assembly, but before `_filter_min_listed` and persistence. Avoid double calls within one path. Replace early `return existing` branches with finalization followed by the existing filter behavior.

- [ ] **Step 6: Persist corrected results**

For branches that already call `_save_parquet`, save the corrected frame. Cache-only/probe-skip branches do not rewrite the large long-history cache on every run; verified sparse corrections are reapplied from `return_corrections.parquet` on read. The dedicated repair command in Task 5 materializes corrections into canonical cache files for evaluators that read Parquet directly.

- [ ] **Step 7: Run focused modules**

```powershell
python -m pytest covariance_engine/tests/test_return_quality.py covariance_engine/tests/test_data_loader.py -v
```

- [ ] **Step 8: Commit Task 4**

```powershell
git add covariance_engine/return_quality.py covariance_engine/data_loader.py covariance_engine/tests/test_return_quality.py covariance_engine/tests/test_data_loader.py
git commit -m "fix: sanitize returns on every price loading path"
```

## Task 5: Recoverable cache-repair command

**Files:**
- Modify: `covariance_engine/return_quality.py`
- Modify: `covariance_engine/tests/test_return_quality.py`

- [ ] **Step 1: Write failing backup and materialization tests**

Expose:

```python
repair_project_price_caches(
    project_root: Path,
    *,
    fetcher: Callable | None = None,
    now: datetime | None = None,
) -> dict
```

Use `tmp_path` with:

```text
data/reference/price_history.parquet
data/raw/price_2026-07-30.parquet
data/exposure_history/v2_old/manifest.json
covariance_engine/config.yaml
```

Tests must assert:

- `_backups/<timestamp>-return-quality/` contains all three input files while preserving relative paths.
- backup is created before either source Parquet changes; inject a fetcher that raises and verify originals still exist.
- verified corrections update canonical history and raw caches.
- unresolved corrections materialize `daily_return = NaN` in both caches.
- output metrics include backup path and per-file changed-row counts.
- temporary `.tmp` files do not remain after success.

- [ ] **Step 2: Verify tests RED, then implement backup**

Use `shutil.copy2` for files and `Path.relative_to(project_root)` to preserve structure. Resolve every source and destination path and assert backup destinations remain under the newly created timestamp directory before copying.

- [ ] **Step 3: Implement atomic materialization**

For each cache:

1. Read Parquet.
2. Run `sanitize_price_returns` with the shared correction path.
3. Write `<name>.parquet.tmp` with zstd compression.
4. Use `os.replace` only after the temporary file is successfully written.

Use one correction resolution pass on `price_history.parquet`; apply the resulting audit cache to raw files without repeating external queries.

- [ ] **Step 4: Add CLI argument parsing**

At module bottom:

```python
def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(Path(__file__).parents[1]))
    args = parser.parse_args()
    metrics = repair_project_price_caches(Path(args.project_root))
    print(json.dumps(metrics, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Add `json` import.

- [ ] **Step 5: Run Task 5 tests and all return/data-loader tests**

- [ ] **Step 6: Commit Task 5**

```powershell
git add covariance_engine/return_quality.py covariance_engine/tests/test_return_quality.py
git commit -m "feat: add recoverable historical return cache repair"
```

## Task 6: Model version invalidation and complete code verification

**Files:**
- Modify: `covariance_engine/exposure_history.py`
- Modify: `covariance_engine/tests/test_exposure_history.py`

- [ ] **Step 1: Write or update the failing version test**

```python
def test_model_version_invalidates_pre_return_quality_archives():
    assert MODEL_VERSION == "2026.08.10.2"
```

- [ ] **Step 2: Run the focused test and verify RED**

Expected: actual value is `2026.08.10.1`.

- [ ] **Step 3: Bump only `MODEL_VERSION`**

```python
MODEL_VERSION = "2026.08.10.2"
```

Do not change `specific_risk.volatility_half_life`; it remains 84.

- [ ] **Step 4: Run focused and full tests**

```powershell
python -m pytest covariance_engine/tests/test_return_quality.py -v
python -m pytest covariance_engine/tests/test_data_loader.py -v
python -m pytest covariance_engine/tests/test_exposure_history.py -v
python -m pytest covariance_engine/tests/ -q
```

Expected: all tests pass with the new total reported; do not reuse the previous count of 184.

- [ ] **Step 5: Run static repository checks**

```powershell
git diff --check
python -m compileall -q covariance_engine
```

- [ ] **Step 6: Commit Task 6**

```powershell
git add covariance_engine/exposure_history.py covariance_engine/tests/test_exposure_history.py
git commit -m "fix: invalidate exposures after return quality change"
```

## Task 7: Repair real caches and produce the clean 84-day checkpoint

**Files:**
- Generate: `_backups/<timestamp>-return-quality/**`
- Generate: `data/reference/return_corrections.parquet`
- Modify generated: `data/reference/price_history.parquet`
- Modify generated: `data/raw/price_*.parquet`
- Generate: `data/exposure_history/<new-version>/**`
- Generate: `data/output/*.npy`
- Generate: `data/exposure_history/<new-version>/strict_evaluation.json`

- [ ] **Step 1: Record pre-repair hashes and counts**

Run a read-only script that records SHA-256, row counts, suspicious count, dates, stocks, and the exact `sz.002594/2025-07-29` row for every target price cache. Save console output in the work log; do not write a second ad-hoc data format.

- [ ] **Step 2: Run the real repair command**

```powershell
python -m covariance_engine.return_quality --project-root "C:\Users\86186\Desktop\协方差矩阵开发"
```

Do not increase configured concurrency if AKShare is slow. If the network is inaccessible, allow unresolved rows to become missing and continue only if the configured quality gates pass.

- [ ] **Step 3: Verify backup and repaired caches**

Check:

- backup directory exists and contains the original reference/raw/manifest files;
- `return_corrections.parquet` has unique `code,date` keys;
- every originally suspicious record is either verified or unresolved;
- verified rows match external `corrected_return` and implied `preclose`;
- unresolved rows have missing `daily_return`;
- the BYD cached return is no longer `-66.94%`;
- no production row was filled with `close/open-1`.

- [ ] **Step 4: Re-run the full unit suite after material cache changes**

```powershell
python -m pytest covariance_engine/tests/ -q
```

- [ ] **Step 5: Rebuild exposures and run the cached production pipeline**

```powershell
python covariance_engine/tests/run_cached.py
```

Verify the selected archive manifest reports `MODEL_VERSION=2026.08.10.2` and does not reuse `v2_2e96189e50d7ea05` as current.

- [ ] **Step 6: Run the strict corrected evaluation**

```powershell
python covariance_engine/tests/evaluate_covariance.py
```

Keep the production specific-risk half-life at 84. Record factor, specific and fixed-weight portfolio Mean Bias/MRAD/P5/P95 plus the separately labelled 252-day diagnostic.

- [ ] **Step 7: Run numerical quality checks**

Record:

- finite status of X, F, sigma and Sigma;
- minimum eigenvalues of F and Sigma;
- condition numbers of F and Sigma;
- equal-weight portfolio specific variance share;
- mean per-stock specific variance share;
- counts of `abs(z)>5`, `abs(z)>10`, `abs(z)>20`;
- top factor-return and specific-return dates after repair.

- [ ] **Step 8: Stop at the clean-data checkpoint and report**

Compare the new 84-day baseline with the exact pre-repair baseline:

```text
factor no-OBA: Mean 1.0405, MRAD 0.2791, P5 0.5890, P95 1.6105
specific 84d: Mean 0.9373, MRAD 0.4096, P5 0.3682, P95 1.9512
portfolio: Mean 0.9824, MRAD 0.2033, P5 0.6359, P95 1.3890
```

Do not change half-life or NW behavior in this task. Use the repaired results to write the separate calibration implementation plan.

## Task 8: Documentation and development/install-library handoff

**Files:**
- Modify: `README.md`
- Modify: `AGENTS.md`
- Modify: `CLAUDE.md`
- Modify: `docs/diagnostics/2026-08-10-specific-risk-and-return-data-diagnosis.md`
- Later sync: `E:\projcet_test\pythonProject\libs\covariance_engine`

- [ ] **Step 1: Update documentation with observed, not projected, behavior**

Document:

- exact detector and fallback semantics;
- correction cache path and statuses;
- quality thresholds;
- new model version and new archive namespace;
- actual verified/unresolved counts;
- actual repaired 84-day evaluation;
- backup location;
- remaining half-life/NW calibration checkpoint.

Remove or revise the wording that says the ex-rights bug is still uncorrected only after real repair verification succeeds.

- [ ] **Step 2: Run documentation checks**

```powershell
git diff --check
```

Read all four changed documents from disk using strict UTF-8 decoding and verify the report links exist.

- [ ] **Step 3: Commit documentation**

```powershell
git add README.md AGENTS.md CLAUDE.md docs/diagnostics/2026-08-10-specific-risk-and-return-data-diagnosis.md
git commit -m "docs: record corrected return quality baseline"
```

- [ ] **Step 4: Back up the install library before synchronization**

Create a timestamped backup under the existing backup convention. Do not copy `data/` implicitly; code and generated caches have separate backup/sync scopes.

- [ ] **Step 5: Sync code to the install library**

Synchronize only the verified package code, tests, config and top-level documentation required by the installed library. Preserve unrelated files in `E:\projcet_test\pythonProject\libs\covariance_engine`.

- [ ] **Step 6: Verify the install library independently**

Run from the install-library directory:

```powershell
python -m pytest covariance_engine/tests/ -q
python -m compileall -q covariance_engine
```

Confirm its `MODEL_VERSION`, `return_quality.py`, config thresholds and README match the development directory. Do not claim synchronization until both commands exit zero.
