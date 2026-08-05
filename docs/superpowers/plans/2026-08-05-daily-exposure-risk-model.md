# CNE5D Daily Exposure Risk Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a backward-compatible 42-factor CNE5D covariance engine with point-in-time daily exposures, complete Growth and Liquidity descriptors, corrected VRA and history windows, and a strict daily out-of-sample quality evaluation.

**Architecture:** Add a historical-source loader for one-time price and financial backfills and a daily exposure archive that incrementally persists aligned point-in-time cross sections. Keep descriptor math in `exposure.py`, regression math in `factor_return.py`, and risk estimators in their current modules; make `pipeline.py` orchestrate the archive without changing its public return contract.

**Tech Stack:** Python 3.11, NumPy, SciPy, Numba, Polars, PyArrow/Parquet, AKShare, BaoStock, pytest.

---

## File map

- Create `covariance_engine/history_loader.py`: long price backfill, historical financial parsing, cache merge, and source fallback.
- Create `covariance_engine/exposure_history.py`: daily archive paths, point-in-time fundamental selection, imputation, quality metadata, and incremental backfill.
- Create `covariance_engine/tests/test_history_loader.py`: deterministic source parsing and cache-merge tests.
- Create `covariance_engine/tests/test_exposure_history.py`: archive, as-of, imputation, and incremental-build tests.
- Modify `covariance_engine/utils/ewma.py`: missing-aware EWMA and Newey-West covariance.
- Modify `covariance_engine/factor_cov.py`: covariance-scale VRA and full-history behavior.
- Modify `covariance_engine/specific_risk.py`: missing-aware NW/VRA and volatility-scale VRA.
- Modify `covariance_engine/exposure.py`: Growth, Liquidity, weighting, final standardization, and point-in-time inputs.
- Modify `covariance_engine/factor_return.py`: one-day and time-varying exposure regression APIs.
- Modify `covariance_engine/pipeline.py`: historical archive orchestration and removal of the 252-row risk truncation.
- Modify `covariance_engine/tests/evaluate_covariance.py`: strict daily CNE5D evaluation and common-sample comparison.
- Modify existing focused unit and integration tests alongside each production change.

## Task 1: Correct VRA scale and missing-observation math

**Files:**
- Modify: `covariance_engine/factor_cov.py:13-228`
- Modify: `covariance_engine/specific_risk.py:18-187`
- Modify: `covariance_engine/utils/ewma.py:13-138`
- Test: `covariance_engine/tests/test_factor_cov.py`
- Test: `covariance_engine/tests/test_specific_risk.py`
- Test: `covariance_engine/tests/test_ewma.py`

- [ ] **Step 1: Add failing factor VRA scale test**

```python
def test_factor_vra_multiplier_is_squared_on_covariance(monkeypatch):
    monkeypatch.setattr(factor_cov, "_estimate_raw_factor_cov", lambda *a, **k: (np.eye(2), np.ones(2)))
    monkeypatch.setattr(factor_cov, "compute_vra_multiplier", lambda *a, **k: 2.0)
    monkeypatch.setattr(factor_cov, "monte_carlo_oba", lambda F, *a, **k: F)
    result = factor_cov.compute_factor_covariance(np.ones((10, 2)))
    np.testing.assert_allclose(result, 4.0 * np.eye(2))
```

- [ ] **Step 2: Add failing specific VRA and NaN tests**

```python
def test_specific_vra_applies_volatility_multiplier_directly():
    returns = np.full((8, 3), 2.0)
    result = _vra_adjustment(returns, np.ones(3), half_life=42)
    np.testing.assert_allclose(result, np.full(3, 2.0))

def test_ewma_volatility_skips_missing_observations():
    complete = ewma_volatility(np.array([0.01, 0.02, 0.03]), half_life=10)
    with_gap = ewma_volatility(np.array([0.01, np.nan, 0.02, 0.03]), half_life=10)
    assert np.isclose(with_gap[-1], complete[-1])
```

- [ ] **Step 3: Run the red tests**

Run:

```powershell
python -m pytest covariance_engine/tests/test_factor_cov.py covariance_engine/tests/test_specific_risk.py covariance_engine/tests/test_ewma.py -q
```

Expected: the new VRA scale and missing-observation assertions fail.

- [ ] **Step 4: Implement the minimal corrections**

Use covariance-scale VRA in `compute_factor_covariance`:

```python
m_t = compute_vra_multiplier(factor_returns, vols, half_life=vra_half_life)
F_vra = (m_t ** 2) * F_raw
```

Use volatility-scale VRA and missing-aware cross-sectional RMS:

```python
standardized = specific_returns / sigma_safe[np.newaxis, :]
B_t = np.sqrt(np.nanmean(standardized ** 2, axis=1))
B_t = B_t[np.isfinite(B_t)]
return sigma * m_t
```

Update EWMA recursions so NaNs leave the previous variance unchanged and update the decay only across valid observations. Update Newey-West loops so lag products contribute only when both observations are finite and normalize by their valid weight sum.

- [ ] **Step 5: Run focused and full tests**

Run:

```powershell
python -m pytest covariance_engine/tests/test_factor_cov.py covariance_engine/tests/test_specific_risk.py covariance_engine/tests/test_ewma.py -q
python -m pytest covariance_engine/tests -q
```

Expected: all tests pass; existing small synthetic exposure warnings may remain.

## Task 2: Correct exposure weighting and complete descriptor formulas

**Files:**
- Modify: `covariance_engine/exposure.py:951-1155,1329-1600`
- Modify: `covariance_engine/utils/matrix_utils.py:91-160`
- Test: `covariance_engine/tests/test_exposure.py`
- Test: `covariance_engine/tests/test_matrix_utils.py`

- [ ] **Step 1: Add failing Growth, Liquidity, and weighting tests**

```python
def test_growth_renormalizes_available_cne5_historical_weights(annual_fundamental_df):
    result = compute_growth(annual_fundamental_df)["GROWTH"][0]
    expected = 0.7231 * 0.10 + 0.2769 * 0.20
    assert np.isclose(result, expected, atol=1e-4)

def test_liquidity_uses_volume_divided_by_shares():
    dates = [f"2026-01-{day:02d}" for day in range(1, 22)]
    df = pl.DataFrame({"code": ["sh.600000"] * 21, "date": dates,
                       "volume": [100.0] * 21, "total_shares": [1000.0] * 21})
    value = compute_liquidity(df)["LIQUIDITY"][-1]
    assert np.isclose(value, np.log(2.1))

def test_style_exposure_has_cap_weighted_zero_mean_after_final_processing():
    X, caps, first_style = make_exposure_fixture()
    result = finalize_style_exposures(X, caps, first_style)
    assert abs(np.average(result[:, first_style], weights=caps)) < 1e-10
    assert np.isclose(np.std(result[:, first_style]), 1.0)
```

- [ ] **Step 2: Run red tests**

Run:

```powershell
python -m pytest covariance_engine/tests/test_exposure.py covariance_engine/tests/test_matrix_utils.py -q
```

Expected: historical Growth weights, share-derived Liquidity, and final cap centering fail.

- [ ] **Step 3: Implement descriptor and standardization corrections**

Change Growth to:

```python
growth = (0.47 / 0.65) * sgro + (0.18 / 0.65) * egro
```

Change Liquidity inputs to `daily_turnover = volume / total_shares`, then compute STOM, STOQ, and STOA from rolling 21-day monthly blocks and combine with `0.35/0.35/0.30` weights.

Introduce one finalization helper with separate centering and regression weights:

```python
def finalize_style_exposures(X, market_caps, first_style):
    cap_weights = np.where(np.isfinite(market_caps) & (market_caps > 0), market_caps, 0.0)
    for k in range(first_style, X.shape[1]):
        X[:, k] = standardize_one_style(X[:, k], cap_weights)
    return X
```

Use `market_caps` for centering and `sqrt(market_caps)` only in `orthogonalize`. After orthogonalization and winsorization, run final style standardization again.

- [ ] **Step 4: Run focused and full tests**

Run the Task 2 focused tests and then `python -m pytest covariance_engine/tests -q`.

Expected: all tests pass and Country/industry columns remain unchanged.

## Task 3: Add long-history price and financial loaders

**Files:**
- Create: `covariance_engine/history_loader.py`
- Create: `covariance_engine/tests/test_history_loader.py`
- Modify: `covariance_engine/data_loader.py:123-236`
- Modify: `covariance_engine/fundamental_loader.py:20-340`

- [ ] **Step 1: Add failing parser and merge tests**

```python
def test_merge_price_history_prefers_validated_local_overlap():
    local = pl.DataFrame({"date": ["2020-01-02"], "code": ["sh.600000"], "close": [10.0]})
    remote = pl.DataFrame({"date": ["2020-01-02", "2020-01-03"], "code": ["sh.600000"] * 2,
                           "close": [99.0, 11.0]})
    result = merge_price_history(local, remote)
    assert result.filter(pl.col("date") == "2020-01-02")["close"][0] == 10.0
    assert result.filter(pl.col("date") == "2020-01-03")["close"][0] == 11.0

def test_parse_financial_history_uses_conservative_availability_date():
    raw = make_akshare_abstract_fixture(report_period="2023-12-31")
    result = parse_financial_abstract_history("600000", raw)
    assert result["available_date"][0] == "2024-05-01"
```

- [ ] **Step 2: Run red tests**

Run `python -m pytest covariance_engine/tests/test_history_loader.py -q`.

Expected: import fails because `history_loader.py` does not exist.

- [ ] **Step 3: Implement source-normalization and cache merge**

Implement these public functions:

```python
def merge_price_history(local: pl.DataFrame, remote: pl.DataFrame) -> pl.DataFrame:
    return pl.concat([remote, local], how="diagonal_relaxed").unique(
        subset=["date", "code"], keep="last", maintain_order=False,
    ).sort(["code", "date"])

def backfill_price_history(codes: list[str], start_date: str, end_date: str,
                           project_root: str, workers: int = 5) -> pl.DataFrame:
    """Use BaoStock first, AKShare/EastMoney second, and persist resumable per-code shards."""

def parse_financial_abstract_history(code: str, raw) -> pl.DataFrame:
    """Return code, report_date, available_date, year, revenue, net_income, eps."""

def ensure_historical_fundamental_cache(codes: list[str], project_root: str) -> pl.DataFrame:
    """Resume per-code fetches and merge them into historical_fundamentals.parquet."""
```

Price shards live under `data/reference/price_history_parts/`; financial shards live under `data/reference/fundamental_history_parts/`. A successful merge writes `data/reference/price_history.parquet` and `data/reference/historical_fundamentals.parquet` atomically through a temporary sibling file and `os.replace`.

- [ ] **Step 4: Integrate the one-time backfill without changing daily Sina updates**

`DataLoader.update_price` loads the long-history cache when present, merges the newest Sina data on top, and keeps the existing `price_YYYY-MM-DD.parquet` output contract. Network backfill is exposed as an explicit `ensure_long_history` call so ordinary cached runs do not unexpectedly start a multi-hour job.

- [ ] **Step 5: Run loader tests**

Run:

```powershell
python -m pytest covariance_engine/tests/test_history_loader.py covariance_engine/tests/test_data_loader.py -q
```

Expected: all loader tests pass without network access.

## Task 4: Build point-in-time inputs and deterministic imputation

**Files:**
- Create: `covariance_engine/exposure_history.py`
- Create: `covariance_engine/tests/test_exposure_history.py`
- Modify: `covariance_engine/exposure.py`

- [ ] **Step 1: Add failing as-of and imputation tests**

```python
def test_fundamentals_asof_never_uses_future_report():
    history = financial_history_fixture()
    result = fundamentals_asof(history, "2024-04-30")
    assert "2023-12-31" not in result["report_date"].to_list()

def test_impute_factor_uses_industry_size_bucket_before_market_median():
    values = np.array([1.0, 3.0, np.nan, 100.0])
    industries = np.array(["A", "A", "A", "B"])
    buckets = np.array([0, 0, 0, 1])
    filled, source = impute_factor(values, industries, buckets)
    assert filled[2] == 2.0
    assert source[2] == "industry_size"

def test_quality_status_is_severe_below_half_raw_coverage():
    assert coverage_status(0.49) == "severe"
```

- [ ] **Step 2: Run red tests**

Run `python -m pytest covariance_engine/tests/test_exposure_history.py -q`.

Expected: import fails because the module is missing.

- [ ] **Step 3: Implement point-in-time helpers**

Implement:

```python
def fundamentals_asof(history: pl.DataFrame, exposure_date: str) -> pl.DataFrame:
    return history.filter(pl.col("available_date") <= exposure_date).sort(
        ["code", "report_date"]
    )

def coverage_status(raw_coverage: float) -> str:
    return "severe" if raw_coverage < 0.50 else "warning" if raw_coverage < 0.80 else "ok"

def impute_factor(values, industries, size_buckets) -> tuple[np.ndarray, np.ndarray]:
    """Fill by industry-size, industry, size, and market medians; return provenance."""
```

Use deterministic quantile size buckets with duplicate-edge handling. If an entire raw factor is missing, use the newest compatible cached exposure column; if none exists, emit a severe status and raise rather than silently publishing an all-zero column.

- [ ] **Step 4: Connect point-in-time Growth and Liquidity to `compute_exposures`**

Extend `compute_exposures` with optional `fundamental_history`, `total_shares`, and `exposure_date` arguments. Existing callers without these arguments keep the current signature behavior. Archive callers supply all three and receive non-constant Growth/Liquidity plus provenance returned by a new `compute_exposures_with_quality` wrapper.

- [ ] **Step 5: Run focused and full tests**

Run Task 4 tests, `test_exposure.py`, and the full suite.

## Task 5: Add the incremental daily exposure archive

**Files:**
- Modify: `covariance_engine/exposure_history.py`
- Modify: `covariance_engine/tests/test_exposure_history.py`
- Modify: `covariance_engine/config.yaml`

- [ ] **Step 1: Add failing archive round-trip and incremental tests**

```python
def test_daily_exposure_archive_round_trip(tmp_path):
    X = np.arange(84, dtype=float).reshape(2, 42)
    save_daily_exposure(tmp_path, "2026-07-30", ["a", "b"], X, np.array([1e9, 2e9]), quality_fixture())
    loaded = load_daily_exposure(tmp_path, "2026-07-30", ["b", "a"])
    np.testing.assert_array_equal(loaded.X, X[[1, 0]])

def test_build_archive_only_computes_missing_dates(tmp_path, monkeypatch):
    save_archive_fixture(tmp_path, "2026-07-29")
    calls = []
    monkeypatch.setattr(exposure_history, "compute_one_date", lambda date, **k: calls.append(date) or fixture_result())
    build_exposure_archive(["2026-07-29", "2026-07-30"], archive_root=tmp_path, inputs=fixture_inputs())
    assert calls == ["2026-07-30"]
```

- [ ] **Step 2: Run red tests**

Run `python -m pytest covariance_engine/tests/test_exposure_history.py -q`.

Expected: archive functions are missing.

- [ ] **Step 3: Implement archive functions**

Use columns `date`, `code`, `market_cap`, `x_00` through `x_41`, `growth_source`, and `liquidity_source`. Write each day to `data/exposure_history/exposures_YYYY-MM-DD.parquet` with Zstd compression. Append one row per date/factor to `exposure_quality.parquet` through a deduplicating rewrite.

Implement `build_exposure_archive` to inspect existing dates, compute only missing dates, and leave incompatible files untouched while reporting them. Save a manifest containing factor order and schema version `1`.

- [ ] **Step 4: Add interrupted-build recovery test and implementation**

Write to `*.parquet.tmp`, validate row count, factor count, finite values, and deterministic code ordering, then call `os.replace`. Ignore leftover temporary files on the next run.

- [ ] **Step 5: Run focused and full tests**

Run exposure-history tests and the full suite.

## Task 6: Estimate factor and specific returns with daily exposures

**Files:**
- Modify: `covariance_engine/factor_return.py`
- Modify: `covariance_engine/tests/test_factor_return.py`
- Modify: `covariance_engine/pipeline.py:145-250`
- Modify: `covariance_engine/tests/test_integration.py`

- [ ] **Step 1: Add failing time-varying regression test**

```python
def test_time_varying_exposures_recover_daily_factor_returns():
    X = np.array([[[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]],
                  [[1.0, 0.0], [1.0, 2.0], [1.0, 4.0]]])
    true_f = np.array([[0.01, 0.02], [0.03, -0.01]])
    returns = np.einsum("tnk,tk->tn", X, true_f)
    estimated, residual = daily_cross_sectional_regression_time_varying(
        returns, X, np.ones((2, 3)), industry_count=None, min_valid=3,
    )
    np.testing.assert_allclose(estimated, true_f)
    np.testing.assert_allclose(residual, 0.0, atol=1e-12)
```

- [ ] **Step 2: Run red test**

Run the named test and expect an import failure for the new API.

- [ ] **Step 3: Implement time-varying regression**

Add a `daily_cross_sectional_regression_time_varying` function accepting `(T,N,K)` exposures and `(T,N)` market caps. Factor the existing per-day solve into `_cross_sectional_regression_one_day`; both fixed and time-varying APIs call it. Recompute the capitalization-weighted industry constraint per day.

For production-scale history, add a streaming wrapper that loads one archive date at a time, aligns its codes to that day's returns, and appends factor/specific returns without materializing a `(T,N,K)` array.

- [ ] **Step 4: Integrate into the pipeline**

`pipeline.compute_covariance` ensures the required exposure dates exist, streams them through the new regression API, and passes all valid factor returns to `compute_factor_covariance`. Pass all available specific returns to `compute_specific_risk`; do not slice either input to 252 rows.

- [ ] **Step 5: Run regression and integration tests**

Run:

```powershell
python -m pytest covariance_engine/tests/test_factor_return.py covariance_engine/tests/test_integration.py -q
python -m pytest covariance_engine/tests -q
```

Expected: all tests pass and the public five-value pipeline return remains unchanged.

## Task 7: Replace the quality evaluator with a strict CNE5D test

**Files:**
- Modify: `covariance_engine/tests/evaluate_covariance.py`
- Create: `covariance_engine/tests/test_evaluate_covariance.py`

- [ ] **Step 1: Add failing rolling-window and weighting tests**

```python
def test_cne5d_bias_uses_twelve_day_window():
    assert CNE5D_BIAS_WINDOW == 12

def test_weighted_bias_mean_uses_market_caps():
    bias = np.array([0.5, 1.0])
    caps = np.array([1.0, 9.0])
    assert np.isclose(weighted_mean_bias(bias, caps), 0.95)

def test_common_sample_requires_same_dates_and_portfolios():
    with pytest.raises(ValueError):
        compare_models(old_result_fixture(), mismatched_new_result_fixture())
```

- [ ] **Step 2: Run red tests**

Run `python -m pytest covariance_engine/tests/test_evaluate_covariance.py -q`.

Expected: the strict evaluator helpers do not exist.

- [ ] **Step 3: Implement strict daily evaluation**

Set `CNE5D_BIAS_WINDOW = 12`, load contemporaneous archived exposures, and re-estimate forecasts every trading day. Evaluate all eligible stocks with cap-weighted specific statistics. Use fixed seeded definitions for 100 random active portfolios and persist their constituent definitions so old/new models use identical portfolios.

Report pure factors, random active, long-only factor tilts, active factor tilts, and robust optimized portfolios. Report Mean Bias, MRAD, P5, and P95 plus size-decile, industry, and listing-age tables. Report no-OBA, eigenvalue-flooring, and Monte Carlo OBA ablations.

- [ ] **Step 4: Add incomplete-history gate**

If there are fewer than `525 + 504 + 12` trading days, print `STRICT CNE5D VALIDATION: NOT ENOUGH HISTORY` and exit with a distinct nonzero status. A `--short-window-diagnostic` option may run local diagnostics but labels every table as non-comparable.

- [ ] **Step 5: Run evaluator unit tests and a synthetic end-to-end evaluation**

Expected: unit tests pass without network and the synthetic evaluator detects deliberately over- and under-scaled covariance forecasts.

## Task 8: Backfill data, build archives, and verify production output

**Files:**
- Modify only if failures reveal an in-scope defect covered by a new failing test.
- Output: `data/reference/price_history.parquet`
- Output: `data/reference/historical_fundamentals.parquet`
- Output: `data/exposure_history/*.parquet`

- [ ] **Step 1: Back up new targets before external-data writes**

Copy existing reference and exposure-history targets into a timestamped child of `_backups/20260805_185027` and write SHA-256 hashes.

- [ ] **Step 2: Run resumable historical backfills**

Run an explicit CLI command that fetches prices from 2016-01-01 and at least five fiscal years of reports. Monitor progress without deleting completed shards. If a provider fails, allow the configured fallback provider; retain the exception summary in the quality report.

- [ ] **Step 3: Build the daily exposure archive**

Backfill point-in-time exposures, verify that each file has 42 factor columns and sorted unique codes, and inspect Growth/Liquidity raw coverage and imputation rates.

- [ ] **Step 4: Run the repaired production pipeline**

Run `python -u run_pipeline.py <latest-date>`. Verify finite and PSD `F`/`Sigma`, exact variance decomposition, non-constant Growth/Liquidity, and successful cache output.

- [ ] **Step 5: Run strict old/new quality comparison**

Run `python -u covariance_engine/tests/evaluate_covariance.py`. The report must state the sample dates, number of daily forecasts, portfolio definitions, and acceptance status. Record results even if the 0.90-1.10 Bias target is not reached.

## Task 9: Final regression, installed-library sync, and handoff

**Files:**
- Sync only changed source/test files and new reference caches to `E:\projcet_test\pythonProject\libs\covariance_engine` after backup.

- [ ] **Step 1: Run fresh workspace verification**

```powershell
python -m compileall -q covariance_engine
python -m pytest covariance_engine/tests -q
git diff --check
```

Expected: compile and tests exit zero; `diff --check` reports no whitespace errors.

- [ ] **Step 2: Back up and sync the installed library**

Copy installed files that will be replaced into `_backups/20260805_185027/installed_library_before_daily_exposure_sync`, then copy workspace versions and verify SHA-256 equality.

- [ ] **Step 3: Run fresh installed-library verification**

Run the installed library's complete test suite and cached pipeline. Verify that its output date, factor order, shapes, finite values, PSD checks, and variance decomposition match the workspace.

- [ ] **Step 4: Deliver evidence and unresolved data limitations**

Report exact commands, test counts, quality tables, cache coverage, backfill failures, and whether the new engine met production acceptance. Do not claim strict validation if the history gate did not pass.

