# CNE5D Calibration Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Correct HSIGMA and market-return calculations, align evaluation with the CNE5D 12-day/63-day methodology, invalidate stale exposures, and rerun the cached pipeline and diagnostics.

**Architecture:** Make surgical changes in the existing exposure and evaluation paths. Reuse `exposure._compute_market_returns` from the pipeline so both callers share one valid-sample rule; keep the 252-day calculation as an explicitly named secondary diagnostic rather than mixing it into the CNE5D result.

**Tech Stack:** Python 3.11+, NumPy, Polars, Numba, pytest.

---

### Task 1: Correct both HSIGMA residual paths

**Files:**
- Modify: `covariance_engine/exposure.py:164-276`
- Test: `covariance_engine/tests/test_exposure.py`

- [ ] Add tests that feed `y = alpha + beta*x` into `_rolling_hsigma_numba` and `_hsigma_latest`, and assert the final residual volatility is zero.
- [ ] Run the two tests and verify they fail because the old code leaves `alpha` in every residual.
- [ ] Replace both residual expressions with `(y_v - y_bar) - beta_est * (x_v - x_bar)`.
- [ ] Rerun the focused tests and the complete exposure test module.

### Task 2: Use the same valid universe in market-return numerator and denominator

**Files:**
- Modify: `covariance_engine/exposure.py:1460-1474`
- Modify: `covariance_engine/pipeline.py:171-183`
- Test: `covariance_engine/tests/test_exposure.py`

- [ ] Add a test with one valid return and one NaN return carrying a much larger market cap; expected market return equals the valid stock's return.
- [ ] Run the test and verify the existing denominator causes it to fail.
- [ ] Filter each daily aggregation to rows where return and market cap are finite and market cap is positive.
- [ ] Replace the duplicated pipeline aggregation with `_compute_market_returns(price_sorted)`.
- [ ] Rerun the focused test and pipeline/exposure unit tests.

### Task 3: Align the CNE5D evaluation window and smoothing

**Files:**
- Modify: `covariance_engine/tests/evaluate_covariance.py`
- Modify: `covariance_engine/tests/test_evaluate_covariance.py`

- [ ] Change the constant test to require `CNE5D_BIAS_WINDOW == 12` and history gates based on 12 days; verify it fails.
- [ ] Add a test for a `trailing_mean(values, 63)` helper that preserves length, leaves the first 62 entries NaN, and averages each complete trailing window; verify the helper is absent.
- [ ] Set the primary window to 12 and add `CNE5D_SMOOTHING_WINDOW = 63`.
- [ ] Apply trailing smoothing to each rolling statistic before `_summarize` computes its mean.
- [ ] Add an explicit `window` argument to `_evaluate_model` so a separately labelled 252-day long-horizon run remains possible.
- [ ] Rerun all evaluator tests.

### Task 4: Define missing portfolio returns as zero

**Files:**
- Modify: `covariance_engine/tests/evaluate_covariance.py:181-242`
- Modify: `covariance_engine/tests/test_evaluate_covariance.py`

- [ ] Add a test for a helper that computes fixed-weight portfolio returns after replacing non-finite stock returns with zero.
- [ ] Verify the old matrix multiplication produces NaN and the desired helper test fails.
- [ ] Implement the helper with `np.nan_to_num(..., nan=0.0, posinf=0.0, neginf=0.0)` and use it in `_evaluate_model`.
- [ ] Rerun evaluator tests and confirm portfolio statistics are finite on a synthetic missing-return sample.

### Task 5: Invalidate old exposure caches and verify the codebase

**Files:**
- Modify: `covariance_engine/exposure_history.py:19`
- Test: `covariance_engine/tests/test_exposure_history.py`

- [ ] Add or update the cache metadata test to require a new model version for the HSIGMA/market-return algorithm.
- [ ] Verify the version test fails, then bump `MODEL_VERSION` to `2026.08.10.1`.
- [ ] Run `python -m pytest covariance_engine/tests/ -q`.
- [ ] Run `git diff --check` and inspect the complete diff for unrelated changes.

### Task 6: Rebuild and assess current cached data

**Files:**
- Generated: `data/exposure_history/<new-version>/`
- Generated: `data/output/*.npy`
- Generated: `data/exposure_history/<new-version>/strict_evaluation.json`

- [ ] Run `python covariance_engine/tests/run_cached.py` and confirm the new namespace is rebuilt rather than reusing the old exposure archive.
- [ ] Record factor/stock covariance finiteness, PSD status, condition numbers, specific-risk mean, and equal-weight factor/specific variance shares.
- [ ] Run the corrected 12-day CNE5D evaluation and save its report.
- [ ] Run the explicitly labelled 252-day long-horizon diagnostic where history permits.
- [ ] Compare the new results with the prior cached baseline; decide whether parameter tuning is supported by evidence.
