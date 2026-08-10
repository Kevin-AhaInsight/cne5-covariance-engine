# CNE5 Risk Model Correctness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restore consistent stock identity, CNE5 exposure formulas, reliable market-cap weights, and working public pipeline entry points.

**Architecture:** Keep the six-module pipeline intact. Add deterministic ordering and a small market-cap snapshot boundary, then correct the confirmed formulas and call contracts with focused regression tests.

**Tech Stack:** Python 3.11, NumPy, Polars, Numba, AKShare, pytest

---

### Task 1: Deterministic exposure row identity

**Files:**
- Modify: `covariance_engine/exposure.py`
- Modify: `covariance_engine/pipeline.py`
- Test: `covariance_engine/tests/test_exposure.py`

- [ ] Add a failing test proving `_pivot_returns` returns deterministic sorted codes and that `compute_exposures(..., stock_codes=...)` follows the requested order.
- [ ] Run the focused tests and confirm the order assertion fails.
- [ ] Sort pivot value columns explicitly and validate/reorder against `stock_codes`.
- [ ] Pass the pipeline's canonical `stock_codes` into `compute_exposures`.
- [ ] Run the focused tests and confirm they pass.

### Task 2: Country exposure and CMRA

**Files:**
- Modify: `covariance_engine/exposure.py`
- Test: `covariance_engine/tests/test_exposure.py`

- [ ] Add failing tests requiring Country to remain one and CMRA to equal the range of cumulative monthly log returns.
- [ ] Run tests and confirm the current zero Country and non-cumulative CMRA fail.
- [ ] Exclude Country from standardization and correct `_cmra_latest`, `_cmra_legacy`, and `_compute_cmra_series` cumulative calculations.
- [ ] Run focused tests and confirm they pass.

### Task 3: Fundamental code normalization

**Files:**
- Modify: `covariance_engine/fundamental_loader.py`
- Modify: `covariance_engine/pipeline.py`
- Test: `covariance_engine/tests/test_data_loader.py`

- [ ] Add a failing cache test where numeric requested codes match prefixed cached codes.
- [ ] Run it and verify an empty result is returned before the fix.
- [ ] Normalize both sides to six-digit codes for filtering and make prefix conversion idempotent.
- [ ] Run the test and verify cached fundamentals are returned.

### Task 4: Stable market capitalization

**Files:**
- Modify: `covariance_engine/fundamental_loader.py`
- Modify: `covariance_engine/pipeline.py`
- Test: `covariance_engine/tests/test_data_loader.py`

- [ ] Add failing tests for a cached AKShare market-cap snapshot and for historical capitalization derived from stable shares rather than daily volume.
- [ ] Run tests and confirm the helper API is absent.
- [ ] Implement snapshot load/fetch/cache and a pure price-history enrichment helper.
- [ ] Replace the pipeline's `close × daily volume` block with the helper.
- [ ] Run focused tests and verify market cap changes only with price for fixed shares.

### Task 5: Weight and OOP contracts

**Files:**
- Modify: `covariance_engine/pipeline.py`
- Modify: `covariance_engine/cov_engine.py`
- Test: `covariance_engine/tests/test_cov_engine.py`
- Test: `covariance_engine/tests/test_integration.py`

- [ ] Add failing tests proving raw market cap reaches regression/specific-risk functions and five pipeline results can be consumed by `CovEngine`.
- [ ] Run focused tests and confirm failures.
- [ ] Remove the pipeline's premature square root and unpack the returned codes.
- [ ] Run focused tests and confirm they pass.

### Task 6: Verification

**Files:**
- Verify all modified files.

- [ ] Run `python -m compileall -q covariance_engine`.
- [ ] Run `python -m pytest covariance_engine/tests/ -q`.
- [ ] Run a two-date exposure stability diagnostic with explicit code alignment.
- [ ] Inspect `git diff --check` and `git diff --stat`.
- [ ] Do not overwrite `data/output` unless all preceding checks pass.
