# Evaluation Covariance Reuse Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate repeated NW-EWMA and VRA estimation across OBA methods without changing strict evaluation results.

**Architecture:** Add a multi-method factor covariance entry point that estimates the common VRA-adjusted covariance once and applies each requested OBA transformation. Keep the existing single-method API as a delegating compatibility wrapper, then switch the strict evaluator to the multi-method entry point and print deterministic progress/ETA.

**Tech Stack:** Python 3.11, NumPy, pytest.

---

### Task 1: Multi-method factor covariance calculation

**Files:**
- Modify: `covariance_engine/tests/test_factor_cov.py`
- Modify: `covariance_engine/factor_cov.py`

- [ ] **Step 1: Write the failing equivalence and single-estimation tests**

Add tests that import `compute_factor_covariance_methods`, compare all three outputs against the existing single-method API with fixed inputs and seed, and monkeypatch `_estimate_raw_factor_cov` to assert the batch call invokes it once.

- [ ] **Step 2: Run tests to verify RED**

Run: `python -m pytest covariance_engine/tests/test_factor_cov.py -k "methods" -v`

Expected: collection fails because `compute_factor_covariance_methods` does not exist.

- [ ] **Step 3: Implement the minimal shared calculation**

Add:

```python
def compute_factor_covariance_methods(
    factor_returns: np.ndarray,
    methods: tuple[str, ...] = ("monte_carlo",),
    vol_half_life: int = 84,
    vol_nw_lags: int = 5,
    corr_half_life: int = 504,
    corr_nw_lags: int = 2,
    vra_half_life: int = 42,
    n_simulations: int = 100,
    floor_ratio: float = 0.01,
    seed: int | None = 42,
    verbose: bool = False,
    max_condition_number: float = 1e6,
) -> dict[str, np.ndarray]:
    F_raw, vols = _estimate_raw_factor_cov(
        factor_returns, vol_half_life, vol_nw_lags,
        corr_half_life, corr_nw_lags,
    )
    multiplier = compute_vra_multiplier(
        factor_returns, vols, half_life=vra_half_life,
    )
    F_vra = (multiplier ** 2) * F_raw
    return {
        method: _apply_oba(
            F_vra, factor_returns, method,
            vol_half_life, vol_nw_lags, corr_half_life, corr_nw_lags,
            n_simulations, floor_ratio, seed, verbose,
            max_condition_number,
        )
        for method in methods
    }
```

Extract only the existing OBA branch into `_apply_oba`; make `compute_factor_covariance()` return the requested item from the new function. Preserve method validation, Monte Carlo condition-number cap, defaults, and exact operation order.

- [ ] **Step 4: Run factor covariance tests**

Run: `python -m pytest covariance_engine/tests/test_factor_cov.py -v`

Expected: all tests pass, with the batch output equal to single-method output for every method.

- [ ] **Step 5: Commit Task 1**

```powershell
git add covariance_engine/factor_cov.py covariance_engine/tests/test_factor_cov.py
git commit -m "perf: reuse factor covariance across OBA methods"
```

### Task 2: Strict evaluator integration and progress

**Files:**
- Modify: `covariance_engine/tests/test_evaluate_covariance.py`
- Modify: `covariance_engine/tests/evaluate_covariance.py`

- [ ] **Step 1: Write failing evaluator integration tests**

Add a small helper test for progress formatting and an AST/source assertion or injected-call test showing `_evaluate_model` uses one multi-method call per forecast day rather than one single-method call per OBA method.

- [ ] **Step 2: Run tests to verify RED**

Run: `python -m pytest covariance_engine/tests/test_evaluate_covariance.py -v`

Expected: the new integration/progress test fails against the current per-method implementation.

- [ ] **Step 3: Switch evaluator to the batch API**

Import `compute_factor_covariance_methods`, call it once per forecast date with `OBA_METHODS`, and retain the existing loop only to store each returned matrix. Add a `_progress_message(name, completed, total, elapsed)` helper and print every 10 completed forecasts and at completion.

- [ ] **Step 4: Run evaluator tests**

Run: `python -m pytest covariance_engine/tests/test_evaluate_covariance.py -v`

Expected: all tests pass.

- [ ] **Step 5: Commit Task 2**

```powershell
git add covariance_engine/tests/evaluate_covariance.py covariance_engine/tests/test_evaluate_covariance.py
git commit -m "perf: reuse covariance estimates in strict evaluation"
```

### Task 3: Regression and runtime verification

**Files:**
- No source changes expected.

- [ ] **Step 1: Run focused tests together**

Run: `python -m pytest covariance_engine/tests/test_factor_cov.py covariance_engine/tests/test_evaluate_covariance.py -v`

Expected: all focused tests pass.

- [ ] **Step 2: Run the full suite**

Run: `python -m pytest covariance_engine/tests/ -q`

Expected: all tests pass with only the repository's documented NumPy warnings.

- [ ] **Step 3: Run a deterministic micro-benchmark**

Time three single-method calls versus one batch call on the same seeded synthetic factor-return matrix. Verify matrices are equal and report measured speedup without extrapolating beyond the benchmark.

- [ ] **Step 4: Run the strict evaluator once**

Run: `python covariance_engine/tests/evaluate_covariance.py`

Expected: progress appears every 10 forecast days; `strict_evaluation.json` is produced; final metrics retain the same schema and finite values.

- [ ] **Step 5: Commit any plan tracking update only if needed**

Do not commit generated caches or evaluation output unless already tracked by repository policy.

### Task 4: Parallel Monte Carlo NW re-estimation

**Files:**
- Modify: `covariance_engine/tests/test_factor_cov.py`
- Modify: `covariance_engine/utils/ewma.py`
- Modify: `covariance_engine/factor_cov.py`

- [ ] **Step 1: Write the failing serial/parallel equivalence test**

Call `monte_carlo_oba` with the same covariance, returns, seed and simulation count using `n_workers=1` and `n_workers=4`. Require `np.testing.assert_array_equal` and add a rejection test for non-positive worker counts.

- [ ] **Step 2: Run the test to verify RED**

Run: `python -m pytest covariance_engine/tests/test_factor_cov.py -k "workers" -v`

Expected: failure because `monte_carlo_oba` does not accept `n_workers`.

- [ ] **Step 3: Release the GIL and parallelize deterministic estimates**

Change `_nw_cov_numba` to `@njit(cache=True, nogil=True)`. Add `n_workers: int = 4` to `monte_carlo_oba`; generate simulated return matrices sequentially from the existing RNG, then use `ThreadPoolExecutor(max_workers=min(n_workers, n_simulations))` and ordered `map` to call `_estimate_raw_factor_cov`. Keep eigenfactor variance accumulation in original simulation order.

- [ ] **Step 4: Run factor covariance and full tests**

Run: `python -m pytest covariance_engine/tests/test_factor_cov.py -v`

Run: `python -m pytest covariance_engine/tests/ -q`

Expected: all tests pass; serial and parallel Monte Carlo matrices are exactly equal.

- [ ] **Step 5: Benchmark 100 simulations**

Measure `n_workers=1` and `n_workers=4` after warm-up on a seeded `(504, 42)` matrix. Report both times and exact equality; do not encode a timing threshold in unit tests.

### Task 5: Split quick, strict and comparison evaluation modes

**Files:**
- Modify: `covariance_engine/tests/test_evaluate_covariance.py`
- Modify: `covariance_engine/tests/evaluate_covariance.py`

- [ ] **Step 1: Add failing mode and stride tests**

Assert that default `quick` uses daily exposure with stride 20, `strict` uses daily exposure with stride 1, and `compare` uses daily plus terminal exposure with stride 20. Exercise `_evaluate_model` on a small monkeypatched sample and assert the batch covariance and specific-risk estimators are called only on stride boundaries.

- [ ] **Step 2: Implement mode configuration and held forecasts**

Add an immutable `EVALUATION_MODES` mapping. Give `_evaluate_model` a `forecast_stride` argument; recompute sigma and all covariance variants only when `output_index % forecast_stride == 0`, otherwise reuse the last estimates while applying the correct daily exposure. In `main`, compute terminal factor returns only for `compare`.

- [ ] **Step 3: Add failing checkpoint round-trip and mismatch tests**

Save a small set of prediction arrays with a fingerprint, reload it, assert exact equality, then assert a mismatched fingerprint is rejected.

- [ ] **Step 4: Implement strict atomic checkpoints**

Hash mode, dates, codes, factor returns, specific returns, portfolios and methods. Save every 10 completed forecasts with `np.savez_compressed` to a temporary file and atomically replace the checkpoint. Resume from `completed`; delete the checkpoint only after the final strict report is written.

- [ ] **Step 5: Update CLI and report separation**

Add `--mode {quick,strict,compare}` with default `quick`. Write `quick_evaluation.json`, `strict_evaluation.json`, or `comparison_evaluation.json`; include mode, stride, models and `complete: true` in the report.

- [ ] **Step 6: Verify**

Run focused evaluator tests, then the full suite. Run `--mode quick` against real cache and record actual time. Do not start strict mode until quick output and checkpoint tests pass.
