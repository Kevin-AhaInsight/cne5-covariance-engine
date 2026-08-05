# CNE5D Daily Exposure and Risk Model Correctness Design

## Goal

Improve the CNE5D-style covariance engine by replacing terminal-date historical regressions with point-in-time daily exposures, completing the Growth and Liquidity factors while preserving the 42-factor API, correcting risk-estimation formulas, and validating the resulting forecasts with an out-of-sample CNE5D-style backtest.

## Compatibility and operating constraints

- Keep the public return contract `(Sigma, X, F, sigma, codes)`.
- Keep the existing factor order: Country, 31 industries, and 10 styles.
- Continue producing a daily matrix when external fundamental data are temporarily unavailable.
- Use the newest valid cache and cross-sectional imputation on data failure, and record a severe quality warning.
- Do not delete old caches during migration. Detect old formats and backfill the new history stores.
- Validate changes in the development workspace before backing up and synchronizing the installed library at `E:\projcet_test\pythonProject\libs\covariance_engine`.

## Architecture

### Historical price backfill

The existing price cache contains about 1,006 trading days. That is insufficient for a strict daily-exposure backtest because a complete Momentum exposure needs 525 observations and the long factor-correlation estimate needs a further 504 observations before the first fully formed out-of-sample forecast.

Add a one-time historical price backfill through AKShare/EastMoney to extend unadjusted daily prices to at least January 2016. Merge by `(date, code)`, prefer already validated local rows on overlap, and retain the existing Sina loader for daily incremental updates. Persist the extended cache so subsequent runs do not repeat the full download.

If the historical source is unavailable, complete code-level and shortened-window validation using local data, but mark the strict long-history forecast acceptance test as unmet. The system must not present a shortened or terminal-exposure test as the strict CNE5D result.

### Daily exposure archive

Create an incremental point-in-time exposure archive:

```text
data/exposure_history/
├── exposures_YYYY-MM-DD.parquet
└── exposure_quality.parquet
```

Each daily exposure file contains `date`, `code`, the 42 factor exposures, `market_cap`, and provenance flags for Growth and Liquidity. The quality table stores raw coverage, imputation rates, source dates, and warnings by factor and exposure date.

The first execution backfills all dates that can be supported by the local price and fundamental history. Subsequent executions calculate only missing dates. Historical cross-sectional regressions use the exposure file for the same date:

```text
r_t = X_t f_t + u_t
```

Only exposures, factor returns, specific returns, and quality metadata are persisted historically. Daily full stock covariance matrices are not retained.

### Data flow

```text
prices and volume ──> share history ──> Size, Liquidity, market-cap weights
historical reports ──────────────────> Growth, value, leverage
industry history ────────────────────> industry exposures
                                      |
                                      v
                            point-in-time X_t archive
                                      |
                                      v
                       daily cross-sectional regression
                              |                 |
                              v                 v
                       factor returns      specific returns
                              |                 |
                              v                 v
                       factor covariance    specific risk
                              \                 /
                               v               v
                         Sigma_t = X_t F_t X_t' + D_t
```

## Growth and Liquidity

### Growth

Cache at least five complete fiscal years per stock. An exposure date may use only reports that were available on or before that date. When an exact announcement date is unavailable, an annual report becomes usable on May 1 of the following year, preventing look-ahead.

Use historical sales growth and earnings growth. Because analyst forecast descriptors are unavailable, renormalize the CNE5 historical descriptor weights:

```text
Growth = 0.7231 * SGRO + 0.2769 * EGRO
```

Prefer revenue per share and EPS. If historical shares are unavailable, use revenue and net-income levels and mark the observation as a fallback.

### Liquidity

Compute turnover from volume and shares instead of the unavailable Sina `turn` field:

```text
STOM = log(sum(volume_t / shares_t, trailing 21 trading days))
STOQ = log(mean(exp(STOM_month), trailing 3 months))
STOA = log(mean(exp(STOM_month), trailing 12 months))
Liquidity = 0.35 * STOM + 0.35 * STOQ + 0.30 * STOA
```

Use historical share-capital changes when available. Otherwise infer stable total shares from the latest reliable market-cap snapshot and mark those observations as estimated.

### Imputation and quality thresholds

Impute missing Growth and Liquidity values in this order:

1. Industry and market-cap bucket median.
2. Industry median.
3. Market-cap bucket median.
4. Whole-market median.

Record whether each exposure is raw or imputed. Warn when raw factor coverage is below 80 percent. Emit a severe warning below 50 percent, but continue producing the covariance matrix using cache and imputation. Growth and Liquidity must never silently become all-zero columns.

## Exposure construction and factor returns

- Center style exposures with total-market-cap weights.
- Scale with equal-weighted cross-sectional standard deviation.
- Use square-root market capitalization only as the regression weight for orthogonalization and daily factor-return estimation.
- Orthogonalize Residual Volatility against Beta and Size, Non-linear Size against Size, and Liquidity against Size.
- Re-standardize after orthogonalization and winsorization.
- Keep Country equal to one and industries as raw single-industry indicators.
- Identify Country and industries through the existing capitalization-weighted industry-return constraint.
- Exclude unavailable returns from each daily regression instead of converting them to zero.

## Factor covariance

- Volatility EWMA half-life: 84 trading days.
- Volatility Newey-West lags: 5.
- Correlation EWMA half-life: 504 trading days.
- Correlation Newey-West lags: 2.
- VRA half-life: 42 trading days.
- Feed all available history into the estimator, with a minimum of 504 observations for the long correlation estimate. Do not truncate the input to 252 observations.
- Treat the VRA statistic as a volatility multiplier and apply it on the covariance scale:

```text
F_vra = m_t^2 * F_raw
```

- Retain Monte Carlo OBA for production comparison. The evaluator must report no-OBA, eigenvalue-flooring, and Monte Carlo variants so that an over-correction is visible.

## Specific risk

- Preserve the documented EWMA, Newey-West, Bayesian Shrinkage, and VRA parameters.
- Make EWMA, Newey-West, and VRA missing-aware; missing observations do not contribute zero returns or weight.
- Treat the VRA statistic as a volatility multiplier:

```text
sigma_vra = m_t * sigma
```

- Report raw and post-shrinkage risk by market-cap decile to detect excessive shrinkage.
- Do not add a fixed global calibration multiplier. A multiplier may be estimated only after structural fixes, on a training period separate from final validation.

## Evaluation design

The evaluation is strictly out of sample and mirrors the daily model:

- Use contemporaneous daily exposures.
- Re-estimate forecasts daily.
- Use a rolling 12-trading-day Bias Statistic for CNE5D comparisons.
- Evaluate all eligible stocks and compute capitalization-weighted specific-risk summaries.
- Also report results by market-cap decile, industry, and listing age.
- Evaluate pure factors, 100 random active portfolios, long-only and active style-tilt portfolios, and robust optimized portfolios.
- Report Mean Bias, MRAD, P5, and P95 for each portfolio class.
- Compare the old and new engines over exactly the same dates and portfolios.

## Validation and acceptance

### Numerical correctness

- `F` and `Sigma` are finite, symmetric, and positive semidefinite within numerical tolerance.
- Portfolio variance equals factor variance plus specific variance.
- Exposure rows, return columns, and stock codes have identical deterministic order.
- Growth and Liquidity are non-constant whenever there is sufficient input data.
- Unit and integration tests pass in both the workspace and installed library.

### Forecast quality

- Target Mean Bias is between 0.90 and 1.10.
- MRAD must improve over the current engine on the identical backtest and should approach the CNE5D reference range.
- P5/P95 and subgroup tests must not show persistent one-directional bias.
- The new model becomes the production default only if it improves the common-sample comparison. Otherwise the old output remains available and the quality report identifies the failed acceptance criteria.

## Failure handling

- Network and source failures fall back to the newest compatible cache.
- Incomplete factor coverage triggers structured warnings and deterministic imputation.
- Corrupt or incompatible caches are ignored without deleting them, and are reported with their paths.
- A daily matrix is not published if numerical invariants fail, because a stale valid matrix is safer than an invalid replacement.
