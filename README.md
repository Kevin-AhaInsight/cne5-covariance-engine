# Covariance Engine

CNE5 (Barra-style) daily stock covariance matrix engine for Chinese A-shares.
Version 0.3.0 defaults to a documented proxy-data model; it is not a strict
CNE5 replication.

Produces an (N × N) PSD stock covariance matrix from factor model
decomposition: **Σ = X·F·Xᵀ + diag(σ²)**.

## Quick Start

```python
from covariance_engine import (
    compute_covariance, get_latest, get_latest_semi_vol,
    get_closing_prices, FACTOR_NAMES,
)

# One line — fetch data + compute everything
Sigma, X, F, sigma, codes = compute_covariance("2026-07-25")
# codes[i] = "sh.600519",  X[i,:] = that stock's 42 factor exposures

# Look up a specific stock
i = codes.index("sh.600519")
print(f"贵州茅台 特质风险: {sigma[i]:.4%}")
print(f"Beta 暴露: {X[i, FACTOR_NAMES.index('Beta')]:.3f}")

# Next time — read cached result instantly (no re-compute)
# Works from any directory — get_latest() auto-locates the package's data/output/
Sigma, X, F, sigma, codes, meta = get_latest()
print(f"Updated: {meta['updated_at']}")

# Semi-volatility (half-variance)
up_vol, down_vol, codes, meta = get_latest_semi_vol()
print(f"茅台 上波动: {up_vol[codes.index('sh.600519')]:.4%}")

# Latest closing prices (zero-network from cache)
prices, actual_date = get_closing_prices()
print(f"茅台 收盘价 ({actual_date}): {prices.get('sh.600519')}")
```

Or via CLI:

```bash
python -m covariance_engine --date 2026-07-25
covariance-engine --date 2026-07-25    # after pip install
```

## Output

`compute_covariance()` stages a complete result set and atomically publishes
`metadata.json` as its commit marker. Failed writes leave the previous complete
result readable; old artifacts are cleaned only after a successful commit:

```
data/output/
├── stock_cov_{date}.npy           (N, N)   ~200 MB   Σ
├── exposures_{date}.npy           (N, 42)  ~2 MB     X
├── factor_cov_{date}.npy          (42, 42) ~14 KB    F
├── specific_risk_{date}.npy       (N,)     ~41 KB    σ
├── up_vol_{date}.npy              (N,)     ~41 KB    up semi-deviation (126-day)
├── down_vol_{date}.npy            (N,)     ~41 KB    down semi-deviation (126-day)
├── codes.txt (%d stocks)                    ~100 KB   stock codes, 1 per line
├── factor_names.json                        ~800 B    42 factor names
└── metadata.json                            ~300 B    run date, size, and data provenance
```

`get_latest()` reads these files without running the pipeline — instant.

## Architecture

Six-module pipeline with progress output (`[1/6]` through `[6/6]`):

    Module 1 → price (Sina probe + AKShare fundamentals + industry) → Parquet
    Module 2 → factor exposures X (N × 42), Numba JIT parallel
    Module 3 → daily WLS regression → factor returns (T × 42)
    Module 4 → NW-EWMA × 2 + VRA + Monte Carlo OBA → F (42 × 42)
    Module 5 → EWMA + NW + Bayesian Shrinkage + VRA → σ (N,)
    Module 6 → Σ = X·F·Xᵀ + diag(σ²) → .npy

On the cached 5,121-stock dataset, the first proxy-mode run (including the
757-day exposure archive build) took about 849s. Subsequent runs can reuse the
versioned archive; runtime depends on how many dates need rebuilding.

42 factors = 1 Country + 31 SW Industries + 10 Style
(size, beta, momentum, residual vol, non-linear size,
book-to-price, earnings yield, growth, leverage, LiquidityProxy).

### Proxy data mode

The production default is `data.mode: proxy`. It does not require historical
turnover or historical share-count data:

- `current_share_proxy`: current total shares are inferred from the reliable
  current snapshot (`total_market_cap / close`) and historical proxy market cap
  is historical close multiplied by those shares.
- `amihud_amount_proxy`: `LiquidityProxy` uses trailing 21/63/252-day medians
  of `abs(return) / amount`, with weights 0.35/0.35/0.30. Every date uses only
  information observable on or before that date.
- `metadata.json` records `data_mode`, `market_cap_source`,
  `liquidity_source`, and `point_in_time_grade` for every committed run.

This mode is graded `partial` point-in-time. Backcasting current shares cannot
represent historical issuance, repurchases, splits, or other share changes,
and amount-based price impact is not the original CNE5 turnover descriptor.
Set `data.mode: strict` only when genuine historical turnover/share evidence is
available; the strict branch remains fail-closed when required coverage is
missing. The public five-value `compute_covariance()` return contract is
unchanged.

## Data Sources & Caching

| Data | Source | Cache | Refresh |
|------|--------|-------|---------|
| Price (K-line) | Sina plus validated local history | `data/raw/`, `data/reference/` | Incremental merge on `(date, code)`; proxy mode requires close, return, volume, and amount but not turnover |
| Fundamentals | AKShare annual income/balance/cash-flow statements | `data/reference/` | Point-in-time by announcement date; resumable yearly cache |
| Industry | AKShare SW classification | `data/reference/` 7-day | Standard cache expiry |

Incremental update (`update_price`) probes a single stock before deciding
whether to fetch the full universe — avoids a 20+ minute network operation
on weekends and holidays when no new trading data exists.

Bundled data at `data/raw/` and `data/reference/` allows zero-network runs when
the required cache is already present. Proxy mode does not fetch historical
turnover or share-count data.

## Install

```bash
cd libs/covariance_engine
pip install -e ".[dev]"
```

Dependencies: numpy, scipy, numba, polars, akshare, aiohttp-socks, py-mini-racer.

## Tests

```bash
python -m pytest covariance_engine/tests/ -v
```

The current suite contains 211 tests. The exposure tests may emit NumPy
warnings for intentionally degenerate synthetic columns; these are expected
test fixtures, not pipeline failures.

## Covariance quality benchmark

The corrected CNE5D benchmark uses a 12-trading-day Bias Statistic and a
63-trading-day trailing smoothing window. A separate unsmoothed 252-day result
is retained as a long-horizon calibration diagnostic and must not be compared
directly with the CNE5D white-paper table.

The evaluator has three explicit modes:

```bash
python covariance_engine/tests/evaluate_covariance.py                # quick
python covariance_engine/tests/evaluate_covariance.py --mode strict  # daily
python covariance_engine/tests/evaluate_covariance.py --mode compare # old/new
```

`quick` is the safe default: daily exposure, a 20-day risk re-estimation
stride, and all three OBA methods. The latest corrected-return cached run used
the former 84-day specific-risk half-life, covered 253 one-day-ahead forecasts
in 478.7s, and reported:

| Test | Mean Bias | MRAD | P5 | P95 |
|------|----------:|-----:|---:|----:|
| Factor covariance (MC OBA) | 1.060 | 0.284 | 0.618 | 1.656 |
| Specific risk | 0.966 | 0.430 | 0.368 | 2.058 |
| Fixed-weight portfolios (MC OBA) | 0.990 | 0.207 | 0.641 | 1.414 |

Missing stock returns are treated as zero for fixed ex-ante portfolios. The
`strict` evaluates only the current daily-exposure model on every forecast day
and checkpoints every 10 days; the measured quick components imply about 56
minutes for the current cache. `compare` evaluates daily and terminal exposure
with a 20-day stride. Quick and comparison results are diagnostic and must not
be reported as strict daily results. Proxy-mode results remain partial point-in-time
because historical shares, industry membership and delisted stocks are not
fully point-in-time reconstructed.

Detailed attribution of specific-risk MRAD, half-life sensitivity,
Newey-West short-history instability, and unadjusted ex-rights returns is in
[`docs/diagnostics/2026-08-10-specific-risk-and-return-data-diagnosis.md`](docs/diagnostics/2026-08-10-specific-risk-and-return-data-diagnosis.md).

The legacy sparse ex-rights detector, correction audit, adjusted-history
download, and its extra Sina proxy test were removed from production on
2026-08-11. Previously corrected historical returns remain materialized in the
price cache; newly fetched rows are not automatically adjusted for ex-rights
events. The local return-coverage gate remains active and performs no network
requests.

## Parameters

All model parameters in `covariance_engine/config.yaml`:

| Parameter | Value |
|-----------|-------|
| Data mode | proxy (current-share market cap + amount-based LiquidityProxy) |
| Factor vol half-life τ₁ | 84 days |
| NW vol lags L₁ | 5 days |
| Factor corr half-life τ₂ | 504 days |
| NW corr lags L₂ | 2 days |
| VRA half-life | 42 days |
| Specific risk EWMA half-life | 21 days |
| Specific risk NW lags/half-life | 5 / 252 days |
| Bayesian shrinkage q | 0.25 |
| OBA method | Monte Carlo (100 simulations) |
| Factor-return history | 756 days (plus one prior exposure day) |
| Full descriptor input | 1281 trading days |

## API Reference

```python
from covariance_engine import (
    compute_covariance,           # Full pipeline → (Σ,X,F,σ,codes), auto-saves
    get_latest,                   # Read cached → (Σ,X,F,σ,codes,meta) | None
    get_latest_semi_vol,          # Read semi-vol → (up_vol,down_vol,codes,meta) | None
    get_closing_prices,           # Latest prices → (prices: dict, actual_date: str)
    FACTOR_NAMES,                 # list[str] — 42 factor column names
    CovEngine,                    # OOP API with SQLite logging
    synthesize_stock_covariance,  # Σ = X·F·Xᵀ + diag(σ²)
)

# Primary API
Sigma, X, F, sigma, codes = compute_covariance("2026-07-25")
# codes[0] = 'sh.600000' — stock code for row 0 of X/sigma and row/col 0 of Sigma

# Lookup by stock code
i = codes.index("sh.600519")
beta_maotai = X[i, FACTOR_NAMES.index("Beta")]

# Read latest without re-computing — auto-locates package data/output/
Sigma, X, F, sigma, codes, meta = get_latest()

# Semi-volatility (126-day half-variance)
up_vol, down_vol, codes, meta = get_latest_semi_vol()

# Latest closing prices (zero-network)
prices, actual_date = get_closing_prices()
# prices = {"sh.600519": 1850.00, "sz.000001": 12.50, ...}

# Object-oriented API (with SQLite compute_log)
engine = CovEngine()
Sigma = engine.get_stock_cov("2026-07-25")
```
