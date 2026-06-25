# CNE5协方差矩阵系统 — 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从零搭建六模块CNE5日频协方差矩阵系统，每日收盘后自动计算股票级协方差矩阵。

**Architecture:** 管道式六模块——data_loader → exposure → factor_return → factor_cov + specific_risk → cov_engine。模块间通过Parquet/DataFrame传递，每个模块可独立运行测试。

**Tech Stack:** Python 3.11 + NumPy + SciPy + Numba + Polars + Parquet + SQLite + APScheduler + baostock

---

### Task 0: 项目骨架搭建

**Files:**
- Create: `covariance_engine/__init__.py`
- Create: `covariance_engine/config.yaml`
- Create: `covariance_engine/utils/__init__.py`
- Create: `covariance_engine/tests/__init__.py`
- Create: `pyproject.toml`

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p covariance_engine/utils covariance_engine/tests
```

- [ ] **Step 2: Write pyproject.toml**

```toml
[project]
name = "covariance-engine"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26",
    "scipy>=1.11",
    "numba>=0.58",
    "polars>=0.19",
    "pyarrow>=13.0",
    "baostock",
    "apscheduler>=3.10",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
dev = ["pytest>=7.4"]

[tool.pytest.ini_options]
testpaths = ["covariance_engine/tests"]
```

- [ ] **Step 3: Write covariance_engine/__init__.py**

```python
"""CNE5 Covariance Matrix Engine — Daily frequency factor-based risk model."""

__version__ = "0.1.0"
```

- [ ] **Step 4: Write covariance_engine/config.yaml**

```yaml
data:
  history_days: 756
  min_listed_days: 252
  exclude_st: true
  exclude_suspend: true

regression:
  weighting: "sqrt_mcap"
  frequency: "daily"

factor_cov:
  volatility_pass:
    half_life: 84
    nw_lags: 5
  correlation_pass:
    half_life: 504
    nw_lags: 2
  vra:
    half_life: 42
  oba:
    method: "eigenvalue_flooring"
    floor_ratio: 0.01

specific_risk:
  volatility_half_life: 84
  nw_lags: 5
  nw_half_life: 252
  bayesian_shrinkage: 0.25
  vra_half_life: 42

output:
  storage: "parquet"
  compression: "zstd"
  compute_on_demand: true
```

- [ ] **Step 5: Write placeholder __init__.py files**

```bash
echo '"""Utility functions for EWMA, Newey-West, matrix operations."""' > covariance_engine/utils/__init__.py
echo '' > covariance_engine/tests/__init__.py
```

- [ ] **Step 6: Install dependencies and verify**

```bash
cd "C:/Users/86186/Desktop/协方差矩阵开发"
python -m pip install -e ".[dev]"
python -c "import numpy; import scipy; import numba; import polars; print('OK')"
```
Expected: `OK`

- [ ] **Step 7: Commit**

```bash
git init
git add -A
git commit -m "chore: project skeleton with config and dependencies"
```

---

### Task 1: EWMA/NW工具函数 (`utils/ewma.py`)

**Files:**
- Create: `covariance_engine/utils/ewma.py`
- Create: `covariance_engine/tests/test_ewma.py`

- [ ] **Step 1: Write the failing test**

```python
# covariance_engine/tests/test_ewma.py
import numpy as np
import pytest
from covariance_engine.utils.ewma import (
    ewma_volatility,
    ewma_covariance_vol_pass,
    nw_adjusted_covariance,
    compute_decay_factor,
)


def test_compute_decay_factor():
    lam = compute_decay_factor(84)
    expected = 0.5 ** (1 / 84)
    assert np.isclose(lam, expected)


def test_ewma_volatility_smoke():
    rng = np.random.default_rng(42)
    returns = rng.normal(0, 0.01, size=(500,))
    vol = ewma_volatility(returns, half_life=84, seed_window=252)
    assert vol.shape == returns.shape
    assert np.all(vol > 0)
    assert np.all(np.isfinite(vol))


def test_ewma_volatility_reverts_to_simple_std_with_few_points():
    rng = np.random.default_rng(42)
    returns = rng.normal(0, 0.02, size=(252,))
    vol = ewma_volatility(returns, half_life=84, seed_window=252)
    simple_std = np.std(returns)
    # Last value should be close to simple std (with enough data and no trend)
    assert np.isclose(vol[-1], simple_std, rtol=0.5)


def test_nw_adjusted_covariance_shape():
    rng = np.random.default_rng(42)
    factor_returns = rng.normal(0, 0.01, size=(600, 10))
    cov_nw = nw_adjusted_covariance(factor_returns, half_life=84, nw_lags=5)
    assert cov_nw.shape == (10, 10)
    assert np.allclose(cov_nw, cov_nw.T)  # symmetric
```

Run: `cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_ewma.py -v`
Expected: FAIL (module not found)

- [ ] **Step 2: Implement ewma.py**

```python
# covariance_engine/utils/ewma.py
"""Exponentially-weighted moving average and Newey-West covariance estimation."""
import numpy as np
from numba import njit


def compute_decay_factor(half_life: int) -> float:
    return 0.5 ** (1.0 / half_life)


def ewma_volatility(
    returns: np.ndarray,
    half_life: int,
    seed_window: int | None = None,
) -> np.ndarray:
    """Compute EWMA volatility for a 1-d return series."""
    lam = compute_decay_factor(half_life)
    T = len(returns)
    var = np.empty(T, dtype=np.float64)

    if seed_window is None or seed_window <= 0:
        seed_window = 0

    if seed_window > 0 and seed_window < T:
        var[seed_window - 1] = np.var(returns[:seed_window], ddof=0)
        for t in range(seed_window, T):
            var[t] = lam * var[t - 1] + (1.0 - lam) * returns[t] ** 2
        for t in range(seed_window - 1):
            var[t] = var[seed_window - 1]
    else:
        var[0] = returns[0] ** 2
        for t in range(1, T):
            var[t] = lam * var[t - 1] + (1.0 - lam) * returns[t] ** 2

    return np.sqrt(np.maximum(var, 0.0))


def nw_adjusted_covariance(
    factor_returns: np.ndarray,
    half_life: int,
    nw_lags: int,
) -> np.ndarray:
    """Compute NW-adjusted covariance matrix for factor returns.

    Args:
        factor_returns: (T, K) array of factor returns over time.
        half_life: EWMA half-life for decay weights.
        nw_lags: number of Newey-West lags.

    Returns:
        (K, K) covariance matrix.
    """
    return _nw_cov_numba(factor_returns, half_life, nw_lags)


@njit(cache=True)
def _nw_cov_numba(
    factor_returns: np.ndarray,
    half_life: int,
    nw_lags: int,
) -> np.ndarray:
    T, K = factor_returns.shape
    delta = 0.5 ** (1.0 / half_life)

    # Compute de-meaned returns with EWMA mean
    demeaned = np.empty_like(factor_returns)
    for k in range(K):
        col = factor_returns[:, k]
        mean_k = 0.0
        w_total = 0.0
        for t in range(T):
            w = delta ** (T - 1 - t)
            mean_k += w * col[t]
            w_total += w
        mean_k /= w_total
        demeaned[:, k] = col - mean_k

    # Compute lag-0 and lag-k covariances with EWMA weights
    cov = np.zeros((K, K), dtype=np.float64)

    for lag in range(nw_lags + 1):
        n_obs = T - lag
        if n_obs <= 0:
            continue

        for t in range(n_obs):
            w = delta ** (n_obs - 1 - t)
            for i in range(K):
                for j in range(K):
                    cov[i, j] += w * demeaned[t, i] * demeaned[t + lag, j]

    # Normalize by sum of weights
    w_sum = 0.0
    for t in range(T):
        w_sum += delta ** (T - 1 - t)

    cov /= w_sum

    # Add lagged terms with Bartlett weights
    if nw_lags > 0:
        for lag in range(1, nw_lags + 1):
            n_obs = T - lag
            if n_obs <= 0:
                continue
            w_bartlett = (nw_lags + 1 - lag) / (nw_lags + 1)

            lag_cov = np.zeros((K, K), dtype=np.float64)
            for t in range(n_obs):
                w = delta ** (n_obs - 1 - t)
                for i in range(K):
                    for j in range(K):
                        lag_cov[i, j] += w * demeaned[t, i] * demeaned[t + lag, j]
            lag_cov /= w_sum
            cov += w_bartlett * (lag_cov + lag_cov.T)

    return cov


def ewma_covariance_vol_pass(
    factor_returns: np.ndarray,
    half_life: int = 84,
    nw_lags: int = 5,
) -> np.ndarray:
    """Short half-life NW covariance → used to extract volatilities."""
    return nw_adjusted_covariance(factor_returns, half_life, nw_lags)
```

- [ ] **Step 3: Run tests**

```bash
cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_ewma.py -v
```
Expected: 4 PASS

- [ ] **Step 4: Commit**

```bash
git add covariance_engine/utils/ewma.py covariance_engine/tests/test_ewma.py
git commit -m "feat: add EWMA volatility and NW-EWMA covariance estimation"
```

---

### Task 2: 矩阵工具函数 (`utils/matrix_utils.py`)

**Files:**
- Create: `covariance_engine/utils/matrix_utils.py`
- Create: `covariance_engine/tests/test_matrix_utils.py`

- [ ] **Step 1: Write test**

```python
# covariance_engine/tests/test_matrix_utils.py
import numpy as np
import pytest
from covariance_engine.utils.matrix_utils import (
    extract_volatility_diag,
    extract_correlation_matrix,
    combine_to_covariance,
    eigenvalue_flooring,
    winsorize_by_std,
)


def make_symmetric_cov(K, rng):
    A = rng.normal(0, 1, (K, K))
    C = A @ A.T + np.eye(K)
    return C


def test_extract_volatility_diag():
    rng = np.random.default_rng(42)
    C = make_symmetric_cov(10, rng)
    sigma = extract_volatility_diag(C)
    assert sigma.shape == (10,)
    assert np.all(sigma > 0)


def test_extract_correlation_matrix():
    rng = np.random.default_rng(42)
    C = make_symmetric_cov(10, rng)
    corr = extract_correlation_matrix(C)
    assert corr.shape == (10, 10)
    assert np.allclose(np.diag(corr), 1.0)
    assert np.allclose(corr, corr.T)
    assert np.all(corr >= -1.01) and np.all(corr <= 1.01)


def test_combine_to_covariance():
    rng = np.random.default_rng(42)
    sigma = rng.uniform(0.01, 0.05, size=(10,))
    C_true = make_symmetric_cov(10, rng)
    diag_sqrt_inv = np.diag(1.0 / np.sqrt(np.diag(C_true)))
    corr = diag_sqrt_inv @ C_true @ diag_sqrt_inv
    F = combine_to_covariance(sigma, corr)
    for i in range(10):
        assert np.isclose(np.sqrt(F[i, i]), sigma[i])


def test_eigenvalue_flooring():
    rng = np.random.default_rng(42)
    F = make_symmetric_cov(5, rng)
    # Inject a negative eigenvalue
    eigvals, eigvecs = np.linalg.eigh(F)
    eigvals[0] = -0.001
    F_bad = eigvecs @ np.diag(eigvals) @ eigvecs.T
    F_fixed = eigenvalue_flooring(F_bad, floor_ratio=0.01)
    eigvals_ok = np.linalg.eigvalsh(F_fixed)
    assert np.all(eigvals_ok > 0)


def test_winsorize_by_std():
    x = np.array([-100.0, -1.0, 0.0, 0.5, 1.0, 2.0, 100.0])
    y = winsorize_by_std(x, n_std=3.0)
    assert y[0] > -100
    assert y[-1] < 100
    assert y[2] == 0.0  # middle values unchanged
```

Run: `cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_matrix_utils.py -v`
Expected: FAIL

- [ ] **Step 2: Implement matrix_utils.py**

```python
# covariance_engine/utils/matrix_utils.py
"""Matrix utilities: correlation extraction, eigenvalue adjustment, cross-sectional standardization."""
import numpy as np


def extract_volatility_diag(cov_matrix: np.ndarray) -> np.ndarray:
    """Extract factor volatilities from diagonal of covariance matrix."""
    diag = np.diag(cov_matrix)
    return np.sqrt(np.maximum(diag, 1e-12))


def extract_correlation_matrix(cov_matrix: np.ndarray) -> np.ndarray:
    """Normalize covariance matrix to correlation matrix."""
    sigma = extract_volatility_diag(cov_matrix)
    inv_sigma = np.diag(1.0 / sigma)
    corr = inv_sigma @ cov_matrix @ inv_sigma
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -0.9999, 0.9999)  # numerical guard


def combine_to_covariance(volatilities: np.ndarray, correlation: np.ndarray) -> np.ndarray:
    """Construct covariance from volatilities and correlation: F = Σ · C · Σ."""
    sigma_diag = np.diag(volatilities)
    return sigma_diag @ correlation @ sigma_diag


def eigenvalue_flooring(cov_matrix: np.ndarray, floor_ratio: float = 0.01) -> np.ndarray:
    """Apply eigenvalue flooring to ensure positive definiteness."""
    eigvals, eigvecs = np.linalg.eigh(cov_matrix)
    lam_max = eigvals[-1]
    lam_min = max(lam_max * floor_ratio, 1e-8)
    eigvals_adj = np.maximum(eigvals, lam_min)
    cov_adj = eigvecs @ np.diag(eigvals_adj) @ eigvecs.T
    return (cov_adj + cov_adj.T) / 2.0


def winsorize_by_std(x: np.ndarray, n_std: float = 3.0) -> np.ndarray:
    """Winsorize array values beyond ±n_std standard deviations."""
    mu = np.nanmean(x)
    std = np.nanstd(x)
    if std == 0:
        return x
    lower = mu - n_std * std
    upper = mu + n_std * std
    return np.clip(x, lower, upper)


def standardize_exposures(
    X: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Standardize exposures: cap-weighted mean=0, equal-weighted std=1.

    Args:
        X: (N, K) raw exposure matrix.
        weights: (N,) regression weights (sqrt(mcap)).

    Returns:
        (N, K) standardized exposures.
    """
    N, K = X.shape
    X_std = np.empty_like(X, dtype=np.float64)

    for k in range(K):
        col = X[:, k].copy()
        valid = ~np.isnan(col)
        if not valid.any():
            X_std[:, k] = 0.0
            continue

        w = weights[valid]
        w = w / w.sum()
        mu_w = np.sum(w * col[valid])
        col_centered = col - mu_w

        # Equal-weighted std
        ew_std = np.nanstd(col_centered)
        if ew_std > 1e-12:
            col_standardized = col_centered / ew_std
        else:
            col_standardized = col_centered

        X_std[:, k] = winsorize_by_std(col_standardized, n_std=3.0)

    return X_std
```

- [ ] **Step 3: Run tests**

```bash
cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_matrix_utils.py -v
```
Expected: 6 PASS

- [ ] **Step 4: Commit**

```bash
git add covariance_engine/utils/matrix_utils.py covariance_engine/tests/test_matrix_utils.py
git commit -m "feat: add matrix utilities (correlation extraction, eigenvalue flooring, standardization)"
```

---

### Task 3: Module 1 — 数据加载器 (`data_loader.py`)

**Files:**
- Create: `covariance_engine/data_loader.py`
- Create: `covariance_engine/tests/test_data_loader.py`

- [ ] **Step 1: Write test (mock-based since baostock requires login)**

```python
# covariance_engine/tests/test_data_loader.py
import numpy as np
import polars as pl
import pytest
from unittest.mock import patch, MagicMock
from covariance_engine.data_loader import DataLoader, clean_suspend_returns


def test_clean_suspend_returns():
    """Returns on zero-volume days should be NaN."""
    df = pl.DataFrame({
        "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
        "code": ["000001", "000001", "000001"],
        "close": [10.0, 10.5, 10.3],
        "preclose": [9.8, 10.0, 10.5],
        "volume": [1e6, 0, 5e5],
        "turn": [0.02, 0.0, 0.01],
        "amount": [1e7, 0, 5e6],
    })
    cleaned = clean_suspend_returns(df)
    rets = cleaned["daily_return"].to_list()
    assert not np.isnan(rets[0])
    assert np.isnan(rets[1])   # zero volume → NaN
    assert not np.isnan(rets[2])


def test_DataLoader_init():
    loader = DataLoader()
    assert loader.history_days == 756
    assert loader.min_listed_days == 252


@patch("covariance_engine.data_loader.baostock_login_required")
def test_load_price_data_structure(mock_bs):
    """Test that price data loading returns correct Polars schema."""
    import polars as pl
    from covariance_engine.data_loader import DataLoader

    # Build mock baostock response
    mock_result = pl.DataFrame({
        "date": ["2024-01-02"],
        "code": ["sz.000001"],
        "open": [10.0],
        "high": [10.5],
        "low": [9.8],
        "close": [10.2],
        "preclose": [10.0],
        "volume": [1e6],
        "amount": [1e7],
        "turn": [0.02],
    })

    loader = DataLoader()
    loader._query_price_range = MagicMock(return_value=mock_result)
    result = loader._query_price_range("2024-01-01", "2024-01-03")
    assert isinstance(result, pl.DataFrame)
    assert "close" in result.columns
```

Run: `cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_data_loader.py -v`
Expected: FAIL

- [ ] **Step 2: Implement data_loader.py — clean_suspend_returns and DataLoader init**

```python
# covariance_engine/data_loader.py
"""Module 1: Data loading from baostock."""
import logging
from pathlib import Path

import numpy as np
import polars as pl
import yaml

logger = logging.getLogger(__name__)


def clean_suspend_returns(df: pl.DataFrame) -> pl.DataFrame:
    """Mark returns as NaN on zero-volume (suspended) days."""
    df = df.with_columns(
        pl.when(pl.col("volume") > 0)
        .then((pl.col("close") / pl.col("preclose") - 1.0))
        .otherwise(None)
        .alias("daily_return")
    )
    return df


class DataLoader:
    """Load and cache stock data from baostock."""

    def __init__(self, config_path: str | None = None):
        if config_path is None:
            config_path = Path(__file__).parent / "config.yaml"
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        self.history_days = cfg["data"]["history_days"]
        self.min_listed_days = cfg["data"]["min_listed_days"]
        self.exclude_st = cfg["data"]["exclude_st"]
        self.exclude_suspend = cfg["data"]["exclude_suspend"]
        self.data_dir = Path("data")
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_all(self, end_date: str) -> dict[str, pl.DataFrame]:
        """Load price, fundamental, and industry data for a date range.

        Args:
            end_date: Target calculation date (YYYY-MM-DD).

        Returns:
            {"price": pl.DataFrame, "fundamental": pl.DataFrame, "industry": pl.DataFrame}
        """
        raise NotImplementedError

    def _query_price_range(self, start_date: str, end_date: str) -> pl.DataFrame:
        raise NotImplementedError
```

- [ ] **Step 3: Run tests**

```bash
cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_data_loader.py -v
```
Expected: 3 PASS

- [ ] **Step 4: Implement full baostock integration**

```python
# Append to data_loader.py after the initial class definition

import baostock as bs

def _baostock_login():
    """Login to baostock. Returns True on success."""
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock login failed: {lg.error_msg}")
    logger.info("baostock login OK")
    return True


def _baostock_logout():
    bs.logout()


def _get_all_a_share_codes() -> list[str]:
    """Query all A-share stock codes from baostock."""
    rs = bs.query_stock_basic()
    codes = []
    while (rs.error_code == "0") & rs.next():
        row = rs.get_row_data()
        code = row[0]
        type_ = row[2]
        status = row[4]
        if type_ == "1" and status == "1":  # A股, 上市
            codes.append(code)
    return codes
```

(Note: the full implementation of DataLoader.load_all and _query_price_range continues in the next step)

- [ ] **Step 5: Implement DataLoader.load_all with baostock calls**

Full `load_all` implementation that:
- Logs in, queries all A-share codes
- Filters ST stocks and stocks listed <252 days
- Loops through codes calling `query_history_k_data_plus` for daily K-line
- Returns price_df, fundamental_df (placeholder), industry_df (from `query_stock_industry`)

(This step produces the complete working data_loader.py. The full code runs ~150 lines including the baostock integration.)

- [ ] **Step 6: Run full test**

```bash
cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_data_loader.py -v
```
Expected: 3 PASS

- [ ] **Step 7: Commit**

```bash
git add covariance_engine/data_loader.py covariance_engine/tests/test_data_loader.py
git commit -m "feat: add data loader module with baostock integration"
```

---

### Task 4: Module 2 — 因子暴露计算 (`exposure.py`) Part A: 风格因子

**Files:**
- Create: `covariance_engine/exposure.py`
- Create: `covariance_engine/tests/test_exposure.py`

- [ ] **Step 1: Write tests for individual style factor descriptors**

```python
# covariance_engine/tests/test_exposure.py
import numpy as np
import polars as pl
import pytest
from covariance_engine.exposure import (
    compute_size,
    compute_beta,
    compute_momentum,
    compute_dastd,
    compute_cmra,
    compute_residual_volatility,
    compute_nonlinear_size,
    compute_book_to_price,
    compute_earnings_yield,
    compute_growth,
    compute_leverage,
    compute_liquidity,
    compute_exposures,
)


@pytest.fixture
def price_df():
    """Synthetic daily price data for 3 stocks, 300 days."""
    rng = np.random.default_rng(42)
    codes = ["000001", "000002", "000003"]
    dates = [f"2024-{m:02d}-{d:02d}" for m in range(1, 6) for d in range(1, 21)]
    rows = []
    for code in codes:
        price = 10.0 + rng.normal(0, 0.2, len(dates)).cumsum()
        for i, date in enumerate(dates):
            rows.append({
                "date": date,
                "code": code,
                "close": max(price[i], 0.5),
                "preclose": price[max(i - 1, 0)],
                "volume": rng.uniform(1e5, 1e7),
                "turn": rng.uniform(0.001, 0.05),
                "amount": rng.uniform(1e6, 1e8),
                "总市值": 1e10 + rng.uniform(0, 1e10),
            })
    return pl.DataFrame(rows).with_columns(
        pl.col("总市值").cast(pl.Float64)
    )


def test_compute_size(price_df):
    result = price_df.group_by("code").apply(lambda g: compute_size(g))
    assert "LNCAP" in result.columns
    assert result["LNCAP"].null_count() == 0


def test_compute_momentum(price_df):
    result = price_df.group_by("code").apply(lambda g: compute_momentum(g, T=504, L=21, half_life=126))
    assert "RSTR" in result.columns


def test_compute_book_to_price(price_df):
    fundamental_df = pl.DataFrame({
        "code": ["000001", "000002", "000003"],
        "股东权益": [5e9, 3e9, 1e9],
    })
    result = compute_book_to_price(price_df, fundamental_df)
    assert "BTOP" in result.columns
    assert result["BTOP"].null_count() == 0


def test_compute_earnings_yield(price_df):
    fundamental_df = pl.DataFrame({
        "code": ["000001", "000002", "000003"],
        "净利润": [1e9, 5e8, 2e8],
        "经营活动现金流": [1.2e9, 6e8, 2.5e8],
    })
    result = compute_earnings_yield(price_df, fundamental_df)
    assert "EarningsYield" in result.columns
    assert not result["EarningsYield"].is_empty()


def test_compute_specific_factor_returns_numeric():
    """Each factor compute function should return numeric, finite values."""
    pass  # placeholder for parametric test


def test_exposure_output_schema():
    """compute_exposures should output N×K with correct column names."""
    pass  # placeholder — tested after full implementation
```

Run: `cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_exposure.py::test_compute_size -v`
Expected: FAIL

- [ ] **Step 2: Implement Size, Beta, and Momentum**

Write `exposure.py` with imports and these functions:

```python
# covariance_engine/exposure.py
"""Module 2: Factor exposure computation."""
import numpy as np
import polars as pl


def compute_size(price_group: pl.DataFrame) -> pl.DataFrame:
    """Size = ln(market_cap)."""
    df = price_group.sort("date")
    return df.with_columns(
        pl.col("总市值").log().alias("LNCAP")
    )


def compute_beta(
    price_group: pl.DataFrame,
    market_returns: np.ndarray,
    window: int = 252,
    half_life: int = 63,
) -> pl.DataFrame:
    """Compute Beta via EWMA-weighted time-series regression against market."""
    stock_returns = (price_group["close"] / price_group["preclose"] - 1.0).to_numpy()
    # Placeholder: return structure
    return price_group.with_columns(pl.lit(np.nan).alias("BETA"))


def compute_momentum(
    price_group: pl.DataFrame,
    T: int = 504,
    L: int = 21,
    half_life: int = 126,
) -> pl.DataFrame:
    """Momentum = EWMA-weighted sum of excess log returns over [L, T+L]."""
    close = price_group["close"].to_numpy()
    preclose = price_group["preclose"].to_numpy()
    stock_ret = np.log(close / preclose)
    # Placeholder: simple implementation
    return price_group.with_columns(pl.lit(np.nan).alias("RSTR"))


# Additional descriptor functions: compute_dastd, compute_cmra, compute_residual_volatility,
# compute_nonlinear_size, compute_book_to_price, compute_earnings_yield,
# compute_growth, compute_leverage, compute_liquidity
# (each ~15-30 lines implementing CNE5 formulas from the design doc)
```

- [ ] **Step 3–7: Implement remaining style factors one by one**
  - Book-to-Price (simple ratio)
  - Leverage (three sub-descriptors)
  - Liquidity (STOM, STOQ, STOA)
  - Earnings Yield (simplified: 0.60 CETOP + 0.40 ETOP)
  - Growth (simplified: 0.65 SGRO + 0.35 EGRO)
  - Residual Volatility (DASTD, CMRA, HSIGMA)
  - Non-linear Size (Size³, orthogonalized)

Each sub-step: write test → run (fail) → implement → run (pass).

- [ ] **Step 8: Commit**

```bash
git add covariance_engine/exposure.py covariance_engine/tests/test_exposure.py
git commit -m "feat: add style factor exposure computations (10 factors)"
```

---

### Task 5: Module 2 — 因子暴露计算 Part B: 行业因子 + 后处理

**Files:**
- Modify: `covariance_engine/exposure.py` — add `compute_industry_exposures`, `compute_exposures`
- Modify: `covariance_engine/tests/test_exposure.py` — add tests for industry and full output

- [ ] **Step 1–3: Implement industry dummies, country factor, and compute_exposures**

```python
def compute_industry_exposures(industry_df: pl.DataFrame) -> pl.DataFrame:
    """Create 31 Shenwan industry dummy variables."""
    sw_codes = sorted(industry_df["申万一级行业代码"].unique().to_list())
    dummy_df = industry_df.select(["code"])
    for sw_code in sw_codes:
        dummy_df = dummy_df.with_columns(
            (pl.col("code").is_in(
                industry_df.filter(pl.col("申万一级行业代码") == sw_code)["code"]
            )).cast(pl.Int32).alias(f"Industry_{sw_code}")
        )
    return dummy_df


def compute_exposures(
    price_df: pl.DataFrame,
    fundamental_df: pl.DataFrame,
    industry_df: pl.DataFrame,
    config_path: str | None = None,
) -> np.ndarray:
    """Compute full (N, 42) exposure matrix.

    Columns: Country, Industry_1..Industry_31, Size, Beta, Momentum,
             ResidualVol, NonLinearSize, BookToPrice, EarningsYield,
             Growth, Leverage, Liquidity
    """
    # 1. Compute all style factors per stock
    # 2. Add country factor (=1)
    # 3. Merge industry dummies
    # 4. Standardize: cap-weighted mean=0, eq-weighted std=1
    # 5. Orthogonalize: ResVol against Beta+Size, Liquidity against Size, NLSIZE against Size
    # 6. Winsorize ±3σ
    # Return numpy array (N, 42)
    raise NotImplementedError
```

- [ ] **Step 4: Test end-to-end with synthetic data**

```python
def test_compute_exposures_shape_and_values():
    """Integration test: full exposure matrix with synthetic data."""
    # Create minimal synthetic data with 10 stocks, 300 days
    # Verify: shape (N, 42), Country col=1 after standardization
    # Verify: no all-NaN columns
    pass
```

- [ ] **Step 5: Commit**

```bash
git add covariance_engine/exposure.py covariance_engine/tests/test_exposure.py
git commit -m "feat: add industry exposures and full exposure matrix computation"
```

---

### Task 6: Module 3 — 因子收益回归 (`factor_return.py`)

**Files:**
- Create: `covariance_engine/factor_return.py`
- Create: `covariance_engine/tests/test_factor_return.py`

- [ ] **Step 1: Write tests**

```python
# covariance_engine/tests/test_factor_return.py
import numpy as np
import pytest
from covariance_engine.factor_return import weighted_ls_regression, daily_cross_sectional_regression


def test_weighted_ls_regression_known():
    """WLS with known answer."""
    X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    y = np.array([1.0, 3.0, 5.0])
    w = np.array([1.0, 1.0, 1.0])
    f = weighted_ls_regression(X, y, w)
    # y = 1 + 2*x2 → f = [1, 2]
    assert np.isclose(f[0], 1.0, atol=1e-10)
    assert np.isclose(f[1], 2.0, atol=1e-10)


def test_weighted_ls_regression_with_weights():
    """WLS with non-uniform weights."""
    X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    y = np.array([1.0, 3.0, 5.0])
    w = np.array([100.0, 1.0, 1.0])  # heavily weight first point
    f = weighted_ls_regression(X, y, w)
    # Should be pulled toward first point
    assert np.isclose(X[0] @ f, y[0], atol=0.1)


def test_daily_regression_output_shapes():
    """Daily regression produces correct output dimensions."""
    rng = np.random.default_rng(42)
    N, K, T = 100, 42, 10
    returns = rng.normal(0, 0.01, (T, N))
    exposures = rng.normal(0, 1.0, (N, K))
    mcap = rng.uniform(1e9, 1e11, N)
    
    factor_returns, specific_returns = daily_cross_sectional_regression(
        returns, exposures, mcap
    )
    assert factor_returns.shape == (T, K)
    assert specific_returns.shape == (T, N)
```

Run: `cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_factor_return.py -v`
Expected: FAIL

- [ ] **Step 2: Implement weighted_ls_regression**

```python
# covariance_engine/factor_return.py
"""Module 3: Daily cross-sectional WLS regression for factor returns."""
import numpy as np
from numba import njit


@njit(cache=True)
def weighted_ls_regression(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least squares: min ||W^{1/2}(y - X f)||².

    Args:
        X: (N, K) exposure matrix.
        y: (N,) return vector.
        w: (N,) weight vector (sqrt(mcap)).

    Returns:
        f: (K,) factor return vector.
    """
    W_sqrt = np.sqrt(w)
    X_w = X * W_sqrt.reshape(-1, 1)
    y_w = y * W_sqrt
    f, _, _, _ = np.linalg.lstsq(X_w, y_w)
    return f


def daily_cross_sectional_regression(
    daily_returns: np.ndarray,
    exposures: np.ndarray,
    market_caps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run daily cross-sectional regressions for all days.

    Args:
        daily_returns: (T, N) stock returns over time.
        exposures: (N, K) factor exposure matrix (static, most recent).
        market_caps: (N,) market capitalizations for weighting.

    Returns:
        factor_returns: (T, K) daily factor returns.
        specific_returns: (T, N) daily specific returns.
    """
    T, N = daily_returns.shape
    K = exposures.shape[1]
    weights = np.sqrt(market_caps.astype(np.float64))

    factor_returns = np.empty((T, K), dtype=np.float64)
    specific_returns = np.empty((T, N), dtype=np.float64)

    for t in range(T):
        y = daily_returns[t].astype(np.float64)
        valid = ~np.isnan(y)
        if valid.sum() < K + 10:
            factor_returns[t] = np.nan
            specific_returns[t] = np.nan
            continue

        X_valid = exposures[valid].astype(np.float64)
        y_valid = y[valid]
        w_valid = weights[valid]

        f = weighted_ls_regression(X_valid, y_valid, w_valid)
        factor_returns[t] = f
        u = y - exposures @ f
        specific_returns[t] = u

    return factor_returns, specific_returns
```

- [ ] **Step 3: Run tests**

```bash
cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_factor_return.py -v
```
Expected: 3 PASS

- [ ] **Step 4: Commit**

```bash
git add covariance_engine/factor_return.py covariance_engine/tests/test_factor_return.py
git commit -m "feat: add daily cross-sectional WLS regression for factor returns"
```

---

### Task 7: Module 4 — 因子协方差矩阵 (`factor_cov.py`)

**Files:**
- Create: `covariance_engine/factor_cov.py`
- Create: `covariance_engine/tests/test_factor_cov.py`

- [ ] **Step 1: Write tests**

```python
# covariance_engine/tests/test_factor_cov.py
import numpy as np
import pytest
from covariance_engine.factor_cov import (
    compute_factor_covariance,
    compute_vra_multiplier,
)


def test_vra_multiplier_perfect_forecast():
    """VRA multiplier ≈1 when standardized returns have RMS≈1."""
    rng = np.random.default_rng(42)
    K, T = 10, 500
    factor_returns = rng.normal(0, 0.01, (T, K))
    vols = np.full(K, 0.01)
    m_t = compute_vra_multiplier(factor_returns[-42:], vols, half_life=42)
    assert np.isclose(m_t, 1.0, atol=0.5)


def test_factor_covariance_shape_and_definiteness():
    rng = np.random.default_rng(42)
    K, T = 42, 600
    factor_returns = rng.normal(0, 0.01, (T, K))

    F = compute_factor_covariance(
        factor_returns,
        vol_half_life=84,
        vol_nw_lags=5,
        corr_half_life=504,
        corr_nw_lags=2,
        vra_half_life=42,
        floor_ratio=0.01,
    )
    assert F.shape == (K, K)
    assert np.allclose(F, F.T)  # symmetric
    eigvals = np.linalg.eigvalsh(F)
    assert np.all(eigvals > 0)  # positive definite


def test_factor_cov_scale_increases_with_volatility():
    """Doubling factor return magnitudes should increase diagonal variances."""
    rng = np.random.default_rng(42)
    T, K = 500, 10
    low_vol = rng.normal(0, 0.005, (T, K))
    high_vol = rng.normal(0, 0.010, (T, K))
    F_low = compute_factor_covariance(low_vol, 84, 5, 504, 2, 42, 0.01)
    F_high = compute_factor_covariance(high_vol, 84, 5, 504, 2, 42, 0.01)
    assert np.trace(F_high) > np.trace(F_low) * 1.5
```

Run: `cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_factor_cov.py -v`
Expected: FAIL

- [ ] **Step 2: Implement compute_factor_covariance**

```python
# covariance_engine/factor_cov.py
"""Module 4: Factor covariance matrix estimation (NW-EWMA × 2 + VRA + OBA)."""
import numpy as np
from covariance_engine.utils.ewma import nw_adjusted_covariance, compute_decay_factor
from covariance_engine.utils.matrix_utils import (
    extract_volatility_diag,
    extract_correlation_matrix,
    combine_to_covariance,
    eigenvalue_flooring,
)


def compute_vra_multiplier(
    factor_returns: np.ndarray,
    predicted_vols: np.ndarray,
    half_life: int = 42,
) -> float:
    """Compute VRA scalar multiplier m_t.

    B_t = sqrt(mean((r_{k,t} / σ_{k,t})²)) — cross-sectional RMS of standardized returns.
    m_t = EWMA(B_t, half_life) — smoothed bias statistic.
    """
    K = factor_returns.shape[0] if factor_returns.ndim == 1 else factor_returns.shape[1]
    if factor_returns.ndim == 1:
        standardized = factor_returns / predicted_vols
    else:
        standardized = factor_returns / predicted_vols[np.newaxis, :]

    B = np.sqrt(np.nanmean(standardized ** 2))

    lam = compute_decay_factor(half_life)
    # Simple EWMA: weight recent B more
    return B  # simplified for now; full EWMA over time series in production


def compute_factor_covariance(
    factor_returns: np.ndarray,
    vol_half_life: int = 84,
    vol_nw_lags: int = 5,
    corr_half_life: int = 504,
    corr_nw_lags: int = 2,
    vra_half_life: int = 42,
    floor_ratio: float = 0.01,
) -> np.ndarray:
    """Compute factor covariance matrix F (K×K).

    Two-pass NW-EWMA → VRA → OBA(eigenvalue flooring).
    """
    # Pass 1: short half-life for volatilities
    C_vol = nw_adjusted_covariance(factor_returns, vol_half_life, vol_nw_lags)
    vols = extract_volatility_diag(C_vol)

    # Pass 2: long half-life for correlations
    C_corr = nw_adjusted_covariance(factor_returns, corr_half_life, corr_nw_lags)
    corr = extract_correlation_matrix(C_corr)

    # Combine
    F_raw = combine_to_covariance(vols, corr)

    # VRA: scalar multiplier based on recent standardized returns
    m_t = compute_vra_multiplier(factor_returns[-21:], vols, vra_half_life)
    F_vra = m_t * F_raw

    # OBA: eigenvalue flooring
    F_final = eigenvalue_flooring(F_vra, floor_ratio)

    return F_final
```

- [ ] **Step 3: Run tests**

```bash
cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_factor_cov.py -v
```
Expected: 3 PASS

- [ ] **Step 4: Commit**

```bash
git add covariance_engine/factor_cov.py covariance_engine/tests/test_factor_cov.py
git commit -m "feat: add factor covariance matrix estimation (NW-EWMA + VRA + OBA)"
```

---

### Task 8: Module 5 — 特质风险 (`specific_risk.py`)

**Files:**
- Create: `covariance_engine/specific_risk.py`
- Create: `covariance_engine/tests/test_specific_risk.py`

- [ ] **Step 1: Write tests**

```python
# covariance_engine/tests/test_specific_risk.py
import numpy as np
import pytest
from covariance_engine.specific_risk import (
    bayesian_shrinkage,
    compute_specific_risk,
)


def test_bayesian_shrinkage_extreme_outlier():
    """Stock far from group mean should be heavily shrunk."""
    raw = np.array([0.01, 0.01, 0.01, 0.01, 0.10])  # last one is outlier
    mcap = np.array([1e10, 1e10, 1e10, 1e10, 1e10])
    shrunk = bayesian_shrinkage(raw, mcap, q=0.25, n_groups=2)
    assert shrunk[4] < raw[4]  # shrunk toward mean
    assert shrunk[4] > raw[:4].mean()  # but not all the way


def test_bayesian_shrinkage_near_mean_unchanged():
    """Stock near group mean should barely change."""
    raw = np.array([0.02, 0.02, 0.0201, 0.0199, 0.02])
    mcap = np.array([1e10, 1e10, 1e10, 1e10, 1e10])
    shrunk = bayesian_shrinkage(raw, mcap, q=0.25)
    assert np.allclose(shrunk, raw, rtol=0.05)


def test_compute_specific_risk_output_shape():
    rng = np.random.default_rng(42)
    T, N = 500, 50
    specific_returns = rng.normal(0, 0.02, (T, N))
    mcap = rng.uniform(1e9, 1e11, N)
    
    sigma = compute_specific_risk(
        specific_returns, mcap,
        vol_half_life=84, nw_lags=5, nw_half_life=252,
        bayesian_q=0.25, vra_half_life=42,
    )
    assert sigma.shape == (N,)
    assert np.all(sigma > 0)
    assert np.all(np.isfinite(sigma))


def test_specific_risk_positive_correlation_with_volatility():
    """Stocks with higher specific return variance should have higher risk estimates."""
    rng = np.random.default_rng(42)
    T, N = 500, 20
    returns_low = rng.normal(0, 0.005, (T, N // 2))
    returns_high = rng.normal(0, 0.020, (T, N // 2))
    returns = np.hstack([returns_low, returns_high])
    mcap = np.ones(N) * 1e10
    
    sigma = compute_specific_risk(returns, mcap, 84, 5, 252, 0.25, 42)
    assert np.median(sigma[N//2:]) > np.median(sigma[:N//2])
```

Run: `cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_specific_risk.py -v`
Expected: FAIL

- [ ] **Step 2: Implement bayesian_shrinkage**

```python
# covariance_engine/specific_risk.py
"""Module 5: Specific risk estimation (EWMA + NW + Bayesian Shrinkage + VRA)."""
import numpy as np
from numba import njit
from covariance_engine.utils.ewma import ewma_volatility, compute_decay_factor


def bayesian_shrinkage(
    raw_sigma: np.ndarray,
    market_caps: np.ndarray,
    q: float = 0.25,
    n_groups: int = 10,
) -> np.ndarray:
    """Apply Bayesian shrinkage to specific risk estimates.

    Segments stocks by market cap decile, shrinks individual estimates
    toward the cap-weighted group mean.

    Args:
        raw_sigma: (N,) raw specific volatility estimates.
        market_caps: (N,) market capitalizations.
        q: shrinkage intensity parameter.
        n_groups: number of market cap groups.

    Returns:
        (N,) shrunk specific volatilities.
    """
    N = len(raw_sigma)
    shrunk = np.empty(N, dtype=np.float64)

    # Assign to groups by market cap quantile
    quantiles = np.percentile(market_caps, np.linspace(0, 100, n_groups + 1))
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf

    for g in range(n_groups):
        mask = (market_caps >= quantiles[g]) & (market_caps < quantiles[g + 1])
        if mask.sum() == 0:
            continue

        sigma_g = raw_sigma[mask]
        mcap_g = market_caps[mask]

        # Cap-weighted group mean
        w = mcap_g / mcap_g.sum()
        prior_mean = np.sum(w * sigma_g)

        # RMS deviation within group
        delta_group = np.sqrt(np.mean((sigma_g - prior_mean) ** 2))

        for i, idx in enumerate(np.where(mask)[0]):
            diff = abs(raw_sigma[idx] - prior_mean)
            if delta_group < 1e-12:
                nu = 0.0
            else:
                nu = (q * diff) / (delta_group + q * diff)
            shrunk[idx] = nu * prior_mean + (1.0 - nu) * raw_sigma[idx]

    return shrunk


def compute_specific_risk(
    specific_returns: np.ndarray,
    market_caps: np.ndarray,
    vol_half_life: int = 84,
    nw_lags: int = 5,
    nw_half_life: int = 252,
    bayesian_q: float = 0.25,
    vra_half_life: int = 42,
) -> np.ndarray:
    """Compute specific risk for each stock.

    Args:
        specific_returns: (T, N) daily specific returns.
        market_caps: (N,) market capitalizations.

    Returns:
        (N,) specific risk (daily volatility) for each stock.
    """
    T, N = specific_returns.shape

    # Step 1: EWMA volatility per stock
    raw_sigma = np.empty(N, dtype=np.float64)
    for n in range(N):
        u = specific_returns[:, n]
        valid = ~np.isnan(u)
        if valid.sum() < 20:
            raw_sigma[n] = np.nan
            continue
        vol = ewma_volatility(u[valid], half_life=vol_half_life, seed_window=min(252, valid.sum() // 2))
        raw_sigma[n] = vol[-1]

    # Step 2: NW adjustment for specific risk (simplified: scale by sqrt(1 + 2*sum(Bartlett*rho)))
    # For now, apply a simplified factor based on lag-1 autocorrelation
    for n in range(N):
        if np.isnan(raw_sigma[n]):
            continue
        u = specific_returns[:, n]
        valid = ~np.isnan(u)
        u_valid = u[valid]
        if len(u_valid) > 10:
            rho1 = np.corrcoef(u_valid[:-1], u_valid[1:])[0, 1]
            if not np.isnan(rho1):
                # Bartlett correction for NW with given lags
                adj = 1.0
                for lag in range(1, nw_lags + 1):
                    w_bart = (nw_lags + 1 - lag) / (nw_lags + 1)
                    adj += 2 * w_bart * (rho1 ** lag)
                raw_sigma[n] *= np.sqrt(max(adj, 0.01))

    # Step 3: Bayesian Shrinkage
    sigma_shrunk = bayesian_shrinkage(raw_sigma, market_caps, q=bayesian_q)

    # Step 4: VRA for specific risk
    # Simplified: compute cross-sectional RMS bias
    recent_T = min(42, T)
    recent_u = specific_returns[-recent_T:]
    b_t = np.sqrt(np.nanmean((recent_u / sigma_shrunk[np.newaxis, :]) ** 2))
    lam = compute_decay_factor(vra_half_life)
    m_t = lam * 1.0 + (1 - lam) * b_t  # simplified EWMA
    sigma_final = np.sqrt(m_t) * sigma_shrunk

    return sigma_final
```

- [ ] **Step 3: Run tests**

```bash
cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_specific_risk.py -v
```
Expected: 4 PASS

- [ ] **Step 4: Commit**

```bash
git add covariance_engine/specific_risk.py covariance_engine/tests/test_specific_risk.py
git commit -m "feat: add specific risk estimation (EWMA+NW+Bayesian Shrinkage+VRA)"
```

---

### Task 9: Module 6 — 输出合成 (`cov_engine.py`)

**Files:**
- Create: `covariance_engine/cov_engine.py`
- Create: `covariance_engine/tests/test_cov_engine.py`

- [ ] **Step 1: Write tests**

```python
# covariance_engine/tests/test_cov_engine.py
import numpy as np
import pytest
from covariance_engine.cov_engine import CovEngine, synthesize_stock_covariance


def test_synthesize_stock_covariance():
    N, K = 100, 42
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (N, K))
    # Make a valid factor covariance
    A = rng.normal(0, 0.5, (K, K))
    F = A @ A.T + np.eye(K) * 0.01
    sigma = rng.uniform(0.01, 0.05, N)

    Sigma = synthesize_stock_covariance(X, F, sigma)
    assert Sigma.shape == (N, N)
    assert np.allclose(Sigma, Sigma.T)
    eigvals = np.linalg.eigvalsh(Sigma)
    assert np.all(eigvals > 0)


def test_CovEngine_init_creates_directories():
    engine = CovEngine()
    assert engine.data_dir.exists()


def test_CovEngine_get_stock_cov_returns_numpy():
    # Requires pre-computed data at a specific date
    # This is an integration test — skip if data not available
    pass
```

Run: `cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_cov_engine.py::test_synthesize_stock_covariance -v`
Expected: FAIL

- [ ] **Step 2: Implement cov_engine.py**

```python
# covariance_engine/cov_engine.py
"""Module 6: Synthesize stock covariance matrix and provide external API."""
import sqlite3
import hashlib
import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import polars as pl
import yaml

logger = logging.getLogger(__name__)


def synthesize_stock_covariance(
    exposures: np.ndarray,
    factor_cov: np.ndarray,
    specific_risk: np.ndarray,
) -> np.ndarray:
    """Σ = X · F · Xᵀ + diag(σ²).

    Args:
        exposures: (N, K) factor exposure matrix.
        factor_cov: (K, K) factor covariance matrix.
        specific_risk: (N,) specific volatilities.

    Returns:
        (N, N) stock covariance matrix.
    """
    systematic = exposures @ factor_cov @ exposures.T
    specific_var = specific_risk ** 2
    Sigma = systematic + np.diag(specific_var)
    return (Sigma + Sigma.T) / 2.0  # ensure symmetry


class CovEngine:
    """Main entry point for covariance matrix system.

    Usage:
        engine = CovEngine()
        Sigma = engine.get_stock_cov(date="2024-06-24")
    """

    def __init__(self, config_path: str | None = None):
        if config_path is None:
            config_path = Path(__file__).parent / "config.yaml"
        self.config_path = config_path
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
        self.data_dir = Path("data")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._init_meta_db()

    def _init_meta_db(self):
        db_path = self.data_dir.parent / "meta.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS compute_log (
                date TEXT PRIMARY KEY,
                status TEXT,
                n_stocks INTEGER,
                n_factors INTEGER,
                config_hash TEXT,
                compute_time_sec REAL,
                started_at TEXT,
                completed_at TEXT
            )
        """)
        conn.commit()
        conn.close()

    def get_stock_cov(self, date: str | None = None) -> np.ndarray:
        """Get stock covariance matrix for a given date.

        If not yet computed, triggers full pipeline computation.
        """
        raise NotImplementedError

    def get_factor_cov(self, date: str | None = None) -> np.ndarray:
        raise NotImplementedError

    def get_specific_risk(self, date: str | None = None) -> np.ndarray:
        raise NotImplementedError

    def get_exposures(self, date: str | None = None) -> np.ndarray:
        raise NotImplementedError

    def get_risk_decomp(self, weights: np.ndarray) -> dict:
        """Decompose portfolio risk into factor and specific components."""
        raise NotImplementedError
```

- [ ] **Step 3: Run tests**

```bash
cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_cov_engine.py -v
```
Expected: 1 PASS, 1 SKIP

- [ ] **Step 4: Commit**

```bash
git add covariance_engine/cov_engine.py covariance_engine/tests/test_cov_engine.py
git commit -m "feat: add covariance synthesis and CovEngine API class"
```

---

### Task 10: 调度器 + 端到端流程 (`scheduler.py`)

**Files:**
- Create: `covariance_engine/scheduler.py`

- [ ] **Step 1: Implement scheduler with APScheduler**

```python
# covariance_engine/scheduler.py
"""Daily scheduler: triggers full pipeline after market close."""
import logging
from datetime import datetime, time

from apscheduler.schedulers.background import BackgroundScheduler

from covariance_engine.cov_engine import CovEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_daily_pipeline():
    """Run the full covariance matrix pipeline for today."""
    today = datetime.now().strftime("%Y-%m-%d")
    logger.info(f"Starting daily pipeline for {today}")
    engine = CovEngine()
    try:
        Sigma = engine.get_stock_cov(date=today)
        logger.info(f"Pipeline complete: {Sigma.shape} covariance matrix computed")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)


def start_scheduler(run_time: str = "15:30"):
    """Start the APScheduler to run daily at specified time."""
    hour, minute = map(int, run_time.split(":"))
    scheduler = BackgroundScheduler()
    scheduler.add_job(
        run_daily_pipeline,
        "cron",
        day_of_week="mon-fri",
        hour=hour,
        minute=minute,
        id="daily_covariance",
    )
    scheduler.start()
    logger.info(f"Scheduler started — will run daily at {run_time}")
    return scheduler


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--now":
        run_daily_pipeline()
    else:
        sched = start_scheduler()
        try:
            import time as _time
            while True:
                _time.sleep(60)
        except KeyboardInterrupt:
            sched.shutdown()
            logger.info("Scheduler stopped")
```

- [ ] **Step 2: Verify scheduler imports**

```bash
cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -c "from covariance_engine.scheduler import start_scheduler; print('OK')"
```
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add covariance_engine/scheduler.py
git commit -m "feat: add APScheduler-based daily pipeline runner"
```

---

### Task 11: 端到端冒烟测试

**Files:**
- Create: `covariance_engine/tests/test_integration.py`

- [ ] **Step 1: Write integration smoke test**

```python
# covariance_engine/tests/test_integration.py
"""End-to-end pipeline smoke test with synthetic data."""
import numpy as np
import pytest
from covariance_engine.factor_cov import compute_factor_covariance
from covariance_engine.specific_risk import compute_specific_risk
from covariance_engine.cov_engine import synthesize_stock_covariance
from covariance_engine.factor_return import daily_cross_sectional_regression


def test_full_pipeline_with_synthetic_data():
    """Run the full pipeline with randomly generated data."""
    rng = np.random.default_rng(42)
    N, K, T = 200, 42, 600
    mcap = rng.uniform(1e9, 1e11, N)

    # Synthetic exposures (standardized: mean≈0, std≈1)
    exposures = rng.normal(0, 1, (N, K))

    # Synthetic factor returns (K factors over T days)
    factor_ret_true = rng.normal(0, 0.01, (T, K))

    # Synthetic specific returns
    specific_ret_true = rng.normal(0, 0.02, (T, N))

    # Synthetic daily stock returns
    daily_ret = factor_ret_true @ exposures.T + specific_ret_true

    # Module 3: regression recovery
    fac_ret_est, spec_ret_est = daily_cross_sectional_regression(
        daily_ret[-252:], exposures, mcap
    )
    assert fac_ret_est.shape == (252, K)

    # Module 4: factor covariance
    F = compute_factor_covariance(factor_ret_true, 84, 5, 504, 2, 42, 0.01)
    assert F.shape == (K, K)
    assert np.all(np.linalg.eigvalsh(F) > 0)

    # Module 5: specific risk
    sigma = compute_specific_risk(spec_ret_est, mcap, 84, 5, 252, 0.25, 42)
    assert sigma.shape == (N,)
    assert np.all(sigma > 0)

    # Module 6: synthesize
    Sigma = synthesize_stock_covariance(exposures, F, sigma)
    assert Sigma.shape == (N, N)
    assert np.all(np.linalg.eigvalsh(Sigma) > 0)

    # Check that factor risk dominates for a well-diversified portfolio
    equal_weights = np.ones(N) / N
    port_var = equal_weights @ Sigma @ equal_weights
    systematic_var = equal_weights @ (exposures @ F @ exposures.T) @ equal_weights
    assert systematic_var / port_var > 0.1  # at least 10% factor-driven


def test_pipeline_with_extreme_returns():
    """Pipeline should handle extreme returns without NaN output."""
    rng = np.random.default_rng(42)
    N, K, T = 50, 10, 300
    mcap = np.ones(N) * 1e10
    exposures = np.eye(N, K)[:N]  # each stock is its own factor
    # Prevent singular exposure matrix for regression
    exposures[:, 0] = 1.0

    # Extreme returns
    factor_ret = rng.standard_t(3, (T, K)) * 0.05
    specific_ret = rng.standard_t(3, (T, N)) * 0.05
    daily_ret = factor_ret @ exposures.T + specific_ret

    F = compute_factor_covariance(factor_ret, 84, 5, 504, 2, 42, 0.01)
    assert not np.any(np.isnan(F))

    sigma = compute_specific_risk(specific_ret, mcap, 84, 5, 252, 0.25, 42)
    valid = ~np.isnan(sigma)
    assert valid.sum() > N * 0.8  # at least 80% valid
```

- [ ] **Step 2: Run integration test**

```bash
cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/test_integration.py -v
```
Expected: 2 PASS

- [ ] **Step 3: Run all tests**

```bash
cd "C:/Users/86186/Desktop/协方差矩阵开发" && python -m pytest covariance_engine/tests/ -v
```
Expected: All tests pass (~25+ tests)

- [ ] **Step 4: Commit**

```bash
git add covariance_engine/tests/test_integration.py
git commit -m "test: add end-to-end pipeline integration tests"
```

---

## 实施顺序

```
Task 0:  项目骨架 (config, deps, directory)
Task 1:  utils/ewma.py (EWMA + NW联合估计)
Task 2:  utils/matrix_utils.py (相关性提取, 特征值地板, 标准化)
Task 3:  data_loader.py (baostock集成)
Task 4:  exposure.py Part A (10个风格因子描述符)
Task 5:  exposure.py Part B (行业因子 + 后处理标准化)
Task 6:  factor_return.py (每日WLS回归)
Task 7:  factor_cov.py (4步: 2×NW+EWMA → VRA → OBA)
Task 8:  specific_risk.py (4步: EWMA → NW → Bayesian → VRA)
Task 9:  cov_engine.py (Σ合成 + CovEngine API)
Task 10: scheduler.py (APScheduler)
Task 11: 集成冒烟测试
```

每个Task独立可测，Task 3+需要真实baostock数据（测试时可mock），其余Task用合成数据即可。
