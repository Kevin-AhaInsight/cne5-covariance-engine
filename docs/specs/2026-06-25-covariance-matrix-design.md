# CNE5协方差矩阵系统 — 设计文档

> 基于Barra CNE5 (China Equity Model 5) 方法论，面向私募量化实盘交易的日频协方差矩阵系统。

## 1. 项目概述

### 1.1 目标

自建CNE5D风格的日频协方差矩阵系统，每日收盘后自动更新，为组合优化、风险归因、风险预算等下游应用提供股票级协方差矩阵。

### 1.2 核心决策

| 决策项 | 选择 | 理由 |
|--------|------|------|
| 模型版本 | CNE5D日频版 | 每日更新，适配日频调仓策略 |
| 数据源 | baostock（免费） | 覆盖价格+基本面+行业分类 |
| 行业分类 | 申万一级（31行业）替代GICS | baostock不提供GICS |
| 因子定义 | 简化版（去掉分析师预测描述符） | baostock无分析师预测数据 |
| 存储 | Parquet + SQLite | 零安装，轻量高效 |
| 调度 | APScheduler | Python库，配置简单 |
| 语言 | Python 3.11+ | 收盘到开盘窗口充足 |

### 1.3 CNE5参考（来自MSCI Barra白皮书）

- 因子结构：1个国家因子 + 32个行业因子(GICS) + 10个风格因子
- 我们版本：1个国家因子 + **31个申万行业因子** + **10个简化风格因子** = **42因子**
- 协方差方法论：EWMA + Newey-West + VRA + OBA(Eigenfactor调整)
- 特质风险：EWMA + NW + Bayesian Shrinkage + VRA

---

## 2. 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    APScheduler (每日15:30)                │
├─────────────────────────────────────────────────────────┤
│  Module 1        Module 2       Module 3                │
│  data_loader ──→ exposure ──→ factor_return            │
│  (baostock)      (因子暴露)     (横截面回归)              │
│      │               │              │                    │
│      │          price_df        factor_return_df        │
│      │          exposure_df     specific_return_df      │
│      │               │              │                    │
│      └───────────────┴──────────────┤                    │
│                                     ↓                    │
│                    Module 4             Module 5         │
│                    factor_cov          specific_risk     │
│                    (因子协方差)          (特质风险)        │
│                         │                   │            │
│                    factor_cov_df      specific_risk_df   │
│                         │                   │            │
│                         └────────┬──────────┘            │
│                                  ↓                       │
│                          Module 6                        │
│                          cov_engine                      │
│                     Σ = X·F·Xᵀ + diag(σ²)               │
│                              │                           │
│                         Parquet + SQLite                 │
└─────────────────────────────────────────────────────────┘
```

---

## 3. 模块详细设计

### 3.1 Module 1: 数据层 (`data_loader.py`)

**功能：** 从baostock拉取所需数据，清洗后存储为Parquet。

**输入：** 日期范围 + 股票池（默认全A股，过滤ST/停牌/新股）

**输出：三张Parquet表**

| DataFrame | 关键字段 | baostock接口 |
|-----------|---------|-------------|
| `price_df` | date, code, open, high, low, close, preclose, volume, amount, turn, 总市值, 流通市值, 上市状态 | `query_history_k_data_plus` |
| `fundamental_df` | code, pubDate, 股东权益(equity), 净利润, 营收, 总资产, 总负债, 长期借款, 经营活动现金流 | `query_balance_data`, `query_profit_data`, `query_cashflow_data` |
| `industry_df` | code, 申万一级行业代码, 申万一级行业名称 | `query_stock_industry` |

**数据质量处理：**
- 剔除上市不足252个交易日的股票（Beta估计需要）
- 停牌日收益标记为NaN，在回归中处理
- 涨跌停板标记（可选，用于后续过滤）

**历史数据窗口：** 至少504个交易日（约2年，满足因子相关性半衰期）加252日（Beta估计窗口）

---

### 3.2 Module 2: 因子暴露 (`exposure.py`)

**功能：** 计算每只股票在42个因子上的暴露值。

**输入：** price_df + fundamental_df + industry_df

**输出：** `exposure_df` — (N × 42) 矩阵，列为各因子暴露

#### 3.2.1 风格因子定义（10个，简化版）

##### Size
- 描述符：`1.0 · LNCAP`
- 计算：$LNCAP = \ln(\text{总市值})$

##### Beta
- 描述符：`1.0 · BETA`
- 计算：时间序列回归 $r_t - r_{ft} = \alpha + \beta R_t + e_t$
- 窗口：252个交易日，半衰期63天
- $R_t$ = 市值加权的全市场超额收益

##### Momentum
- 描述符：`1.0 · RSTR`
- 计算：$RSTR = \sum_{t=L}^{T+L} w_t[\ln(1+r_t) - \ln(1+r_{ft})]$
- T=504, L=21（去掉最近1个月避免短期反转）
- 半衰期：126天

##### Residual Volatility
- 描述符：`0.74 · DASTD + 0.16 · CMRA + 0.10 · HSIGMA`
- DASTD：252天日收益率波动率，半衰期42天
- CMRA：过去12个月累计对数收益的极差
- HSIGMA：Beta回归残差波动率，252天窗口，半衰期63天
- **正交化：** 对Beta和Size做正交

##### Non-linear Size
- 描述符：`1.0 · NLSIZE`
- 标准化Size暴露的立方，然后对Size正交化、winsorize

##### Book-to-Price
- 描述符：`1.0 · BTOP`
- 计算：最近报告普通股账面价值 / 当前市值

##### Earnings Yield（简化版）
- ~~CNE5: 0.68 EPFWD + 0.21 CETOP + 0.11 ETOP~~
- **简化：`0.60 CETOP + 0.40 ETOP`**
- CETOP：滚动12个月经营现金流 / 当前市值
- ETOP：滚动12个月净利润 / 当前市值

##### Growth（简化版）
- ~~CNE5: 0.47 SGRO + 0.24 EGRO + 0.18 EGRLF + 0.11 EGRSF~~
- **简化：`0.65 SGRO + 0.35 EGRO`**
- SGRO：过去5年营收增长率（年数据回归）
- EGRO：过去5年EPS增长率（年数据回归）

##### Leverage
- 描述符：`0.38 · MLEV + 0.35 · DTOA + 0.27 · BLEV`
- MLEV = (市值 + 优先股 + 长期借款) / 市值
- DTOA = 总负债 / 总资产
- BLEV = (普通股权益 + 优先股 + 长期借款) / 普通股权益

##### Liquidity
- 描述符：`0.35 · STOM + 0.35 · STOQ + 0.30 · STOA`
- STOM：过去21个交易日换手率之和的对数
- STOQ：过去3个月的月均换手率
- STOA：过去12个月的月均换手率
- **正交化：** 对Size做正交

#### 3.2.2 行业因子（31个申万一级行业）

- 每个股票分配到唯一申万一级行业
- 行业哑变量（31列，0/1）
- 约束：$\sum_i w_i \cdot f_{industry\_i} = 0$（市值加权均值为0）

#### 3.2.3 国家因子

- 所有股票暴露值为1
- 代表市值加权全市场组合

#### 3.2.4 暴露后处理流程

1. 回归加权（√市值）去均值 → cap-weighted mean = 0
2. 等权标准差标准化 → equal-weighted std = 1
3. 正交化处理（Residual Vol → Beta+Size, Liquidity → Size, NLSIZE → Size）
4. Winsorize截尾（±3σ）

---

### 3.3 Module 3: 因子收益回归 (`factor_return.py`)

**功能：** 每日横截面WLS回归，将股票收益分解为因子收益+特质收益。

**输入：** price_df（日收益） + exposure_df

**输出：** `factor_return_df`（T×42） + `specific_return_df`（T×N）

#### 回归方程

$$r_n = \sum_k X_{nk} f_k + u_n$$

> 与CNE5公式(B1)一致

#### 回归设置

- **权重：** $v_n = \sqrt{MCap_n}$（加权最小二乘WLS）
- **约束：** $\sum_{i \in industries} w_i \cdot f_i = 0$（行业市值加权=0，消除与国家因子的共线性）
- **实现方法：** 对行业暴露做市值加权中心化预处理，无截距项回归
- **频率：** 每日

#### 输出

- `factor_return_df`：每一行是一个交易日，每一列是一个因子的日收益
- `specific_return_df`：每一行是一个交易日，每一列是一只股票的特质收益

---

### 3.4 Module 4: 因子协方差矩阵 (`factor_cov.py`)

**功能：** 从历史因子收益序列估计因子协方差矩阵F（42×42）。

**输入：** factor_return_df（至少504+个交易日）

**输出：** `factor_cov_df` — 日频因子协方差矩阵

#### 核心思路：波动率与相关性分离估计

CNE5/USE4将协方差矩阵拆为波动率和相关性分别估计，因为两者衰减速度不同：

$$F = \Sigma \cdot C \cdot \Sigma$$

- $\Sigma$ = diag(σ₁, ..., σ_K)：因子波动率（对角线矩阵），用短半衰期
- $C$：因子相关系数矩阵，用长半衰期

#### Step 1 & 2: 两次Newey-West+EWMA联合估计

NW和EWMA不是分步操作，而是一次性联合估计。对每个滞后期k（0到L），计算指数加权自协方差矩阵，然后用Bartlett权重加总：

$$C(\tau, L) = C_{0,\delta(\tau)} + \sum_{k=1}^{L} \frac{L+1-k}{L+1} \left(C_{k,\delta(\tau)} + C_{k,\delta(\tau)}^T\right)$$

其中 $\delta = 0.5^{1/\tau}$，$C_{k,\delta}$ 是滞后k期的指数加权自协方差矩阵。

**这个联合估计做两遍，参数不同：**

| | Pass 1（提取波动率） | Pass 2（提取相关性） |
|------|------|------|
| 半衰期 $\tau$ | **84天** | **504天** |
| NW滞后期 $L$ | **5天** | **2天** |
| Bartlett权重 | $w_k = 1 - k/(L+1)$ | $w_k = 1 - k/(L+1)$ |
| 结果 | $C(\tau_1, L_1)$ | $C(\tau_2, L_2)$ |

**从两次估计中提取波动率和相关性：**

$$\Sigma = \text{diag}\left(C(\tau_1, L_1)\right)^{1/2} \quad \text{（Pass 1的对角线开方）}$$

$$C = \text{diag}\left(C(\tau_2, L_2)\right)^{-1/2} \cdot C(\tau_2, L_2) \cdot \text{diag}\left(C(\tau_2, L_2)\right)^{-1/2} \quad \text{（Pass 2标准化为相关矩阵）}$$

**合成原始因子协方差矩阵：** $F_{raw} = \Sigma \cdot C \cdot \Sigma$

#### Step 3: Volatility Regime Adjustment (VRA)

VRA通过一个**标量乘数**校准整个协方差矩阵到当前市场波动水平：

1. 每日计算标准化因子收益的截面RMS偏误：
   $$B_t = \sqrt{\frac{1}{K} \sum_{k=1}^{K} \left(\frac{r_{k,t}}{\sigma_{k,t}}\right)^2}$$
   其中 $\sigma_{k,t}$ 是Step 1/2输出的预测波动率

2. 对 $B_t$ 做EWMA（半衰期**42天**），得到乘数 $m_t$

3. 整体缩放：$F_{vra} = m_t \cdot F_{raw}$

如果模型预测准确，$B_t$ 应接近1（标准化收益的RMS应≈1）。$m_t > 1$ 表示风险被低估，需要上调。

#### Step 4: Eigenfactor风险调整（简化版OBA）

CNE5标准OBA使用Monte Carlo模拟估计eigenfactor偏差。初版使用简化方案：

1. 特征分解：$F_{vra} = U \Lambda U^T$
2. 特征值地板：$\lambda_i^{adj} = \max(\lambda_i, \lambda_{min})$，$\lambda_{min}$ = 最大特征值的1%
3. （可选）Ledoit-Wolf收缩：$F_{adj} = \alpha F_{vra} + (1-\alpha) F_{structured}$
4. 重构：$F_{final} = U \Lambda_{adj} U^T$

**后续升级：** 完整Monte Carlo OBA（按USE4 Methodology Notes中的Monte Carlo模拟方法）

#### 输出格式

- 42×42的numpy数组
- 保存为Parquet（带日期索引和因子名称标签）
- 保证正定性和对称性

---

### 3.5 Module 5: 特质风险 (`specific_risk.py`)

**功能：** 对每只股票估计特质波动率。

**输入：** specific_return_df（T×N 特质收益序列）

**输出：** `specific_risk_df` — 每只股票的日特质波动率

#### 四步处理

##### Step 1: EWMA波动率

每只股票独立估计：

$$\sigma^2_{n,t} = \lambda \cdot \sigma^2_{n,t-1} + (1-\lambda) \cdot u^2_{n,t}$$

半衰期：**84天**

##### Step 2: Newey-West自相关修正

| 参数 | 值 |
|------|-----|
| NW滞后 | 5天 |
| NW半衰期 | **252天**（注意：不同于因子NW的84天） |

##### Step 3: Bayesian Shrinkage（USE4公式5.6-5.9）

1. 按总市值将股票分为10组（decile）
2. 每组内计算：
   - **先验均值** $\bar{\sigma}(s)$ = 组内市值加权的特质波动率均值
   - **组内离散度** $\Delta_{Group}$ = 组内特质波动率的等权RMS偏差：
     $$\Delta_{Group} = \sqrt{\frac{1}{N(s)} \sum_{n \in s} (\hat{\sigma}_n - \bar{\sigma}(s))^2}$$

3. 收缩强度（给先验的权重）：
   $$\nu_n = \frac{q \cdot |\hat{\sigma}_n - \bar{\sigma}(s_n)|}{\Delta_{Group} + q \cdot |\hat{\sigma}_n - \bar{\sigma}(s_n)|}$$

   其中 $q = 0.25$（CNE5 Bayesian Shrinkage Parameter）

4. 收缩后的特质波动率：
   $$\sigma_n^{SH} = \nu_n \cdot \bar{\sigma}(s_n) + (1 - \nu_n) \cdot \hat{\sigma}_n$$

**直觉：** $|\hat{\sigma}_n - \bar{\sigma}|$ 越大 → $\nu_n \to 1$ → 越不相信个股自身估计，更多向组均值收缩。$q$ 控制整体收缩力度。

##### Step 4: Volatility Regime Adjustment

对特质收益也做VRA（与因子VRA同理）：

1. 计算特质收益的截面偏误统计量（半衰期**42天**）
2. 乘数调整所有股票的特质波动率

---

### 3.6 Module 6: 输出合成 (`cov_engine.py`)

**功能：** 合成完整股票协方差矩阵，提供统一对外接口。

**输入：** exposure_df + factor_cov_df + specific_risk_df

**输出：** 股票协方差矩阵及风险指标

#### 核心公式

$$\Sigma = X \cdot F \cdot X^T + \text{diag}(\sigma^2)$$

- $X$: N×K 暴露矩阵
- $F$: K×K 因子协方差矩阵
- $\sigma^2$: N×1 特质方差向量
- $\Sigma$: N×N 股票协方差矩阵

#### 对外API

```python
from cov_engine import CovEngine

engine = CovEngine(date="2024-06-24")  # 加载当日计算结果

# 矩阵级输出
Sigma = engine.get_stock_cov()          # → np.ndarray (N, N)
F     = engine.get_factor_cov()         # → np.ndarray (K, K)
sigma = engine.get_specific_risk()      # → np.ndarray (N,)
X     = engine.get_exposures()          # → np.ndarray (N, K)

# 风险分解
result = engine.get_risk_decomp(weights)  # → dict
# {
#   "total_risk": float,
#   "factor_risk": float,
#   "specific_risk": float,
#   "factor_contributions": {"Country": ..., "Size": ..., ...}
# }

# 便捷功能
cov_sub = engine.get_stock_cov(codes=["000001", "600519"])  # 子集矩阵
```

#### 计算/加载策略

- `date` 不存在 → 自动触发全流程计算
- `date` 已计算 → 直接从Parquet加载
- 元数据（计算时间、参数hash、股票数等）存SQLite

---

## 4. 数据存储设计

### 4.1 目录结构

```
project_root/
├── data/
│   ├── raw/                  # 原始baostock数据（Parquet）
│   │   ├── price/
│   │   │   └── YYYY-MM-DD.parquet
│   │   ├── fundamental/
│   │   └── industry/
│   ├── processed/            # 中间计算结果（Parquet）
│   │   ├── exposures/
│   │   │   └── YYYY-MM-DD.parquet
│   │   ├── factor_returns/
│   │   └── specific_returns/
│   └── output/               # 最终协方差矩阵
│       ├── factor_cov/
│       │   └── YYYY-MM-DD.parquet
│       ├── specific_risk/
│       └── stock_cov/        # 大矩阵，按需生成
├── meta.db                   # SQLite元数据库
└── config.yaml               # 参数配置文件
```

### 4.2 SQLite元数据表

```sql
-- 计算运行记录
CREATE TABLE IF NOT EXISTS compute_log (
    date TEXT PRIMARY KEY,
    status TEXT,           -- 'success' / 'failed'
    n_stocks INTEGER,
    n_factors INTEGER,
    config_hash TEXT,      -- 参数配置的hash
    compute_time_sec REAL,
    started_at TEXT,
    completed_at TEXT
);

-- 参数快照
CREATE TABLE IF NOT EXISTS param_snapshot (
    config_hash TEXT PRIMARY KEY,
    config_json TEXT,      -- 完整参数JSON
    created_at TEXT
);
```

---

## 5. 配置参数 (`config.yaml`)

```yaml
# Module 1: Data
data:
  history_days: 756          # 历史数据窗口（至少504+252）
  min_listed_days: 252       # 最小上市天数
  exclude_st: true           # 排除ST
  exclude_suspend: true      # 排除停牌

# Module 3: Factor Return Regression
regression:
  weighting: "sqrt_mcap"     # 回归权重
  frequency: "daily"

# Module 4: Factor Covariance (两遍NW-EWMA + VRA + OBA)
factor_cov:
  volatility_pass:
    half_life: 84            # 波动率半衰期（天）
    nw_lags: 5               # Newey-West滞后期
  correlation_pass:
    half_life: 504           # 相关性半衰期（天）
    nw_lags: 2               # Newey-West滞后期
  vra:
    half_life: 42            # VRA偏误统计量EWMA半衰期（天）
  oba:
    method: "eigenvalue_flooring"  # 初版简化方案
    floor_ratio: 0.01        # 地板比例（相对最大特征值）

# Module 5: Specific Risk
specific_risk:
  volatility_half_life: 84
  nw_lags: 5
  nw_half_life: 252          # 特质NW用更长半衰期
  bayesian_shrinkage: 0.25
  vra_half_life: 42

# Module 6: Output
output:
  storage: "parquet"
  compression: "zstd"
  compute_on_demand: true    # 股票协方差按需计算
```

---

## 6. 性能优化策略

### 6.1 计算瓶颈分析

| 步骤 | 复杂度 | 瓶颈类型 |
|------|--------|---------|
| 数据拉取 | O(N×T) I/O | 网络+磁盘 |
| 暴露计算 | O(N×T) | CPU |
| 横截面回归 | O(N×K²) 每日 | CPU密集 |
| 因子协方差 | O(K²×T) | CPU |
| 特质风险 | O(N×T) | CPU |
| 股票协方差合成 | O(N²×K) | CPU+内存 |

- N ≈ 3000~5000（全A股）
- K = 42
- T ≈ 504~756（历史天数）

### 6.2 优化措施

1. **Numba JIT编译：** 对EWMA循环、NW计算等热点函数使用 `@njit` 装饰器
2. **Polars替代Pandas：** 数据清洗和聚合操作使用Polars（比Pandas快5-10倍）
3. **每日回归向量化：** WLS回归使用 `numpy.linalg.lstsq` 向量化批量处理
4. **稀疏矩阵利用：** 行业哑变量是稀疏的，回归中可利用稀疏结构
5. **增量计算：** 已计算过的历史暴露/因子收益不需每日重算，增量追加即可
6. **大矩阵按需生成：** 完整N×N股票协方差矩阵（5000×5000≈200MB）按需计算，不预先存储

---

## 7. 参数（CNE5标准值汇总）

| 参数 | CNE5值 | 用途 |
|------|--------|------|
| 因子波动率半衰期 (τ₁) | 84天 | NW-EWMA Pass 1（提取波动率） |
| NW波动率滞后期 (L₁) | 5天 | Bartlett核加总自协方差 |
| 因子相关性半衰期 (τ₂) | 504天 | NW-EWMA Pass 2（提取相关性） |
| NW相关性滞后期 (L₂) | 2天 | Bartlett核加总自协方差 |
| VRA半衰期 | 42天 | $B_t$偏误统计量EWMA → 标量乘数$m_t$ |
| 特质波动率半衰期 | 84天 | EWMA特质波动率 |
| 特质NW滞后 | 5天 | NW自相关修正 |
| 特质NW半衰期 | 252天 | 特质NW用更长窗口（不同于因子） |
| Bayesian Shrinkage q | 0.25 | 收缩强度参数 |
| Beta回归窗口 | 252天 (hl 63天) | Beta因子暴露计算 |
| Momentum窗口 | 504天 (hl 126天, lag 21天) | Momentum因子暴露计算 |
| DASTD半衰期 | 42天 | Residual Vol因子 — DASTD描述符 |
| HSIGMA半衰期 | 63天 | Residual Vol因子 — HSIGMA描述符 |

---

## 8. 文件清单

```
covariance_engine/
├── __init__.py
├── config.yaml                    # 参数配置
├── data_loader.py                 # Module 1: baostock数据拉取
├── exposure.py                    # Module 2: 因子暴露计算
├── factor_return.py               # Module 3: 横截面WLS回归
├── factor_cov.py                  # Module 4: 因子协方差矩阵（5步）
├── specific_risk.py               # Module 5: 特质风险（4步）
├── cov_engine.py                  # Module 6: 合成+对外接口
├── utils/
│   ├── __init__.py
│   ├── ewma.py                    # EWMA/NW通用工具函数
│   ├── regression.py              # WLS回归（拉格朗日约束）
│   └── matrix_utils.py            # 特征分解、正定性检查
├── scheduler.py                   # APScheduler调度入口
└── tests/
    ├── test_data_loader.py
    ├── test_exposure.py
    ├── test_factor_return.py
    ├── test_factor_cov.py
    ├── test_specific_risk.py
    └── test_cov_engine.py
```
