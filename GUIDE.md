# Covariance Engine 使用指南

## 环境要求

- **Python 3.11+**（不要用 3.13，Numba 可能不兼容）
- **Windows**（已在 Win11 测试；macOS/Linux 也能跑但需要自己解决 MiniRacer 编译）
- **C++ 编译环境**（MiniRacer 依赖）：Windows 上装 [Visual Studio Build Tools](https://visualstudio.microsoft.com/zh-hans/downloads/#build-tools-for-visual-studio-2022)，勾选"Desktop development with C++"

## 1. 解压

**必须解压到纯英文路径**，否则 MiniRacer 会报编码错误：

```bash
# 正确
D:\projects\covariance_engine\

# 错误 — 中文路径会导致 GBK 乱码
D:\项目\协方差引擎\
```

## 2. 安装

```bash
cd D:\projects\covariance_engine
pip install -e ".[dev]"
```

如果 MiniRacer 编译失败，先确认 Build Tools 装好了，然后试试：

```bash
pip install py-mini-racer
```

## 3. 验证安装

```bash
# 跑测试，97个应该全过
python -m pytest covariance_engine/tests/ -v
```

预期输出：`97 passed in ~20s`

## 4. 跑管道

压缩包里已经带了缓存数据（到 2026-07-30），第一次可以直接验证：

```bash
python run_pipeline.py
```

这会自动检测已有缓存，跳过网络拉取，~100s 输出最新的协方差矩阵。

### 指定日期

```bash
python run_pipeline.py 2026-07-31
```

如果缓存日期不够新，会自动从新浪拉取增量数据（~7分钟全量拉取 + ~4分钟计算）。

### 仅用本地缓存

```bash
python covariance_engine/tests/run_cached.py
```

跳过网络探针检查，纯本地计算，适合周末/假期。

## 5. API 使用

### 一键计算

```python
from covariance_engine import compute_covariance

Sigma, X, F, sigma, codes = compute_covariance("2026-07-30")
# Sigma: (N, N) 协方差矩阵 — 用于组合优化
# X:     (N, 42) 因子暴露   — 用于风险归因
# F:     (42, 42) 因子协方差 — 用于因子风险分解
# sigma: (N,) 特质风险      — 用于个股风控
# codes: [str] 股票代码     — 对应矩阵的行列
```

### 读取最新缓存（零网络，瞬时）

```python
from covariance_engine import get_latest, get_latest_semi_vol

# 协方差矩阵
Sigma, X, F, sigma, codes, meta = get_latest()
print(f"更新时间: {meta['updated_at']}")

# 半方差（上行/下行风险）
up_vol, down_vol, codes, meta = get_latest_semi_vol()
```

### 查特定股票

```python
from covariance_engine import get_latest, FACTOR_NAMES

Sigma, X, F, sigma, codes, meta = get_latest()

# 贵州茅台
i = codes.index("sh.600519")
print(f"特质风险: {sigma[i]:.4%}")          # 日频
print(f"Beta 暴露: {X[i, FACTOR_NAMES.index('Beta')]:.3f}")

# 因子协方差
print(f"因子协方差形状: {F.shape}")          # (42, 42)

# 申万行业
for j, name in enumerate(FACTOR_NAMES[:32]):
    if X[i, j] == 1:
        print(f"行业: {name}")
        break
```

### 收盘价查询

```python
from covariance_engine import get_closing_prices

prices, actual_date = get_closing_prices()            # 最近交易日
prices, actual_date = get_closing_prices("2026-07-30") # 指定日期
# prices = {"sh.600519": 1850.0, "sz.000001": 12.5, ...}
```

非交易日自动回退到最近交易日（最多14天），零网络开销。

### OOP API（带 SQLite 日志）

```python
from covariance_engine import CovEngine

engine = CovEngine()
Sigma = engine.get_stock_cov("2026-07-30")
F = engine.get_factor_cov("2026-07-30")
```

## 6. 因子说明

42 个因子：

```
1. Country          — 国家因子（全1，标准化后为0）
2-32. 申万一级行业   — 农林牧渔、基础化工、钢铁...（31个）
33. Size            — 对数市值
34. Beta            — 市值加权市场 Beta
35. Momentum        — 12-1月相对强度（RSTR）
36. ResVol          — 残差波动率（DASTD + CMRA + HSigma）
37. NLSIZE          — 非线性市值（Size³）
38. BTOP            — 账面市值比
39. EarnYield       — 盈利收益率
40. Growth          — 增长（当前为 NaN，需要5年财报）
41. Leverage        — 杠杆率
42. LiquidityProxy  — abs(return) / amount 的21/63/252日滚动中位数组合
```

## 7. 模型评估

```bash
python covariance_engine/tests/evaluate_covariance.py
```

跑 CNE5 白皮书第五章的滚动偏误检验，输出：

| 指标 | 含义 |
|------|------|
| Mean Bias | 1.0 = 完美预测，>1 = 略低估风险（保守） |
| MRAD | 平均相对偏差，越小越好 |
| P5 / P95 | 偏误分布的 5% / 95% 分位 |

当前 CNE5D 口径使用12日 Bias Statistic 和63日 trailing mean。最新 daily-exposure
无OBA结果：因子 Mean Bias 1.041、特质风险0.937、固定权重组合0.982；另保留
未平滑252日结果作为长期诊断，不能与日频白皮书数值直接比较。

## 8. 每日调度

如需每日自动运行：

```bash
# 后台运行，每个交易日自动计算
python -m covariance_engine.scheduler

# 立即跑一次
python -m covariance_engine.scheduler --now
```

## 9. 代理池维护

`scores.json` 里的 SOCKS5 代理会随时间衰减。如果某天拉数据变慢：

- 代理可用数降到 20 以下 → 需要补充新代理
- 当前可用量会打印在日志里：`36 working (14.5s)`

获取新代理后，按 `scores.json` 格式添加即可。

## 10. 常见问题

| 问题 | 解决方案 |
|------|---------|
| `ImportError: py_mini_racer` | 装 Build Tools，重装 `pip install py-mini-racer` |
| Numba 编译报错 | `pip install numba --force-reinstall`，首次编译慢（~30s/函数）正常 |
| 管道提示无代理 | `scores.json` 里没有可用代理，需补充 |
| 管道跳过拉取 | 缓存已覆盖目标日期，正常行为 |
| 周末/假期跑管道 | 探针检测无新交易日，自动跳过拉取（~18s） |
| `stock_financial_abstract` 报错 | AKShare 版本问题，`pip install akshare --upgrade` |
| Σ 条件数过高 | MC OBA 默认行为（~10B），换成 `eigenvalue_flooring` 降至 ~100 |
| Growth/LiquidityProxy 全 NaN | 输入证据不足；质量门会拒绝静默生成，需检查财报或成交额缓存 |

## 目录结构

```
covariance_engine/
├── covariance_engine/     # 核心库
│   ├── pipeline.py        # 管道入口
│   ├── exposure.py        # 因子暴露计算（Numba JIT）
│   ├── factor_return.py   # WLS 横截面回归
│   ├── factor_cov.py      # 因子协方差（NW-EWMA + VRA + OBA）
│   ├── specific_risk.py   # 特质风险（EWMA + NW + Bayesian Shrinkage）
│   ├── semi_vol.py        # 半方差
│   ├── cov_engine.py      # OOP API + Σ 合成
│   ├── data_loader.py     # 数据加载器
│   ├── sina_loader.py     # 新浪 K 线异步拉取（Session 池化）
│   ├── fundamental_loader.py  # AKShare 基本面拉取
│   ├── scheduler.py       # APScheduler 每日定时
│   ├── config.yaml        # 模型参数
│   └── tests/             # 184个测试 + 评估/诊断脚本
├── data/
│   ├── raw/               # 价格/基本面/行业 Parquet
│   ├── reference/         # 行业分类 + 财报缓存
│   └── output/            # Σ, X, F, σ, 半方差 .npy
├── scores.json            # SOCKS5 代理池
├── run_pipeline.py        # 快捷入口
├── pyproject.toml
└── CLAUDE.md              # 开发者参考
```
