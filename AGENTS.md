# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Project Overview

自建CNE5D风格日频协方差矩阵系统，用于私募量化实盘交易。基于Barra CNE5方法论，目标输出每日股票级协方差矩阵供组合优化/风险归因使用。当前库版本为 0.3.0，生产默认使用标注为 partial point-in-time 的 proxy 模式，不宣称严格 CNE5 复刻。

已封装为可安装Python库（`E:\projcet_test\pythonProject\libs\covariance_engine\`），本目录为开发工作区。

## Tech Stack

- **Language:** Python 3.11+（不可用python3别名，使用`python`）
- **数值计算:** NumPy + SciPy + Numba（`@njit(cache=True)` JIT编译热点循环）
- **数据处理:** Polars
- **存储:** Parquet（原始+中间数据）+ `.npy`（管道产出矩阵）+ SQLite（元数据）
- **调度:** APScheduler
- **数据源:** 新浪财经K线（aiohttp-socks + MiniRacer + SOCKS5代理池） + AKShare（申万行业分类 + 财务报表摘要）

## Architecture: 六模块管道 + 半方差

```
Module 1: data_loader + sina_loader + fundamental_loader → Parquet
Module 2: exposure.py      → 因子暴露矩阵 X (N × 42)
Module 3: factor_return.py → WLS横截面回归 → f (T×42), u (T×N)
Module 4: factor_cov.py    → NW-EWMA×2 + VRA + Monte Carlo OBA → F (42×42)
Module 5: specific_risk.py → EWMA + NW + Bayesian Shrinkage + VRA → σ (N,)
Module 6: pipeline.py      → Σ = X·F·Xᵀ + diag(σ²) → .npy
   +ν:   semi_vol.py       → up_vol / down_vol (126-day half-variance) → .npy
```

因子数量：K = 1(国家) + 31(申万一级) + 10(风格) = 42；第 42 个风格因子名为 `LiquidityProxy`。

管道入口是 `pipeline.compute_covariance(end_date)`，自动处理数据加载→暴露→因子收益→因子协方差→特质风险→Σ合成→半方差→输出保存。全程进度输出 `[1/6]`~`[6/6]`。

在 5,121 只股票缓存上，首次 proxy 模式运行（含 757 日暴露归档重建）实测约 849s；后续耗时取决于需要重建的日期数量。网络拉取耗时随代理池和数据源状态变化，不固定承诺。

## 核心公共 API

```python
from covariance_engine import (
    compute_covariance,           # 全管道 → (Σ,X,F,σ,codes)，五项返回契约保持不变
    get_latest,                   # 读缓存协方差 → (Σ,X,F,σ,codes,meta)
    get_latest_semi_vol,          # 读缓存半方差 → (up_vol,down_vol,codes,meta)
    get_closing_prices,           # 收盘价 → ({code: price}, actual_date)
    FACTOR_NAMES,                 # 42个因子名称
    CovEngine,                    # OOP API (SQLite日志)
    synthesize_stock_covariance,  # Σ = XFXᵀ + diag(σ²)
)
```

`get_latest()` 和 `get_latest_semi_vol()` 自动定位包目录的 `data/output/`，从任意工作目录调用均可。`get_closing_prices(date=None)` 返回最近交易日收盘价字典，非交易日自动回退（最多14天），零网络开销。

## 数据加载（Module 1）

```
sina_loader.py     → 代理池测试 → Session池化(asyncio,15并发)拉取新浪K线 → MiniRacer线程化解码
fundamental_loader.py → ThreadPoolExecutor(5线程)拉AKShare财报 → Parquet缓存（API限速~2有效并发）
data_loader.py     → 股票池 → sina_loader → 日期过滤 → 收益率 → Parquet
```

增量更新 (`update_price`) 先用单只股票(sh.600519)作为探针检测是否有新交易日——周末/假期跳过全量抓取（~18s vs ~7min全量）。关键细节：

- **新浪K线**: `{code}.replace(".", "")` 后拼接URL，返回全历史K线。`prevclose`只在最早~27条有，`_fetch_one`内部用前一行close推算
- **Session池化**: `_fetch_all()` 预建 session 池（每代理一个 `ClientSession`），消除每次请求 ~500ms SOCKS5 重握手开销。finally 块统一清理
- **MiniRacer线程化**: `asyncio.to_thread()` 把 MiniRacer 创建+JS解码卸载到线程池，避免同步CPU操作阻塞事件循环
- **代理池**: `scores.json`（158个SOCKS5代理，实际可用~30-50个），按general分降序，每500只输出进度+ETA。失败自动换代理重试最多3次
- **基本面**: AKShare `stock_financial_abstract`通过指标索引号提取。`总资产=股东权益/(1-资产负债率/100)`，`总负债=总资产-股东权益`。30天TTL，通过600519权益变化自动检测新季报。东方财富API限速，有效并发仅~2，故默认5线程
- **市值（proxy 默认）**: 用当前快照的 `total_market_cap / close` 推算当前总股本，再回乘历史收盘价；缺失快照不会用市场中位数伪造股本
- **LiquidityProxy（proxy 默认）**: 使用 `abs(return) / amount` 的 21/63/252 日滚动中位数，权重为 0.35/0.35/0.30，不需要历史换手率
- **strict 模式**: 保留历史换手率/股本证据路径；证据不足时质量门拒绝生成，不静默补零

## 暴露计算（Module 2）

`compute_exposures` 关键设计：
1. **只算最后一期**: 暴露X是截面(N,42)，所有`_latest`函数返回(N,)而非(N,T)
2. **一次pivot + Numba并行**: pivot→(N,T)→4个Numba函数用ThreadPoolExecutor(4)并行→直接组装(N,42)
3. **CNE5对齐**: Beta回归用市值加权市场收益；RSTR用超额对数收益(减rf≈0)；NLSIZE = (标准化Size)³

## CNE5参数

| 参数 | 值 |
|------|-----|
| 因子波动率半衰期 τ₁ | 84天 |
| NW波动率滞后期 L₁ | 5天 |
| 因子相关性半衰期 τ₂ | 504天 |
| NW相关性滞后期 L₂ | 2天 |
| VRA半衰期 | 42天 |
| 特质波动率半衰期 | 84天 |
| 特质NW滞后/半衰期 | 5天 / 252天 |
| Bayesian Shrinkage q | 0.25 |
| OBA | Monte Carlo (100 simulations) |
| 半方差窗口 | 126天 |

## 数据存储路径

```
data/
├── raw/          Parquet   {price,fundamental,industry}_{date}.parquet（仅保留最新）
├── reference/    Parquet   sw_industry.parquet, fundamentals.parquet
├── exposure_history/        版本化的逐日 42 因子暴露归档
├── output/       .npy      {exposures,factor_cov,specific_risk,stock_cov}_{date}.npy
└── cov_engine.db SQLite    compute_log + param_snapshot
```

`compute_covariance()` 每次运行先清理 `data/output/` 旧.npy，再保存新结果——目录中始终只有最新一份。

## Commands

```bash
# 安装（在库目录）
cd E:\projcet_test\pythonProject\libs\covariance_engine
python -m pip install -e ".[dev]"

# 管道
python run_pipeline.py                           # 从缓存跑全管道
python run_pipeline.py 2026-07-25                # 指定日期
python -m covariance_engine --date 2026-07-25    # CLI入口（等同于上面）
python covariance_engine/tests/run_cached.py     # 跳过网络探测，纯本地缓存跑

# 测试（当前184个）
python -m pytest covariance_engine/tests/ -v                     # 全量
python -m pytest covariance_engine/tests/test_exposure.py -v     # 62个暴露测试
python -m pytest covariance_engine/tests/test_factor_cov.py -v   # 因子协方差
python -m pytest covariance_engine/tests/test_data_loader.py -v  # 数据加载
python -m pytest covariance_engine/tests/ -q                     # 精简输出

# 模型评估（CNE5D 12日窗口 + 63日平滑；无OBA基线约1053s）
python covariance_engine/tests/evaluate_covariance.py

# 调度
python -m covariance_engine.scheduler         # APScheduler每日
python -m covariance_engine.scheduler --now   # 立即跑
```

## 模型评估

`evaluate_covariance.py` 实现了 CNE5白皮书第5章的滚动偏误检验：

```
加载缓存 → Module 2 暴露 → Module 3 全历史WLS因子收益
→ 逐日滚动估计协方差（调用库 compute_factor_covariance/compute_specific_risk）
→ 1天外预测 vs 实际 → 12日 Bias Statistic → 63日 trailing mean → Mean B / P5 / P95 / MRAD
```

纯调用库函数，不修改库代码，不手写 EWMA 循环。另输出未平滑的252日长期校准诊断，不能与CNE5D白皮书日频结果直接比较。修复后756个因子收益日全部有效：无OBA两模型滚动基线实测约1053秒；默认三种OBA的完整比较超过20分钟，不再沿用旧的576秒估计。

### 基准结果（2023-06→2026-07，253个1日外预测，daily exposure，无OBA）

| 测试项 | Mean Bias | MRAD | P5 | P95 |
|--------|-----------|------|-----|------|
| 因子协方差 | 1.041 | 0.279 | 0.589 | 1.611 |
| 特质风险 | 0.937 | 0.410 | 0.368 | 1.951 |
| 固定权重组合 | 0.982 | 0.203 | 0.636 | 1.389 |

固定事前组合的缺失个股收益按0处理。Mean Bias >1 表示模型低估风险，<1 表示模型高估风险。当前12日结果不支持“因子风险对regime切换明显过慢”的结论；特质风险平均尺度接近1，但横截面离散度偏大。proxy模式仍存在当前股本回推、当前行业分类和生存者偏差，不能宣称严格点时复刻。

## 已知陷阱

- **Sina prevclose缺失**: 仅最早~27条有，`_fetch_one`内部用前一行close推算
- **Sina无turnover**: proxy 模式不依赖历史换手率；strict 模式若缺少换手率/股本证据会 fail-closed
- **MiniRacer不线程安全**: 每个实例只能单线程使用。现已通过 `asyncio.to_thread()` 在线程池中创建和调用，既避免阻塞事件循环又保证线程安全
- **代理池衰减**: `scores.json` 中158个代理随时间衰减，实际可用约30-50个。质量最好的代理会被高频使用，score会下降
- **Windows事件循环**: `sina_loader.py`模块加载时设`WindowsSelectorEventLoopPolicy`
- **Windows GBK编码**: `__file__` 在中文路径下返回乱码。评估脚本等独立脚本应硬编码项目路径（`r"C:\Users\86186\Desktop\协方差矩阵开发"`），不可依赖 `os.path.dirname(__file__)`。库内代码不受影响。
- **行业哑变量共线性**: Country列(全1)标准化→全0
- **资产负债率>100%**: 34只股票资不抵债，对应行总资产/总负债为NaN
- **Numba cache**: `@njit(cache=True)`首次编译~1s/函数，后续从`__pycache__`秒加载。库目录首次运行需重编译
- **Growth/LiquidityProxy全NaN**: Growth需要5年可用财报，LiquidityProxy需要正成交额和收益率；两者全列无原始观测时会拒绝静默生成
- **非交易日期**: `update_price`先用单只探针检测，周末/假期自动跳过；但`end_date`传非交易日且缓存日期小于它时仍会触发探针检查(~18s，含代理测试~15s+单只拉取~1.5s)
- **性能诊断**: `covariance_engine/tests/diagnose_async.py` 测试6个维度（Session开销/并发吞吐/MiniRacer/基本面并行/请求分解/代理健康），用于排查异步性能问题
- **库vs开发目录**: 开发目录有Numba缓存，库目录(`E:\...libs\covariance_engine`)首次运行编译慢。修改代码后需同步两个目录
- **Monte Carlo OBA数值稳定性**: 独立调用 `oba_method="monte_carlo"` 可能产生较高条件数；生产管道对 MC 结果执行条件数上限处理。最近一次真实 proxy 管道的 F 条件数为 1714、Σ 条件数为 37867，均为 PSD
- **代码与缓存同步**: 主目录和安装库可同步代码，但 `data/` 下行情、归档和输出需要单独备份，不会随代码同步自动覆盖
