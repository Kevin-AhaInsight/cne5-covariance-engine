# CLAUDE.md

本项目是面向中国 A 股的 CNE5D 风格日频协方差矩阵库，当前版本为
`0.3.0`。生产默认使用明确标注的 `proxy` 数据模式，不宣称严格复刻
CNE5；`strict` 模式保留给未来获得完整历史股本/换手率证据时使用。

## 项目结构

六模块管道：

```text
Module 1  data_loader + sina_loader + fundamental_loader → Parquet
Module 2  exposure/exposure_history → N×42 因子暴露
Module 3  factor_return → 每日 WLS 因子收益与特质收益
Module 4  factor_cov → NW-EWMA×2 + VRA + Monte Carlo OBA
Module 5  specific_risk → EWMA + NW + Bayesian Shrinkage + VRA
Module 6  pipeline → Σ = X·F·Xᵀ + diag(σ²)
          semi_vol → 126 日上行/下行半方差
```

因子数固定为 42：1 个 Country、31 个申万一级行业、10 个风格因子。
第 42 个风格因子名为 `LiquidityProxy`。

主要入口：

```python
from covariance_engine import compute_covariance
Sigma, X, F, sigma, codes = compute_covariance("2026-07-25")
```

五项返回值契约保持不变；`get_latest()` 和 `get_latest_semi_vol()` 从包目录
的 `data/output/` 读取最近结果。

## 数据模式

配置文件为 `covariance_engine/config.yaml`，默认：

```yaml
data:
  mode: "proxy"
```

代理模式不依赖历史换手率或历史股本：

- `current_share_proxy`：用当前快照的
  `total_market_cap / close` 推算当前总股本，再乘历史收盘价得到代理市值。
- `amihud_amount_proxy`：用 `abs(return) / amount` 的 21/63/252 日滚动中位数，
  权重为 0.35/0.35/0.30，严格不使用未来数据。
- 输出 `metadata.json` 必须记录 `data_mode`、
  `market_cap_source`、`liquidity_source` 和 `point_in_time_grade`。

代理市值不能反映历史增发、回购、拆股等股本变化；LiquidityProxy 也不等同于
CNE5 原始换手率流动性。因此代理模式的点时性等级为 `partial`。缺失快照不会
使用全市场中位数偷偷伪造股本；strict 模式证据不足时必须 fail-closed。

## 数据源与缓存

- 新浪 K 线与本地缓存：价格、收益率、成交量、成交额。
- AKShare：申万行业和年度财务数据。
- Parquet：`data/raw/`、`data/reference/`、版本化的
  `data/exposure_history/`。
- NPY：`data/output/` 的暴露、因子协方差、特质风险、股票协方差和半方差。
- SQLite：`data/cov_engine.db` 的运行日志和参数快照。

proxy 模式不应为了历史换手率重新调用 Baostock。网络抓取前先做单只探针，
周末/节假日应跳过全量拉取；基本面接口要保持低并发，避免东方财富限速。

## 常用命令

```powershell
# 安装库
cd E:\projcet_test\pythonProject\libs\covariance_engine
python -m pip install -e ".[dev]"

# 管道
python run_pipeline.py 2026-07-25
python -m covariance_engine --date 2026-07-25
python covariance_engine/tests/run_cached.py

# 测试
python -m pytest covariance_engine/tests/ -q
python -m pytest covariance_engine/tests/test_exposure.py -v
python -m pytest covariance_engine/tests/test_factor_cov.py -v
python -m pytest covariance_engine/tests/test_data_loader.py -v

# 原有 CNE5 风格质量基准（只读缓存）
python covariance_engine/tests/evaluate_covariance.py
```

当前测试套件为 175 项。主目录最近一次完整运行结果为 `175 passed`；暴露
测试的退化合成列可能产生 NumPy warning，但不代表管道失败。

首次在 5,121 只股票缓存上建立 757 日 proxy 暴露归档并跑完整管道，实测约
849 秒；后续耗时取决于需要重建的日期数量。代码同步不等于行情和输出缓存同步，
`data/` 应单独备份管理。

## 质量基准

原有 CNE5 风格基准覆盖 752 个测试日，每 20 个交易日重估一次因子协方差。
当前环境实测约 576 秒：

| 项目 | Mean Bias | MRAD | P5 | P95 |
|---|---:|---:|---:|---:|
| 因子协方差（MC OBA） | 0.820 | 0.277 | 0.512 | 1.246 |
| 特质风险 | 1.145 | 0.467 | 0.482 | 1.906 |

该旧基准脚本使用 turnover-implied 市值和终点暴露，不能作为 proxy 模式的
严格验证。CNE5 参考值为因子 Mean Bias/MRAD `1.07/0.234`、特质风险
`0.98/0.252`，历史区间不同，不能直接视为同口径复制结果。

最近一次真实 proxy 管道输出：暴露 `5076×42`，因子协方差 PSD 且条件数
`3942`，股票协方差 PSD 且条件数 `38952`。

## 开发注意事项

- 使用 Windows 的 `python`，不要假设存在 `python3`。
- 中文路径下独立脚本不要依赖乱码的 `__file__` 推导项目根目录；需要时使用明确路径。
- Numba `cache=True` 在安装库首次运行会重新编译，不能把首次编译耗时当成日常耗时。
- `monte_carlo` OBA 可能产生较高条件数；生产管道保留条件数上限处理。
- 修改开发目录后，同步到 `E:\projcet_test\pythonProject\libs\covariance_engine` 前，
  先备份两个目标，并用 SHA-256 核对核心文件。
