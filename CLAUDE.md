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

# CNE5D质量评估（默认quick；strict必须显式指定）
python covariance_engine/tests/evaluate_covariance.py
python covariance_engine/tests/evaluate_covariance.py --mode strict
python covariance_engine/tests/evaluate_covariance.py --mode compare
```

当前测试套件为 231 项。主目录最近一次完整运行结果为 `231 passed`；暴露
测试的退化合成列可能产生 NumPy warning，但不代表管道失败。

首次在 5,121 只股票缓存上建立 757 日 proxy 暴露归档并跑完整管道，实测约
849 秒；后续耗时取决于需要重建的日期数量。代码同步不等于行情和输出缓存同步，
`data/` 应单独备份管理。

## 质量基准

主评估按 CNE5D 使用 12 个交易日 Bias Statistic，并对统计序列做 63 日 trailing
mean；另保留未平滑的 252 日长期校准诊断，二者不得混用。固定事前组合遇到个股
缺失收益时按 0 处理，不按当日可用股票重归一化。

默认`quick`使用daily exposure、20日风险重估步长和三种OBA；下表是生产参数切换到
21日特质风险半衰期之前的84日基准，最新253日真实缓存运行耗时478.7秒。MC OBA结果为：

| 项目 | Mean Bias | MRAD | P5 | P95 |
|---|---:|---:|---:|---:|
| 因子协方差 | 1.060 | 0.284 | 0.618 | 1.656 |
| 特质风险 | 0.966 | 0.430 | 0.368 | 2.058 |
| 固定权重组合 | 0.990 | 0.207 | 0.641 | 1.414 |

`strict`只跑当前daily-exposure模型并逐日重估，4线程MC逐元素保持一致，每10日保存
断点；按实测分段推算当前缓存约56分钟。`compare`以20日步长比较新旧暴露。quick和
compare结果不得当作严格逐日评级。最近一次真实 proxy 管道输出：暴露 `5076×42`，F 条件数
`1714`、股票协方差条件数 `37867`，均为 PSD。单只股票特质方差占比均值约
`60.2%`，等权 5,076 股票组合为 `0.074%`，后者低是分散化结果，不是特质风险消失。

## 开发注意事项

- 使用 Windows 的 `python`，不要假设存在 `python3`。
- 中文路径下独立脚本不要依赖乱码的 `__file__` 推导项目根目录；需要时使用明确路径。
- Numba `cache=True` 在安装库首次运行会重新编译，不能把首次编译耗时当成日常耗时。
- `monte_carlo` OBA 可能产生较高条件数；生产管道保留条件数上限处理。
- 旧的稀疏除权异常检测、修正审计、前复权历史下载和额外代理测试已于2026-08-11删除。历史正确收益保留在行情缓存中；新增行情不再自动修正除权偏差，收益覆盖率质量门仍为纯本地检查。
- 修改开发目录后，同步到 `E:\projcet_test\pythonProject\libs\covariance_engine` 前，
  先备份两个目标，并用 SHA-256 核对核心文件。
