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

- **新浪K线与收益率**: `{code}.replace(".", "")` 后拼接URL，返回全历史K线。`prevclose`只在最早~27条有，`_fetch_one`内部用前一行未复权close推算普通日收益。2026-08-11已删除旧的稀疏异常检测、审计表、自动前复权抓取和代理测试链路；生产运行不会再下载新浪前复权历史
- **历史修正保留**: 先前已经物化到`price_history.parquet`和原始行情缓存的正确历史收益保持不变，不回滚为修复前数据。新增行情不再自动识别或修正除权偏差
- **收益率质量门**: 最近504日单日有效收益覆盖率低于90%告警、低于80%拒绝生成；最新行情行覆盖率低于前20日正常水平中位数的90%也拒绝生成。该门槛控制总体覆盖率，不等价于“存在任意unresolved候选就停机”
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
| 特质波动率半衰期 | 21天 |
| 特质NW滞后/半衰期 | 5天 / 252天 |
| Bayesian Shrinkage q | 0.25 |
| OBA | Monte Carlo (100 simulations) |
| 半方差窗口 | 126天 |

特质波动率半衰期的生产值已于2026-08-11从84天调整为21天。该调整只改变特质风险EWMA及由此生成的σ和Σ；因子波动率半衰期仍为84天，特质NW、shrinkage和VRA参数不变。切换后的完整评估尚未生成，旧84天评估结果必须明确标注旧口径。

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

# 测试（当前211个）
python -m pytest covariance_engine/tests/ -v                     # 全量
python -m pytest covariance_engine/tests/test_exposure.py -v     # 62个暴露测试
python -m pytest covariance_engine/tests/test_factor_cov.py -v   # 因子协方差
python -m pytest covariance_engine/tests/test_data_loader.py -v  # 数据加载
python -m pytest covariance_engine/tests/ -q                     # 精简输出

# 模型评估（默认quick约478.7s；strict必须显式指定）
python covariance_engine/tests/evaluate_covariance.py                # quick：20日步长，单模型
python covariance_engine/tests/evaluate_covariance.py --mode strict  # strict：逐日，单模型，10日断点
python covariance_engine/tests/evaluate_covariance.py --mode compare # compare：20日步长，新旧模型

# 调度
python -m covariance_engine.scheduler         # APScheduler每日
python -m covariance_engine.scheduler --now   # 立即跑
```

## 模型评估

`evaluate_covariance.py` 实现了 CNE5白皮书第5章的滚动偏误检验：

```
加载缓存 → Module 2 暴露 → Module 3 全历史WLS因子收益
→ 按所选模式滚动估计协方差（调用库 compute_factor_covariance/compute_specific_risk）
→ 1天外预测 vs 实际 → 12日 Bias Statistic → 63日 trailing mean → Mean B / P5 / P95 / MRAD
```

纯调用库函数，不手写 EWMA 循环。默认`quick`只评估daily exposure，风险每20日重估并在区间内沿用；最新真实缓存运行478.7秒。`strict`只评估当前daily exposure并逐日重估，4线程Monte Carlo保持固定随机样本和汇总顺序，每10日原子保存断点；按quick分段耗时推算当前缓存约56分钟。`compare`以20日步长比较daily/terminal exposure。三种模式分别写入独立JSON，quick/compare不得冒充严格逐日结果。另输出未平滑的252日长期诊断，不能与CNE5D白皮书日频结果直接比较。

### Quick基准结果（2023-06→2026-07，253个1日外预测，daily exposure，MC OBA，20日风险步长）

| 测试项 | Mean Bias | MRAD | P5 | P95 |
|--------|-----------|------|-----|------|
| 因子协方差 | 1.060 | 0.284 | 0.618 | 1.656 |
| 特质风险 | 0.966 | 0.430 | 0.368 | 2.058 |
| 固定权重组合 | 0.990 | 0.207 | 0.641 | 1.414 |

固定事前组合的缺失个股收益按0处理。Mean Bias >1 表示模型低估风险，<1 表示模型高估风险。当前12日结果不支持“因子风险对regime切换明显过慢”的结论；特质风险平均尺度接近1，但横截面离散度偏大。proxy模式仍存在当前股本回推、当前行业分类和生存者偏差，不能宣称严格点时复刻。

### 收益率修复前后同口径绩效

以下比较使用相同样本（2023-06-15至2026-07-30、253个1日外预测）、相同daily exposure、相同20日风险重估步长、相同12日Bias Statistic + 63日平滑，并统一使用无OBA结果。修复前为`MODEL_VERSION=2026.08.10.1`（归档`v2_2e96189e50d7ea05`），修复后为`MODEL_VERSION=2026.08.10.2`（归档`v2_f572c22f15a3baae`）。不能拿修复前无OBA直接和修复后MC OBA比较。

| 测试项 | 修复前 Mean Bias | 修复后 Mean Bias | 修复前 MRAD | 修复后 MRAD | MRAD变化 |
|--------|------------------|------------------|------------|------------|----------|
| 因子协方差（无OBA） | 1.041 | 1.063 | 0.279 | 0.285 | +2.07% |
| 特质风险 | 0.937 | 0.966 | 0.410 | 0.430 | +4.99% |
| 固定权重组合（无OBA） | 0.982 | 0.992 | 0.203 | 0.207 | +1.68% |

结果不是“全面变好”或“全面变差”：特质风险和组合的Mean Bias更接近1，说明整体风险尺度校准改善；因子Mean Bias从1.041升至1.063，尺度校准略微变差。三项MRAD均小幅上升，说明12日窗口下的截面/时序离散度变差，其中最明显的是特质风险（约+5%）。收益率修复的首要目标是删除除权伪收益、恢复数据真实性，不能因为某个汇总MRAD短期变差就回退正确数据；同时也不能把Mean Bias接近1解读为整体绩效全面提升。当前修复后MC OBA结果仍以本节前一张Quick基准表为准。

### 2026-08-10特质风险与历史收益诊断

完整记录：[`docs/diagnostics/2026-08-10-specific-risk-and-return-data-diagnosis.md`](docs/diagnostics/2026-08-10-specific-risk-and-return-data-diagnosis.md)。后续修改相关代码前必须先阅读该报告，尤其注意区分“确认bug”“离线诊断替代”和“尚未上线的参数建议”。

关键结论：

- 特质风险逐层归因表明，NW近零因子集中在短历史/高缺失股票，Bayesian shrinkage修复了绝大多数极端值；NW、shrinkage分组、q和VRA都不是当前MRAD约0.410的主要来源。
- 完整生产链条的离线特质风险MRAD：21日半衰期0.3681、42日0.3908、84日0.4096。21日在年度、市值、上市年限和31个当前行业分组中均未恶化，但单股风险估计变化更大；生产参数随后于2026-08-11调整为21日。
- 新浪`preclose`回填曾存在未复权除权bug。要求异常前至少60个有效观测后，初始诊断发现855条低于-21%的收益，分布在657只股票、213日；同一条件下没有高于+21%的记录，且低于-25%的695条记录日内变化全部在±20%内。
- 历史修复曾通过新浪前复权K线完成：4,120条验证记录对应的修正数据已物化到`price_history.parquet`及原始行情缓存；旧审计表和前复权分片已于2026-08-11移出活动数据目录。比亚迪2025-07-29仍保留修正后的约+0.3662%收益。
- 诊断性地用`close/open-1`替换855条疑似记录后，84日特质MRAD从0.4096降至0.4047，21日从0.3681降至0.3628；无OBA因子MRAD从0.2791降至0.2627。`close/open-1`只用于离线归因，遗漏隔夜收益，严禁直接作为生产复权方案。
- 后续新增行情沿用“原始收益→稀疏异常检测→新浪前复权验证→审计缓存→覆盖率质量门”流程。当前优先遗留项是让前复权分股票缓存校验所需截止日期；在此修复前，不能宣称未来新增除权异常已经完全自动闭环。
- 5,076只股票等权组合的特质方差占比约0.0737%，但单股特质方差占比均值约60.18%。组合层面的约0.1%主要来自`1/N`分散，不是单股特质风险被算得过小。

## 已知陷阱

- **新增行情不做自动复权修正**: 旧的稀疏异常检测和新浪前复权验证链路已删除。新增行情继续按未复权相邻收盘价计算收益，因此除权日可能产生偏差；覆盖率质量门不会识别这种数值定义错误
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

## 2026-08-11本轮修改复盘与防错规则

以下规则来自本轮实际出现的问题。后续处理数据修复、模型重建和绩效评估时必须执行，不能依赖对话记忆或临时判断。

1. **先检查已有实现和数据源能力，再引入新数据源**：本轮曾优先尝试AKShare/东方财富补历史收益，受到接口访问和限速影响，也一度忽略新浪代码已经具备前复权K线入口。以后先检查现有loader、缓存和原始响应，用1只已知除权股票完成端到端探针，再决定是否增加外部依赖。代理池只能解决网络出口和并发可用性，不能解决接口本身缺字段、服务端限流或数据定义不匹配。
2. **不得用大规模抓取代替问题定位**：历史异常是稀疏点修复，不应先重抓全市场全部历史。固定顺序为：本地缓存核查→统计候选数量和股票数→单只确认→小批量试跑→估算总时长→按待验证股票并发抓取。BaoStock有低日限额，不作为本项目批量历史补全的默认来源。
3. **所有长任务启动前必须给出可验证的进度模型**：开始前记录总任务数、已完成、成功、失败、未处理和预计耗时；运行中至少每500只股票或每10个评估日输出进度与ETA。任务超过10分钟必须支持断点续跑或原子分片，不能只报告“仍在运行”。用户询问进度时必须从进程输出、分片文件数或断点内容读取真实数字，不能凭估计回答。
4. **缓存有效必须同时满足结构、版本、输入指纹和日期覆盖**：任何时间序列缓存都必须校验所需截止日期；算法或数据清洗变化必须评估是否提升`MODEL_VERSION`，评估前必须核对归档`manifest.json`确实匹配当前版本，不能仅凭目录日期或文件数量选择归档。
5. **历史修正资产已退出生产路径**：旧`return_corrections.parquet`和新浪前复权分片只保存在备份目录用于追溯，不再作为生产输入。已物化的正确行情不得用安装库旧缓存覆盖。
6. **先跑现有测试和评估入口，不重新发明测试管道**：本轮已有`evaluate_covariance.py`可复用，后续应先阅读其调用链、模式和产物，再修改或新增脚本。评估代码必须调用库的风险估计函数；若性能不足，先剖析重复计算并复用同一预测日的协方差中间结果，不能为了“严格”而无界增加重复计算。
7. **严格评估不能直接全量盲跑**：先运行quick建立基线和单位任务耗时，再用少量日期验证strict的正确性、确定性、内存和断点恢复，之后才启动全量。当前quick是20日风险重估步长，strict是逐日重估；两者均可输出每日1日外预测，但计算成本与口径不同。未经完整strict产物验证，不得把耗时推算或部分断点称为最终严格结果。
8. **绩效比较必须从结果文件读取元数据并逐项锁定口径**：本轮曾错误地把差异解释为“调整前不是20日评估”，但修复前后实际都是20日风险重估。以后比较前必须核对样本起止、预测日数量、exposure模式、风险重估步长、Bias窗口、平滑窗口、OBA方法、组合集合和缺失收益处理；任一项不同就不能直接归因。禁止把无OBA与MC OBA、252日长期诊断与CNE5D 12日结果混比。
9. **数据正确性和汇总绩效必须分开评价**：修正除权伪收益是确认的数据bug，不能因MRAD短期上升而回退；同时也不能因为Mean Bias更接近1就宣称模型全面改善。报告必须分别写数据正确性、Mean Bias尺度校准、MRAD离散度、P5/P95尾部和矩阵PSD/条件数，并明确哪些变化可归因、哪些只是相关。
10. **不要在证据不足时调参掩盖数据问题**：21/42/84日半衰期、NW上界、shrinkage分组和VRA调整必须在清洁数据、同口径评估后决定。已确认计算bug先修，数据代理误差单独披露，参数优化最后进行；诊断候选不得直接写成生产配置。
11. **开发目录、安装库和数据资产分开验收**：代码同步到`E:\projcet_test\pythonProject\libs\covariance_engine`后，必须分别核对关键文件哈希或内容、运行目标目录测试，并检查实际import路径。行情缓存、暴露归档和输出矩阵不会随代码自动同步，必须单独列出是否已备份、重建和复制，不能笼统称为“全部同步”。
12. **文档必须随最终实现收口**：本轮设计文档一度仍写AKShare/东方财富，而生产最终改用新浪前复权；AGENTS.md也曾保留“除权问题尚未修复”的过时描述。每次方案改变后都要搜索README、CLAUDE、AGENTS、设计文档和测试注释中的旧数据源、旧版本、旧耗时与旧绩效；历史设计可保留，但必须标注已被什么实现取代。
