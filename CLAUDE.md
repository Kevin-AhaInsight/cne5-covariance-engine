# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

自建CNE5D风格日频协方差矩阵系统，用于私募量化实盘交易。基于Barra CNE5方法论，数据源为baostock（免费），目标输出每日股票级协方差矩阵供组合优化/风险归因使用。

完整设计文档：`docs/specs/2026-06-25-covariance-matrix-design.md`

参考材料：`CNE5参考资料/` — CNE5白皮书（Empirical Notes）和Datasheet

## Tech Stack

- **Language:** Python 3.11+（不可用python3别名，使用`python`）
- **数值计算:** NumPy + SciPy + Numba（JIT编译热点循环）
- **数据处理:** Polars（比Pandas快5-10倍）
- **存储:** Parquet（矩阵数据）+ SQLite（元数据）
- **调度:** APScheduler
- **数据源:** baostock

## Architecture: 六模块管道

```
Module 1: data_loader.py  →  baostock拉取 → price_df, fundamental_df, industry_df (Parquet)
Module 2: exposure.py      →  因子暴露计算 → exposure_df (N × 42)
Module 3: factor_return.py →  WLS横截面回归 → factor_return_df (T×42), specific_return_df (T×N)
Module 4: factor_cov.py    →  两遍NW-EWMA + VRA + OBA → factor_cov_df (42×42)
Module 5: specific_risk.py →  EWMA + NW + Bayesian Shrinkage + VRA → specific_risk_df (N×1)
Module 6: cov_engine.py    →  Σ = X·F·Xᵀ + diag(σ²) → 对外API
```

因子数量：K = 1(国家) + 31(申万一级行业) + 10(简化风格) = 42

## 关键设计决策

- **行业分类：** 申万一级31行业替代GICS（baostock无GICS）
- **因子简化：** Earnings Yield去掉EPFWD（0.68→0），Growth去掉EGRLF/EGRSF（0.29→0），权重重新分配
- **OBA：** 初版用特征值地板+Ledoit-Wolf替代完整Monte Carlo
- **VRA：** 标量乘数m_t乘以整个协方差矩阵（非逐因子调整）
- **NW+EWMA：** 联合估计（非两步分离），做两遍（短半衰期提取波动率，长半衰期提取相关性）

## CNE5标准参数

| 参数 | 值 |
|------|-----|
| 因子波动率半衰期 | 84天 |
| NW波动率滞后期 | 5天 |
| 因子相关性半衰期 | 504天 |
| NW相关性滞后期 | 2天 |
| VRA半衰期 | 42天 |
| 特质波动率半衰期 | 84天 |
| 特质NW滞后/半衰期 | 5天 / 252天 |
| Bayesian Shrinkage q | 0.25 |

## 项目约定

- 模块间通过Parquet文件/DataFrame传递数据，不通过数据库
- 每个模块可独立运行和测试
- 历史数据至少756天（504天相关性窗口 + 252天Beta窗口）
- 收盘后APScheduler触发，计算结果存Parquet，第二天策略直接load
- 对外接口：`CovEngine(date).get_stock_cov()` 返回numpy数组

## Commands

```bash
# 运行全流程
python -m covariance_engine.scheduler

# 运行单个模块
python -m covariance_engine.data_loader --date 2024-06-24
python -m covariance_engine.exposure --date 2024-06-24

# 运行测试
python -m pytest tests/ -v
python -m pytest tests/test_factor_cov.py -v

# 依赖安装
python -m pip install numpy scipy numba polars pyarrow baostock apscheduler pyyaml
```
