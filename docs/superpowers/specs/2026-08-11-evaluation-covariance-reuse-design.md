# 评估脚本协方差复用设计

## 目标

缩短 `evaluate_covariance.py` 的严格逐日评估耗时，同时保持所有预测矩阵和最终统计结果不变。

## 范围

- 保留 253 个逐日预测点，不改为抽样评估。
- 保留 daily exposure 与 terminal exposure 两套模型。
- 保留 `none`、`eigenvalue_flooring`、`monte_carlo` 三种 OBA。
- 保留 504 日风险历史、12 日 Bias 窗口、63 日平滑和 252 日长期诊断。
- Monte Carlo 保留 100 次模拟和固定随机种子。

## 设计

在 `factor_cov.py` 增加一个批量计算入口。它对一份因子收益只计算一次原始 NW-EWMA 协方差与 VRA 倍数，然后从同一个 VRA 后矩阵派生三种 OBA 结果。现有 `compute_factor_covariance()` 委托该入口计算单一方法，公共行为与返回值不变。

`evaluate_covariance.py` 每个模型、每个预测日调用一次批量入口，替代三次完整调用；同时每 10 个预测日输出完成数、耗时和 ETA。进度输出不进入结果文件。

Monte Carlo OBA 在主线程按原有随机数生成器和顺序预生成全部模拟收益，再用最多 4 个线程并行执行确定性的 NW-EWMA 重估。`_nw_cov_numba` 以 `nogil=True` 编译，使线程能够真正并行；`executor.map` 保持输入顺序，后续汇总顺序不变。`monte_carlo_oba` 提供默认值为 4 的 `n_workers` 可选参数，允许测试和受限环境显式使用单线程。

不对特质风险做近似或跨日复用，因为逐日扩展窗口会改变输入；本次不触碰该算法。

## 正确性约束

- 批量入口各方法结果必须与现有单方法入口逐元素一致。
- Monte Carlo 固定种子结果必须可重复。
- Monte Carlo 在 `n_workers=1` 与 `n_workers=4` 下必须逐元素一致。
- 评估日期、预测数组形状、组合定义及 Bias/MRAD 汇总口径不变。
- 先增加失败测试，再实施最小代码修改，最后运行相关测试和全量测试。

## 非目标

- 不减少模拟次数。
- 不改变 CNE5D 参数或风险模型公式。
- 不把 terminal exposure 比较改成可选项。

## 评估模式拆分

原严格脚本把日常回归、当前生产模型验收和旧模型对照合并，导致默认命令执行 506 次 Monte Carlo OBA。拆分为三个显式模式：

- `quick`（默认）：仅 daily exposure，风险每 20 日重估并在区间内沿用，三种 OBA；报告标记为诊断性、不可替代严格逐日结果。
- `strict`：仅 daily exposure，逐日重估，三种 OBA；这是当前生产模型的正式质量验收。
- `compare`：daily exposure 与 terminal exposure 两套模型，均每 20 日重估；用于暴露方案归因，不作为生产模型严格评级。

只有 `compare` 计算 terminal exposure 因子收益。报告必须记录 mode、stride、模型列表和完成状态，并分别写入不同文件，禁止相互覆盖。

`strict` 每完成 10 个预测日原子保存预测数组和输入指纹。再次运行时仅在 mode、日期、代码、收益输入、组合和方法指纹全部一致时续跑；不一致则拒绝旧断点并重新开始。成功写出最终报告后删除断点文件。
