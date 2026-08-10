# CNE5D 代理市值与流动性设计

## 目标

在不获取历史换手率和历史股本的条件下，让 42 因子日频风险模型可运行，同时不隐藏代理假设。历史财务、行情、成交量和成交额继续使用现有缓存。

## 运行口径

生产默认使用 `proxy` 口径。保留 `strict` 口径用于未来获得历史股本后的严格时点计算，但本次不新增网络抓取。

### 代理历史市值

由当前可靠市值快照计算当前总股本：

`current_total_shares = current_total_market_cap / current_close`

上市后的历史代理市值为：

`proxy_market_cap[t] = historical_close[t] * current_total_shares`

不得向股票首个行情日期以前回填。市场收益、Size、NLSIZE、横截面标准化和 WLS 权重统一使用该代理市值。来源标记为 `current_share_proxy`。

### LiquidityProxy

不伪造历史换手率。每日 Amihud 非流动性定义为：

`illiq[t] = abs(return[t]) / amount[t]`

只使用当日可见、成交额为正的数据。分别计算最近 21、63、252 个交易日的有效观测中位数，转换为流动性方向：

`liquidity_horizon = -log(median(illiq) + epsilon)`

三个期限按 0.35、0.35、0.30 合成；缺少某个期限时对剩余权重归一化。随后按现有流程做市值加权标准化并对 Size 正交化。公开因子数仍为 42，第 42 列名称改为 `LiquidityProxy`，来源标记为 `amihud_amount_proxy`。

## 数据质量与元数据

- 代理模式不得把非有限暴露填 0。
- Growth 和 LiquidityProxy 继续使用行业×规模分组插补；全列无原始观测仍报错。
- 暴露归档指纹包含运行口径和因子名称，严格模式旧缓存不能被代理模式复用。
- 输出 `metadata.json` 记录 `data_mode=proxy`、`market_cap_source=current_share_proxy`、`liquidity_source=amihud_amount_proxy` 和 `point_in_time_grade=partial`。
- 质量表继续记录原始覆盖率和插补率。

## API 与兼容性

`compute_covariance(end_date)` 的五项返回值保持不变。默认生产入口使用代理模式，不新增必填参数。严格模式通过配置保留，不作为当前默认路径。

## 测试与验收

1. 代理市值测试证明当前股本按历史收盘价回推，且不会产生上市前记录。
2. LiquidityProxy 测试证明未来收益/成交额变化不影响过去暴露，并验证高价格冲击对应较低流动性暴露。
3. 无历史换手率的合成数据仍能生成完整 42 因子暴露。
4. 元数据和归档指纹准确记录代理来源。
5. 164 项既有测试和新增测试全部通过。
6. 在真实缓存上跑通六模块管道，再运行严格评估脚本；报告中明确模型为部分时点一致的代理口径。

## 已知限制

当前股本回推无法反映历史增发、回购和拆股，因此 Size、市场收益和 WLS 权重不是严格 point-in-time。LiquidityProxy 衡量成交额价格冲击，不等同于原 CNE5 换手率流动性。结果不得标记为严格复刻 CNE5。
