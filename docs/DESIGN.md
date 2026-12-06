# 系统设计文档 · 植保无人机配件多路召回与空域禁飞适配联动（`drone_part_recall`）

## 1. 系统定位与架构概览

- 领域方向：`AI/ML - 搜索与推荐`
- 运行依赖：纯 Python 3.11 标准库（零第三方依赖）
- 核心业务对象：植保飞手维修检索词与机型固件禁售改件清单 → 多路校准适配配件召回集与空域禁改件拦截单
- **业务对象与输出**：对象：植保飞手维修检索词与机型固件禁售改件清单；结果：多路校准适配配件召回集与空域禁改件拦截单
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| `airframe_term_fetch` | 机身型号/桨叶/电调/喷头 BM25 文本召回与极端分值数值稳定归一 | 模块门面 `service.py` | `src/drone_part_recall/airframe_term_fetch/contracts.py`, `src/drone_part_recall/airframe_term_fetch/bm25_scorer.py`, `src/drone_part_recall/airframe_term_fetch/service.py` | `tests/test_airframe_term_fetch.py` |
| `compat_embed_fetch` | 配件机械接口与电压兼容性向量检索及 Welford 零方差防除零标准化 | 模块门面 `service.py` | `src/drone_part_recall/compat_embed_fetch/contracts.py`, `src/drone_part_recall/compat_embed_fetch/vector_matcher.py`, `src/drone_part_recall/compat_embed_fetch/service.py` | `tests/test_compat_embed_fetch.py` |
| `part_channel_merger` | 多路异构分数分位数/RRF 秩融合、尺度不变性保障、空集保护与摘要缓存失效 | 模块门面 `service.py` | `src/drone_part_recall/part_channel_merger/contracts.py`, `src/drone_part_recall/part_channel_merger/rank_calibrator.py`, `src/drone_part_recall/part_channel_merger/service.py` | `tests/test_part_channel_merger.py` |
| `airspace_mod_blocker` | 违规增程/超载改件与空域禁售规则优先级裁决及半开生效窗拦截 | 模块门面 `service.py` | `src/drone_part_recall/airspace_mod_blocker/contracts.py`, `src/drone_part_recall/airspace_mod_blocker/ban_rule_engine.py`, `src/drone_part_recall/airspace_mod_blocker/service.py` | `tests/test_airspace_mod_blocker.py` |
| `pilot_click_debias` | 飞手历史首屏曝光位置偏置 IPS 逆倾向加权纠偏与 SNIPS 效用估计 | 模块门面 `service.py` | `src/drone_part_recall/pilot_click_debias/contracts.py`, `src/drone_part_recall/pilot_click_debias/ips_estimator.py`, `src/drone_part_recall/pilot_click_debias/service.py` | `tests/test_pilot_click_debias.py` |
| `firmware_gate_cache` | SQLite WAL 固件适配与禁售改件清单乐观锁升版及配置摘要缓存失效 | 模块门面 `service.py` | `src/drone_part_recall/firmware_gate_cache/contracts.py`, `src/drone_part_recall/firmware_gate_cache/gate_repository.py`, `src/drone_part_recall/firmware_gate_cache/service.py` | `tests/test_firmware_gate_cache.py` |
| `repair_recall_ledger` | 召回与禁改件拦截审计台账持久化、原子 JSON 报告导出与守恒核验 | 模块门面 `service.py` | `src/drone_part_recall/repair_recall_ledger/contracts.py`, `src/drone_part_recall/repair_recall_ledger/audit_exporter.py`, `src/drone_part_recall/repair_recall_ledger/service.py` | `tests/test_repair_recall_ledger.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 规则优先级冲突仲裁 | 多条空域改件规则冲突与输入顺序敏感 | 统一按 `(-priority, ACTION_PRECEDENCE[DENY<WARN<ALLOW], -specificity, rule_id)` 排序裁决，同优先级强制 `DENY` 覆盖 `ALLOW`，输入顺序打乱结果严格不变 | `src/drone_part_recall/airspace_mod_blocker/ban_rule_engine.py:79` | `tests/test_airspace_mod_blocker.py::TestAirspaceModBlocker::test_equal_priority_deny_overrides_allow_regardless_of_rule_order` |
| 版本生效时间窗重叠控制 | 临时禁飞与季节性改件限售生效时间窗边界与跨时区误差 | 将查询时刻与规则起止时间统一转为 UTC aware `datetime`，严格按半开区间 `[effective_from, effective_until)` 判定（含起点、不含终点） | `src/drone_part_recall/airspace_mod_blocker/ban_rule_engine.py:29` | `tests/test_airspace_mod_blocker.py::TestAirspaceModBlocker::test_half_open_effective_window_exact_start_and_end_boundaries` |
| 并发更新乐观锁冲突拦截 | 固件适配与禁售清单并发更新覆盖（丢失更新） | 在 SQLite WAL `BEGIN IMMEDIATE` 事务中执行 `UPDATE ... SET version = version + 1 WHERE policy_key = ? AND version = ?`，影响行数为 0 时抛出 `FirmwareGateVersionConflictError` | `src/drone_part_recall/firmware_gate_cache/gate_repository.py:149` | `tests/test_firmware_gate_cache.py::TestFirmwareGateCache::test_optimistic_lock_commits_fresh_version_and_rejects_stale_writer` |
| 极端得分数值溢出稳定性 | 极端 BM25 分值与人工权重导致指数上溢/下溢及 `NaN` | 先清洗 `NaN`/`±Inf` 并限幅，再以平移最大值的 log-sum-exp softmax 及分段安全 sigmoid 归一化，保证 `±5000` 极端分值下不抛 `OverflowError` 且概率和为 1 | `src/drone_part_recall/airframe_term_fetch/bm25_scorer.py:75` | `tests/test_airframe_term_fetch.py::TestAirframeTermFetch::test_extreme_positive_and_negative_scores_no_overflow_or_nan` |
| 单趟方差归约与零方差保护 | 同机型配件恒定参数导致零方差除零及大偏移方差灾难性抵消 | 使用 Welford 单遍在线算法估计均值与方差；方差低于阈值时屏蔽该维输出 `0.0` 并记录 `zero_variance_dims`，余弦相似度对零范数向量安全返回 `0.0` | `src/drone_part_recall/compat_embed_fetch/vector_matcher.py:43` | `tests/test_compat_embed_fetch.py::TestCompatEmbedFetch::test_welford_avoids_catastrophic_cancellation_on_large_offset` |
| 空集与零正样本安全评测 | 异构召回通道量纲悬殊破坏融合排序（尺度敏感） | 对各通道独立计算并列感知中点经验分位数与 RRF 倒数秩分数，对任意正仿射变换 `alpha * s + beta (alpha > 0)` 保持融合分数与排序严格不变 | `src/drone_part_recall/part_channel_merger/rank_calibrator.py:19` | `tests/test_part_channel_merger.py::TestPartChannelMerger::test_positive_affine_rescaling_preserves_exact_fused_ranking` |
| 多路异构分数融合与位置纠偏 | 单通道或全通道无命中空集导致 `ValueError`/`ZeroDivisionError` | 显式处理单通道空集（降级 `single_channel_fallback`）与全空召回集（返回 `empty_recall` 与空列表），并剔除非有限分数 | `src/drone_part_recall/part_channel_merger/rank_calibrator.py:70` | `tests/test_part_channel_merger.py::TestPartChannelMerger::test_both_channels_empty_degrades_safely_without_exception` |
| 版本与参数变更缓存自动失效 | 固件策略与禁售改件清单升级后旧版召回缓存未失效 | 以规范化 SHA-256 `config_digest` 与 `policy_version` 共同构成缓存键，并在 M6 升版回调中立即驱逐 M3 旧版缓存条目 | `src/drone_part_recall/part_channel_merger/service.py:41` | `tests/test_part_channel_merger.py::TestPartChannelMerger::test_policy_digest_bump_invalidates_stale_merged_cache` |
| 品类集中命中导致终排退化 | 同类配件（如多款电调/桨叶）占满前页，飞手一次维修难以配齐品类 | M3 融合截断与 M5 终排共用品类覆盖规划器：首位保留最相关单件，前页单类占比受 `max_category_share` 约束，命中的请求品类各保底一席，被挤出件以 `is_alternate=true` 候补返回且候选总数守恒 | `src/drone_part_recall/part_channel_merger/coverage_ranker.py` | `tests/test_category_coverage_terminal.py::TestTerminalRankingCoverage::test_terminal_front_page_is_not_occupied_by_one_category` |
| 全维零方差兼容通道满权重挤占文本召回 | 同机型配件全部机电参数恒定，兼容向量通道分值完全无区分度，满权重会压过可靠的 BM25 文本召回 | 依据 M2 `feature_stats` 全维 `zero_variance_masked` 判定通道退化，按 `degenerate_channel_reliability` 缩放融合权重（不清零），并将实际权重暴露于 `merged_recall.channel_reliability` | `src/drone_part_recall/part_channel_merger/service.py` | `tests/test_category_coverage_terminal.py::TestTerminalRankingCoverage::test_zero_variance_compat_channel_does_not_outweigh_text_recall` |
| 上游目录品类更新后沿用旧覆盖结果 | 目录调整配件 `category` 后，旧缓存与旧覆盖/候补仍被复用 | M3 查询指纹纳入每个候选的品类与请求品类集合，目录品类一变即缓存失效；M5 每轮基于当前目录重新计算 `category_coverage` / `displaced_alternates` | `src/drone_part_recall/part_channel_merger/service.py` | `tests/test_category_coverage_terminal.py::TestTerminalRankingCoverage::test_catalog_category_change_recomputes_coverage_without_stale_cache` |

## 4. 核心不变式与一致性约束

- **版本与缓存一致性**：每次策略、词典、特征契约或权限配置发生发布或回滚，均生成确定性配置指纹并同步失效关联子系统缓存。
- **并发写原子性**：所有状态切换均在 SQLite WAL 事务内执行版本校验与原子落盘，过期提交直接拒绝并保留错误码。
- **数值与边界稳定性**：概率归一化、方差归约与空集指标计算均经过极端值保护，确保无 `NaN` / `Inf` 或除零异常。

## 5. 运行边界与非目标范围

- 本系统定位为单机离线自足的检索/推荐核心引擎（CLI + 标准库 HTTP 服务），不依赖外部消息队列、分布式向量库或第三方 Python 运行时包。
- 持久化状态默认写入本地 SQLite WAL 数据库与原子 JSON 快照文件；容器部署支持纯标准库跨架构（`arm64` / `amd64`）无网运行。
