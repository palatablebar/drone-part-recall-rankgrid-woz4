# 架构与核心设计 · 植保无人机配件多路召回与空域禁飞适配联动（`drone_part_recall`）

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| `airframe_term_fetch` | 机身型号/桨叶/电调/喷头 BM25 文本召回与极端分值数值稳定归一 | `src/drone_part_recall/airframe_term_fetch/contracts.py` `src/drone_part_recall/airframe_term_fetch/bm25_scorer.py` `src/drone_part_recall/airframe_term_fetch/service.py` | `tests/test_airframe_term_fetch.py` |
| `compat_embed_fetch` | 配件机械接口与电压兼容性向量检索及 Welford 零方差防除零标准化 | `src/drone_part_recall/compat_embed_fetch/contracts.py` `src/drone_part_recall/compat_embed_fetch/vector_matcher.py` `src/drone_part_recall/compat_embed_fetch/service.py` | `tests/test_compat_embed_fetch.py` |
| `part_channel_merger` | 多路异构分数分位数/RRF 秩融合、尺度不变性保障、空集保护、零方差通道可靠性降权、品类覆盖截断与摘要缓存失效 | `src/drone_part_recall/part_channel_merger/contracts.py` `src/drone_part_recall/part_channel_merger/rank_calibrator.py` `src/drone_part_recall/part_channel_merger/coverage_ranker.py` `src/drone_part_recall/part_channel_merger/service.py` | `tests/test_part_channel_merger.py` `tests/test_category_coverage_terminal.py` |
| `airspace_mod_blocker` | 违规增程/超载改件与空域禁售规则优先级裁决及半开生效窗拦截 | `src/drone_part_recall/airspace_mod_blocker/contracts.py` `src/drone_part_recall/airspace_mod_blocker/ban_rule_engine.py` `src/drone_part_recall/airspace_mod_blocker/service.py` | `tests/test_airspace_mod_blocker.py` |
| `pilot_click_debias` | 飞手历史首屏曝光位置偏置 IPS 逆倾向加权纠偏、SNIPS 效用估计与品类覆盖终排/候补 | `src/drone_part_recall/pilot_click_debias/contracts.py` `src/drone_part_recall/pilot_click_debias/ips_estimator.py` `src/drone_part_recall/pilot_click_debias/service.py` | `tests/test_pilot_click_debias.py` `tests/test_category_coverage_terminal.py` |
| `firmware_gate_cache` | SQLite WAL 固件适配与禁售改件清单乐观锁升版及配置摘要缓存失效 | `src/drone_part_recall/firmware_gate_cache/contracts.py` `src/drone_part_recall/firmware_gate_cache/gate_repository.py` `src/drone_part_recall/firmware_gate_cache/service.py` | `tests/test_firmware_gate_cache.py` |
| `repair_recall_ledger` | 召回与禁改件拦截审计台账持久化、原子 JSON 报告导出与守恒核验 | `src/drone_part_recall/repair_recall_ledger/contracts.py` `src/drone_part_recall/repair_recall_ledger/audit_exporter.py` `src/drone_part_recall/repair_recall_ledger/service.py` | `tests/test_repair_recall_ledger.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 多条空域改件规则冲突与输入顺序敏感 | `src/drone_part_recall/airspace_mod_blocker/ban_rule_engine.py:79` | `tests/test_airspace_mod_blocker.py::TestAirspaceModBlocker::test_equal_priority_deny_overrides_allow_regardless_of_rule_order` |
| INV-02 | 临时禁飞与季节性改件限售生效时间窗边界与跨时区误差 | `src/drone_part_recall/airspace_mod_blocker/ban_rule_engine.py:29` | `tests/test_airspace_mod_blocker.py::TestAirspaceModBlocker::test_half_open_effective_window_exact_start_and_end_boundaries` |
| INV-03 | 固件适配与禁售清单并发更新覆盖（丢失更新） | `src/drone_part_recall/firmware_gate_cache/gate_repository.py:149` | `tests/test_firmware_gate_cache.py::TestFirmwareGateCache::test_optimistic_lock_commits_fresh_version_and_rejects_stale_writer` |
| INV-04 | 极端 BM25 分值与人工权重导致指数上溢/下溢及 `NaN` | `src/drone_part_recall/airframe_term_fetch/bm25_scorer.py:75` | `tests/test_airframe_term_fetch.py::TestAirframeTermFetch::test_extreme_positive_and_negative_scores_no_overflow_or_nan` |
| INV-05 | 同机型配件恒定参数导致零方差除零及大偏移方差灾难性抵消 | `src/drone_part_recall/compat_embed_fetch/vector_matcher.py:43` | `tests/test_compat_embed_fetch.py::TestCompatEmbedFetch::test_welford_avoids_catastrophic_cancellation_on_large_offset` |
| INV-06 | 异构召回通道量纲悬殊破坏融合排序（尺度敏感） | `src/drone_part_recall/part_channel_merger/rank_calibrator.py:19` | `tests/test_part_channel_merger.py::TestPartChannelMerger::test_positive_affine_rescaling_preserves_exact_fused_ranking` |
| INV-07 | 单通道或全通道无命中空集导致 `ValueError`/`ZeroDivisionError` | `src/drone_part_recall/part_channel_merger/rank_calibrator.py:70` | `tests/test_part_channel_merger.py::TestPartChannelMerger::test_both_channels_empty_degrades_safely_without_exception` |
| INV-08 | 固件策略与禁售改件清单升级后旧版召回缓存未失效 | `src/drone_part_recall/part_channel_merger/service.py:41` | `tests/test_part_channel_merger.py::TestPartChannelMerger::test_policy_digest_bump_invalidates_stale_merged_cache` |
| INV-09 | 同类配件集中命中使单品类占满终排前列，一次维修难以配齐 | `src/drone_part_recall/part_channel_merger/coverage_ranker.py` | `tests/test_category_coverage_terminal.py::TestTerminalRankingCoverage::test_terminal_front_page_is_not_occupied_by_one_category` |
| INV-10 | 兼容向量全维零方差时以满权重挤掉更可靠的文本召回 | `src/drone_part_recall/part_channel_merger/service.py` | `tests/test_category_coverage_terminal.py::TestTerminalRankingCoverage::test_zero_variance_compat_channel_does_not_outweigh_text_recall` |
| INV-11 | 上游目录品类更新后沿用旧覆盖与候补结果 | `src/drone_part_recall/part_channel_merger/service.py` | `tests/test_category_coverage_terminal.py::TestTerminalRankingCoverage::test_catalog_category_change_recomputes_coverage_without_stale_cache` |
