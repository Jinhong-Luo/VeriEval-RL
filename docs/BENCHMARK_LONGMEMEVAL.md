# Benchmark Branch 3: `feat/bench-longmemeval`

## 数据源说明
- 直接使用官方免鉴权公开数据集 **`xiaowu0162/longmemeval-cleaned`**（`longmemeval_oracle.json`，共 500 条），抽取 **15 道真实样本**（`{'knowledge-update': 5, 'temporal-reasoning': 5, 'abstention': 5}`）。

## 零修改复用的核心模块
- `src/verieval_rl/eval/metrics.py`：`summarize_eval_results`
- `src/verieval_rl/rl/graft.py`：`TrajectoryGraph.build(key_fn=...)`、`compute_advantages`
- `src/verieval_rl/rl/verl_masks.py`：`build_multiturn_rl_batch`、`verify_rl_gradient_isolation_with_verl`

## 实测结果摘要（`reports/longmemeval_eval.json`）
- **6 类校准矩阵**：严格区分 `STALE_MEMORY_HALLUCINATION(-1.0)`、`MEMORY_RETRIEVAL_MISS(0.0)`、`TEMPORAL_ORDER_ERROR(0.0)`、`ABSTENTION_FAILURE(-1.0)` 与 `CONFLICT_QUARANTINED(rl=false)`。
- **15 题 × 2 epochs Inspect AI 记忆对照评测**：
  - `naive_flat_memory`（无时态覆写基线）：`pass@1=0.0`, `pass^2=0.0`, 首错 `{'ABSTENTION_FAILURE': 10, 'STALE_MEMORY_HALLUCINATION': 10, 'TEMPORAL_ORDER_ERROR': 10}`
  - `versioned_temporal_memory`（时间戳版本覆写记忆）：`pass@1=1.0`, `pass^2=1.0`
- **GRAFT 步级信用与防误合并**：`graft_td` 下更新检索优势 `1.4142` vs 陈旧检索 `-1.4142`；相似查询文本但版本集合哈希不同的反例中，`naive_text` 误合并成 2 节点，`MemoryStateKey` 保持 3 个独立节点（`fresh_v2=+1.0`, `stale_v1=-1.0`）。
- **`verl` 梯度隔离**：`obs_grad_max_abs=0.0`, `obs_perturbation_loss_delta=0.0`。

## 一键复现
```bash
git checkout feat/bench-longmemeval
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
.venv/bin/pytest -v
.venv/bin/python scripts/run_longmemeval_eval.py
```

## 局限性
- 使用 `longmemeval_oracle.json`（聚焦目标会话版本覆写与时态归因，而非百万 token 大海捞针全库索引 `longmemeval_m_cleaned.json`）。
