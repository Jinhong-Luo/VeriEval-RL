# Benchmark Branch 1: `feat/bench-gaia-swarm`

## 数据源说明（透明回退）
- 首选请求：`gaia-benchmark/GAIA`（当前服务器未配置 `HF_TOKEN`，该仓库 `gated=true`）。
- 实际回退：`hotpotqa/hotpot_qa`（`distractor/validation`，共 7405 条），免鉴权公开抽取 **8 道 2-hop 任务**（`{'comparison': 4, 'bridge': 4}`）。
- 未编造任何假题；后续配置 `HF_TOKEN` 并通过 GAIA 协议后可直接在 `dataset.py` 启用官方 GAIA。

## 零修改复用的核心模块
- `src/verieval_rl/eval/metrics.py`：`summarize_eval_results`（`Pass@1/Pass@2/Pass^1/Pass^2` + 首错分布）
- `src/verieval_rl/rl/graft.py`：`TrajectoryGraph.build(key_fn=...)`、`compute_advantages(mode="grpo"|"gigpo"|"graft")`
- `src/verieval_rl/rl/verl_masks.py`：`build_multiturn_rl_batch`、`verify_rl_gradient_isolation_with_verl`

## 实测结果摘要（`reports/gaia_swarm_eval.json`）
- **7 类校准矩阵**：`strict_3layer` 全部精准归因（`PLAN_DECOMPOSITION_ERR` / `WORKER_A_MISS` / `WORKER_B_MISS` / `AGGREGATION_ERROR` / `UNGROUNDED_ANSWER(-1.0)` / `CONFLICT_QUARANTINED(rl=false)`）；`naive_answer_only` 误放行无证据猜答并误罚冲突样本。
- **8 题 × 2 epochs Inspect AI Swarm 评测**：
  - `gold_swarm`: `pass@1=1.0`, `pass^2=1.0`
  - `noisy_worker_b`: `pass@1=0.6875`, `pass@2=1.0`, `pass^2=0.375`, 首错 `{'WORKER_B_MISS': 5}`
- **Swarm 步级信用分配（`Worker-A` 正确、`Worker-B` 失败）**：
  - `grpo`: `worker_a_false_punish_rate=1.0`, `WA=-1.0`, `WB=-1.0`
  - `graft_td`: `worker_a_false_punish_rate=0.0`, `WA=-0.0`, `WB=-2.0`
  - 防误合并反例：`naive_text` 节点数=2 vs `SwarmStateKey` 节点数=3（`BOTH_HIT=+1.0`, `WB_MISS=-1.0`）
- **`verl` 梯度隔离**：`obs_grad_max_abs=0.0`, `obs_perturbation_loss_delta=0.0`, `strictly_isolated=True`。

## 一键复现
```bash
git checkout feat/bench-gaia-swarm
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
.venv/bin/pytest -v
.venv/bin/python scripts/run_gaia_swarm_eval.py
```

## 局限性
- 因 `GAIA` gated 鉴权受限，本次运行在 `HotpotQA` 2-hop 子集与本地 `SwarmCorpusTools` 上完成；Swarm 为确定性/可控噪声脚本化 Worker（用于验证评测归因与步级信用机制，而非刷榜）。
