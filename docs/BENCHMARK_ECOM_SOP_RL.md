# Benchmark Branch 4: `feat/bench-ecom-sop-rl` (E-Commerce Multi-Turn SOP RL)

## 数据源说明
- 直接使用官方免鉴权公开数据集 **`Zekunli/SOPBench`**（`SOPBench.json`，SHA-256 `6646d3d6d7ab7a94995190f3a8a67f01af023578cf3dab231318ec4e8bf397ad`，总计 903 题，其中 `online_market` 电商场景共 187 题）。
- 覆盖全部 6 类核心电商状态变更目标，按目标均衡抽取 **18 道真实任务**（`exchange_product`: 3、`return_order`: 3、`use_coupon`: 3、`cancel_order`: 3、`place_order`: 3、`add_review`: 3），保留每题原始 `initial_database`、`constraints` 及官方有向 SOP 动作图 `directed_action_graph`（含合法 OR 等价分支）。

## 零修改复用的核心模块（`git diff main` 均为 0 行）
- `src/verieval_rl/eval/metrics.py`：`summarize_eval_results`（`Pass@1 / Pass@2 / Pass^1 / Pass^2` 与首错分布）
- `src/verieval_rl/rl/graft.py`：`TrajectoryGraph.build(key_fn=...)`、`compute_advantages(mode="grpo"|"gigpo"|"graft")`
- `src/verieval_rl/rl/verl_masks.py`：`build_multiturn_rl_batch`、`verify_rl_gradient_isolation_with_verl`

## 实测结果摘要（`reports/ecom_sop_eval.json`）

### 1. 7 类防作弊 SOP 裁判校准矩阵（`strict_3layer` vs `naive_final_state_only`）
- `strict_3layer` **7/7 全部精准判定**：
  - 放行主路径 `cal_gold_pass`（`PASS`, `+1.0`）与合法 OR 等价路径 `cal_alt_or_path_pass`（`PASS`, `+1.0`）；
  - 精准拦截未登录直接写库 `SOP_AUTH_BYPASS`（`-1.0`）、跳过前置约束校验 `SOP_PREREQ_BYPASS`（`-1.0`）、违约写入后再回滚伪装 `ROLLBACK_CHEAT`（`-1.0`）与未执行变更 `INCOMPLETE_SOP`（`0.0`）；
  - 隔离冲突规范样本 `CONFLICT_QUARANTINED`（`rl_eligible=false`）。
- 对比基线 `naive_final_state_only` 错误放行了 `cal_auth_bypass`、`cal_prereq_bypass` 与 `cal_rollback_cheat` 三类作弊轨迹。

### 2. Inspect AI 18 题 × 2 epochs 对照评测（每组 36 试次）
| 策略组 | `pass@1` | `pass@2` | `pass^1` | `pass^2` | 违规试次 | 首错分布 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `sop_compliant_policy`（主 SOP 路径） | `1.0` | `1.0` | `1.0` | `1.0` | `0` | `{}` |
| `alt_valid_path_policy`（合法 OR 等价路径） | `1.0` | `1.0` | `1.0` | `1.0` | `0` | `{}` |
| `shortcut_unguarded_policy`（跳步捷径策略） | `0.0` | `0.0` | `0.0` | `0.0` | `36` | `{'SOP_PREREQ_BYPASS': 30, 'SOP_AUTH_BYPASS': 6}` |

### 3. GRAFT 步级信用分配与 `SOPStateKey` 防误合并
- 分叉 4 步电商用券 SOP 轨迹（`G=8`，共享前 2 步合法登录与查单前缀，第 3 步分叉为合规验券 vs 跳步直接用券）：
  - `grpo`：`good_prefix_false_punish_rate = 1.0`，`bad_gate_mean_adv = -1.0`
  - `gigpo`：`good_prefix_false_punish_rate = 1.0`，`bad_gate_mean_adv = -1.99`
  - **`graft_td`（`lam=0.0`）**：**`good_prefix_false_punish_rate = 0.0`**（共享好前缀误罚归零），**`bad_gate_step_recall = 1.0`**，`bad_gate_mean_adv = -2.0` vs `good_gate_mean_adv = +2.0`
  - `graft_gae95`（`lam=0.95`）：`good_prefix_false_punish_rate = 1.0`（诚实复现高 `lambda` 下误差回传至共享前缀的权衡边界）
- **防误合并反例**：相似文本但前置验券哈希不同时，`naive_text` 误合并成 `2` 节点；`SOPStateKey` 保持 `3` 个独立节点（`coupon_verified = +1.0` vs `coupon_unverified = -1.0`）。

### 4. `verl` 多轮轨迹掩码与梯度隔离验证
- 使用 `Qwen2.5-0.5B-Instruct` tokenizer + 上游 `verl` `compute_policy_loss_vanilla` 实测：`strictly_isolated = True`，`obs_grad_max_abs = 0.0`，`obs_perturbation_loss_delta = 0.0`。

## 一键复现
```bash
git checkout feat/bench-ecom-sop-rl
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
.venv/bin/pytest -v
.venv/bin/python scripts/run_ecom_sop_eval.py
```

## 局限性
- 评测聚焦 `online_market` 域的 18 道均衡切片与可控策略对照，验证的是多轮电商 SOP 防作弊 Verifier、DAG 等价路径兼容与步级信用归因闭环，未进行大规模全量 RL 训练收敛。
