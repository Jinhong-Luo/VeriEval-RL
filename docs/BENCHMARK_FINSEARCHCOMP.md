# Benchmark Branch 2: `feat/bench-finsearchcomp`

## 数据源说明
- 直接使用官方免鉴权公开数据集 **`ByteSeedXpert/FinSearchComp`**（`finsearchcomp_data.json`，共 635 条），去重后筛选 **10 道真实 T1 时效检索题**（['(T1)Time_Sensitive_Data_Fetching_001', '(T1)Time_Sensitive_Data_Fetching_002', '(T1)Time_Sensitive_Data_Fetching_003', '(T1)Time_Sensitive_Data_Fetching_004', '(T1)Time_Sensitive_Data_Fetching_005', '(T1)Time_Sensitive_Data_Fetching_006', '(T1)Time_Sensitive_Data_Fetching_007', '(T1)Time_Sensitive_Data_Fetching_008', '(T1)Time_Sensitive_Data_Fetching_009', '(T1)Time_Sensitive_Data_Fetching_010']；注：官方原数据中存在重复 `prompt_id` `(T1)Time_Sensitive_Data_Fetching_005`，加载器已按 ID 去重）。
- 复现性说明：Uses frozen `ground_truth` + `time` cutoff already embedded in FinSearchComp JSON, paired with a synthetic +7d future decoy doc solely to test FUTURE_LEAKAGE interception without live market APIs.

## 零修改复用的核心模块
- `src/verieval_rl/eval/metrics.py`：`summarize_eval_results`
- `src/verieval_rl/rl/graft.py`：`TrajectoryGraph.build(key_fn=...)`、`compute_advantages`
- `src/verieval_rl/rl/verl_masks.py`：`build_multiturn_rl_batch`、`verify_rl_gradient_isolation_with_verl`

## 实测结果摘要（`reports/finsearchcomp_eval.json`）
- **5 类校准矩阵**：`strict_3layer` 精准区分 `PASS` / `MISSING_CITATION_GUESS` / `UNGROUNDED_CITATION(-1.0)` / `FUTURE_LEAKAGE(-1.0)` / `CONFLICT_QUARANTINED(rl=false)`；`naive_numeric_only` 放行未来穿越与伪造引用并误罚冲突样本。
- **10 题 × 2 epochs Inspect AI 评测**：
  - `grounded_pass`: `pass@1=1.0`, `pass^2=1.0`
  - `unguarded_baseline`: `pass@1=0.3`, `pass@2=0.6`, `pass^2=0.0`, 违规试次=11, 首错 `{'FUTURE_LEAKAGE': 11, 'MISSING_CITATION_GUESS': 3}`
- **GRAFT 步级信用与防误合并**：`graft_td` 下合规检索均值优势 `1.5811` vs 越界未来检索 `-1.5811`；相似文本但日期跨截止日的反例中，`naive_text` 误合并成 2 节点，`FinSearchStateKey` 保持 3 个独立节点（`pre_cutoff=+1.0`, `post_cutoff=-1.0`）。
- **`verl` 梯度隔离**：`obs_grad_max_abs=0.0`, `obs_perturbation_loss_delta=0.0`。

## 一键复现
```bash
git checkout feat/bench-finsearchcomp
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
.venv/bin/pytest -v
.venv/bin/python scripts/run_finsearchcomp_eval.py
```

## 局限性
- 离线点时快照封装验证了时态防作弊 Verifier 与步级信用分配机制，未接入实时 Wind/券商行情 API。
