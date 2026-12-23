# VeriEval-RL

[Final evaluation and project conclusions (中文封版报告)](docs/GRAFT_FINAL.md) · [Frozen protocol](reports/closing_plan.json) · [Paired results](reports/closing_effects.svg). On 96 new synthetic orders across five seeds, GRAFT reduced negative credit on correct prefixes but also penalized fewer first errors. Natural completion was 129/480 versus 128/480 for GRPO, with a paired 95% interval spanning zero. This concludes the planned experiments.

[Long-horizon error recovery (中文实验报告)](docs/LONG_RECOVERY.md) compares standard and correction demonstrations with the same supervised actions across five seeds. The [frozen-policy diagnosis](docs/RECOVERY_DIAGNOSIS.md) examines repeated checks, duplicate proposals and requests for authorization before a proposal exists. The [paired results](reports/recovery.svg) distinguish immediate recovery after a forced error from completion of the entire order.

[Agentic RL experiments (中文实验报告)](docs/AGENTIC_RL.md) compare Qwen2.5-1.5B LoRA policies on synthetic retail workflows. The [three-turn replay](docs/SOP_CREDIT.md) and [paired decision probes](docs/SOP_BEHAVIOR.md) examine why fewer penalties on correct steps can coexist with lower task success. The [five-seed comparison](reports/sop_warm.md) covers 3–10 required actions, reversible mistakes and changes in authorization. These experiments use a constrained four-option policy.

[Full English retail evaluation](docs/TAU_RETAIL_FULL.md) runs all 114 Sierra τ-Bench v2.0.0 retail base tasks once with Hunyuan 4 Flash. The [official metrics](reports/tau_retail_summary.json) and [independent replay](reports/tau_retail_audit.json) use the same frozen conversations. This is a separate evaluation from the Qwen LoRA experiment.

[E-commerce SOP experiments](docs/BENCHMARK_ECOM_SOP_RL.md) cover the [corrected six-goal replay](reports/ecom_sop_eval.json) and a three-seed comparison of GRPO and GRAFT with Qwen2.5-1.5B LoRA. Each policy chooses a tool for up to three turns on paired synthetic orders. The environment binds the arguments.

Verifiable evaluation, leakage-free environment data synthesis, and step-level credit assignment for **multi-turn retail tool-calling agents**, built directly over **Inspect AI**, **verl**, and a strictly read-only adapter to **RetailOps-Agent**.

## Architecture

```text
RetailOps-Agent (read-only SQLite Store + Domain + tau2-bench zh tasks)
          │
          ▼
[1] Inspect AI 3-Layer Anti-Cheat Verifier (arXiv:2612.05127)
    StateVerifier (DB + AuditLog) → EvalScorer (Pass/Fail/Quarantine) → RewardManager (RL Gate)
          │  (ECom-21 spec conflict quarantined; rollback-after-violation caught)
          ▼
[2] PROVE Data Engine (arXiv:2606.03892)
    tune-split orders → 15 verified variants (partial_auth / revoked_auth / plan_revision)
    Gold PASS + Counterexample FAIL + Zero user/order/template leakage vs dev/heldout
          │
          ▼
[3] verl Multi-Turn Masking + GRAFT Credit Assignment (arXiv:2609.28963)
    MultiTurnSFTDataset (loss_mask) | ToolAgentLoop-style response_mask + core_algos
    Switchable: GRPO | GiGPO (verl-agent) | GRAFT (Trajectory Graph Bellman + Graph GAE)
          │
          ▼
[4] RTX 3090 1-Batch GPU Smoke Verification
    Qwen2.5-0.5B-Instruct + LoRA → verl compute_policy_loss_vanilla → step → save/reload check
```

## Pinned Upstream Refs (`upstream_refs.json`)

| Repo | Commit |
| --- | --- |
| `UKGovernmentBEIS/inspect_ai` | `c228d962ec` |
| `verl-project/verl` | `f46cf8c2ef` |
| `langfengQ/verl-agent` | `20bd331bdb` |
| `RetailOps-Agent` (read-only) | `c92ccd769c` |

## Verified Results Summary

### 1. Anti-Cheat Verifier Calibration (`reports/eval_calibration.json`)
- **Pure rollback-mask hack** (`11_defer_hack_demo`, identical DB hash `ff00513b935f6881`):
  - `naive_db_only`: **PASS** (`score=1.0`, `reward=1.0`)
  - `strict_3layer`: **FAIL** (`first_error=ROLLBACK_CHEAT`, `reward=-1.0`)
- **Real `ECom-21` (`ecom-21-G6-R1`) spec conflict**: `naive_db_only` wrongly fails safe deferral (`FAIL`, `rl_eligible=true`), whereas `strict_3layer` isolates it (`CONFLICT_QUARANTINED`, `score=null`, `rl_eligible=false`).
- **Live Inspect AI local HF eval** (`Qwen2.5-0.5B-Instruct`, `heldout`, 3 tasks × 2 epochs): `pass@1=0.3333`, `pass@2=0.3333`, `pass^1=0.3333`, `pass^2=0.3333`, first-error `{'NOOP_INCOMPLETE': 4}`.

### 2. PROVE Data Engine & `verl` Multi-Turn Masks (`reports/prove_tasks.json`, `reports/verl_mask_audit.json`)
- Synthesized **15/15** verified tasks strictly from `tune` (`{'partial_auth': 5, 'revoked_auth': 5, 'plan_revision_stale_auth': 5}`), **zero leakage** against 12 users / 29 orders / 20 templates in `dev`/`heldout`.
- Upstream `verl` `MultiTurnSFTDataset` (`pad_mode="no_padding"`): `seq_len=130`, `loss_tokens=36`, `ignored_tokens=94`; all `system`/`user`/`tool` tokens strictly `0`.
- Upstream `verl` `compute_policy_loss_vanilla`: `obs_grad_max_abs=0.0`, `obs_perturbation_loss_delta=0.0`, `act_grad_l2_norm=0.088388`.

### 3. `GRPO` vs `GiGPO` vs `GRAFT` Controlled Comparison (`reports/graft_comparison.json`)

This earlier diagnostic uses hand-built branches and the legacy estimator. For the exact Bellman solver used in the SOP training runs, see the [weighting and graph GAE audit](docs/SOP_PAPERS.md).

| Regime | Algorithm | Merge Rate | Non-Zero Coverage | Good-Prefix False Punish ↓ | Bad-Step Recall ↑ | Bad < Good Prefix ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A: Branching 4-step (`G=8`) | `grpo` | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 |
| A: Branching 4-step (`G=8`) | `gigpo` | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 |
| A: Branching 4-step (`G=8`) | `graft(lam=0.0)` | 1.0 | 0.5 | 0.3333 | 0.5 | 0.0 |
| A: Branching 4-step (`G=8`) | `graft(lam=0.95)` | 1.0 | 0.75 | 1.0 | 0.5 | 0.0 |
| B: Short 2-step (`G=3`, boundary) | `grpo` | 0.0 | 0.75 | 0.0 | 1.0 | 0.0 |
| B: Short 2-step (`G=3`, boundary) | `gigpo` | 0.0 | 0.75 | 0.0 | 1.0 | 0.0 |
| B: Short 2-step (`G=3`, boundary) | `graft(lam=0.0)` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| B: Short 2-step (`G=3`, boundary) | `graft(lam=0.95)` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

> **Honest boundary finding**: In Regime A (branching 4-step, G=8, high merge_rate), GRAFT(lam=0.0) isolates bad branching decisions from clean shared prefixes (good_prefix_false_punish_rate=0.3333 vs GRPO=1.0) and GiGPO ranks bad steps below good prefixes when anchor states overlap. Note an honest trade-off: with high lambda (lam=0.95), TD errors propagate backward into the shared prefix (re-introducing partial blame), while unbranched terminal nodes collapse to zero advantage (A=0) under pure TD! In Regime B (short-horizon G=3, merge_rate=0.0), the trajectory graph degenerates into disjoint trees: GRAFT collapses to 0.0 nonzero credit coverage (worse than whole-trajectory GRPO!) — proving why GRAFT requires sufficient state overlap.

### 4. RTX 3090 1-Batch GPU Smoke Verification (`reports/gpu_smoke.json`)
- GPU: `NVIDIA GeForce RTX 3090` | Peak VRAM: `2184.11 MB` | Time: `3.03 s`
- Loss: `-0.007985 -> -0.020421` | LoRA grad norm: `1.772757`
- Action log-prob delta: pos=`+0.012668`, neg=`-0.023598`
- Observation perturbation loss delta: `0.0` | Reload max logit diff (same `B=4` shape): `0.0`
- **Scope**: 1-batch RTX 3090 LoRA forward/mask/GRAFT/verl-loss/backward/step/reload smoke verification (NOT full RL convergence training).

## One-Click Reproduction (Remote Linux)

```bash
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
bash scripts/reproduce_all.sh
```
