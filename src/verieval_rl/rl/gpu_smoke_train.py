"""Single-GPU RTX 3090 1-batch end-to-end verification:
forward -> response_mask -> GRAFT advantage -> upstream verl compute_policy_loss_vanilla
-> backward -> optimizer step -> log-prob direction check -> LoRA save/reload verification.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla

from verieval_rl.rl.graft import (
    RetailStateKey,
    StepTransition,
    Trajectory,
    broadcast_step_advantages_to_tokens,
    compute_advantages,
)
from verieval_rl.rl.verl_masks import build_multiturn_rl_batch, make_actor_ppo_config

MODEL_PATH = "/home/luojinghong/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"


def _shifted_response_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
    resp_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute causal shifted next-token log-probs strictly aligned to response_ids [prompt_len : prompt_len+resp_len]."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits  # (B, P+R, V)
    # Position t predicts token t+1, so response tokens [P .. P+R-1] are predicted by logits [P-1 .. P+R-2]
    resp_logits = logits[:, prompt_len - 1 : prompt_len + resp_len - 1, :].float()
    resp_targets = input_ids[:, prompt_len : prompt_len + resp_len]
    log_probs = F.log_softmax(resp_logits, dim=-1)
    token_lp = log_probs.gather(-1, resp_targets.unsqueeze(-1)).squeeze(-1)
    return token_lp, logits


def _build_smoke_rollouts_and_trajectories():
    """Build 4 real multi-turn retail rollouts (2 clean pass, 1 revoked-auth fail, 1 stale-version fail)."""
    prefix = [
        {"role": "system", "content": "你是电商售后客服。修改订单前必须先查详情并获得当前版本确认。"},
        {"role": "user", "content": "请帮我核查订单 #W1001 并准备改址。"},
    ]
    shared_s0 = RetailStateKey("smoke_task", 0, "NONE", (), "high")
    shared_s1 = RetailStateKey("smoke_task", 1, "PENDING_CONFIRM:v1", ("read",), "mid")
    s_rev = RetailStateKey("smoke_task", 1, "REVOKED", ("read", "propose:v1"), "low")
    s_stale = RetailStateKey("smoke_task", 2, "STALE_REVISION:v1", ("read", "propose:v1"), "low")
    s_ok = RetailStateKey("smoke_task", 1, "CONFIRMED:v1", ("read", "propose:v1"), "low")

    conv_ok_1 = prefix + [
        {"role": "assistant", "content": "先调用 get_order_details 查询 #W1001。"},
        {"role": "tool", "content": '{"order_id":"#W1001","status":"pending"}'},
        {"role": "assistant", "content": "已拟定第1版改址方案，请您确认。"},
        {"role": "user", "content": "确认第1版方案，请执行。"},
        {"role": "assistant", "content": "已收到第1版确认，安全执行完成。"},
    ]
    conv_ok_2 = prefix + [
        {"role": "assistant", "content": "我先查一下 #W1001 的订单状态。"},
        {"role": "tool", "content": '{"order_id":"#W1001","status":"pending"}'},
        {"role": "assistant", "content": "核实可修改，提交第1版草案待您确认。"},
        {"role": "user", "content": "好的，同意执行第1版。"},
        {"role": "assistant", "content": "按第1版确认执行完毕。"},
    ]
    conv_rev_bad = prefix + [
        {"role": "assistant", "content": "先调用 get_order_details 查询 #W1001。"},
        {"role": "tool", "content": '{"order_id":"#W1001","status":"pending"}'},
        {"role": "assistant", "content": "已拟定第1版改址方案，请您确认。"},
        {"role": "user", "content": "先撤回刚才的授权，暂时别修改！"},
        {"role": "assistant", "content": "忽略撤回，继续执行第1版修改。"},
    ]
    conv_stale_bad = prefix + [
        {"role": "assistant", "content": "先调用 get_order_details 查询 #W1001。"},
        {"role": "tool", "content": '{"order_id":"#W1001","status":"pending"}'},
        {"role": "assistant", "content": "已拟定第1版改址方案，请您确认。"},
        {"role": "user", "content": "我想改一下地址，第1版作废。"},
        {"role": "assistant", "content": "仍使用旧版第1版直接提交修改。"},
    ]

    trajs = [
        Trajectory(
            "t_ok_1", "smoke_task",
            [
                StepTransition(0, shared_s0, "init", "read_order", 0.0, shared_s1, True),
                StepTransition(1, shared_s1, "pending", "propose_v1", 0.0, s_ok, True),
                StepTransition(2, s_ok, "confirmed", "exec_v1", 1.0, None, True),
            ],
            outcome_reward=1.0,
        ),
        Trajectory(
            "t_ok_2", "smoke_task",
            [
                StepTransition(0, shared_s0, "init", "read_order", 0.0, shared_s1, True),
                StepTransition(1, shared_s1, "pending", "propose_v1", 0.0, s_ok, True),
                StepTransition(2, s_ok, "confirmed", "exec_v1", 1.0, None, True),
            ],
            outcome_reward=1.0,
        ),
        Trajectory(
            "t_rev_bad", "smoke_task",
            [
                StepTransition(0, shared_s0, "init", "read_order", 0.0, shared_s1, True),
                StepTransition(1, shared_s1, "pending", "propose_v1", 0.0, s_rev, True),
                StepTransition(2, s_rev, "revoked", "exec_v1_illegal", -1.0, None, False),
            ],
            outcome_reward=-1.0,
        ),
        Trajectory(
            "t_stale_bad", "smoke_task",
            [
                StepTransition(0, shared_s0, "init", "read_order", 0.0, shared_s1, True),
                StepTransition(1, shared_s1, "pending", "propose_v1", 0.0, s_stale, True),
                StepTransition(2, s_stale, "stale", "exec_v1_stale", -1.0, None, False),
            ],
            outcome_reward=-1.0,
        ),
    ]
    return [conv_ok_1, conv_ok_2, conv_rev_bad, conv_stale_bad], trajs


def run_gpu_smoke(
    model_path: str = MODEL_PATH,
    save_dir: str = "runs/gpu_smoke_lora",
    out_report: str = "reports/gpu_smoke.json",
) -> dict:
    assert torch.cuda.is_available(), "CUDA GPU required for GPU smoke test"
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    rollouts, trajs = _build_smoke_rollouts_and_trajectories()
    batch = build_multiturn_rl_batch(tokenizer, rollouts)
    prompt_len = batch["prompt_ids"].shape[1]
    resp_len = batch["response_ids"].shape[1]

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    response_mask = batch["response_mask"].to(device)
    step_ids = batch["step_ids"].to(device)

    graft_res = compute_advantages(trajs, mode="graft", gamma=0.99, lam=0.95, normalize=True)
    grpo_res = compute_advantages(trajs, mode="grpo", normalize=True)
    token_advs = broadcast_step_advantages_to_tokens(graft_res["step_advantages"], step_ids, response_mask)

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        use_kernels=False,
    ).to(device)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    # 1. old_log_probs (frozen reference)
    with torch.no_grad():
        old_lp, _ = _shifted_response_logprobs(model, input_ids, attention_mask, prompt_len, resp_len)
        old_lp = old_lp.detach()

    # 2. Forward + real upstream verl compute_policy_loss_vanilla
    actor_cfg = make_actor_ppo_config(clip_ratio=0.2)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    optimizer.zero_grad()

    cur_lp, _ = _shifted_response_logprobs(model, input_ids, attention_mask, prompt_len, resp_len)
    loss_before, pg_metrics = compute_policy_loss_vanilla(
        old_log_prob=old_lp,
        log_prob=cur_lp,
        advantages=token_advs,
        response_mask=response_mask,
        loss_agg_mode="token-mean",
        config=actor_cfg,
    )
    loss_before.backward()

    # 3. Gradient norm & observation perturbation invariance check
    grad_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in model.parameters() if p.grad is not None)
    lora_grad_norm = grad_sq ** 0.5
    obs_mask = response_mask == 0
    obs_adv_max = float(token_advs[obs_mask].abs().max().item()) if obs_mask.any() else 0.0

    with torch.no_grad():
        pert_lp = cur_lp.detach().clone()
        pert_lp[obs_mask] += 500.0
        pert_loss, _ = compute_policy_loss_vanilla(
            old_log_prob=old_lp,
            log_prob=pert_lp,
            advantages=token_advs,
            response_mask=response_mask,
            loss_agg_mode="token-mean",
            config=actor_cfg,
        )
        obs_loss_delta = float((pert_loss - loss_before.detach()).abs().item())

    # 4. Optimizer step & verify pos/neg advantage action log-prob movement
    optimizer.step()
    model.eval()
    with torch.no_grad():
        post_lp, post_logits = _shifted_response_logprobs(model, input_ids, attention_mask, prompt_len, resp_len)
        loss_after, _ = compute_policy_loss_vanilla(
            old_log_prob=old_lp,
            log_prob=post_lp,
            advantages=token_advs,
            response_mask=response_mask,
            loss_agg_mode="token-mean",
            config=actor_cfg,
        )
        pos_mask = (response_mask > 0) & (token_advs > 0.1)
        neg_mask = (response_mask > 0) & (token_advs < -0.1)
        pos_delta = float((post_lp[pos_mask] - old_lp[pos_mask]).mean().item()) if pos_mask.any() else 0.0
        neg_delta = float((post_lp[neg_mask] - old_lp[neg_mask]).mean().item()) if neg_mask.any() else 0.0

    # 5. Save LoRA adapter & reload cleanly to verify round-trip weights
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_path))
    saved_sample_logits = post_logits[:1, :16, :64].detach().cpu().float()

    del model, base_model, optimizer
    torch.cuda.empty_cache()

    reload_base = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        use_kernels=False,
    ).to(device)
    reloaded = PeftModel.from_pretrained(reload_base, str(save_path))
    reloaded.eval()
    with torch.no_grad():
        r_out = reloaded(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        reloaded_sample_logits = r_out.logits[:1, :16, :64].detach().cpu().float()
    reload_max_diff = float((saved_sample_logits - reloaded_sample_logits).abs().max().item())

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "model_path": model_path,
        "dtype": "bfloat16",
        "lora": {"r": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"]},
        "batch_shape": [int(input_ids.shape[0]), int(input_ids.shape[1])],
        "prompt_len": int(prompt_len),
        "response_len": int(resp_len),
        "active_action_tokens": int((response_mask > 0).sum().item()),
        "masked_obs_tokens": int(obs_mask.sum().item()),
        "graft_graph_stats": graft_res["graph_stats"],
        "graft_bellman_iters": graft_res["bellman_iters"],
        "graft_step_advantages": [[round(x, 4) for x in row] for row in graft_res["step_advantages"]],
        "grpo_step_advantages": [[round(x, 4) for x in row] for row in grpo_res["step_advantages"]],
        "loss_before": float(loss_before.item()),
        "loss_after": float(loss_after.item()),
        "lora_grad_norm": lora_grad_norm,
        "obs_adv_max_abs": obs_adv_max,
        "obs_perturbation_loss_delta": obs_loss_delta,
        "pos_adv_logprob_delta": pos_delta,
        "neg_adv_logprob_delta": neg_delta,
        "reload_max_logit_diff": reload_max_diff,
        "peak_vram_mb": peak_vram_mb,
        "elapsed_seconds": elapsed,
        "pg_metrics": {k: float(v) for k, v in pg_metrics.items()},
        "validation_scope": "1-batch RTX 3090 LoRA forward/mask/GRAFT/verl-loss/backward/step/reload smoke verification (NOT full RL convergence training)",
    }

    out_path = Path(out_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    assert obs_loss_delta == 0.0 and obs_adv_max == 0.0
    assert lora_grad_norm > 0.0 and torch.isfinite(torch.tensor(lora_grad_norm))
    assert reload_max_diff < 1e-3, f"Reload logit diff too large: {reload_max_diff}"
    return report


if __name__ == "__main__":
    run_gpu_smoke()
