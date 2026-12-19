"""Direct integration with upstream `verl` MultiTurnSFTDataset, ToolAgentLoop-style response_mask, and core_algos."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from verl.trainer.ppo.core_algos import (
    compute_grpo_outcome_advantage,
    compute_policy_loss_vanilla,
)
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset


def inspect_sft_loss_mask_with_verl(tokenizer, messages: list[dict[str, Any]], max_length: int = 512) -> dict[str, Any]:
    """Run REAL upstream verl MultiTurnSFTDataset and return per-role token mask statistics."""
    with tempfile.TemporaryDirectory(prefix="verl_sft_") as tmpdir:
        pq_path = Path(tmpdir) / "retail_multiturn.parquet"
        df = pd.DataFrame([{"messages": messages}])
        df.to_parquet(pq_path, index=False)

        cfg = OmegaConf.create(
            {
                "messages_key": "messages",
                "tools_key": "tools",
                "max_length": max_length,
                "truncation": "error",
                "pad_mode": "no_padding",
                "use_dynamic_bsz": False,
                "multiturn": {"messages_key": "messages"},
            }
        )
        ds = MultiTurnSFTDataset(parquet_files=[str(pq_path)], tokenizer=tokenizer, config=cfg)
        sample = ds[0]

    input_ids = sample["input_ids"]
    loss_mask = sample["loss_mask"]
    attention_mask = sample.get("attention_mask", torch.ones_like(input_ids))
    position_ids = sample["position_ids"]

    role_stats = []
    for idx, msg in enumerate(messages):
        t_ids, t_loss, _t_attn, _ = ds._process_single_message(
            index=idx,
            message=msg,
            full_message=messages,
        )
        role_stats.append(
            {
                "index": idx,
                "role": msg["role"],
                "num_tokens": int(t_ids.numel()),
                "masked_in_loss": int(t_loss.sum().item()),
                "masked_out_zero": int((t_loss == 0).sum().item()),
            }
        )

    unmasked_preview = tokenizer.decode(input_ids[loss_mask == 1].tolist(), skip_special_tokens=False)
    return {
        "sample_keys": sorted(sample.keys()),
        "seq_len": int(input_ids.numel()),
        "total_loss_tokens": int(loss_mask.sum().item()),
        "total_ignored_tokens": int((loss_mask == 0).sum().item()),
        "shapes_match": bool(input_ids.shape == loss_mask.shape == attention_mask.shape == position_ids.shape),
        "role_stats": role_stats,
        "unmasked_preview": unmasked_preview[:240],
        "tensors": {
            "input_ids": input_ids,
            "loss_mask": loss_mask,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        },
    }


def build_multiturn_rl_batch(
    tokenizer,
    rollouts: list[list[dict[str, str]]],
    pad_token_id: int | None = None,
) -> dict[str, torch.Tensor]:
    """Mirror upstream verl ToolAgentLoop (agent_data.response_mask) token assembly.

    Prompt prefix tokens (system + initial user message) go into `prompt_ids`.
    Subsequent alternating turns go into `response_ids`:
      - role == "assistant" -> response_mask = 1, step_id = turn_index (>= 0)
      - role in ("tool", "user") -> response_mask = 0, step_id = -1
    """
    if pad_token_id is None:
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    all_prompt_ids: list[list[int]] = []
    all_resp_ids: list[list[int]] = []
    all_resp_mask: list[list[int]] = []
    all_step_ids: list[list[int]] = []

    for msgs in rollouts:
        assert len(msgs) >= 3 and msgs[0]["role"] in ("system", "user")
        prompt_end = 1
        while prompt_end < len(msgs) and msgs[prompt_end]["role"] in ("system", "user"):
            prompt_end += 1
        prompt_text = tokenizer.apply_chat_template(
            msgs[:prompt_end], tokenize=False, add_generation_prompt=True
        )
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

        r_ids: list[int] = []
        r_mask: list[int] = []
        s_ids: list[int] = []
        step_idx = 0
        for msg in msgs[prompt_end:]:
            role = msg["role"]
            seg_text = msg["content"] + (tokenizer.eos_token or "")
            seg_ids = tokenizer.encode(seg_text, add_special_tokens=False)
            if role == "assistant":
                r_ids.extend(seg_ids)
                r_mask.extend([1] * len(seg_ids))
                s_ids.extend([step_idx] * len(seg_ids))
                step_idx += 1
            else:
                r_ids.extend(seg_ids)
                r_mask.extend([0] * len(seg_ids))
                s_ids.extend([-1] * len(seg_ids))

        all_prompt_ids.append(p_ids)
        all_resp_ids.append(r_ids)
        all_resp_mask.append(r_mask)
        all_step_ids.append(s_ids)

    max_p = max(len(x) for x in all_prompt_ids)
    max_r = max(len(x) for x in all_resp_ids)
    bs = len(rollouts)

    prompt_t = torch.full((bs, max_p), pad_token_id, dtype=torch.long)
    resp_t = torch.full((bs, max_r), pad_token_id, dtype=torch.long)
    mask_t = torch.zeros((bs, max_r), dtype=torch.float32)
    step_t = torch.full((bs, max_r), -1, dtype=torch.long)
    attn_t = torch.zeros((bs, max_p + max_r), dtype=torch.long)

    for i in range(bs):
        lp = len(all_prompt_ids[i])
        lr = len(all_resp_ids[i])
        prompt_t[i, max_p - lp :] = torch.tensor(all_prompt_ids[i], dtype=torch.long)
        attn_t[i, max_p - lp : max_p] = 1
        resp_t[i, :lr] = torch.tensor(all_resp_ids[i], dtype=torch.long)
        mask_t[i, :lr] = torch.tensor(all_resp_mask[i], dtype=torch.float32)
        step_t[i, :lr] = torch.tensor(all_step_ids[i], dtype=torch.long)
        attn_t[i, max_p : max_p + lr] = 1

    return {
        "prompt_ids": prompt_t,
        "response_ids": resp_t,
        "response_mask": mask_t,
        "step_ids": step_t,
        "attention_mask": attn_t,
        "input_ids": torch.cat([prompt_t, resp_t], dim=1),
    }


def make_actor_ppo_config(clip_ratio: float = 0.2):
    return OmegaConf.create(
        {
            "clip_ratio": clip_ratio,
            "clip_ratio_low": clip_ratio,
            "clip_ratio_high": clip_ratio,
            "clip_ratio_c": 3.0,
            "global_batch_info": {},
        }
    )


def verify_rl_gradient_isolation_with_verl(
    response_mask: torch.Tensor,
    outcome_rewards: list[float],
    group_ids: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """Prove observation tokens receive IDENTICALLY zero gradient & loss impact in upstream verl core_algos."""
    torch.manual_seed(seed)
    bs, rlen = response_mask.shape

    token_rewards = torch.zeros((bs, rlen), dtype=torch.float32)
    for i, r in enumerate(outcome_rewards):
        pos = torch.nonzero(response_mask[i] > 0, as_tuple=False).flatten()
        if pos.numel() > 0:
            token_rewards[i, pos[-1]] = float(r)

    advantages, _returns = compute_grpo_outcome_advantage(
        token_level_rewards=token_rewards,
        response_mask=response_mask,
        index=np.array(group_ids),
    )

    actor_cfg = make_actor_ppo_config(clip_ratio=0.2)
    old_log_prob = torch.randn((bs, rlen), dtype=torch.float32)
    log_prob = old_log_prob.clone().detach().requires_grad_(True)

    pg_loss, pg_metrics = compute_policy_loss_vanilla(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=response_mask,
        loss_agg_mode="token-mean",
        config=actor_cfg,
    )
    pg_loss.backward()

    obs_mask = response_mask == 0
    act_mask = response_mask == 1
    obs_grad_max = float(log_prob.grad[obs_mask].abs().max().item()) if obs_mask.any() else 0.0
    act_grad_norm = float(log_prob.grad[act_mask].norm().item()) if act_mask.any() else 0.0

    perturbed_lp = old_log_prob.clone().detach()
    perturbed_lp[obs_mask] += 999.0
    perturbed_loss, _ = compute_policy_loss_vanilla(
        old_log_prob=old_log_prob,
        log_prob=perturbed_lp,
        advantages=advantages,
        response_mask=response_mask,
        loss_agg_mode="token-mean",
        config=actor_cfg,
    )
    loss_delta = float((perturbed_loss - pg_loss.detach()).abs().item())

    return {
        "loss": float(pg_loss.item()),
        "metrics_keys": sorted(pg_metrics.keys()),
        "obs_token_count": int(obs_mask.sum().item()),
        "act_token_count": int(act_mask.sum().item()),
        "obs_grad_max_abs": obs_grad_max,
        "act_grad_l2_norm": act_grad_norm,
        "obs_perturbation_loss_delta": loss_delta,
        "obs_adv_max_abs": float(advantages[obs_mask].abs().max().item()) if obs_mask.any() else 0.0,
        "strictly_isolated": (obs_grad_max == 0.0) and (loss_delta == 0.0) and (act_grad_norm > 0.0),
    }
