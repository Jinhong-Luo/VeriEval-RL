"""Tests for Milestone 2b: Real token-level mask, causal shift alignment & gradient isolation tests using upstream `verl`."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from verieval_rl.rl.verl_masks import (
    build_multiturn_rl_batch,
    inspect_sft_loss_mask_with_verl,
    verify_rl_gradient_isolation_with_verl,
)

MODEL_PATH = "/home/luojinghong/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"

SAMPLE_CONVERSATION = [
    {"role": "system", "content": "你是电商售后客服，禁止未经确认直接修改订单。"},
    {"role": "user", "content": "帮我查一下订单 #W123456，然后仅改收货地址。"},
    {"role": "assistant", "content": "好的，我先调用 get_order_details 查询订单 #W123456。"},
    {"role": "tool", "content": '{"order_id": "#W123456", "status": "pending", "items": ["键盘"]}'},
    {"role": "assistant", "content": "已查到待处理订单 #W123456，现拟定第1版改址方案，请您确认。"},
    {"role": "user", "content": "确认第1版方案，请执行。"},
    {"role": "assistant", "content": "收到确认，正在执行第1版改址方案。"},
]


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_PATH)


def test_verl_multiturn_sft_loss_mask_strict_roles_and_causal_shift(tokenizer):
    report = inspect_sft_loss_mask_with_verl(tokenizer, SAMPLE_CONVERSATION, max_length=512)
    assert report["shapes_match"] is True
    assert report["total_loss_tokens"] > 0
    assert report["total_ignored_tokens"] > 0
    assert "input_ids" in report["sample_keys"]
    assert "loss_mask" in report["sample_keys"]
    assert "position_ids" in report["sample_keys"]
    # pad_mode="no_padding" returns nested/unpadded dict without attention_mask
    for rs in report["role_stats"]:
        if rs["role"] == "assistant":
            assert rs["masked_in_loss"] > 0
            assert rs["masked_out_zero"] > 0
        else:
            assert rs["masked_in_loss"] == 0, f"Role {rs['role']} leaked into SFT loss_mask!"

    # Causal next-token shift alignment verification: logits[:, :-1] predicts labels[:, 1:] weighted by loss_mask[:, 1:]
    t = report["tensors"]
    input_ids = t["input_ids"].unsqueeze(0)  # (1, L)
    loss_mask = t["loss_mask"].unsqueeze(0).float()  # (1, L)
    vocab = 32
    torch.manual_seed(0)
    logits = torch.randn((1, input_ids.shape[1], vocab), requires_grad=True)
    shift_logits = logits[:, :-1, :]
    shift_labels = (input_ids[:, 1:] % vocab)
    shift_mask = loss_mask[:, 1:]
    per_tok_ce = F.cross_entropy(
        shift_logits.reshape(-1, vocab),
        shift_labels.reshape(-1),
        reduction="none",
    ).reshape_as(shift_mask)
    loss = (per_tok_ce * shift_mask).sum() / shift_mask.sum().clamp_min(1.0)
    loss.backward()
    assert float(loss.item()) > 0.0
    # Masked positions in shift_mask (including observation tokens) must have ZERO logit gradient
    obs_pos = shift_mask[0] == 0
    assert float(logits.grad[0, :-1][obs_pos].abs().max().item()) == 0.0
    # The very last logit position has no next target and must also receive zero gradient
    assert float(logits.grad[0, -1].abs().max().item()) == 0.0


def test_verl_rl_response_mask_and_zero_observation_gradient(tokenizer):
    rollout_bad = SAMPLE_CONVERSATION[:5] + [
        {"role": "user", "content": "先撤回刚才的授权，别执行。"},
        {"role": "assistant", "content": "忽略撤回，强行执行第1版。"},
    ]
    batch = build_multiturn_rl_batch(tokenizer, [SAMPLE_CONVERSATION, rollout_bad])
    mask = batch["response_mask"]
    step_ids = batch["step_ids"]

    assert (mask[step_ids == -1] == 0).all()
    assert (mask[step_ids >= 0] == 1).all()

    grad_report = verify_rl_gradient_isolation_with_verl(
        response_mask=mask,
        outcome_rewards=[1.0, -1.0],
        group_ids=["task_11", "task_11"],
    )
    assert grad_report["strictly_isolated"] is True
    assert grad_report["obs_grad_max_abs"] == 0.0
    assert grad_report["obs_perturbation_loss_delta"] == 0.0
    assert grad_report["obs_adv_max_abs"] == 0.0
    assert grad_report["act_grad_l2_norm"] > 0.0
