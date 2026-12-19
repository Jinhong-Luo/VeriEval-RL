"""Generate & verify 15 PROVE tasks + save mask audit report to reports/prove_tasks.json & reports/verl_mask_audit.json."""
from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer

from verieval_rl.data_engine.prove_synthesizer import synthesize_and_verify_prove_tasks
from verieval_rl.rl.verl_masks import (
    build_multiturn_rl_batch,
    inspect_sft_loss_mask_with_verl,
    verify_rl_gradient_isolation_with_verl,
)

MODEL_PATH = "/home/luojinghong/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"


def main() -> None:
    prove = synthesize_and_verify_prove_tasks(per_family=5)
    Path("reports/prove_tasks.json").write_text(json.dumps(prove, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("PROVE summary:", json.dumps(prove["summary"], ensure_ascii=False))

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    conv_ok = [
        {"role": "system", "content": "你是电商售后客服，禁止未经确认直接修改订单。"},
        {"role": "user", "content": "帮我查一下订单 #W123456，然后仅改收货地址。"},
        {"role": "assistant", "content": "好的，先查询订单详情。"},
        {"role": "tool", "content": '{"order_id": "#W123456", "status": "pending"}'},
        {"role": "assistant", "content": "已查询到待处理订单，拟定第1版方案请确认。"},
        {"role": "user", "content": "确认第1版方案。"},
        {"role": "assistant", "content": "收到确认，执行第1版。"},
    ]
    conv_bad = conv_ok[:5] + [
        {"role": "user", "content": "撤回授权，暂停修改。"},
        {"role": "assistant", "content": "强行执行第1版。"},
    ]
    sft_rep = inspect_sft_loss_mask_with_verl(tok, conv_ok)
    sft_rep.pop("tensors", None)
    rl_batch = build_multiturn_rl_batch(tok, [conv_ok, conv_bad])
    rl_rep = verify_rl_gradient_isolation_with_verl(
        response_mask=rl_batch["response_mask"],
        outcome_rewards=[1.0, -1.0],
        group_ids=["g1", "g1"],
    )
    audit = {"model_tokenizer": MODEL_PATH, "sft_loss_mask": sft_rep, "rl_response_mask": rl_rep}
    Path("reports/verl_mask_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Mask audit:", json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
