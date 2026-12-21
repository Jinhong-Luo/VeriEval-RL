"""单卡 LoRA 小实验。私有目录保留权重和逐轮采样，仅导出汇总。"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import torch

from verieval_rl.adapters.ecom_sop.dataset import SHA256, load_sopbench_online_market_slice
from verieval_rl.adapters.ecom_sop.rollouts import TEMPLATES, cases, split_hash
from verieval_rl.rl.sop_lora import Policy, delta, fingerprint, metrics, train_batch

MODEL_HASH = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    if args.steps <= 0 or torch.cuda.device_count() != 1:
        raise ValueError("需要正的采样轮数并且只暴露一块 GPU")
    with (args.model / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_HASH:
            raise ValueError("模型文件与冻结版本不符")
    out = args.out
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    torch.manual_seed(args.seed)
    pool, _ = load_sopbench_online_market_slice(per_goal=100)
    splits = {k: cases(pool, k, n, args.seed) for k, n in
              (("sft", 16), ("rl", 2 * args.steps), ("test", 24))}
    policy = Policy(args.model)
    seen_menus = {c.menu for c in splits["sft"] + splits["rl"]}
    if len(seen_menus) != 16 or len({c.menu for c in splits["test"]} - seen_menus) != 8:
        raise RuntimeError("工具位置划分不符合预期")
    result = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct", "weight_sha256": MODEL_HASH,
        "versions": {p: version(p) for p in ("torch", "transformers", "peft")},
        "device": torch.cuda.get_device_name(), "seed": args.seed, "lora_rank": 8, "alpha": 16,
        "trainable": sum(p.numel() for p in policy.params.values()),
        "sopbench_sha256": SHA256, "templates": TEMPLATES,
        "synthetic_splits": {k: {"size": len(v), "sha256": split_hash(v)} for k, v in splits.items()},
        "group_size": 8, "temperature": 1.2, "rollout_batches": args.steps, "max_turns": 3,
        "sft_lr": 0.00015, "rl_lr": 0.000035, "epochs_per_group": 2, "clip": 0.2,
        "gamma": 1.0, "lambda": 0.95, "kl_coef": 0, "reward": "strict pass 1, otherwise 0",
        "arms": {},
    }

    def evaluate(name, extra):
        rows = [dict(e.result(), unseen_menu=e.case.menu not in seen_menus)
                for e in policy.collect(splits["test"])]
        save(out / f"{name}_eval.json", rows)
        result["arms"][name] = {
            "adapter_sha256": fingerprint(policy.params), "test": metrics(rows), **extra,
            "test_unseen_menu": metrics([r for r in rows if r["unseen_menu"]]),
        }
        print(name, metrics(rows), flush=True)
        if name != "base":
            policy.model.save_pretrained(out / name, save_embedding_layers=False)
        save(out / "progress.json", result)
        return rows

    evaluate("base", {})
    teacher = policy.collect(splits["sft"], teacher=True)
    if not all(e.result()["pass"] for e in teacher):
        raise ValueError("监督示例未通过裁判")
    optimizer = torch.optim.AdamW(policy.params.values(), lr=result["sft_lr"], weight_decay=0)
    curve = [policy.update(teacher[i:i+4], optimizer) for i in range(0, len(teacher), 4)]
    evaluate("sft", {"curve": curve})
    start = {n: p.detach().clone() for n, p in policy.params.items()}
    predictions = {}
    initial_sample = None
    for arm in ("grpo", "graft"):
        with torch.no_grad():
            for n, p in policy.params.items():
                p.copy_(start[n])
        initial = fingerprint(policy.params)
        if initial != result["arms"]["sft"]["adapter_sha256"]:
            raise RuntimeError("起点未还原")
        optimizer = torch.optim.AdamW(policy.params.values(), lr=result["rl_lr"], weight_decay=0)
        rng = torch.Generator().manual_seed(args.seed + 1)
        curve = []
        for step in range(args.steps):
            prompts = splits["rl"][4*step:4*(step+1)]
            group = [c for c in prompts for _ in range(result["group_size"])]
            stats, rows = train_batch(policy, group, arm, rng, optimizer, result["temperature"])
            if step == 0:
                sample = [(r["task"], r["actions"], r["pass"]) for r in rows]
                if initial_sample is not None and initial_sample != sample:
                    raise RuntimeError("相同起点首批采样不一致")
                initial_sample = sample
                result["initial_rollout_sha256"] = hashlib.sha256(json.dumps(sample).encode()).hexdigest()
            curve.append(stats)
            save(out / f"{arm}_rollouts_{step:02d}.json", rows)
            print(arm, step + 1, "reward", stats["reward"], "mixed", stats["mixed_groups"],
                  "active", stats["signal_steps"], flush=True)
        change = delta(policy.params, start)
        if not change or not any(u["grad_norm"] > 0 for s in curve for u in s["updates"]):
            raise RuntimeError(f"{arm} 未产生有效权重更新")
        predictions[arm] = evaluate(arm, {
            "start_sha256": initial, "lora_delta_l2": change,
            "optimizer_steps": sum(len(s["updates"]) for s in curve), "curve": curve,
        })
    a, b = predictions["grpo"], predictions["graft"]
    if [r["task"] for r in a] != [r["task"] for r in b]:
        raise RuntimeError("评测对齐失败")
    result["paired"] = {
        "grpo_only": sum(x["pass"] and not y["pass"] for x, y in zip(a, b, strict=True)),
        "graft_only": sum(y["pass"] and not x["pass"] for x, y in zip(a, b, strict=True)),
    }
    result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() // 2**20
    save(out / "summary.json", result)


if __name__ == "__main__":
    main()
