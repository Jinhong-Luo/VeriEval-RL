"""从冻结采样独立重放奖励，重载每个适配器并复核留出集的逐题动作。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from train_sop_lora import MODEL_HASH, save
from verieval_rl.adapters.ecom_sop.dataset import load_sopbench_online_market_slice
from verieval_rl.adapters.ecom_sop.rollouts import TOOLS, Episode, cases, split_hash
from verieval_rl.rl.sop_lora import Policy, fingerprint, metrics
from verieval_rl.rl.sop_objectives import advantages


def require(ok, name):
    if not ok:
        raise ValueError("核验失败 " + name)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(out, summary, arm, tasks):
    """两种优势在完全相同的轨迹上重算，按人次计数，不混合不同采样策略。"""
    group_size = summary["group_size"]
    curve = summary["arms"][arm]["curve"]
    require(len(curve) == summary["rollout_batches"], "批次数")
    counts = {"episodes": 0, "actions": 0, "passed": 0, "correct_prefix_steps_on_failed_episodes": 0,
              "grpo_negative_on_these_steps": 0, "graft_negative_on_these_steps": 0}
    for index, step in enumerate(curve):
        rows = read(out / f"{arm}_rollouts_{index:02d}.json")
        batch = [c for c in tasks[index*4:index*4+4] for _ in range(group_size)]
        require(len(rows) == step["sampled"] == len(batch), "采样组")
        keys, ids, rewards, selected = [], [], [], []
        for i, (case, row) in enumerate(zip(batch, rows, strict=True)):
            ep = Episode(case)
            for name, _ in row["actions"]:
                ep.step(case.menu.index(name))
            rebuilt = ep.result()
            require(all(row[k] == json.loads(json.dumps(v)) for k, v in rebuilt.items()), "终态与判分")
            require(len(row["logp"]) == len(ep.keys) and
                    all(math.isfinite(p) and p <= 0 for p in row["logp"]), "策略概率")
            keys.append(ep.keys)
            ids.append(rebuilt["task"])
            rewards.append(int(rebuilt["pass"]))
            if not rebuilt["pass"]:
                for t, name in enumerate(TOOLS[:2]):
                    if t >= len(ep.history) or ep.history[t][0] != name:
                        break
                    selected.append((i, t))
        require(sum(rewards) / len(rows) == step["reward"], "回报")
        require(sum(map(len, keys)) == step["actions"], "步数")
        counts["episodes"] += len(rows)
        counts["passed"] += sum(rewards)
        counts["actions"] += step["actions"]
        counts["correct_prefix_steps_on_failed_episodes"] += len(selected)
        for mode in ("grpo", "graft"):
            weights = advantages(mode, keys, rewards, ids)
            if arm == mode:
                require(all(math.isclose(v, w, abs_tol=1e-7)
                            for r, a in zip(rows, weights, strict=True)
                            for v, w in zip(r["advantages"], a, strict=True)), "步级优势")
            counts[f"{mode}_negative_on_these_steps"] += sum(weights[i][t] < -1e-7 for i, t in selected)
    return counts


def verify(model, out):
    summary = read(out / "summary.json")
    seed = summary["seed"]
    require(summary["weight_sha256"] == MODEL_HASH, "模型标识")
    pool, _ = load_sopbench_online_market_slice(100)
    splits = {k: cases(pool, k, v["size"] // 2, seed) for k, v in summary["synthetic_splits"].items()}
    for k, batch in splits.items():
        require(split_hash(batch) == summary["synthetic_splits"][k]["sha256"], "样本指纹")
    seen = {c.menu for c in splits["sft"] + splits["rl"]}
    torch.manual_seed(seed)
    policy = Policy(model)
    checks = {}
    for arm in ("base", "sft", "grpo", "graft"):
        recorded = summary["arms"][arm]
        check = {}
        if arm in ("grpo", "graft"):
            require(recorded["start_sha256"] == summary["arms"]["sft"]["adapter_sha256"], "SFT 起点")
            require(recorded["lora_delta_l2"] > 0 and recorded["optimizer_steps"] > 0, "权重变化")
            check["replay"] = replay(out, summary, arm, splits["rl"])
        if arm != "base":
            path = out / arm / "adapter_model.safetensors"
            state = load_file(str(path))
            set_peft_model_state_dict(policy.model, state)
            check["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        require(fingerprint(policy.params) == recorded["adapter_sha256"], "适配器指纹")
        rows = [dict(ep.result(), unseen_menu=ep.case.menu not in seen)
                for ep in policy.collect(splits["test"])]
        require(json.loads(json.dumps(rows)) == read(out / f"{arm}_eval.json"), "逐题轨迹")
        require(metrics(rows) == recorded["test"], "留出集计分")
        require(metrics([r for r in rows if r["unseen_menu"]]) == recorded["test_unseen_menu"], "未见排列")
        check["matched_traces"] = len(rows)
        checks[arm] = check
        print(seed, arm, check, flush=True)
    save(out / "verified.json", {**summary, "verification": checks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with (args.model / "model.safetensors").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == MODEL_HASH, "模型文件")
    verify(args.model, args.out)
