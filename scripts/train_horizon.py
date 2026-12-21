"""单卡、固定预算、多臂配对。训练目录不可复写，测试在全部训练结束后独立运行。"""

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

import torch

from train_sop_lora import MODEL_HASH, save
from verieval_rl.adapters.ecom_sop.horizon import cases
from verieval_rl.rl.horizon_policy import collect, update
from verieval_rl.rl.sop_credit import EPS, graph_stats
from verieval_rl.rl.sop_lora import Policy, delta, fingerprint
from verieval_rl.rl.sop_mix import credit
from verieval_rl.rl.sop_objectives import advantages

ARMS = {"grpo": "business", "gigpo": "business", "graft": "business",
        "fixed50": "business", "adaptive": "business",
        "graft_prefix": "prefix", "graft_hybrid": "hybrid"}
PARAMS = dict(temperature=1.2, group=6, tasks_per_batch=3, batches=8, epochs=2,
              sft_epochs=3, sft_batch=4, sft_lr=1.5e-4, rl_lr=3.5e-5, clip=.2, gamma=1.,
              lam=.95, kl=0, optimizer="AdamW", weight_decay=0, max_grad_norm=1., rank=8, alpha=16)
SPLITS = ("sft", "train", "dev", "test")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def manifest():
    paths = [Path(__file__), Path("scripts/train_sop_lora.py"),
             Path("src/verieval_rl/adapters/ecom_sop/horizon.py")]
    paths.extend(Path("src/verieval_rl/rl") / f"{n}.py"
                 for n in ("horizon_policy", "sop_objectives", "sop_lora", "sop_credit", "sop_mix"))
    return dict(params=PARAMS, arms=ARMS, base=MODEL_HASH,
                splits={k: digest([asdict(c) for c in cases(k)]) for k in SPLITS},
                versions={k: version(k) for k in ("torch", "peft", "transformers")},
                source={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def check_model(model):
    if torch.cuda.device_count() != 1:
        raise ValueError("只允许单卡")
    with (model / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_HASH:
            raise ValueError("基座指纹不匹配")


def sample_stats(batch, arm):
    results = [r.env.result() for r in batch]
    rewards = [int(r["pass"]) for r in results]
    ids = [r["task"] for r in results]
    keys = [r.keys[ARMS[arm]] for r in batch]
    actions = [r.actions for r in batch]
    w, extra = credit(arm.split("_")[0], keys, actions, ids, rewards)
    graph = advantages("graft", keys, rewards, ids)
    signal = sum(abs(a) > EPS for row in w for a in row)
    stats = dict(reward=fmean(rewards), sampled=len(batch), signal=signal,
                 valid=sum(len(r.actions)-s["invalid"]-s["redundant"]-int(s["rejected_write"])
                           for r, s in zip(batch, results, strict=True)),
                 input_tokens=sum(len(x) for r in batch for x in r.inputs),
                 **graph_stats(keys, actions, ids, graph), **extra)
    records = [dict(s, choices=r.actions, logp=r.old, advantages=v)
               for s, r, v in zip(results, batch, w, strict=True)]
    return stats, records, w


def run(policy, seed, root):
    out = root / str(seed)
    out.mkdir()
    params = policy.params
    p = PARAMS
    arms = {}

    def record(name, start, **data):
        policy.model.save_pretrained(out / name, save_embedding_layers=False)
        torch.cuda.synchronize()
        arms[name] = dict(adapter=fingerprint(params), seconds=time.monotonic()-start,
                          peak_mib=torch.cuda.max_memory_allocated() // 2**20, **data)
        dev = [r.env.result() for r in collect(policy, cases("dev"))]
        save(out / f"{name}_dev.json", dev)
        arms[name]["dev"] = sum(r["pass"] for r in dev)
        print(seed, name, "dev", arms[name]["dev"], "seconds", round(arms[name]["seconds"], 1),
              "updates", arms[name]["updates"], flush=True)
        save(out / "progress.json", arms)

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    initial = fingerprint(params)
    demos = collect(policy, cases("sft"), teacher=True)
    if not all(r.env.result()["pass"] for r in demos):
        raise ValueError("SFT 演示未通过")
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(params.values(), lr=p["sft_lr"], weight_decay=0)
    curve = []
    for _ in range(p["sft_epochs"]):
        rng.shuffle(demos)
        for i in range(0, len(demos), p["sft_batch"]):
            curve.append(update(policy, demos[i:i+p["sft_batch"]], optimizer))
    record("sft", start, curve=curve, initial=initial, updates=len(curve))
    base = {k: v.detach().clone() for k, v in params.items()}
    first = None
    for arm in ARMS:
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(base[k])
        initial = fingerprint(params)
        if initial != arms["sft"]["adapter"]:
            raise ValueError("SFT 恢复失败")
        optimizer = torch.optim.AdamW(params.values(), lr=p["rl_lr"], weight_decay=0)
        generator = torch.Generator().manual_seed(seed+1)
        curve = []
        tasks = cases("train")
        if len(tasks) != p["batches"]*p["tasks_per_batch"]:
            raise ValueError("训练划分长度不符")
        for step in range(p["batches"]):
            n = p["tasks_per_batch"]
            group = [c for c in tasks[n*step:n*(step+1)] for _ in range(p["group"])]
            batch = collect(policy, group, p["temperature"], generator)
            stats, rows, weights = sample_stats(batch, arm)
            if step == 0:
                fp = digest([(r["task"], r["actions"], r["logp"]) for r in rows])
                if first is not None and fp != first:
                    raise ValueError("首批采样或旧分数不一致")
                first = fp
            stats["updates"] = []
            if stats["signal"]:
                for _ in range(p["epochs"]):
                    stats["updates"].append(update(policy, batch, optimizer, p["temperature"], weights))
            stats["sha256"] = digest(rows)
            save(out / f"{arm}_{step}.json", rows)
            curve.append(stats)
        change = delta(params, base)
        updates = sum(len(b["updates"]) for b in curve)
        if bool(change) != bool(updates):
            raise ValueError("更新计数与权重变化不一致")
        record(arm, start, initial=initial, first_batch=first, delta=change, curve=curve, updates=updates)
    save(out / "trained.json", arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(3101, 3106)))
    args = parser.parse_args()
    check_model(args.model)
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    save(args.out / "manifest.json", dict(manifest(), seeds=args.seeds, device=torch.cuda.get_device_name()))
    for s in args.seeds:
        torch.manual_seed(s)
        policy = Policy(args.model)
        run(policy, s, args.out)
        del policy
