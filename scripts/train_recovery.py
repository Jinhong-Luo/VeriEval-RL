"""五种子、等监督动作预算，两种示范均使用相同的错误回执环境。"""

import argparse
import hashlib
import random
import time
from pathlib import Path

import torch

from train_horizon import (ARMS, PARAMS, Policy, cases, check_model, delta, digest, fingerprint,
                           manifest, sample_stats, save, update)
from train_horizon_warm import WARM, demonstrations, warm_manifest
from verieval_rl.rl.recovery import sample, supervision, teach

SEEDS = list(range(3101, 3106))
GROUPS = ("clean", "repair")
METHODS = {name: ARMS[name] for name in ("grpo", "graft_hybrid", "adaptive")}


def schedule(seed):
    epochs = list(demonstrations())
    tasks = cases("sft")
    rng = random.Random(seed)
    for _ in range(PARAMS["sft_epochs"]):
        rng.shuffle(tasks)
        epochs.append(tasks.copy())
    return epochs


def description(group):
    info = manifest()
    info.update(recovery=group, seeds=SEEDS, arms=METHODS, warm=warm_manifest())
    for name in (Path(__file__), Path("src/verieval_rl/rl/recovery.py"),
                 Path("src/verieval_rl/adapters/ecom_sop/recovery.py")):
        info["source"][str(name.relative_to(Path.cwd()) if name.is_absolute() else name)] = (
            hashlib.sha256(name.read_bytes()).hexdigest())
    checks = {seed: supervision(schedule(seed), group == "repair", digest) for seed in SEEDS}
    totals = {v["supervised_actions"] for v in checks.values()}
    if len(totals) != 1:
        raise ValueError("不同种子监督预算不一致")
    info.update(supervised_actions=totals.pop(), supervision=checks,
                supervision_sha256=digest([r["supervision_sha256"] for r in checks.values()]))
    return info


def supervised(policy, tasks, start, end, lr, size, repair):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    initial = fingerprint(policy.params)
    optimizer = torch.optim.AdamW(policy.params.values(), lr=lr, weight_decay=0)
    curve = []
    labels = tokens = 0
    for epoch in range(start, end):
        batch = teach(policy, tasks[epoch], epoch, repair)
        labels += sum(len(r.actions) for r in batch)
        tokens += sum(len(x) for r in batch for x in r.inputs)
        for i in range(0, len(batch), size):
            curve.append(update(policy, batch[i:i+size], optimizer))
    torch.cuda.synchronize()
    return dict(curve=curve, initial=initial, seconds=time.monotonic()-t0,
                peak_mib=torch.cuda.max_memory_allocated() // 2**20, updates=len(curve),
                adapter=fingerprint(policy.params), labels=labels, input_tokens=tokens)


def rl(policy, seed, arm, base, out):
    with torch.no_grad():
        for k, v in policy.params.items():
            v.copy_(base[k])
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    p = PARAMS
    initial = fingerprint(policy.params)
    optimizer = torch.optim.AdamW(policy.params.values(), lr=p["rl_lr"], weight_decay=0)
    rng = torch.Generator().manual_seed(seed + 1)
    curve = []
    train = cases("train")
    for step in range(p["batches"]):
        n = p["tasks_per_batch"]
        tasks = [c for c in train[step*n:(step+1)*n] for _ in range(p["group"])]
        batch = sample(policy, tasks, p["temperature"], rng)
        stats, rows, weights = sample_stats(batch, arm)
        if step == 0:
            first = digest([(r["task"], r["actions"], r["logp"]) for r in rows])
        stats["updates"] = []
        if stats["signal"]:
            for _ in range(p["epochs"]):
                stats["updates"].append(update(policy, batch, optimizer, p["temperature"], weights))
        stats["sha256"] = digest(rows)
        save(out / f"{arm}_{step}.json", rows)
        curve.append(stats)
    change = delta(policy.params, base)
    steps = sum(len(b["updates"]) for b in curve)
    if bool(change) != bool(steps):
        raise ValueError("权重变化与有效更新不符")
    torch.cuda.synchronize()
    return dict(adapter=fingerprint(policy.params), first_batch=first, initial=initial, curve=curve,
                delta=change, updates=steps, seconds=time.monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated() // 2**20)


def train(policy, root, group, seed, initial):
    out = root / group / str(seed)
    out.mkdir()
    with torch.no_grad():
        for k, v in policy.params.items():
            v.copy_(initial[k])
    tasks = schedule(seed)
    repair = group == "repair"
    before = supervised(policy, tasks, 0, WARM["epochs"], WARM["lr"], WARM["batch"], repair)
    save(root / group / f"warm_{seed}.json", before)
    record = supervised(policy, tasks, WARM["epochs"], len(tasks), PARAMS["sft_lr"], PARAMS["sft_batch"], repair)
    if before["adapter"] != record["initial"] or before["updates"] + record["updates"] != 66:
        raise ValueError("监督训练交接不符")
    base = {n: v.detach().clone() for n, v in policy.params.items()}
    arms = {}
    first = None
    for arm in ("sft", *METHODS):
        if arm != "sft":
            record = rl(policy, seed, arm, base, out)
            first = first or record["first_batch"]
            if record["initial"] != arms["sft"]["adapter"] or first != record["first_batch"]:
                raise ValueError("同监督组内的首批动作或概率不一致")
        policy.model.save_pretrained(out / arm, save_embedding_layers=False)
        dev = [s.env.result() for s in sample(policy, cases("dev"))]
        save(out / f"{arm}_dev.json", dev)
        record["dev"] = sum(r["pass"] for r in dev)
        arms[arm] = record
        save(out / "progress.json", arms)
        print(group, seed, arm, "dev", record["dev"], "updates", record["updates"],
              "seconds", round(record["seconds"], 1), flush=True)
    save(out / "trained.json", arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check_model(args.model)
    configs = {g: description(g) for g in GROUPS}
    if configs["clean"]["supervision_sha256"] != configs["repair"]["supervision_sha256"]:
        raise ValueError("两种示范的标签、菜单或批序不同")
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    for name in GROUPS:
        (args.out / name).mkdir()
        save(args.out / name / "manifest.json", dict(configs[name], device=torch.cuda.get_device_name()))
    for seed in SEEDS:
        torch.manual_seed(seed)
        policy = Policy(args.model)
        initial = {n: v.detach().clone() for n, v in policy.params.items()}
        for name in GROUPS:
            train(policy, args.out, name, seed, initial)
        del initial, policy
