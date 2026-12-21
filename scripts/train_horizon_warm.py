"""只在 SFT 分区扩充工具顺序。保留原来的终段监督和完整 RL 协议。"""

import argparse
import hashlib
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from train_horizon import (Policy, cases, check_model, collect, digest, fingerprint, manifest,
                           run, save, update)

WARM = dict(epochs=8, batch=4, lr=.0001, generator="sop-permutation-2")


def demonstrations():
    rng = random.Random(WARM["generator"])
    for _ in range(WARM["epochs"]):
        tasks = [replace(c, permutation=tuple(rng.sample(range(4), 4))) for c in cases("sft")]
        rng.shuffle(tasks)
        yield tasks


def warm_manifest():
    return dict(**WARM, sha256=digest([[asdict(c) for c in batch] for batch in demonstrations()]),
                script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def warm(policy):
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.AdamW(policy.params.values(), lr=WARM["lr"], weight_decay=0)
    curve = []
    for tasks in demonstrations():
        demos = collect(policy, tasks, teacher=True)
        if not all(r.env.result()["pass"] for r in demos):
            raise ValueError("增强示范未通过终态检查")
        n = WARM["batch"]
        for i in range(0, len(demos), n):
            curve.append(update(policy, demos[i:i+n], optimizer))
    torch.cuda.synchronize()
    return dict(curve=curve, seconds=time.monotonic()-start, adapter=fingerprint(policy.params),
                peak_mib=torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    check_model(args.model)
    seeds = list(range(3101, 3106))
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    save(args.out / "manifest.json", dict(manifest(), seeds=seeds, device=torch.cuda.get_device_name(),
                                         warm=warm_manifest()))
    for s in seeds:
        torch.manual_seed(s)
        policy = Policy(args.model)
        before = warm(policy)
        save(args.out / f"warm_{s}.json", before)
        print(s, "warm", len(before["curve"]), "seconds", round(before["seconds"], 1), flush=True)
        run(policy, s, args.out)
        del policy
