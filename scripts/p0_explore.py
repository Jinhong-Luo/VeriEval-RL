"""首种子终态基线零更新后，在盲测之前锁定一次高温敏感性对照。"""
import argparse
from pathlib import Path

import torch

import p0_train as protocol
from p0_evaluate import check, restore
from p0_train import SEEDS, Policy, check_model, config, digest, learn, read, save

EXTRA_TEMP = 3.0


def specification(root):
    return dict(base=digest(read(root/"auth.json")), temp=EXTRA_TEMP, seeds=SEEDS,
                source=digest(Path(__file__).read_text()), arms=list("ABCD"),
                purpose="secondary: raise exploration under identical raw rollout count")


def run(model, root):
    check_model(model)
    data = read(root/"tree.json")
    check(config(data) == read(root/"auth.json"), "主实验指纹")
    extra = root/"explore"
    extra.mkdir(mode=0o700)
    save(extra/"plan.json", specification(root))
    # 只在此独立进程中覆盖采样与概率比使用的温度。其余超参数完全一致。
    protocol.TEMP = EXTRA_TEMP
    for s in SEEDS:
        seed = str(s)
        folder = root/"weights"/seed
        expected = read(folder/"done.json")["ordinary"]["adapter"]
        torch.manual_seed(s)
        policy = Policy(model)
        runs = {}
        for arm in "ABCD":
            restore(policy, folder/"ordinary", expected)
            out = extra/seed/arm
            out.mkdir(parents=True)
            runs[arm] = learn(policy, data, s, arm, out)
            check(runs[arm]["initial"] == expected and runs[arm]["first"] == runs["A"]["first"],
                  "探索对照未配对")
        save(extra/seed/"done.json", runs)
        del policy


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    run(**vars(p.parse_args()))
