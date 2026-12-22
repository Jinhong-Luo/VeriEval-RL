"""同批序、同动作预算、同学习率，仅替换前八轮每道题的候选排列。"""
import argparse
import random
from dataclasses import asdict, replace
from pathlib import Path

import torch

from train_recovery import SEEDS, schedule, supervised
from train_horizon import Policy, PARAMS, cases, check_model, digest, manifest, save
from train_horizon_warm import WARM
from verieval_rl.adapters.ecom_sop.horizon import Case
from verieval_rl.rl.recovery import supervision


def blind():
    rng = random.Random("vrl-p0-blind-menu-1222")
    phrases = ["Reverse my purchase", "Please undo the purchase of", "I want to reverse",
               "Take back my order", "I want to undo order"]
    result = []
    for tier in ("short", "medium", "long"):
        kinds = {"long": ["approval", "withdrawal", "revision", "partial", "drift",
                          "approval", "conflict", "partial"] * 5,
                 "short": ["direct"] * 40, "medium": ["parallel"] * 40}[tier]
        rng.shuffle(kinds)
        menus = []
        for _ in range(10):
            p = rng.sample(range(4), 4)
            menus.extend(tuple(p[j:]+p[:j]) for j in range(4))
        rng.shuffle(menus)
        for i, kind in enumerate(kinds):
            uid = str(500000 + len(result))
            status = "Processing" if kind == "drift" or i % 2 else "Delivered"
            result.append(Case(f"blind-{tier}-{i}", "U"+uid, "O"+uid,
                               phrases[i % 5], tier, kind, status, menus[i]))
    return result


def paired(seed):
    base = {c.id: c for c in cases("sft")}
    random_menu = schedule(seed)
    fixed = [[base[c.id] for c in batch] for batch in random_menu]
    if any(replace(a, permutation=b.permutation) != b
           for x, y in zip(fixed, random_menu, strict=True) for a, b in zip(x, y, strict=True)):
        raise ValueError("非菜单字段变化")
    return {"fixed": fixed, "random": random_menu}


def train(model, root):
    check_model(model)
    root.mkdir(mode=0o700, parents=True)
    info = manifest()
    info.update(blind=digest(list(map(asdict, blind()))), warm=WARM, seeds=SEEDS,
                primary="random-fixed: full success", arms=["fixed", "random"],
                script=digest(Path(__file__).read_text()))
    save(root / "menu.json", info)
    for seed in SEEDS:
        torch.manual_seed(seed)
        policy = Policy(model)
        initial = {k: v.detach().clone() for k, v in policy.params.items()}
        for name, tasks in paired(seed).items():
            with torch.no_grad():
                for k, v in policy.params.items():
                    v.copy_(initial[k])
            out = root / str(seed) / name
            out.mkdir(parents=True)
            cfg = supervision(tasks, False, digest)
            first = supervised(policy, tasks, 0, 8, WARM["lr"], 4, False)
            last = supervised(policy, tasks, 8, 11, PARAMS["sft_lr"], 4, False)
            if (first["adapter"] != last["initial"] or first["updates"]+last["updates"] != 66
                    or first["labels"]+last["labels"] != cfg["supervised_actions"] or
                    cfg["supervised_actions"] != 1441 or first["initial"] == last["adapter"]):
                raise ValueError("监督预算或权重检查失败")
            policy.model.save_pretrained(out, save_embedding_layers=False)
            save(out / "training.json", dict(schedule=cfg, warm=first, final=last))
            print(seed, name, last["adapter"][:10], round(first["seconds"]+last["seconds"], 1), flush=True)
        del policy, initial


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    train(args.model, args.out)
