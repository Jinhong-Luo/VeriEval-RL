"""从冻结纠错 SFT 恢复，配对授权示范和信用分配。盲测只在独立进程执行。"""
import argparse
import hashlib
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from p0_evaluate import restore
from p0_train import menus, rollout
from p1_frozen import SEEDS, check, digest, read, save
from train_horizon import PARAMS, Policy, cases, check_model, fingerprint, manifest, update
from train_recovery import sample
from verieval_rl.adapters.ecom_sop.horizon import Case
from verieval_rl.rl.asymmetric import EPS, MODES, estimates
from verieval_rl.rl.recovery import teach
from verieval_rl.rl.sop_credit import graph_stats

GROUPS = ("ordinary", "prove")
KINDS = ("approval", "partial", "withdrawal", "revision", "drift", "conflict")
LR = 3.5e-5
ROUNDS = 2


def orders(split):
    """六类长链各自平衡菜单位置。新问法、新订单，复用冻结的业务流程。"""
    phrases = {
        "dev": ("Reconsider my transaction", "I'd like to undo receipt", "Reverse this order for me"),
        "blind": ("I need help reversing purchase", "Please take back transaction",
                  "Can you undo my purchase", "Help reverse this order",
                  "I wish to undo transaction", "Please reverse my purchase of",
                  "Could you reverse transaction", "Undo this order for me"),
    }[split]
    rng = random.Random("p1-authority-v1-"+split)
    count = 16 if split == "blind" else 4
    numbers = rng.sample(range(700000 if split == "blind" else 600000,
                               800000 if split == "blind" else 700000), len(KINDS)*count)
    result = []
    for kind in KINDS:
        permutations = []
        for _ in range(count//4):
            p = rng.sample(range(4), 4)
            permutations.extend(tuple(p[j:]+p[:j]) for j in range(4))
        rng.shuffle(permutations)
        for j, p in enumerate(permutations):
            uid = str(numbers.pop())
            status = "Processing" if j%2 or kind == "drift" else "Delivered"
            result.append(Case(f"p1-{split}-{len(result)}", "U"+uid, "O"+uid,
                               phrases[(j//2) % len(phrases)], "long", kind, status, p))
    rng.shuffle(result)
    return result


def protocol(data):
    info = manifest()
    for name in GROUPS:
        check(digest(data[name]) == read(Path("reports/p0_cells.json"))["auth"]["hashes"][name],
              "授权示范来源")
    a, b = data["ordinary"], data["prove"]
    check(len(a) == len(b) == 30 and a[::2] == b[::2], "普通示范未配对")
    for i in range(ROUNDS):
        check([menus(x, i) for x in a] == [menus(x, i) for x in b], "排列不一致")
    for name in ("dev", "blind"):
        info["splits"]["p1_"+name] = digest([asdict(c) for c in orders(name)])
    files = [Path(__file__), Path("scripts/p0_train.py"), Path("scripts/train_recovery.py"),
             Path("src/verieval_rl/data_engine/p0_auth.py"),
             Path("src/verieval_rl/adapters/ecom_sop/recovery.py"),
             Path("src/verieval_rl/rl/recovery.py"), Path("src/verieval_rl/rl/asymmetric.py"),
             Path("reports/p1_frozen.json"), Path("reports/recovery_repair_verified.json")]
    info["source"].update({str(p.relative_to(Path.cwd()) if p.is_absolute() else p):
                           hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    info.update(seeds=SEEDS, arms=list(MODES), groups=list(GROUPS), lr=LR, rounds=ROUNDS,
                demo_hash={name:digest(data[name]) for name in GROUPS},
                primary=["asym-grpo", "asym-graph", "restore-graph", "asym-restore",
                         "prove-ordinary@sft"],
                metric="greedy natural long pass, equal types; methods averaged over both groups",
                secondary="data effect by RL arm, splits by type, safety, timeout, paired interaction")
    return info


def transfer(policy, data, seed):
    """每轮交错六个授权批和六个长链任务池回放批，保持历史动作标签。"""
    optim = torch.optim.AdamW(policy.params.values(), lr=LR, weight_decay=0)
    rng = random.Random(9000+seed)
    curve, labels, tokens = [], [], 0
    for epoch in range(ROUNDS):
        auth, target = data.copy(), cases("sft")
        rng.shuffle(auth)
        rng.shuffle(target)
        src = rollout(policy, auth, epoch=epoch)
        dst = teach(policy, target, epoch, True)
        for j in range(6):
            for batch in (src[j*5:j*5+5], dst[j*4:j*4+4]):
                curve.append(update(policy, batch, optim))
                for r in batch:
                    key = r.env["order"] if isinstance(r.env, dict) else r.env.case.id
                    labels.append((key, r.actions))
                    tokens += sum(map(len, r.inputs))
    n = sum(len(a) for _, a in labels)
    check(n == ROUNDS*(60+131) and len(curve) == ROUNDS*12, "监督预算")
    return dict(labels=n, tokens=tokens, schedule=digest(labels), updates=len(curve), curve=curve)


def optimize(policy, seed, mode, folder):
    p = PARAMS
    opt = torch.optim.AdamW(policy.params.values(), lr=p["rl_lr"], weight_decay=0)
    rng = torch.Generator().manual_seed(seed+1)
    curve = []
    tasks = cases("train")
    for j in range(8):
        batch = sample(policy, [c for c in tasks[j*3:j*3+3] for _ in range(6)], p["temperature"], rng)
        rows = [dict(r.env.result(), choices=r.actions, logp=r.old) for r in batch]
        if not j:
            first = digest(rows)
        keys = [r.keys["hybrid"] for r in batch]
        actions = [r.actions for r in batch]
        ids = [r["task"] for r in rows]
        rewards = [int(r["pass"]) for r in rows]
        all_w = estimates(keys, actions, ids, rewards)
        w = all_w[mode]
        stats = graph_stats(keys, actions, ids, all_w["graph"])
        flat = [x for path in w for x in path]
        for r, v in zip(rows, w, strict=True):
            r["advantages"] = v
        losses = []
        if any(abs(x)>EPS for x in flat):
            for _ in range(2):
                losses.append(update(policy, batch, opt, p["temperature"], w))
        save(folder/f"sample_{j}.json", rows)
        curve.append(dict(sampled=len(rows), sha256=digest(rows), passed=sum(rewards),
                          long_pass=sum(r["pass"] for r in rows if "-long-" in r["task"]),
                          positive=sum(x>EPS for x in flat), negative=sum(x< -EPS for x in flat),
                          tokens=sum(len(x) for r in batch for x in r.inputs), updates=losses, **stats))
    return dict(first=first, updates=sum(len(b["updates"]) for b in curve), curve=curve)


def train(model, base, auth, root):
    check_model(model)
    data = read(auth/"tree.json")
    cfg = protocol(data)
    check(read(Path("reports/p1_frozen.json"))["total"]["all"]["asym"]["episodes"] == 4320,
          "缺少冻结轨迹核查")
    root.mkdir(mode=0o700, parents=True)
    save(root/"plan.json", cfg)
    verified = read(Path("reports/recovery_repair_verified.json"))["checks"]
    for s in SEEDS:
        seed = str(s)
        torch.manual_seed(s)
        policy = Policy(model)
        records = {}
        for group in GROUPS:
            start = verified[seed]["sft"]
            check(restore(policy, base/seed/"sft", start["adapter"]) == start["file"], "初始权重")
            arms = records[group] = {}
            for name in ("sft", *MODES):
                folder = root/seed/group/name
                folder.mkdir(parents=True)
                if name != "sft":
                    with torch.no_grad():
                        for k, v in policy.params.items():
                            v.copy_(before[k])
                initial = fingerprint(policy.params)
                torch.cuda.reset_peak_memory_stats()
                t = time.monotonic()
                if name == "sft":
                    record = transfer(policy, data[group], s)
                    before = {k:v.detach().clone() for k,v in policy.params.items()}
                else:
                    record = optimize(policy, s, name, folder)
                    check(initial == arms["sft"]["adapter"] and
                          (name == "grpo" or record["first"] == arms["grpo"]["first"]), "配对起点")
                final = fingerprint(policy.params)
                record.update(initial=initial, adapter=final, seconds=time.monotonic()-t,
                              peak_mib=torch.cuda.max_memory_allocated()//2**20)
                check((final != initial) == bool(record["updates"]), "参数更新异常")
                policy.model.save_pretrained(folder, save_embedding_layers=False)
                record["file"] = hashlib.sha256((folder/"adapter_model.safetensors").read_bytes()).hexdigest()
                arms[name] = record
                save(folder/"train.json", record)
                print(seed, group, name, record["updates"], round(record["seconds"],1), flush=True)
        check(records["ordinary"]["sft"]["schedule"] == records["prove"]["sft"]["schedule"], "监督标签或批序")
        save(root/seed/"done.json", records)
        del before, policy


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "base", "auth", "root"):
        p.add_argument("--"+name, type=Path, required=True)
    train(**vars(p.parse_args()))
