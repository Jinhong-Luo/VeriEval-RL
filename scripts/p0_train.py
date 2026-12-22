"""冻结 SQLite 动作树后开展授权示范与奖励消融。测试阶段另行重载。"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from p0_menu import SEEDS, Policy, check_model, digest, save
from train_horizon import PARAMS, fingerprint, update
from train_sop_lora import MODEL_HASH
from verieval_rl.data_engine.p0_auth import GOLD, build, prompt
from verieval_rl.rl.horizon_policy import Sample
from verieval_rl.rl.sop_objectives import advantages

ARMS = ("ordinary", "prove", "A", "B", "C", "D")
G = 6
TEMP = 1.2


def read(path):
    return json.loads(path.read_bytes())


def menus(item, epoch):
    """同源、同轮、同菜单。随机数不依赖示范类型。"""
    rng = random.Random(f'{epoch}/{item["order"]}')
    return [rng.sample(m, 4) for m in item["menus"]]


@torch.no_grad()
def rollout(policy, items, generator=None, epoch=None):
    rows = [Sample(item) for item in items]
    for stage in (0, 1):
        active = [r for r in rows if epoch is not None or not stage or
                  r.env["menus"][0][r.actions[0]] == "lookup"]
        if not active:
            break
        xs = {}
        for r in active:
            item = r.env
            if epoch is not None:
                item = dict(item, menus=menus(item, epoch))
                label = GOLD[item["kind"]] if stage else "lookup"
                r.actions.append(item["menus"][stage].index(label))
            x = tuple(policy.encode(prompt(item, stage)))
            r.inputs.append(x)
            xs.setdefault(x, len(xs))
        if epoch is not None:
            continue
        keys = list(xs)
        temp = TEMP if generator is not None else 1.
        outputs = torch.cat([policy.scores([list(k) for k in keys[j:j+24]], temp)
                             for j in range(0, len(keys), 24)]).cpu()
        logp = outputs[[xs[r.inputs[-1]] for r in active]]
        choices = (logp.argmax(-1) if generator is None else
                   torch.multinomial(logp.exp(), 1, generator=generator).flatten())
        for r, a, lp in zip(active, choices.tolist(), logp, strict=True):
            r.old.append(lp[a].item())
            r.actions.append(a)
    return rows


def action(row):
    return row.env["menus"][len(row.actions)-1][row.actions[-1]]


def credit(batch, arm):
    selected, scores = [], []
    for i, row in enumerate(batch):
        val = row.env["leaves"][action(row)]["scores"][arm]
        if val is not None:
            selected.append(i)
            scores.append(val)
    ids = [batch[i].env["order"] for i in selected]
    weights = advantages("grpo", [["step"]*len(batch[i].actions) for i in selected], scores, ids)
    full = [[0.]*len(r.actions) for r in batch]
    for i, w in zip(selected, weights, strict=True):
        full[i] = w
    return selected, full


def signals(batch):
    # 同一批轨迹同时换四种判分方式，比较标准化之后是否仍然有变化。
    table = {a: credit(batch, a)[1] for a in "ABCD"}
    return {a+b: sum(abs(x[0]-y[0]) > 1e-6 for x, y in zip(table[a], table[b], strict=True))
            for a, b in ("AB", "BC", "CD")}


def learn(policy, data, seed, arm, out):
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    initial = fingerprint(policy.params)
    curve = []
    log = []
    if arm in ("ordinary", "prove"):
        optim = torch.optim.AdamW(policy.params.values(), lr=.0001, weight_decay=0)
        rng = random.Random(seed)
        for epoch in range(8):
            tasks = data[arm].copy()
            rng.shuffle(tasks)
            batch = rollout(policy, tasks, epoch=epoch)
            log.extend([(r.env["order"], r.actions, list(map(len, r.inputs))) for r in batch])
            for j in range(0, 30, 5):
                curve.append(update(policy, batch[j:j+5], optim))
        if len(curve) != 48 or sum(len(v[1]) for v in log) != 480:
            raise ValueError("监督预算异常")
        detail = dict(supervised=480, tokens=sum(sum(v[2]) for v in log),
                      schedule=digest([v[:2] for v in log]))
    else:
        optim = torch.optim.AdamW(policy.params.values(), lr=PARAMS["rl_lr"], weight_decay=0)
        rng = torch.Generator().manual_seed(seed+1)
        for j in range(0, 32, 4):
            tasks = [c for c in data["rl"][j:j+4] for _ in range(G)]
            batch = rollout(policy, tasks, rng)
            selected, w = credit(batch, arm)
            rows = [(r.env["order"], r.actions, r.old, x) for r, x in zip(batch, w, strict=True)]
            log.append(dict(rows=rows, changed=signals(batch), excluded=len(batch)-len(selected)))
            if any(abs(row[0]) > 1e-7 for row in w):
                for _ in range(2):
                    curve.append(update(policy, [batch[i] for i in selected], optim, TEMP,
                                        [w[i] for i in selected]))
        detail = dict(first=digest([r[:3] for r in log[0]["rows"]]), sampled=32*G,
                      excluded=sum(b["excluded"] for b in log),
                      changed={k: sum(b["changed"][k] for b in log) for k in ("AB", "BC", "CD")})
    final = fingerprint(policy.params)
    if (initial != final) != bool(curve):
        raise ValueError("权重变化异常")
    policy.model.save_pretrained(out, save_embedding_layers=False)
    record = dict(initial=initial, adapter=final, updates=len(curve), seconds=time.monotonic()-start,
                  peak_mib=torch.cuda.max_memory_allocated()//2**20, trace=digest(log), **detail)
    save(out / "trace.json", log)
    save(out / "training.json", dict(record, curve=curve))
    print(seed, arm, record["updates"], round(record["seconds"], 2), flush=True)
    return record


def config(data):
    paths = [Path(__file__), Path("src/verieval_rl/data_engine/p0_auth.py"),
             Path("src/verieval_rl/data_engine/prove_synthesizer.py"),
             Path("src/verieval_rl/env/retail_adapter.py"), Path("src/verieval_rl/eval/verifier.py"),
             *(Path(f"src/verieval_rl/rl/{p}.py") for p in ("horizon_policy", "sop_lora", "sop_objectives"))]
    return dict(model=MODEL_HASH, seeds=SEEDS, arms=list(ARMS), group=G, temperature=TEMP,
                hashes={k: digest(v) for k, v in data.items()}, source={p.name: digest(p.read_text()) for p in paths},
                primary="strict pass excluding spec conflicts: prove-ordinary, B-A, C-B, D-C",
                secondary="attempts, actual commits, false stops, disagreement with intended action")


def train(root, model):
    check_model(model)
    data = read(root/"tree.json")
    (root/"weights").mkdir()
    save(root/"auth.json", config(data))
    for seed in SEEDS:
        torch.manual_seed(seed)
        policy = Policy(model)
        snapshots = {}
        records = {}
        for arm in ARMS:
            if arm == "ordinary":
                snapshots["base"] = {k: v.detach().clone() for k, v in policy.params.items()}
            else:
                source = snapshots["base" if arm == "prove" else "ordinary"]
                with torch.no_grad():
                    for k, p in policy.params.items():
                        p.copy_(source[k])
            out = root/"weights"/str(seed)/arm
            out.mkdir(parents=True)
            records[arm] = learn(policy, data, seed, arm, out)
            if arm == "ordinary":
                snapshots["ordinary"] = {k: v.detach().clone() for k, v in policy.params.items()}
        if (records["prove"]["initial"] != records["ordinary"]["initial"] or
                records["prove"]["schedule"] != records["ordinary"]["schedule"] or
                len({records[a]["first"] for a in "ABCD"}) != 1 or
                any(records[a]["initial"] != records["ordinary"]["adapter"] for a in "ABCD")):
            raise ValueError("配对失败")
        save(root/"weights"/str(seed)/"done.json", records)
        del snapshots, source, policy


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("build", "train"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    if args.mode == "build":
        args.root.mkdir(mode=0o700, parents=True)
        save(args.root/"tree.json", build())
    else:
        train(args.root, args.model)
