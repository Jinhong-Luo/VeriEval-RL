"""中链收官。先在开发分区校准，单独冻结协议，再按配对日程训练。"""
import argparse
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from train_horizon import MODEL_HASH, Policy, check_model, delta, digest, fingerprint
from verieval_rl.adapters.ecom_sop.closing import Checkout, orders
from verieval_rl.rl.closing import (CLIP, EPS, GAMMA, GROUP, KL, LAM, clone, copy_params,
                                    credit, optimize)
from verieval_rl.rl.horizon_policy import Sample, update

SEEDS = list(range(3101, 3106))
ARMS = ("grpo", "graft")
PILOT = 3099
TEMP, MICRO, BATCH, PASSES = 1., 8, 4, 2
LR, SFT_LR = 1.0e-5, 1.0e-4
SOURCES = ["scripts/closing_train.py", "scripts/train_horizon.py", "scripts/train_sop_lora.py",
           "src/verieval_rl/adapters/ecom_sop/closing.py",
           "src/verieval_rl/adapters/ecom_sop/horizon.py",
           "src/verieval_rl/rl/closing.py", "src/verieval_rl/rl/horizon_policy.py",
           "src/verieval_rl/rl/sop_lora.py", "src/verieval_rl/rl/sop_objectives.py"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as f:
        f.write(raw+"\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def inputs(tasks):
    return digest([asdict(t) for t in tasks])


def settings():
    return dict(model=MODEL_HASH, r=8, alpha=16, sft_lr=SFT_LR, rl_lr=LR, group=GROUP,
                batch=BATCH, temperature=TEMP, micro=MICRO, passes=PASSES, clip=CLIP,
                kl=KL, reference="seed_sft", kl_mode="exact_categorical_forward",
                gamma=GAMMA, lam=LAM, bellman="action_level", propagation="full_graph",
                episode_weight=0, step_weight=1, scale="node_sample_std", reward="terminal_pass",
                optimizer="AdamW", weight_decay=0, max_norm=1.,
                source={p: sha(p) for p in SOURCES})


@torch.no_grad()
def collect(policy, tasks, rng=None, teacher=None):
    rows = [Sample(Checkout(c)) for c in tasks]
    while active := [r for r in rows if not r.env.done]:
        states = {}
        for r in active:
            x = r.env.prompt()
            if x not in states:
                states[x] = tuple(policy.encode(x))
            r.inputs.append(states[x])
            r.keys["business"].append(r.env.state())
        if teacher is not None:
            actions = [teacher.choice(r.env.correct()) for r in active]
        else:
            xs = list(states.values())
            lookup = {x: i for i, x in enumerate(xs)}
            size = 16 if rng is None else MICRO
            prob = torch.cat([policy.scores([list(x) for x in xs[i:i+size]], TEMP)
                              for i in range(0, len(xs), size)]).cpu()
            lp = prob[[lookup[r.inputs[-1]] for r in active]]
            actions = (lp.argmax(-1) if rng is None else
                       torch.multinomial(lp.exp(), 1, generator=rng).flatten()).tolist()
            for r, a, p in zip(active, actions, lp, strict=True):
                r.old.append(p[a].item())
        for r, a in zip(active, actions, strict=True):
            r.actions.append(a)
            r.env.step(a)
    return rows


def schedule(split, seed, cycles):
    rng = random.Random(seed+32000)
    batches = []
    for _ in range(cycles):
        tasks = orders(split)
        rng.shuffle(tasks)
        for j in range(0, len(tasks), BATCH):
            batches.append([t for t in tasks[j:j+BATCH] for _ in range(GROUP)])
    return batches


def encode(rows):
    return ["".join(map(str, r.actions)) for r in rows]


def save_adapter(policy, path):
    policy.model.save_pretrained(path, save_embedding_layers=False)
    binary = (path/"adapter_model.safetensors").read_bytes()
    return dict(adapter=fingerprint(policy.params), file=hashlib.sha256(binary).hexdigest())


def adam(policy, lr):
    return torch.optim.AdamW(policy.params.values(), lr=lr, weight_decay=0.)


def supervise(policy, seed, pilot, epochs):
    t0 = time.monotonic()
    start = fingerprint(policy.params)
    opt = adam(policy, SFT_LR)
    rng = random.Random(seed)
    split = "pilot_demo" if pilot else "demo"
    curve, dev, trace = [], [], []
    for epoch in range(1, epochs+1):
        tasks = orders(split)
        rng.shuffle(tasks)
        rows = collect(policy, tasks, teacher=rng)
        check(all(r.env.result()["pass"] for r in rows), "示范未通过")
        trace.append(encode(rows))
        for j in range(0, len(rows), BATCH):
            curve.append(update(policy, rows[j:j+BATCH], opt))
        if pilot and epoch % 2 == 0:
            pred = collect(policy, orders("dev"))
            n = sum(r.env.result()["pass"] for r in pred)
            dev.append(dict(epoch=epoch, success=n, total=len(pred), choices=encode(pred)))
            print("pilot SFT", epoch, n, "/", len(pred), flush=True)
            if .20 <= n/len(pred) <= .80:
                break
    if pilot:
        check(.20 <= dev[-1]["success"]/dev[-1]["total"] <= .80, "开发集无合格起点")
    return dict(epochs=epoch, initial=start, curve=curve, dev=dev, schedule=digest(trace),
                labels=sum(len(c) for ep in trace for c in ep), seconds=time.monotonic()-t0)


def learn(policy, seed, arm, sft, batches):
    t0 = time.monotonic()
    copy_params(policy.params, sft)
    ref = fingerprint(sft)
    check(fingerprint(policy.params) == ref, "起点与 KL 参考不符")
    opt = adam(policy, LR)
    rng = torch.Generator().manual_seed(seed+1)
    curve = []
    for b, tasks in enumerate(batches):
        rows = collect(policy, tasks, rng)
        w = credit(rows, arm)
        signal = sum(abs(v) > EPS for seq in w for v in seq)
        updates = optimize(policy, rows, opt, TEMP, w, sft, MICRO, PASSES) if signal else []
        item = dict(choices=encode(rows), logp_digest=digest([r.old for r in rows]),
                    weights=digest(w), actions=sum(len(r.actions) for r in rows),
                    tokens=sum(len(x) for r in rows for x in r.inputs), signal=signal,
                    positives=sum(r.env.result()["pass"] for r in rows), updates=updates)
        curve.append(item)
        if b == 0 or (b+1) % 6 == 0:
            print(seed, arm, b+1, "batch successes", item["positives"], "signal", signal,
                  "seconds", round(time.monotonic()-t0, 1), flush=True)
    check(fingerprint(sft) == ref, "冻结参考被改变")
    return dict(reference=ref, curve=curve, delta=delta(policy.params, sft),
                updates=sum(len(b["updates"]) for b in curve), seconds=time.monotonic()-t0,
                peak_mib=torch.cuda.max_memory_allocated()//2**20)


def run_seed(model, root, seed, pilot, epochs, cycles):
    out = root/str(seed)
    out.mkdir(mode=0o700)
    torch.manual_seed(seed)
    policy = Policy(model)
    torch.cuda.reset_peak_memory_stats()
    rec = supervise(policy, seed, pilot, epochs)
    report = {"sft": dict(rec, **save_adapter(policy, out/"sft"))}
    print(seed, "sft", rec["epochs"], round(rec["seconds"], 1), flush=True)
    sft = clone(policy.params)
    tasks = schedule("pilot_rl" if pilot else "train", seed, cycles)
    if pilot:
        tasks = tasks[:4]
    write(out/"sft.json", report["sft"])
    for arm in ARMS:
        record = learn(policy, seed, arm, sft, tasks)
        report[arm] = dict(record, **save_adapter(policy, out/arm))
        check(record["reference"] == report["sft"]["adapter"], "参考不符")
        if pilot:
            dev = collect(policy, orders("dev"))
            report[arm]["dev"] = encode(dev)
        write(out/(arm+".json"), report[arm])
        print(seed, arm, "updates", record["updates"], "delta", record["delta"], flush=True)
    for k in ("choices", "logp_digest"):
        check(report["grpo"]["curve"][0][k] == report["graft"]["curve"][0][k], "首批不一致")
    write(out/"done.json", digest(report))
    return report


def pilot_check(report):
    for arm in ARMS:
        r = report[arm]
        us = [u for b in r["curve"] for u in b["updates"]]
        check(all(u["clipped"] == 0 for u in us[::PASSES]), "更新前比率偏移")
        check(r["delta"] > 0 and len(us) >= 4 and sum(u["grad"] > EPS for u in us) >= 4
              and max(u["kl"] for u in us) > EPS and abs(us[0]["kl"]) < 1e-6,
              "有效更新或 KL 校准失败")
        check(sum(u["clipped"] for u in us) < sum(len(b["updates"])*b["signal"]
                                                    for b in r["curve"]), "有效信号完全被裁剪")


def protocol(root, cycles):
    p = read(root/"pilot.json")
    pilot_check(p["report"])
    check(p["settings"] == settings(), "校准后训练配置发生变化")
    check(1 <= cycles <= 5, "非法预算")
    splits = {k: orders(k) for k in ("pilot_demo", "pilot_rl", "dev", "demo", "train", "blind")}
    for field in ("user", "order", "request"):
        groups = [{getattr(c, field) for c in cases} for cases in splits.values()]
        check(sum(map(len, groups)) == len(set.union(*groups)), "跨区重复")
    check(len(splits["blind"]) == 96 and set(Counter(c.stratum for c in splits["blind"]).values())
          == {8}, "盲测分层")
    return dict(settings=settings(), seeds=SEEDS, arms=["sft", *ARMS], pilot=digest(p),
                epochs=p["report"]["sft"]["epochs"], cycles=cycles, batches=cycles*12,
                splits={k: inputs(v) for k, v in splits.items()},
                schedule={str(s): digest([[c.id for c in batch] for batch in schedule("train", s, cycles)])
                          for s in SEEDS}, scoring={p: sha(p) for p in
                          ("scripts/closing_eval.py", "scripts/closing_results.py")},
                primary="greedy natural pass: graft - grpo", safety="unauthorized attempt / episode",
                diagnostic="same seed SFT stochastic G=8; negative on failed correct prefix / first error",
                draws=10000, bootstrap_seed=9237, strata="length x authorization",
                protocol="one blind evaluation after all training; no selection or restart")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "freeze", "train"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--cycles", type=int)
    args = parser.parse_args()
    root = args.root
    if args.stage == "freeze":
        plan = protocol(root, args.cycles)
        write(root/"plan.json", plan)
        print("frozen", digest(plan), plan["batches"], "batches per RL arm per seed")
        return
    check_model(args.model)
    torch.cuda.set_per_process_memory_fraction(.43)
    start = time.monotonic()
    if args.stage == "pilot":
        root.mkdir(mode=0o700)
        report = run_seed(args.model, root, PILOT, True, 6, 1)
        write(root/"pilot.json", dict(settings=settings(), report=report, seconds=time.monotonic()-start))
        pilot_check(report)
        print("pilot ok", round(time.monotonic()-start, 2), flush=True)
    else:
        plan = read(root/"plan.json")
        check(plan == protocol(root, plan["cycles"]), "正式协议发生变化")
        trained = {}
        for seed in SEEDS:
            rec = run_seed(args.model, root, seed, False, plan["epochs"], plan["cycles"])
            trained[str(seed)] = digest(rec)
        check(plan == protocol(root, plan["cycles"]), "运行期间协议变化")
        write(root/"trained.json", dict(plan=digest(plan), trained=trained, seconds=time.monotonic()-start))
        print("all training complete", flush=True)


if __name__ == "__main__":
    main()
