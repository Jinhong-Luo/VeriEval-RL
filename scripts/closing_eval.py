"""先验证 15 份权重及全部训练，再一次性揭盲。重放与复算无需模型。"""
import argparse
import hashlib
import math
import time
from pathlib import Path

import torch

from closing_results import summarize
from closing_train import (ARMS, BATCH, EPS, GROUP, PASSES, SEEDS, Checkout, Policy, Sample,
                           check, check_model, collect, credit, digest, encode, fingerprint, orders,
                           protocol, read, schedule, write)


def replay(task, code):
    row = Sample(Checkout(task))
    first = None
    for t, ch in enumerate(code):
        a = int(ch)
        row.keys["business"].append(row.env.state())
        if first is None and a not in row.env.correct():
            first = t
        row.actions.append(a)
        row.env.step(a)
    r = row.env.result()
    check(r["pass"] or first is not None, "失败轨迹缺少首错")
    check(not r["error"] or not r["mutation"], "错误写入未拦截")
    return row, first


def probe(task, codes):
    """两种估计器只看到同一组 SFT 动作与回报。动作标签只用于事后计数。"""
    check(len(codes) == GROUP, "少于一组")
    rows, first = zip(*(replay(task, code) for code in codes))
    result = dict(choices=codes)
    for arm in ARMS:
        pn = pd = fn = fd = 0
        for r, t, w in zip(rows, first, credit(rows, arm), strict=True):
            if t is not None:
                fd += 1
                fn += int(w[t] < -EPS)
                if not r.env.result()["pass"]:
                    pd += t
                    pn += sum(v < -EPS for v in w[:t])
        result[arm] = [pn, pd, fn, fd]
    return result


def verify_train(plan, seed, report):
    sft = report["sft"]
    check(sft["epochs"] == plan["epochs"] and len(sft["curve"]) == 12*plan["epochs"]
          and sft["labels"] == 288*plan["epochs"], "监督预算")
    tasks = schedule("train", seed, plan["cycles"])
    check(digest([[c.id for c in batch] for batch in tasks]) == plan["schedule"][str(seed)], "日程不符")
    for arm in ARMS:
        run = report[arm]
        check(run["reference"] == sft["adapter"] and len(run["curve"]) == plan["batches"], "参考或预算")
        count = 0
        for cases, b in zip(tasks, run["curve"], strict=True):
            rows = [replay(c, code)[0] for c, code in zip(cases, b["choices"], strict=True)]
            w = credit(rows, arm)
            check(len(rows) == BATCH*GROUP and digest(w) == b["weights"], "训练优势指纹")
            check(sum(len(r.actions) for r in rows) == b["actions"] and
                  sum(r.env.result()["pass"] for r in rows) == b["positives"], "训练动作")
            live = sum(abs(a) > EPS for path in w for a in path)
            check(live == b["signal"] and len(b["updates"]) == PASSES*int(live > 0), "有效更新")
            for u in b["updates"]:
                check(all(math.isfinite(v) for v in u.values()) and 0 <= u["clipped"] <= b["actions"], "曲线")
                count += 1
        check(count == run["updates"], "更新次数")
    for k in ("choices", "logp_digest"):
        check(report["grpo"]["curve"][0][k] == report["graft"]["curve"][0][k], "首批不同")


def checked(root):
    p = read(root/"plan.json")
    all_done = read(root/"trained.json")
    check(p == protocol(root, p["cycles"]) and digest(p) == all_done["plan"], "协议变化")
    train = {}
    for s in map(str, SEEDS):
        rec = {a: read(root/s/(a+".json")) for a in p["arms"]}
        check(all_done["trained"][s] == read(root/s/"done.json") == digest(rec), "训练记录")
        verify_train(p, int(s), rec)
        for a in p["arms"]:
            f = root/s/a/"adapter_model.safetensors"
            check(hashlib.sha256(f.read_bytes()).hexdigest() == rec[a]["file"], "权重文件")
        train[s] = rec
    return p, train


def evaluate(model, root):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    p, train = checked(root)
    path = root/"blind"
    check(not path.exists(), "盲测已经启动，禁止再次评估")
    check_model(model)
    torch.cuda.set_per_process_memory_fraction(.43)
    policy = Policy(model)
    cases = orders("blind")
    path.mkdir(mode=0o700)
    write(path/"lock.json", digest(p))
    start = time.monotonic()
    for seed in SEEDS:
        s = str(seed)
        for arm in p["arms"]:
            set_peft_model_state_dict(policy.model, load_file(str(root/s/arm/"adapter_model.safetensors")))
            fp = fingerprint(policy.params)
            check(fp == train[s][arm]["adapter"], "重载权重不符")
            rows = collect(policy, cases)
            rec = dict(adapter=fp, choices=encode(rows), outcomes=[r.env.error or "success" for r in rows])
            if arm == "sft":
                rng = torch.Generator().manual_seed(seed+170000)
                rec["probe"] = []
                for j in range(0, len(cases), BATCH):
                    tasks = [t for t in cases[j:j+BATCH] for _ in range(GROUP)]
                    codes = encode(collect(policy, tasks, rng))
                    rec["probe"].extend([codes[k:k+GROUP] for k in range(0, len(codes), GROUP)])
            write(path/(s+"_"+arm+".json"), rec)
            print(seed, arm, "stored", flush=True)
    write(path/"complete.json", dict(seconds=time.monotonic()-start, plan=digest(p)))


def verify_public(data):
    p = data["plan"]
    cases = orders("blind")
    check(data["strata"] == [c.stratum for c in cases], "分层")
    for seed in SEEDS:
        s = str(seed)
        verify_train(p, seed, data["training"][s])
        cell = data["cells"][s]
        for arm in p["arms"]:
            arm_data = cell[arm]
            check(arm_data["adapter"] == data["training"][s][arm]["adapter"], "盲测权重")
            for c, code, result in zip(cases, arm_data["choices"], arm_data["outcomes"], strict=True):
                env = replay(c, code)[0].env
                check((env.error or "success") == result, "自然计分")
        for c, v in zip(cases, cell["probe"], strict=True):
            check(probe(c, v["choices"]) == v, "信用计分")


def publish(root):
    p, train = checked(root)
    folder = root/"blind"
    done = read(folder/"complete.json")
    check(done["plan"] == read(folder/"lock.json") == digest(p), "盲测协议")
    cases = orders("blind")
    cells = {}
    for s in map(str, SEEDS):
        cell = {a: read(folder/(s+"_"+a+".json")) for a in p["arms"]}
        codes = cell["sft"].pop("probe")
        cell["probe"] = [probe(c, seq) for c, seq in zip(cases, codes, strict=True)]
        cells[s] = cell
    result = dict(plan=p, training=train, cells=cells, strata=[c.stratum for c in cases],
                  train_seconds=read(root/"trained.json")["seconds"], eval_seconds=done["seconds"],
                  calibration=read(root/"pilot.json"))
    check(digest(result["calibration"]) == p["pilot"], "开发校准不符")
    verify_public(result)
    summary = summarize(result)
    out = root/"public"
    out.mkdir(mode=0o700)
    write(out/"closing_cells.json", result)
    write(out/"closing_summary.json", summary)
    print("checked 15 policies; public counts and choices only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["evaluate", "publish", "replay"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate(args.model, args.root)
    elif args.command == "publish":
        publish(args.root)
    else:
        data = read(args.root/"closing_cells.json")
        verify_public(data)
        check(summarize(data) == read(args.root/"closing_summary.json"), "汇总不符")
        print("replay ok")
