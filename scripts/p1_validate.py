"""独立核对在线采样、冻结指标及可脱敏公开的动作索引。"""
import argparse
from pathlib import Path
import hashlib
import json
import math
import random
from collections import Counter

from p1_frozen import replay
from p1_train import (SEEDS, GROUPS, MODES, ROUNDS, EPS, check, digest, read, cases, protocol,
                      menus, orders)
from verieval_rl.adapters.ecom_sop.recovery import RecoveryEpisode
from verieval_rl.data_engine.p0_auth import GOLD
from verieval_rl.rl.recovery import example


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def supervision(data, seed):
    rng = random.Random(seed+9000)
    labels = []
    for epoch in range(ROUNDS):
        source, target = data.copy(), cases("sft")
        rng.shuffle(source)
        rng.shuffle(target)
        for j in range(6):
            for item in source[5*j:5*j+5]:
                m = menus(item, epoch)
                labels.append((item["order"], [m[0].index("lookup"), m[1].index(GOLD[item["kind"]])]))
            for task in target[4*j:4*j+4]:
                labels.append((task.id, example(task, epoch, True)[2]))
    return digest(labels)


def verify_rows(rows, mode):
    """复算优势。标准答案只在估计完成后统计正确前置和首错。"""
    matrix, labels = replay(rows)
    weights = matrix[mode]
    stat = Counter()
    for row, w, path in zip(rows, weights, labels, strict=True):
        check(w == row.get("advantages", w), "信用分配变化")
        stat["sampled"] += 1
        stat["passed"] += row["pass"]
        stat["steps"] += len(w)
        long = "-long-" in row["task"]
        stat["long_pass"] += int(long and row["pass"])
        for v, (tag, redundant) in zip(w, path, strict=True):
            stat["positive"] += int(v > EPS)
            stat["negative"] += int(v < -EPS)
            if long:
                stat["long_steps"] += 1
                stat["long_nonzero"] += int(abs(v)>EPS)
                stat[tag] += 1
                stat[tag+"_negative"] += int(v < -EPS)
                stat[tag+"_positive"] += int(v > EPS)
                stat["waste_positive"] += int(redundant and v > EPS)
    return dict(stat, advantage_sha=digest(weights))


def unpack(choices, j):
    """按训练日程从公开的候选编号重放，不需要提示或原始订单。"""
    tasks = [c for c in cases("train")[3*j:3*j+3] for _ in range(6)]
    rows = []
    for c, seq in zip(tasks, choices, strict=True):
        env = RecoveryEpisode(c)
        for a in seq:
            env.step(int(a))
        rows.append(dict(env.result(), choices=list(map(int, seq))))
    return rows


def verify_arm(folder, record, mode):
    check(record == read(folder/"train.json"), "训练记录不一致")
    check(sha(folder/"adapter_model.safetensors") == record["file"], "适配器校验失败")
    info = {k:v for k,v in record.items() if k != "curve"}
    info["record_sha"] = digest(record)
    if mode == "sft":
        check(len(record["curve"]) == record["updates"] == 24 and record["labels"] == 382, "SFT 预算")
        return info
    steps, curve = 0, []
    check(len(record["curve"]) == 8, "采样批数")
    for j, b in enumerate(record["curve"]):
        rows = read(folder/f"sample_{j}.json")
        check(len(rows) == 18 and digest(rows) == b["sha256"], "采样摘要")
        if not j:
            check(record["first"] == digest([{k:v for k,v in r.items() if k != "advantages"}
                                              for r in rows]), "首批概率")
        stat = verify_rows(rows, mode)
        codes = ["".join(map(str, r["choices"])) for r in rows]
        check(digest(unpack(codes, j)) == digest([{k:v for k,v in r.items()
              if k not in ("advantages", "logp")} for r in rows]), "训练环境重放")
        check(all(stat[k] == b[k] for k in ("passed","positive","negative","steps","long_pass")),
              "轨迹计数变化")
        check(all(len(r["logp"]) == len(r["choices"]) and all(math.isfinite(x) and x <= 0
                  for x in r["logp"]) for r in rows), "动作概率错误")
        updates = len(b["updates"])
        check(updates == 2*int(stat["positive"]+stat["negative"] > 0), "无效更新")
        steps += updates
        curve.append(dict(counts=stat, choices=codes, sampled_sha=b["sha256"],
                          states=b["states"], updates=updates, input_tokens=b["tokens"],
                          losses=[u["loss"] for u in b["updates"]]))
    check(steps == record["updates"], "有效更新不一致")
    return dict(info, curve=curve)


def validate(root, auth, seed):
    data = read(auth/"tree.json")
    check(protocol(data) == read(root/"plan.json"), "冻结清单或源文件变化")
    path = root/str(seed)
    anchor = read(Path("reports/recovery_repair_verified.json"))["checks"][str(seed)]["sft"]
    done = read(path/"done.json")
    result = {}
    for group in GROUPS:
        arms = result[group] = {}
        for mode in ("sft", *MODES):
            r = arms[mode] = verify_arm(path/group/mode, done[group][mode], mode)
            if mode == "sft":
                check(r["initial"] == anchor["adapter"] and
                      r["schedule"] == supervision(data[group], seed), "示范不一致")
            else:
                check(r["initial"] == arms["sft"]["adapter"] and
                      r["first"] == arms["grpo"]["first"], "首批配对")
    check(result["prove"]["sft"]["schedule"] == result["ordinary"]["sft"]["schedule"], "两组标签")
    return result


def public_check(path):
    data = read(path)
    for split in ("dev", "blind"):
        from dataclasses import asdict
        check(data["plan"]["splits"]["p1_"+split] == digest([asdict(c) for c in orders(split)]),
              "题集指纹")
    for seed in SEEDS:
        for group in GROUPS:
            for mode in MODES:
                arm = data["training"][str(seed)][group][mode]
                for j,b in enumerate(arm["curve"]):
                    check(verify_rows(unpack(b["choices"], j), mode) == b["counts"], "公开优势重放")
    print("五种子八组在线训练的 5760 条轨迹与逐步优势重放通过")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("public", type=Path)
    public_check(p.parse_args().public)
