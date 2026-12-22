"""校验历史冻结文件，在同一批动作上配对复算。正确性标签不参与训练。"""
import argparse
import json
from collections import Counter
from pathlib import Path

from train_horizon import cases, digest, save
from train_recovery import SEEDS
from verieval_rl.adapters.ecom_sop.recovery import RecoveryEpisode
from verieval_rl.rl.asymmetric import EPS, MODES, estimates
from verieval_rl.rl.sop_mix import credit


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def replay(rows, original=None):
    table = {c.id: c for c in cases("train")}
    labels, keys, business, choices, ids, rewards = [], [], [], [], [], []
    for row in rows:
        case = table[row["task"]]
        env = RecoveryEpisode(case)
        first = True
        path, other, signs = [], [], []
        for a in row["choices"]:
            path.append(env.key("hybrid"))
            other.append(env.key("business"))
            good = a in env.correct()
            if first and good:
                tag = "success_prefix" if row["pass"] else "failure_prefix"
            elif first:
                tag = "first_error"
            else:
                tag = "later"
            first &= good
            env.step(a)
            signs.append((tag, env.history[-1][1] in ("invalid", "repeat")))
        result = env.result()
        check(digest(result) == digest({k: row[k] for k in result}), "环境结果变化")
        if signs[-1][0] == "success_prefix":
            signs[-1] = ("final", False)
        choices.append(row["choices"])
        ids.append(case.id)
        rewards.append(int(result["pass"]))
        keys.append(path)
        business.append(other)
        labels.append(signs)
    matrix = estimates(keys, choices, ids, rewards)
    if original:
        old = (credit("adaptive", business, choices, ids, rewards)[0] if original == "adaptive"
               else matrix["graph" if original == "graft_hybrid" else original])
        check(old == [r["advantages"] for r in rows], "原始优势不一致")
    return matrix, labels


def audit(root):
    by_source = {}
    total = {part: {m: Counter() for m in MODES} for part in ("all", "long")}
    for group in ("clean", "repair"):
        frozen = read(Path(f"reports/recovery_{group}_verified.json"))
        for arm in ("grpo", "graft_hybrid", "adaptive"):
            counters = {m: Counter() for m in MODES}
            for s in SEEDS:
                folder = root/group/str(s)
                record = read(folder/"trained.json")[arm]
                check(digest(record) == frozen["checks"][str(s)][arm]["trained"], "训练指纹")
                for j, stats in enumerate(record["curve"]):
                    rows = read(folder/f"{arm}_{j}.json")
                    check(digest(rows) == stats["sha256"] and len(rows) == 18, "采样指纹")
                    matrix, labels = replay(rows, arm)
                    for mode in MODES:
                        for r, path, w in zip(rows, labels, matrix[mode], strict=True):
                            c = Counter(episodes=1, steps=len(path))
                            for (tag, redundant), v in zip(path, w, strict=True):
                                c[tag] += 1
                                c["nonzero"] += int(abs(v)>EPS)
                                c[tag+"_negative"] += int(v < -EPS)
                                c[tag+"_positive"] += int(v > EPS)
                                c["waste_positive"] += int(redundant and v > EPS)
                            counters[mode].update(c)
                            total["all"][mode].update(c)
                            if "-long-" in r["task"]:
                                total["long"][mode].update(c)
            by_source[group+"_"+arm] = counters
    check(total["all"]["grpo"]["episodes"] == 4320, "历史分母")
    return dict(total=total, source=by_source, seeds=SEEDS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = audit(args.root)
    save(args.output, data)
    for part, result in data["total"].items():
        for m, r in result.items():
            print(part, m, *[r[k] for k in ("steps", "failure_prefix", "failure_prefix_negative",
                  "success_prefix", "success_prefix_positive", "first_error", "first_error_negative",
                  "waste_positive", "nonzero")])
