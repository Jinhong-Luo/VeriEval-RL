"""对公开逐题二值结果作交叉配对重采样。差值为左组减右组，单位为成功率。"""

import argparse
import json
import random
from hashlib import sha256
from math import isclose
from pathlib import Path

ARMS = ("sft", "grpo", "graft_hybrid", "adaptive")
BETWEEN = (("repair", "clean"), ("clean", "legacy"), ("repair", "legacy"))
WITHIN = (("graft_hybrid", "grpo"), ("adaptive", "grpo"),
          ("grpo", "sft"), ("graft_hybrid", "sft"), ("adaptive", "sft"))
TIERS = ("short", "medium", "long")
TASKS = {tier: [f"test-{tier}-{i}" for i in range(8)] for tier in TIERS}
TASKS["all"] = sum(TASKS.values(), [])
DRAW_SEED = 7201


def check(ok, reason):
    if not ok:
        raise ValueError("配对核验失败 " + reason)


def validate_scores(info, seeds, split):
    """用逐种子、逐长度、全量统计交叉核对 by_task 的列顺序和分母。"""
    data = info[split]
    table = data["by_task"]
    ids = [k.replace("test-", split+"-") for k in TASKS["all"]]
    check(set(table) == set(ids), split+" 题号集合")
    check(all(len(line) == len(seeds) and all(type(x) is int and x in (0, 1) for x in line)
              for line in table.values()), "逐题结果缺列或不是二值")

    def verify(row, results):
        check(row["n"] == len(results) and row["passed"] == sum(results)
              and isclose(row["rate"], sum(results)/len(results)), split+" 逐题统计与汇总不一致")

    verify(data, [v for line in table.values() for v in line])
    for tier in TIERS:
        verify(data["by_tier"][tier], [v for k in ids if k.split("-")[1] == tier for v in table[k]])
    for idx, seed in enumerate(seeds):
        verify(info["seeds"][str(seed)][split], [table[k][idx] for k in ids])


def validate(reports):
    ref = reports["legacy"]["manifest"]
    clean = reports["clean"]["manifest"]
    check("recovery" not in ref, "旧基线分组")
    for name in ("clean", "repair"):
        group = reports[name]["manifest"]
        check(group.get("recovery") == name and set(group["arms"]) == set(ARMS[1:]), "纠错分组")
        check(group["supervision_sha256"] == clean["supervision_sha256"]
              and group["supervised_actions"] == clean["supervised_actions"] > 0, "监督标签与批序")
    seeds = ref["seeds"]
    check(len(set(seeds)) == len(seeds) == 5, "种子数量或重复")
    p = ref["params"]
    batch = p["group"] * p["tasks_per_batch"]
    budget = batch * p["batches"]
    check(p["tasks_per_batch"] * p["batches"] == 24, "RL 题量")
    tables, actual = {}, {}
    for name, report in reports.items():
        manifest = report["manifest"]
        order = report["seeds"]
        check(sorted(seeds) == sorted(order) and order == manifest["seeds"], "配对种子")
        check(all(manifest[k] == ref[k] for k in ("base", "params", "splits", "versions")),
              "基座、超参、划分或版本")
        check(all(manifest["arms"][a] == ref["arms"][a] for a in ARMS[1:]), "状态键")
        check(all(manifest["warm"][k] == ref["warm"][k] for k in ("epochs", "batch", "lr")),
              "前段监督超参")
        tables[name], actual[name] = {}, {}
        for arm in ARMS:
            info = report["arms"][arm]
            check(set(info["seeds"]) == set(map(str, seeds)), "逐臂种子")
            for split in ("dev", "test"):
                validate_scores(info, order, split)
            tables[name][arm] = {k: [line[order.index(s)] for s in seeds]
                                 for k, line in info["test"]["by_task"].items()}
            counts = {}
            for s in map(str, seeds):
                run = info["seeds"][s]
                counts[s] = run["updates"]
                if arm == "sft":
                    check(run["updates"] == len(run["loss"]) == 66, "每种子监督更新数")
                    if name != "legacy":
                        check(run["labels"] == manifest["supervised_actions"], "监督标签数量")
                        check(run["pre_sft"] == reports["clean"]["arms"]["sft"]["seeds"][s]["pre_sft"],
                              "监督训练配对起点")
                else:
                    check(run["initial"] == report["arms"]["sft"]["seeds"][s]["adapter"], "RL 起点")
                    curve = run["curve"]
                    check(len(curve) == p["batches"] and all(b["sampled"] == batch for b in curve),
                          "单种子 RL 采样预算")
                    check(all(b["updates"] == (p["epochs"] if b["signal"] else 0) for b in curve)
                          and sum(b["updates"] for b in curve) == run["updates"], "RL 实际更新数")
            check(info["training"]["updates"] == sum(counts.values()), "训练更新合计")
            if arm != "sft":
                check(info["training"]["sampled"] == budget*len(seeds), "RL 采样合计")
            actual[name][arm] = counts
    return seeds, tables, dict(rl_episodes_per_arm_seed=budget, updates=actual,
                               supervision_sha256=clean["supervision_sha256"],
                               supervised_actions=clean["supervised_actions"])


def resample(tables, nseeds, draws):
    """一次抽 5 个种子，每档抽 8 道题，再取笛卡尔积。所有实验共用每一轮抽样。"""
    rng = random.Random(DRAW_SEED)
    samples = {(name, arm): {k: [] for k in TASKS} for name in tables for arm in ARMS}
    for _ in range(draws):
        indices = rng.choices(range(nseeds), k=nseeds)
        strata = {t: rng.choices(TASKS[t], k=len(TASKS[t])) for t in TIERS}
        for (name, arm), out in samples.items():
            table = tables[name][arm]
            total = 0
            for tier, ids in strata.items():
                n = sum(table[task][i] for task in ids for i in indices)
                out[tier].append(n)
                total += n
            out["all"].append(total)
    return samples


def compare(reports, draws=5000):
    seeds, tables, budget = validate(reports)
    samples = resample(tables, len(seeds), draws)

    def pair(left, right):
        a, b = [tables[group][arm] for group, arm in (left, right)]
        results = {}
        for tier in ("long", "all", "short", "medium"):
            ids = TASKS[tier]
            n = len(ids)*len(seeds)
            diff = {k: [x-y for x, y in zip(a[k], b[k], strict=True)] for k in ids}
            changes = [d for line in diff.values() for d in line]
            boot = sorted(x-y for x, y in zip(samples[left][tier], samples[right][tier], strict=True))
            results[tier] = dict(
                tasks=len(ids), cells=n, delta=sum(changes)/n,
                ci95=[boot[int(.025*draws)]/n, boot[int(.975*draws)]/n],
                left_passed=sum(sum(a[k]) for k in ids), right_passed=sum(sum(b[k]) for k in ids),
                left_only=changes.count(1), right_only=changes.count(-1),
                delta_by_seed={str(s): sum(diff[k][i] for k in ids)/len(ids) for i, s in enumerate(seeds)},
                net_by_task={k: sum(line) for k, line in diff.items()})
        return results

    return dict(seeds=seeds, budget=budget,
                bootstrap=dict(seed=DRAW_SEED, draws=draws, method="paired_seeds_x_tasks_within_tier"),
                between={f"{a}_minus_{b}": {arm: pair((a, arm), (b, arm)) for arm in ARMS}
                         for a, b in BETWEEN},
                within={name: {f"{a}_minus_{b}": pair((name, a), (name, b)) for a, b in WITHIN}
                        for name in tables})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("legacy", "clean", "repair", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    data = {k: getattr(args, k).read_bytes() for k in ("legacy", "clean", "repair")}
    report = compare({k: json.loads(v) for k, v in data.items()})
    report["input_sha256"] = {k: sha256(v).hexdigest() for k, v in data.items()}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k: v["long"]["delta"] for k, v in report["between"]["repair_minus_clean"].items()}))
