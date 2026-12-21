"""读取重载复核后的冻结文件。公开逐题二值结果和聚合指标，不发布对话或策略输入。"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from statistics import fmean, pstdev

TIERS = ("short", "medium", "long")
DRAW_SEED = 7201


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def tasks(split):
    return [f"{split}-{tier}-{i}" for tier in TIERS for i in range(8)]


def tier_of(row):
    return row["task"].split("-")[1]


def behavior(rows):
    steps = sum(len(r["actions"]) for r in rows)
    failures = Counter(r["error"] for r in rows if not r["pass"])
    passed = sum(r["pass"] for r in rows)
    repeat = sum(r["redundant"] for r in rows)
    invalid = sum(r["invalid"] for r in rows)
    rejected = sum(r["rejected_write"] for r in rows)
    # 有效停止按正确决策计入。错误停止虽然没有被拒写，也不推进业务。
    useful = steps - repeat - invalid - rejected - failures["early_stop"]
    return dict(n=len(rows), passed=passed, rate=passed / len(rows), steps=steps,
                repeat=repeat, repeat_episodes=sum(r["redundant"] > 0 for r in rows),
                invalid=invalid, rejected_write=rejected, timeout=failures["timeout"],
                useful=useful, errors=dict(failures))


def evaluate(groups, split):
    ids = tasks(split)
    outcomes = {task: [] for task in ids}
    for group in groups:
        check(sorted(r["task"] for r in group) == sorted(ids), "评测题号缺失或重复")
        for row in group:
            outcomes[row["task"]].append(int(row["pass"]))
    rows = [r for group in groups for r in group]
    rates = [fmean(r["pass"] for r in group) for group in groups]
    return dict(**behavior(rows), by_task=outcomes, seed_sd=pstdev(rates),
                by_tier={t: behavior([r for r in rows if tier_of(r) == t]) for t in TIERS})


def signals(rows):
    active = [sum(abs(a) > 1e-7 for a in r["advantages"]) for r in rows]
    steps = sum(len(r["actions"]) for r in rows)
    return dict(groups=len({r["task"] for r in rows}),
                signal_groups=len({r["task"] for r, s in zip(rows, active) if s}),
                signal=sum(active), steps=steps, coverage=sum(active) / steps,
                reward=fmean(r["pass"] for r in rows))


def batches(directory, arm, info, params):
    result = []
    expected = Counter(dict.fromkeys(tasks("train"), params["group"]))
    for idx, b in enumerate(info["curve"]):
        rows = read(directory / f"{arm}_{idx}.json")
        check(digest(rows) == b["sha256"], "训练采样指纹不一致")
        expected.subtract(r["task"] for r in rows)
        stats = behavior(rows)
        check(stats["steps"] == b["steps"] and stats["n"] == b["sampled"]
              and stats["rate"] == b["reward"] and signals(rows)["signal"] == b["signal"]
              and stats["useful"] == b["valid"] - stats["errors"].get("early_stop", 0),
              "训练统计不一致")
        result.append((b, rows))
    check(len(result) == params["batches"] and not any(expected.values()), "训练预算或题组不一致")
    check(sum(len(b["updates"]) for b, _ in result) == info["updates"], "更新计数不一致")
    return result


def train_stats(records, *, breakdown=False):
    bs = [b for b, _ in records]
    rows = [r for _, group in records for r in group]
    stats = behavior(rows)
    steps = stats["steps"]
    updates = [(u, b["steps"]) for b in bs for u in b["updates"]]
    exposure = sum(n for _, n in updates)
    result = dict(sampled=stats["n"], reward=stats["rate"], steps=steps, useful=stats["useful"],
                  input_tokens=sum(b["input_tokens"] for b in bs), action_tokens=steps,
                  signal=sum(b["signal"] for b in bs), merge=1-sum(b["states"] for b in bs)/steps,
                  updates=len(updates), grad_norm=fmean(u["grad_norm"] for u, _ in updates) if updates else None)
    result["coverage"] = result["signal"] / steps
    for name in ("clipped", "ratio_outside_clip"):
        result[name] = sum(u[name]*n for u, n in updates)/exposure if exposure else None
    if "alpha" in bs[0]:
        result["alpha"] = sum(b["alpha"]*b["steps"] for b in bs)/steps
    if breakdown:
        # 同题跨种子不共享训练信号。每个批次先按任务分组，再对种子和批次求和。
        result["by_tier"] = {}
        for tier in TIERS:
            parts = [signals([r for r in group if tier_of(r) == tier]) for _, group in records]
            counts = {k: sum(p[k] for p in parts) for k in ("groups", "signal_groups", "steps", "signal")}
            result["by_tier"][tier] = dict(**counts, coverage=counts["signal"]/counts["steps"],
                                          reward=fmean(p["reward"] for p in parts))
        result["by_merge"] = {}
        for name, high in (("lt_0.5", False), ("ge_0.5", True)):
            subset = [r for r in records if (r[0]["merge"] >= .5) == high]
            if subset:
                result["by_merge"][name] = dict(batches=len(subset), **train_stats(subset))
    return result


def paired(outcomes, draws):
    """每次统一抽种子，各长度内独立抽题。两种索引取笛卡尔积，全部算法复用相同抽样。"""
    rng = random.Random(DRAW_SEED)
    indices = list(range(len(next(iter(outcomes.values()))["test-short-0"])))
    strata = {t: [k for k in tasks("test") if k.split("-")[1] == t] for t in TIERS}
    samples = {a: {t: [] for t in (*TIERS, "all")} for a in outcomes}
    for _ in range(draws):
        seeds = rng.choices(indices, k=len(indices))
        selected = {t: rng.choices(ids, k=len(ids)) for t, ids in strata.items()}
        for arm, table in outcomes.items():
            group = samples[arm]
            for tier, ids in selected.items():
                group[tier].append(sum(table[k][s] for k in ids for s in seeds)/(len(ids)*len(seeds)))
            group["all"].append(fmean(group[t][-1] for t in TIERS))

    def compare(arm, ref, tier):
        ids = strata.get(tier, tasks("test"))
        delta = fmean(outcomes[arm][i][s]-outcomes[ref][i][s] for i in ids for s in indices)
        bs = sorted(a-b for a, b in zip(samples[arm][tier], samples[ref][tier], strict=True))
        return dict(delta=delta, ci95=[bs[int(.025*draws)], bs[int(.975*draws)]])

    refs = ("grpo", "graft" if "graft" in outcomes else "graft_hybrid")
    return {a: {ref: {t: compare(a, ref, t) for t in (*TIERS, "all")} for ref in refs}
            for a in outcomes}


def summarize(root, draws=5000):
    manifest = read(root / "manifest.json")
    verified = read(root / "verified.json")
    check(verified["manifest"] == manifest, "重载清单不一致")
    seeds = manifest["seeds"]
    check(seeds and len(set(seeds)) == len(seeds), "种子缺失或重复")
    dirs = [root / str(seed) for seed in seeds]
    trained = [read(d / "trained.json") for d in dirs]
    arms = {}
    for arm in ("sft", *manifest["arms"]):
        runs, records, dev, test = {}, [], [], []
        for seed, directory, state in zip(seeds, dirs, trained, strict=True):
            info = state[arm]
            dev.append(read(directory / f"{arm}_dev.json"))
            test.append(read(directory / f"{arm}_test.json"))
            audit = verified["checks"][str(seed)][arm]
            check(digest(info) == audit["trained"] and digest(dev[-1]) == audit["dev"]
                  and digest(test[-1]) == audit["test"], "重载记录指纹不一致")
            check(sum(r["pass"] for r in dev[-1]) == info["dev"], "开发集分数不一致")
            run = {k: info[k] for k in ("seconds", "peak_mib", "updates", "adapter", "initial")}
            run.update(test=behavior(test[-1]), dev=behavior(dev[-1]), curve=[])
            if arm != "sft":
                check(info["initial"] == state["sft"]["adapter"], "初始适配器不一致")
                batch = batches(directory, arm, info, manifest["params"])
                run.update(delta=info["delta"], curve=[train_stats([b]) for b in batch])
                records.append(batch)
            else:
                run["loss"] = [u["loss"] for u in info["curve"]]
                if "warm" in manifest:
                    cfg = manifest["warm"]
                    warm = read(root / f"warm_{seed}.json")
                    n = len(warm["curve"])
                    check(warm["adapter"] == info["initial"], "增强监督衔接不一致")
                    check(n == cfg["epochs"] * ((24 + cfg["batch"] - 1) // cfg["batch"]),
                          "增强监督更新数不一致")
                    run["warm"] = dict(seconds=warm["seconds"], peak_mib=warm["peak_mib"],
                                       updates=n, sha256=digest(warm))
                    run["seconds"] += warm["seconds"]
                    run["peak_mib"] = max(run["peak_mib"], warm["peak_mib"])
                    run["updates"] += n
                    run["loss"] = [u["loss"] for u in warm["curve"]] + run["loss"]
                    if "recovery" in manifest:
                        check(digest(warm) == audit["warm_sha256"], "复核后的监督记录发生变化")
                        run.update(labels=warm["labels"] + info["labels"],
                                   input_tokens=warm["input_tokens"] + info["input_tokens"],
                                   pre_sft=warm["initial"])
            runs[str(seed)] = run
        training = train_stats([b for group in records for b in group], breakdown=True) if records else {}
        if records and "recovery" in manifest:
            values = [a for group in records for _, batch in group for r in batch for a in r["advantages"]]
            pos = sum(a > 1e-7 for a in values)
            neg = sum(a < -1e-7 for a in values)
            check(pos + neg == training["signal"] and len(values) == training["steps"], "动作优势计数")
            training["signs"] = dict(positive=pos, negative=neg, zero=len(values)-pos-neg)
        training.update(seconds=sum(r["seconds"] for r in runs.values()),
                        peak_mib=max(r["peak_mib"] for r in runs.values()),
                        updates=sum(r["updates"] for r in runs.values()))
        arms[arm] = dict(dev=evaluate(dev, "dev"), test=evaluate(test, "test"), seeds=runs,
                         training=training, curve=[train_stats(group) for group in zip(*records, strict=True)])
    contrasts = paired({a: info["test"]["by_task"] for a, info in arms.items()}, draws)
    for arm in arms:
        arms[arm]["paired"] = contrasts[arm]
    return dict(manifest=manifest, seeds=seeds, arms=arms,
                bootstrap=dict(seed=DRAW_SEED, draws=draws, method="paired_seeds_x_tasks_within_tier"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.dumps(summarize(args.root), ensure_ascii=False, indent=2, allow_nan=False)
    args.out.write_text(report + "\n", encoding="utf-8")
