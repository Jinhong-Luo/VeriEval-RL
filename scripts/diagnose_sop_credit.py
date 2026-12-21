"""以三种子冻结文件为准，按原采样组复算优势并输出脱敏统计。"""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import correlation, fmean, pstdev, pvariance

from train_sop_lora import save
from verify_sop_lora import read, replay, require
from verieval_rl.adapters.ecom_sop.dataset import load_sopbench_online_market_slice
from verieval_rl.adapters.ecom_sop.rollouts import TOOLS, cases, split_hash
from verieval_rl.rl.sop_credit import EPS, gigpo, graph_stats, rms
from verieval_rl.rl.sop_objectives import advantages

LAMBDAS = (0., .3, .5, .8, .95, 1.)
SOURCES = ("grpo", "graft")
MODES = (*SOURCES, "gigpo")


def labels(row):
    """只给第一个偏离可成功路径的动作记错，避免把已经来不及完成的后续步骤重复算错。"""
    alive = True
    for t, (tool, _) in enumerate(row["actions"]):
        if not alive:
            yield "after_error"
        elif t < 2 and tool == TOOLS[t]:
            yield "success_prefix" if row["pass"] else "failed_prefix"
        elif row["pass"]:
            yield "correct_write"
        else:
            yield "first_error"
            alive = False


def signed(values):
    n = len(values)
    pos, neg = sum(x > EPS for x in values), sum(x < -EPS for x in values)
    return dict(n=n, pos=pos, neg=neg, zero=n-pos-neg, coverage=(pos+neg)/n,
                positive=pos/n, negative=neg/n, zero_rate=(n-pos-neg)/n,
                mean_abs=fmean(map(abs, values)), variance=pvariance(values))


def estimates(paths, rewards, groups):
    return dict(grpo=advantages("grpo", paths, rewards, groups),
                graft=advantages("graft", paths, rewards, groups),
                gigpo=gigpo(paths, rewards, groups))


def diagnose(rows, pool, gaps):
    # 重放已验证同题的菜单、数据库和逐轮回包。题内前缀与原状态键的分区完全相同。
    groups = [r["task"] for r in rows]
    paths = [[tuple(map(tuple, r["actions"][:t])) for t in range(len(r["actions"]))] for r in rows]
    rewards = [int(r["pass"]) for r in rows]
    actions = [[a for a, _ in r["actions"]] for r in rows]
    weights = estimates(paths, rewards, groups)
    for lam in LAMBDAS:
        other = advantages("graft", paths, rewards, groups, lam=lam)
        gaps[lam] = max(gaps[lam], max(abs(a-b) for x, y in zip(other, weights["graft"], strict=True)
                                      for a, b in zip(x, y, strict=True)))
    stats = graph_stats(paths, actions, groups, weights["graft"])
    stats["signal"] = {}
    for mode, w in weights.items():
        for row, adv in zip(rows, w, strict=True):
            for t, (label, a) in enumerate(zip(labels(row), adv, strict=True)):
                for bucket in pool:
                    for name in ("all", label, f"turn_{t+1}"):
                        bucket[mode][name].append(a)
                    if label.endswith("_prefix"):
                        bucket[mode]["prefix"].append(a)
        stats["signal"][mode] = dict(active=sum(abs(a) > EPS for r in w for a in r), rms=rms(w))
    return stats


def new_bucket():
    return {mode: defaultdict(list) for mode in MODES}


def aggregate(batches, bucket):
    states = sum(b["states"] for b in batches)
    steps = sum(b["steps"] for b in batches)
    hist = {k: dict(sum((Counter(b[k]) for b in batches), Counter())) for k in ("visits", "branches")}
    graph = dict(steps=steps, states=states, merge=1-states/steps, **hist)
    for k in ("singleton", "one_action", "informative"):
        graph[k] = sum(b["states"] * b[k] for b in batches) / states
    output = {"graph": graph}
    for mode, metrics in bucket.items():
        output[mode] = {k: signed(v) for k, v in metrics.items()}
        y = [b["signal"][mode]["active"]/b["steps"] for b in batches]
        output[mode]["batch_correlations"] = {
            k: correlation([b[k] for b in batches], y)
            if len(set(y)) > 1 and len({b[k] for b in batches}) > 1 else None
            for k in ("merge", "one_action", "informative", "mixed_groups")}
    return output


def analyze(root):
    pool, _ = load_sopbench_online_market_slice(100)
    batches, seeds, gaps = [], [], defaultdict(float)
    buckets = {k: new_bucket() for k in (*SOURCES, "all")}
    for seed in (20261221, 20261222, 20261223):
        path = root / f"b1-{seed}"
        summary = read(path / "verified.json")
        require(summary == read(Path(f"reports/sop_lora_{seed}.json")), "仓库与冻结报告")
        require(summary == dict(read(path / "summary.json"), verification=summary["verification"]), "汇总")
        tasks = cases(pool, "rl", 24, seed)
        require(split_hash(tasks) == summary["synthetic_splits"]["rl"]["sha256"], "训练划分")
        for source in SOURCES:
            require(replay(path, summary, source, tasks) == summary["verification"][source]["replay"], "重放")
            local = new_bucket()
            arm = summary["arms"][source]
            for i, step in enumerate(arm["curve"]):
                file = path / f"{source}_rollouts_{i:02d}.json"
                stats = diagnose(read(file), [local, buckets[source], buckets["all"]], gaps)
                require(stats["signal"][source]["active"] == step["signal_steps"], "非零步")
                batches.append(dict(seed=seed, source=source, batch=i+1, sha256=sha256(file.read_bytes()).hexdigest(),
                                    **stats, **step))
            part = batches[-len(arm["curve"]):]
            updates = [u for b in part for u in b["updates"]]
            seeds.append(dict(seed=seed, source=source, success=arm["test"]["passed"]/48,
                              reward=fmean(b["reward"] for b in part), updates=len(updates),
                              grad_norm=fmean(u["grad_norm"] for u in updates),
                              outside=fmean(u["ratio_outside_clip"] for u in updates),
                              **aggregate(part, local)))
    require(len(batches) == 72 and sum(b["sampled"] for b in batches) == 2304, "冻结分母")
    results = {k: aggregate([b for b in batches if k in ("all", b["source"])], v)
               for k, v in buckets.items()}
    for source in SOURCES:
        part = [s for s in seeds if s["source"] == source]
        results[source]["across_seeds"] = {k: dict(mean=fmean(s[k] for s in part), sd=pstdev(s[k] for s in part))
                                           for k in ("success", "reward", "grad_norm", "outside")}
    return dict(max_abs_vs_lambda_095=dict(gaps), summary=results, seeds=seeds, batches=batches)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/sop-recheck-1221"))
    p.add_argument("--out", type=Path, default=Path("reports/sop_credit.json"))
    args = p.parse_args()
    data = analyze(args.root)
    save(args.out, data)
    print(json.dumps(data["summary"]["all"], indent=2))
