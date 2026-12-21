"""按冻结动作前状态统计错误机会、预算和恢复。原始轨迹与业务实体不写入报告。"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from summarize_horizon import check, digest, read
from verieval_rl.adapters.ecom_sop.horizon import Episode, cases

ARMS = ("sft", "grpo", "graft_hybrid", "adaptive")
CLASSES = ("repeat_check", "repeat_propose", "authorize_without_plan")
METRICS = ("opportunities", "hits", "next_observed", "next_same", "next_same_tool",
           "next_progress", "eventual_progress", "budget_lost", "already_impossible",
           "still_possible", "recovered", "timeout", "opportunity_episodes",
           "hit_episodes", "recovered_episodes", "timeout_episodes", "first_feasible_after")


def opportunities(ep):
    """每步每类至多一次机会。分工具机会可同时发生，不能直接相加。"""
    menu = set(ep.menu())
    result = {}
    seen = set(ep.checks) & menu
    if seen:
        result["repeat_check"] = seen
        for name in seen:
            result[name] = {name}
    if "propose" in menu and ep.plan != "none":
        context = "needs_revision" if ep.consent == "revise" else ep.plan
        result["repeat_propose"] = result[f"propose_{context}"] = {"propose"}
    if "authorize" in menu:
        if ep.plan == "none":
            result["authorize_without_plan"] = {"authorize"}
        elif ep.consent == "revise":
            result["authorize_before_revision"] = {"authorize"}
    if "order" in menu and ep.observed not in ("unknown", "stale"):
        result["repeat_order"] = {"order"}
    if "login" in menu and ep.logged_in:
        result["repeat_login"] = {"login"}
    return result


def replay(case, row, seed):
    env = Episode(case)
    steps, needed = [], case.length
    other = Counter()
    for i, (tool, reply) in enumerate(row["actions"]):
        choice = env.menu().index(tool)
        if "choices" in row:
            check(choice == row["choices"][i], "训练字母与工具不符")
        available = opportunities(env)
        hit = {k for k, values in available.items() if tool in values}
        progress = choice in env.correct()
        # 每个必要动作（含状态漂移后的补查和修订）恰好使最短剩余路径缩短一步。
        slack = case.limit - i - needed
        steps.append((tool, available, hit, progress, slack))
        if tool == "order" and env.observed == "stale":
            other["necessary_recheck"] += 1
        if tool == "authorize" and env.plan == "revised":
            other["authorize_revised"] += 1
        if tool == "revise" and env.consent == "revise":
            other["requested_revision"] += 1
        needed -= int(progress)
        env.step(choice)
        check(env.history[-1] == (tool, reply), "重放回包不符")
        check(not hit or (not progress and reply in ("invalid", "repeat")), "错误分类冲突")
    result = env.result()
    check(digest(result) == digest({k: row[k] for k in result}), "重放终态不符")
    ok, timeout = result["pass"], result["error"] == "timeout"
    check(not ok or needed == 0, "最短路径长度不符")
    counters = defaultdict(Counter)
    for i, (tool, available, hit, _, slack) in enumerate(steps):
        for key in available:
            c = counters[key]
            c["opportunities"] += 1
            c["opportunity_episodes"] = 1
            if key not in hit:
                continue
            if not c["hits"]:
                c.update(hit_episodes=1, recovered_episodes=int(ok), timeout_episodes=int(timeout),
                         first_feasible_after=int(slack > 0))
            c.update(hits=1, already_impossible=int(slack < 0), budget_lost=int(slack == 0),
                     still_possible=int(slack > 0), recovered=int(ok), timeout=int(timeout),
                     eventual_progress=int(any(x[3] for x in steps[i+1:])))
            if i + 1 < len(steps):
                name, _, next_hit, advance, _ = steps[i+1]
                c.update(next_observed=1, next_same=int(key in next_hit), next_progress=int(advance),
                         next_same_tool=int(key in next_hit and tool == name))
    return dict(seed=seed, task=case.id, kind=case.kind, tier=case.tier, passed=int(ok),
                error=result["error"], timeout=int(timeout), steps=len(steps), other=other,
                classes=counters)


def pool(rows, details=False):
    counts = {k: Counter(dict.fromkeys(METRICS, 0)) for k in CLASSES}
    auxiliary, other = defaultdict(Counter), Counter()
    for row in rows:
        other.update(row["other"])
        for k, c in row["classes"].items():
            if k in counts:
                counts[k].update(c)
            elif details:
                auxiliary[k].update(c)
    summary = dict(episodes=len(rows), passed=sum(r["passed"] for r in rows),
                   steps=sum(r["steps"] for r in rows), timeout=sum(r["timeout"] for r in rows),
                   errors=Counter(r["error"] for r in rows if r["error"]), classes=counts)
    if details:
        summary.update(detail=auxiliary, other=other)
    return summary


def aggregate(rows):
    by_seed, by_kind, by_task = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        by_seed[str(row["seed"])].append(row)
        by_kind[row["kind"]].append(row)
        by_task[row["task"]].append([row["seed"], row["passed"], row["error"],
                                     *[row["classes"].get(k, {}).get("hits", 0) for k in CLASSES]])
    return dict(overall=pool(rows, True), by_seed={s: pool(group) for s, group in by_seed.items()},
                by_kind={k: pool(group) for k, group in by_kind.items()}, by_task=by_task)


def summarize(root):
    verified = read(root / "verified.json")
    manifest = verified["manifest"]
    check(manifest == read(root / "manifest.json"), "运行清单不一致")
    groups = {split: cases(split) for split in ("dev", "test", "train")}
    for split, tasks in groups.items():
        check(digest([asdict(c) for c in tasks]) == manifest["splits"][split], "任务划分不一致")
    seeds, params = manifest["seeds"], manifest["params"]
    check(seeds and len(set(seeds)) == len(seeds), "种子为空或重复")
    arms = {}
    for arm in ARMS:
        if arm != "sft" and arm not in manifest["arms"]:
            continue
        data = defaultdict(list)
        for seed in seeds:
            path = root / str(seed)
            audit = verified["checks"][str(seed)][arm]
            record = read(path / "trained.json")[arm]
            check(digest(record) == audit["trained"] and record["adapter"] == audit["adapter"], "训练记录指纹")
            adapter = path / arm / "adapter_model.safetensors"
            check(hashlib.sha256(adapter.read_bytes()).hexdigest() == audit["file"], "权重文件指纹")
            if "warm_sha256" in audit:
                check(digest(read(root / f"warm_{seed}.json")) == audit["warm_sha256"], "额外监督指纹")
            for split in ("dev", "test"):
                rows = read(path / f"{arm}_{split}.json")
                check(digest(rows) == audit[split], "评测指纹")
                data[split].extend(replay(c, r, seed) for c, r in zip(groups[split], rows, strict=True))
            if arm == "sft":
                continue
            batch = []
            check(len(record["curve"]) == params["batches"], "训练批次")
            for i, step in enumerate(record["curve"]):
                rows = read(path / f"{arm}_{i}.json")
                check(digest(rows) == step["sha256"] and len(rows) == step["sampled"], "采样指纹")
                batch.extend(rows)
            ordered = [c for c in groups["train"] for _ in range(params["group"])]
            check(len(batch) == audit["episodes"] and record["updates"] == audit["updates"]
                  and sum(len(r["actions"]) for r in batch) == audit["actions"], "训练分母不一致")
            data["train"].extend(replay(c, r, seed) for c, r in zip(ordered, batch, strict=True))
        arms[arm] = {split: aggregate([r for r in rows if r["tier"] == "long"])
                     for split, rows in data.items()}
        if "train" in data:
            arms[arm]["train_all"] = pool(data["train"], True)
    return dict(seeds=seeds, verified_sha256=digest(verified), arms=arms,
                by_task_columns=["seed", "passed", "error", *CLASSES])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.root), sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
