"""在各训练臂的冻结采样上复算状态键与混合优势。先按原批次归一化，再分层计数。"""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from itertools import groupby
from math import isclose, sqrt
from pathlib import Path

from verieval_rl.adapters.ecom_sop.horizon import Episode, cases
from verieval_rl.adapters.ecom_sop.rollouts import TOOLS
from verieval_rl.rl.sop_credit import EPS, gigpo
from verieval_rl.rl.sop_mix import mix
from verieval_rl.rl.sop_objectives import advantages

KEYS = ("prefix", "business", "hybrid")
MIXES = ("fixed25", "fixed50", "fixed75", "adaptive", "no_visits", "no_coverage", "no_rms")
LABELS = ("failed_prefix", "success_prefix", "first_error")


def require(ok, name):
    if not ok:
        raise ValueError("消融复核失败 " + name)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def replay(case, row):
    """正确动作只用于离线标注。首次偏离后即使纠正成功，后续动作也不算连续前置步。"""
    env = Episode(case)
    keys = {k: [] for k in KEYS}
    labels, observations = [], []
    clean = True
    for a in row["choices"]:
        for k in keys:
            keys[k].append(env.key(k))
        observations.append((env.prompt(), env.status))
        correct = a in env.correct()
        env.step(a)
        label = ""
        if clean and not correct:
            label, clean = "first_error", False
        elif clean and not env.done:
            label = "success_prefix" if row["pass"] else "failed_prefix"
        labels.append(label)
    require(all(row[k] == v for k, v in json.loads(json.dumps(env.result())).items()), "动作与判分")
    return keys, row["choices"], labels, observations, case.tier


def historical(row):
    h = tuple(map(tuple, row["actions"]))
    prefix = [h[:t] for t in range(len(h))]
    labels = [""] * len(h)
    for t, (tool, _) in enumerate(h):
        if t < 2 and tool == TOOLS[t]:
            labels[t] = "success_prefix" if row["pass"] else "failed_prefix"
        else:
            if not row["pass"]:
                labels[t] = "first_error"
            break
    return {"prefix": prefix}, [a for a, _ in h], labels, prefix, "legacy"


def estimate(keys, actions, tasks, rewards):
    # 保留原始采样顺序和整批的 RMS，分层时不重新缩放。
    graphs = {k: advantages("graft", paths, rewards, tasks) for k, paths in keys.items()}
    primary = "business" if "business" in keys else "prefix"
    paths = keys[primary]
    grpo = advantages("grpo", paths, rewards, tasks)
    modes = dict(grpo=grpo, gigpo=gigpo(paths, rewards, tasks), graft=graphs[primary])
    for name in MIXES:
        modes[name], _ = mix(paths, actions, tasks, grpo, graphs[primary],
                             "adaptive" if name == "no_rms" else name, balance=name != "no_rms")
    return modes, graphs


def label_counts(edges, scores, labels):
    counts = Counter()
    for i, t in edges:
        a = scores[i][t]
        counts["active"] += abs(a) > EPS
        counts["square"] += a*a
        label = labels[i][t]
        if label:
            counts[label] += 1
            counts[label+"_pos"] += a > EPS
            counts[label+"_neg"] += a < -EPS
    return counts


def grouped(rows, samples, source):
    """按同题采样组产出可加计数，不跨组构图。"""
    paths, actions, labels, observations, tiers = zip(*samples, strict=True)
    keys = {k: [path[k] for path in paths] for k in paths[0]}
    tasks = [r["task"] for r in rows]
    rewards = [int(r["pass"]) for r in rows]
    modes, graphs = estimate(keys, actions, tasks, rewards)
    logged = graphs[source[6:]] if source.startswith("graft_") else modes[source]
    require(all(isclose(v, w, rel_tol=0, abs_tol=EPS)
                for r, line in zip(rows, logged, strict=True)
                for v, w in zip(r["advantages"], line, strict=True)), "原训练优势")
    seen = set()
    for task, ids in groupby(range(len(rows)), key=tasks.__getitem__):
        require(task not in seen, "同题样本未连续排列")
        seen.add(task)
        indices = list(ids)
        edges = [(i, t) for i in indices for t in range(len(actions[i]))]
        detail = {}
        for k, key in keys.items():
            visits = defaultdict(list)
            for i, t in edges:
                visits[key[i][t]].append((i, t))
            joins = [es for es in visits.values() if len({keys["prefix"][i][t] for i, t in es}) > 1]
            detail[k] = Counter(
                states=len(visits), joins=len(joins), joined_steps=sum(map(len, joins)),
                conflicts=sum(len({observations[i][t] for i, t in es}) > 1 for es in visits.values()),
                active=sum(abs(graphs[k][i][t]) > EPS for i, t in edges),
                changed_vs_prefix=sum(abs(graphs[k][i][t]-graphs["prefix"][i][t]) > EPS for i, t in edges))
        merge = 1 - detail.get("business", detail["prefix"])["states"]/len(edges)
        counts = Counter(groups=1, episodes=len(indices), passed=sum(rewards[i] for i in indices),
                         steps=len(edges))
        by_mode = {k: label_counts(edges, scores, labels) for k, scores in modes.items()}
        yield tiers[indices[0]], merge, counts, detail, by_mode


def summarize(groups):
    base = Counter()
    graph, modes = defaultdict(Counter), defaultdict(Counter)
    for _, _, counts, detail, by_mode in groups:
        base.update(counts)
        for k, v in detail.items():
            graph[k].update(v)
        for k, v in by_mode.items():
            modes[k].update(v)
    n = base["steps"]
    for v in graph.values():
        v.update(dict(merge=1-v["states"]/n, merge_vs_prefix=1-v["states"]/graph["prefix"]["states"],
                      coverage=v["active"]/n, conflict_rate=v["conflicts"]/v["states"]))
    for v in modes.values():
        v.update(dict(coverage=v["active"]/n, rms=sqrt(v.pop("square")/n)))
        for label in LABELS:
            v.setdefault(label, 0)
            for suffix in ("_pos", "_neg"):
                key = label + suffix
                v.setdefault(key, 0)
                v[key+"_rate"] = v[key]/v[label] if v[label] else None
    return dict(**base, graphs=graph, modes=modes)


def batches(root, manifest):
    p = manifest["params"]
    train = cases("train")
    require(digest([asdict(c) for c in train]) == manifest["splits"]["train"], "训练划分")
    require(len(train) == p["batches"] * p["tasks_per_batch"], "训练样本总数")
    for seed in manifest["seeds"]:
        directory = root / str(seed)
        frozen = json.loads((directory / "trained.json").read_bytes())
        for arm in manifest["arms"]:
            record = frozen[arm]
            require(record["initial"] == frozen["sft"]["adapter"], "SFT 起点")
            require(len(record["curve"]) == p["batches"], "采样批次数")
            for b, stats in enumerate(record["curve"]):
                rows = json.loads((directory / f"{arm}_{b}.json").read_bytes())
                require(digest(rows) == stats["sha256"], "采样指纹")
                m = p["tasks_per_batch"]
                tasks = [c for c in train[b*m:(b+1)*m] for _ in range(p["group"])]
                yield seed, arm, rows, [replay(c, r) for c, r in zip(tasks, rows, strict=True)]


def old_batches(root, manifest):
    expected = {(s, a, b) for s in (20261221, 20261222, 20261223)
                for a in ("grpo", "graft") for b in range(1, 13)}
    for batch in manifest["batches"]:
        seed, arm, b = batch["seed"], batch["source"], batch["batch"]
        expected.remove((seed, arm, b))
        data = (root / f"b1-{seed}" / f"{arm}_rollouts_{b-1:02d}.json").read_bytes()
        rows = json.loads(data)
        require(len(rows) == 32 and sha256(data).hexdigest() == batch["sha256"], "三步历史采样")
        yield seed, arm, rows, list(map(historical, rows))
    require(not expected, "三步历史批次数")


def analyze(root):
    legacy = (root / "b1-20261221").is_dir()
    file = Path("reports/sop_credit.json") if legacy else root / "manifest.json"
    manifest = json.loads(file.read_bytes())
    strata = {k: defaultdict(list) for k in ("source", "tier", "seed", "merge_band")}
    all_groups = []
    count = 0
    for seed, arm, rows, samples in (old_batches if legacy else batches)(root, manifest):
        count += 1
        for g in grouped(rows, samples, arm):
            tier, merge = g[:2]
            band = "lt50" if merge < .5 else "50_to_lt75" if merge < .75 else "ge75"
            for name, level in (("source", arm), ("tier", tier), ("seed", seed), ("merge_band", band)):
                strata[name][level].append(g)
            all_groups.append(g)
    return dict(manifest_sha256=sha256(file.read_bytes()).hexdigest(), batches=count, threshold=EPS,
                primary="prefix" if legacy else "business", overall=summarize(all_groups),
                **{k: {level: summarize(gs) for level, gs in buckets.items()} for k, buckets in strata.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["overall"], indent=2))
