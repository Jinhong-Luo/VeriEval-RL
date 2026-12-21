"""固定冻结轨迹、γ=1、按边实例求后续均值，只切换 Bellman 的动作权重。"""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from verieval_rl.rl.sop_credit import EPS, nodes
from verieval_rl.rl.sop_objectives import _future_gae, _normalize, advantages


def contrast(rows, lambdas, *, full_graph=False):
    """历史前缀严格递增。按题分图，独立终点，返回各边归一化前后的优势。"""
    tasks = [r["task"] for r in rows]
    histories = [list(map(tuple, r["actions"])) for r in rows]
    keys = [[tuple(h[:t]) for t in range(len(h))] for h in histories]
    rewards = [int(r["pass"]) for r in rows]
    outgoing = nodes(keys, tasks)
    horizon = max(map(len, keys))
    target = {(i, t): (tasks[i], k[t+1]) if t+1 < len(k) else None
              for i, k in enumerate(keys) for t in range(len(k))}
    output = {}
    for mode in ("edge_level", "action_level"):
        value, td = {}, {}
        for u in sorted(outgoing, key=lambda x: len(x[1]), reverse=True):
            q, buckets = {}, defaultdict(list)
            for i, t in outgoing[u]:
                v = target[i, t]
                q[i, t] = rewards[i] if v is None else value[v]
                buckets[histories[i][t][0]].append(q[i, t])
            value[u] = (fmean(q.values()) if mode == "edge_level"
                        else fmean(fmean(vs) for vs in buckets.values()))
            td.update({e: x - value[u] for e, x in q.items()})

        for lam in lambdas:
            raw = {}
            for (i, t), v in target.items():
                # 历史键严格递增。用整批最长后缀作上界时，先到图末端就会停止。
                hops = (horizon if full_graph else len(keys[i])) - t - 1
                raw[i, t] = td[i, t] + _future_gae(v, hops, outgoing, target, td, lam)
            normalized = {}
            for edges in outgoing.values():
                z = _normalize([raw[e] for e in edges], on_state=True)
                normalized.update(zip(edges, z, strict=True))
            if mode == "edge_level":
                ref = advantages("graft", keys, rewards, tasks, lam=lam)
                if any(abs(x - ref[i][t]) > EPS for (i, t), x in normalized.items()):
                    raise ValueError("实例加权结果偏离训练实现")
            output[mode, lam] = ([raw[e] for e in target], [normalized[e] for e in target])
    return output


def inconsistent(rows, z):
    """计算同一批同一状态、动作、回包却得到不同优势所涉及的全部步骤。"""
    groups = defaultdict(list)
    values = iter(z)
    for row in rows:
        h = tuple(map(tuple, row["actions"]))
        for t in range(len(h)):
            groups[row["task"], h[:t+1]].append(next(values))
    return sum(len(v) for v in groups.values() if max(v) - min(v) > EPS)


def summarize(raw, z, split, baseline, paired):
    raw0, z0 = baseline
    tail = [abs(a-b) for a, b in zip(raw, raw0, strict=True)]
    delta = [abs(a-b) for a, b in zip(z, z0, strict=True)]
    return dict(steps=len(z), active=sum(abs(a) > EPS for a in z), same_edge_split=sum(split),
                nonzero_tail=sum(x > EPS for x in tail), max_abs_tail=max(tail),
                changed_vs_lambda0=sum(x > EPS for x in delta), max_abs_change=max(delta),
                changed_vs_edge=sum(abs(a-b) > EPS for a, b in zip(z, paired, strict=True)))


def analyze(root, manifest):
    from diagnose_sop_credit import LAMBDAS, SOURCES

    batches = json.loads(manifest.read_bytes())["batches"]
    expected = {(s, a, b) for s in (20261221, 20261222, 20261223)
                for a in SOURCES for b in range(1, 13)}
    pools = {k: {a: defaultdict(lambda: ([], [], [])) for a in (*SOURCES, "all")}
             for k in ("summary", "full_graph")}
    for batch in batches:
        s, a, b = batch["seed"], batch["source"], batch["batch"]
        expected.remove((s, a, b))
        content = (root / f"b1-{s}" / f"{a}_rollouts_{b-1:02d}.json").read_bytes()
        rows = json.loads(content)
        if sha256(content).hexdigest() != batch["sha256"] or len(rows) != 32:
            raise ValueError("冻结批次指纹或采样数不符")
        for horizon, pool in pools.items():
            scores = contrast(rows, LAMBDAS, full_graph=horizon == "full_graph")
            for key, (raw, z) in scores.items():
                split = inconsistent(rows, z)
                for source in (a, "all"):
                    pool[source][key][0].extend(raw)
                    pool[source][key][1].extend(z)
                    pool[source][key][2].append(split)
    if expected:
        raise ValueError("缺少冻结批次")
    result = dict(gamma=1, threshold=EPS, episodes=len(batches)*32, future_weight="edge_level")
    for horizon, by_source in pools.items():
        result[horizon] = {source: [dict(mode=mode, lam=lam, **summarize(
            *data, pool[mode, 0][:2], pool["edge_level", lam][1]))
            for (mode, lam), data in pool.items()] for source, pool in by_source.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/sop-recheck-1221"))
    parser.add_argument("--manifest", type=Path, default=Path("reports/sop_credit.json"))
    parser.add_argument("--out", type=Path, default=Path("reports/sop_action_weight.json"))
    args = parser.parse_args()
    data = analyze(args.root, args.manifest)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(data["summary"]["all"], indent=2))
