"""解释连续正确前置步为何仍可能在可纠错环境获得负优势。"""

import argparse
import json
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from statistics import fmean

from ablate_sop_credit import batches, require
from verieval_rl.adapters.ecom_sop.horizon import Episode, cases
from verieval_rl.rl.sop_credit import EPS, nodes
from verieval_rl.rl.sop_objectives import advantages


def inspect_group(rows, samples, tasks):
    paths = [d[0]["business"] for d in samples]
    rewards = [int(r["pass"]) for r in rows]
    groups = [r["task"] for r in rows]
    graph = advantages("graft", paths, rewards, groups)
    visits = nodes(paths, groups)

    @cache
    def value(task, key):
        return fmean(successor(j, u) for j, u in visits[task, key])

    def successor(j, u):
        return rewards[j] if u+1 == len(paths[j]) else value(groups[j], paths[j][u+1])

    for (task, _), edges in visits.items():
        # 同一业务节点上对照实际采样的各个动作，不引入没有采到的候选。
        for i, t in edges:
            if samples[i][2][t] != "failed_prefix":
                continue
            if graph[i][t] >= -EPS:
                yield {"category": "nonnegative"}
                continue
            env = Episode(tasks[task])
            for a in rows[i]["choices"][:t]:
                env.step(a)
            correct = {env.menu()[a] for a in env.correct()}
            tool = rows[i]["actions"][t][0]
            require(tool in correct, "前置标签")
            choices = defaultdict(lambda: [0, 0])
            targets = defaultdict(list)
            other_positive = set()
            for j, u in edges:
                name = rows[j]["actions"][u][0]
                choices[name][0] += rewards[j]
                choices[name][1] += 1
                targets[name].append(successor(j, u))
                if graph[j][u] > EPS:
                    other_positive.add(name)
            require(other_positive and tool not in other_positive, "确定性相同动作优势一致")
            estimates = {k: fmean(v) for k, v in targets.items()}
            require(all(estimates[a] > estimates[tool] for a in other_positive), "后继价值次序")
            rates = {a: s/n for a, (s, n) in choices.items()}
            if other_positive <= correct:
                category = "legal_alternative"
            elif other_positive.isdisjoint(correct):
                category = "detour"
            else:
                category = "both"
            yield dict(category=category, task=task, turn=t+1, chosen=tool, advantage=graph[i][t],
                       empirical_reversal=all(rates[a] < rates[tool] for a in other_positive),
                       successor_value=estimates,
                       positive_tools=sorted(other_positive), progressing_tools=sorted(correct),
                       observed_successes_and_visits=dict(choices))


def analyze(root):
    manifest = json.loads((root / "manifest.json").read_bytes())
    tasks = {case.id: case for case in cases("train")}
    counts, reversals = defaultdict(Counter), Counter()
    examples = {}
    for seed, arm, rows, samples in batches(root, manifest):
        for event in inspect_group(rows, samples, tasks):
            category = event["category"]
            for label in ("all", arm):
                counts[label][category] += 1
            if category != "nonnegative":
                reversals[category] += event["empirical_reversal"]
                examples.setdefault(category, dict(seed=seed, source=arm, **event))
    return dict(failed_prefix=counts, empirical_reversals=reversals, first_examples=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["failed_prefix"]["all"])
