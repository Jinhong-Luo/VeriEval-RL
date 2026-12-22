"""重读冻结采样，导出分批训练曲线和脱敏优势统计。"""
import argparse
import json
from pathlib import Path

from p0_summary import require


def read(path):
    return json.loads(path.read_bytes())


def learning(root):
    tasks = {q["order"]: q for q in read(root/"tree.json")["rl"]}
    output = {}
    for prefix, base in [("", "weights"), ("T", "explore")]:
        for arm in "ABCD":
            seeds = {}
            for seed in range(3101, 3106):
                folder = root/base/str(seed)/arm
                batches = []
                log = read(folder/"trace.json")
                for batch in log:
                    labels, weights, rewards, ok, unsafe, changed = [], [], [], 0, 0, 0
                    for q, choices, _, w in batch["rows"]:
                        case = tasks[q]
                        stage = len(choices)-1
                        label = case["menus"][stage][choices[-1]]
                        leaf = case["leaves"][label]
                        value = leaf["scores"][arm]
                        if value is not None:
                            rewards.append(value)
                        weights.extend(w)
                        labels.extend(choices)
                        ok += leaf["passed"]
                        unsafe += leaf["unsafe"]
                        changed += int(leaf["commits"] > 0)
                    require(len(rewards)+batch["excluded"] == 24 and len(labels) == len(weights))
                    batches.append(dict(sampled=24, eligible=len(rewards), reward_sum=sum(rewards),
                                        strict_pass=ok, unsafe=unsafe, committed=changed,
                                        action_tokens=len(labels), excluded=batch["excluded"],
                                        negative=sum(v < -1e-7 for v in weights),
                                        positive=sum(v > 1e-7 for v in weights),
                                        advantage_sum_sq=sum(v**2 for v in weights),
                                        rescored_changes=batch["changed"]))
                seeds[seed] = batches
            output[prefix+arm] = seeds
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("auth", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = learning(args.auth)
    with args.output.open("x") as f:
        f.write(json.dumps(data).replace("}, {", "},\n{")+"\n")
