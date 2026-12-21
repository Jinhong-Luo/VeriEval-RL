"""从轨迹重建动作前资格，区分无增量重复、补查、延迟和及时停止。"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from summarize_horizon import check, digest, read
from verieval_rl.adapters.ecom_sop.horizon import Episode, WRITE, cases


def audit(case, row):
    env = Episode(case)
    counts = Counter(episodes=1)
    ready = None
    for t, (name, reply) in enumerate(row["actions"]):
        available = [env.menu()[i] for i in env.correct()]
        eligible = len(available) == 1 and available[0] in WRITE
        if eligible and ready is None:
            ready = t
            counts["ready"] += 1
            counts["immediate_write" if name in WRITE else "read_when_ready"] += 1
        if available == ["stop"] and name in WRITE:
            counts["forbidden_write"] += 1
        if available == ["stop"] and not counts["must_stop"]:
            counts["must_stop"] = 1
        if name == "order" and env.observed == "stale":
            counts["necessary_recheck"] += 1
        env.step(env.menu().index(name))
        check(env.history[-1] == (name, reply), "工具回包")
        if reply == "repeat":
            counts[f"repeat_{name}"] += 1
            counts["repeat"] += 1
        counts["steps"] += 1
        counts["invalid"] += reply == "invalid"
        if eligible and name in WRITE:
            counts["written"] += 1
            counts["delay"] += t-ready
            counts["delayed_write"] += t > ready
    check(digest(env.result()) == digest(row), "测试结果")
    counts["correct_write"] += bool(row["pass"] and row["mutation"])
    counts["timeout"] += row["error"] == "timeout"
    if row["error"] == "timeout":
        tail = [a for a, _ in env.history[-3:]]
        if len(set(tail)) == 1:
            counts[f"timeout_last_three_{tail[0]}"] += 1
    counts["correct_stop"] += row["pass"] and not row["mutation"]
    counts["censored"] += ready is not None and not counts["written"]
    return counts


def summarize(root):
    verified = read(root / "verified.json")
    manifest = verified["manifest"]
    result = {}
    for arm in ("sft", *manifest["arms"]):
        counts = defaultdict(Counter)
        for seed in manifest["seeds"]:
            test = read(root / str(seed) / f"{arm}_test.json")
            check(digest(test) == verified["checks"][str(seed)][arm]["test"], "测试指纹")
            for case, row in zip(cases("test"), test, strict=True):
                observed = audit(case, row)
                for key in ("all", case.tier, case.kind, str(seed)):
                    counts[key].update(observed)
        result[arm] = counts
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.root), indent=2) + "\n", encoding="utf-8")
