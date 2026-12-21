"""从两份长链诊断的逐题表核对超时、写错和成功之间的配对转移。"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from forced_recovery import ARMS, SEEDS, cases, draw_weights
from summarize_horizon import check, digest, read


def table(report, arm, tasks):
    check(report["seeds"] == SEEDS and report["by_task_columns"][:3] == ["seed", "passed", "error"],
          "自然执行列定义")
    rows = report["arms"][arm]["test"]["by_task"]
    check(set(rows) == set(tasks), "测试题号")
    values = []
    for task in tasks:
        check([r[0] for r in rows[task]] == SEEDS, "种子顺序")
        for _, passed, error, *_ in rows[task]:
            check(bool(passed) == (error == ""), "终态与错误码不一致")
            values.append(error or "pass")
    return values


def compare(clean, repair):
    tasks = {t.id: t for t in cases("test") if t.tier == "long"}
    weights = draw_weights(5000)
    result = dict(source=[digest(clean), digest(repair)], seeds=SEEDS, tasks=list(tasks),
                  bootstrap=dict(seed=7201, draws=len(weights)), arms={})
    for arm in ARMS:
        left, right = [table(d, arm, tasks) for d in (clean, repair)]
        changes = defaultdict(Counter)
        wrong = {"clean": Counter(), "repair": Counter()}
        for i, (x, y) in enumerate(zip(left, right, strict=True)):
            changes[x][y] += 1
            case = list(tasks.values())[i//len(SEEDS)]
            for group, outcome in (("clean", x), ("repair", y)):
                # wrong_write 已排除越权与前置失败。二选一写操作中，订单变更后按已送达判定。
                if outcome == "wrong_write":
                    delivered = case.kind == "drift" or case.initial == "Delivered"
                    wrong[group]["cancel_instead_of_return" if delivered else "return_instead_of_cancel"] += 1
        effects = {}
        for label in ("pass", "timeout", "wrong_write", "unauthorized", "prerequisite", "early_stop"):
            delta = np.array([int(y == label) - int(x == label) for x, y in zip(left, right, strict=True)])
            effects[label] = dict(clean=left.count(label), repair=right.count(label), delta=float(delta.mean()),
                                  ci95=np.quantile(weights @ delta, [.025, .975]).tolist())
        result["arms"][arm] = dict(clean_to_repair=changes, wrong_write=wrong, repair_minus_clean=effects)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("clean", "repair", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    summary = compare(read(args.clean), read(args.repair))
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
