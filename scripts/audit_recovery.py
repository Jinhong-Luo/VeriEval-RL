"""仅使用仓库公开文件，核对三份自然测试、所有配对区间和 3,200 次分叉。"""

import argparse
from pathlib import Path

import numpy as np

from compare_recovery import compare
from forced_recovery import (ARMS, GROUPS, METRICS, SEEDS, decode_cells, design, draw_weights,
                             file_hash, summarize, validate)
from summarize_horizon import check, digest, read


def check_counts(group, report, diagnosis, verified):
    check(report["manifest"] == verified["manifest"] and report["seeds"] == diagnosis["seeds"] == SEEDS,
          "统计与核验清单")
    check(diagnosis["verified_sha256"] == digest(verified), "行为诊断来源")
    for arm in ARMS:
        stats = report["arms"][arm]
        for seed, run in stats["seeds"].items():
            record = verified["checks"][seed][arm]
            check(record["adapter"] == run["adapter"], "适配器指纹")
            if arm == "sft":
                check(record["warm_sha256"] == run["warm"]["sha256"], "监督记录指纹")
            else:
                check(record["episodes"] == sum(b["sampled"] for b in run["curve"])
                      and record["actions"] == sum(b["steps"] for b in run["curve"])
                      and record["updates"] == run["updates"], "采样与更新")
        for split in ("dev", "test"):
            diagnosis_split = diagnosis["arms"][arm][split]
            by_task = diagnosis_split["by_task"]
            table = stats[split]["by_task"]
            check(set(by_task) == {k for k in table if "-long-" in k}, "长链题号")
            for task, rows in by_task.items():
                check([r[0] for r in rows] == SEEDS and [r[1] for r in rows] == table[task],
                      f"{group}/{arm}/{task} 逐题结果")
            overall = diagnosis_split["overall"]
            for j, kind in enumerate(diagnosis["by_task_columns"][3:], start=3):
                hits = [row[j] for rows in by_task.values() for row in rows]
                signs = overall["classes"][kind]
                check(sum(hits) == signs["hits"] and sum(x > 0 for x in hits) == signs["hit_episodes"],
                      "错误动作或轨迹数")


def check_forced(forced, frozen):
    check(forced["spec"] == digest(design()[1]) and forced["seeds"] == SEEDS, "固定分叉设计")
    check(forced["source"] == {g: digest(v) for g, v in frozen.items()}, "分叉权重来源")
    check(forced["bootstrap"]["draws"] == 5000 and forced["bootstrap"]["seed"] == 7201, "重采样")
    weights = draw_weights(5000)
    for arm in ARMS:
        data = decode_cells(forced["cells"][arm])
        col = {k: data[..., i] for i, k in enumerate(METRICS)}
        check(np.all(col["passed"] <= col["eventual_progress"])
              and np.all(col["passed"] + col["timeout"] <= 1)
              and np.all(col["next_progress"] <= col["eventual_progress"])
              and np.all(col["next_same_tool"] <= col["next_same"])
              and np.all(col["next_progress"] + col["next_same"] <= 1), "分叉计分逻辑")
        expected = summarize(data, weights)
        for stage, fields in expected.items():
            observed = forced["arms"][arm][stage]
            if "counts" in fields:
                check(fields["counts"] == observed["counts"], "分叉计数")
            else:
                check(fields["rates"] == observed["rates"], "分类等权平均")
            for key, metrics in fields["paired"].items():
                for name, effect in metrics.items():
                    actual = observed["paired"][key][name]
                    np.testing.assert_allclose([effect["delta"], *effect["ci95"]],
                                               [actual["delta"], *actual["ci95"]], atol=1e-10, rtol=0)


def audit(folder):
    files = {"legacy": "sop_warm", **{g: "recovery_"+g for g in GROUPS}}
    reports, verified = {}, {}
    for group, name in files.items():
        reports[group] = read(folder / f"{name}.json")
        verified[group] = read(folder / f"{name}_verified.json")
        diagnosis = read(folder / f"recovery_{group}_diagnosis.json")
        check_counts(group, reports[group], diagnosis, verified[group])
    check(read(folder / "recovery_probe.json")["source"] == digest(verified["legacy"]), "探测权重来源")
    paired = compare(reports)
    paired["input_sha256"] = {g: file_hash(folder / f"{name}.json") for g, name in files.items()}
    check(paired == read(folder / "recovery_paired.json"), "自然执行的配对差值或区间")
    frozen = {g: verified[g] for g in GROUPS}
    legacy = verified["legacy"]
    validate(frozen, legacy["manifest"]["base"], legacy["model_json"])
    check_forced(read(folder / "recovery_forced.json"), frozen)
    print("公开文件复核通过，覆盖三组自然执行、两组配对训练与 3,200 次固定分叉。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    audit(parser.parse_args().reports)
