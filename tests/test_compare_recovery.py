"""用已公开的旧报告构造受控配对，不依赖新训练、GPU 或私有记录。"""

import json
import runpy
import unittest
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
script = runpy.run_path(str(ROOT / "scripts" / "compare_recovery.py"))


def reference():
    old = json.loads((ROOT / "reports" / "sop_warm.json").read_bytes())
    groups = {"legacy": old}
    for name in ("clean", "repair"):
        report = deepcopy(old)
        m = report["manifest"]
        m.update(recovery=name, supervision_sha256="a"*64, supervised_actions=100,
                 arms={a: m["arms"][a] for a in script["ARMS"][1:]})
        report["arms"] = {a: report["arms"][a] for a in script["ARMS"]}
        for seed, stats in report["arms"]["sft"]["seeds"].items():
            stats.update(pre_sft=seed, labels=100)
        groups[name] = report
    return groups


def overwrite(report, arm, result):
    """只改变受控检验中某一臂的测试二值表，同步分母与汇总。"""
    info = report["arms"][arm]
    test = info["test"]

    def assign(row, values):
        row.update(n=len(values), passed=sum(values), rate=sum(values)/len(values))

    table = test["by_task"]
    for task in table:
        table[task] = [int(result(task, i)) for i in range(5)]
    for i, seed in enumerate(report["seeds"]):
        assign(info["seeds"][str(seed)]["test"], [v[i] for v in table.values()])
    for tier, stats in test["by_tier"].items():
        assign(stats, [x for k, v in table.items() if tier in k for x in v])
    assign(test, [x for v in table.values() for x in v])


class PairedRecoveryTest(unittest.TestCase):
    def test_ordered_by_seed_id_and_shared_resampling(self):
        reports = reference()
        repair = reports["repair"]
        repair["manifest"]["seeds"].reverse()
        repair["seeds"].reverse()
        for arm in repair["arms"].values():
            for split in ("dev", "test"):
                for v in arm[split]["by_task"].values():
                    v.reverse()
        stats = script["compare"](reports, draws=100)
        for arm in stats["between"]["repair_minus_clean"].values():
            self.assertEqual(arm["all"]["ci95"], [0, 0])
            self.assertEqual(arm["all"]["left_only"] + arm["all"]["right_only"], 0)

    def test_constant_difference_within_each_stratum(self):
        reports = reference()
        overwrite(reports["repair"], "adaptive", lambda k, i: "long" in k)
        overwrite(reports["clean"], "adaptive", lambda k, i: "medium" in k)
        overwrite(reports["repair"], "grpo", lambda k, i: False)
        stats = script["compare"](reports, draws=100)
        a = stats["between"]["repair_minus_clean"]["adaptive"]
        self.assertEqual(a["long"]["ci95"], [1, 1])
        self.assertEqual(a["medium"]["ci95"], [-1, -1])
        self.assertEqual(a["all"]["ci95"], [0, 0])
        self.assertEqual((a["all"]["left_only"], a["all"]["right_only"]), (40, 40))
        self.assertEqual(a["long"]["net_by_task"]["test-long-2"], 5)
        self.assertEqual(set(a["long"]["delta_by_seed"].values()), {1})
        self.assertEqual(stats["within"]["repair"]["adaptive_minus_grpo"]["all"]["delta"], 1/3)

    def test_partial_change_with_paired_task_and_seed(self):
        groups = reference()
        overwrite(groups["clean"], "grpo", lambda k, i: False)
        overwrite(groups["repair"], "grpo", lambda k, i: i == 2 and k == "test-long-5")
        x = script["compare"](groups, draws=500)["between"]["repair_minus_clean"]["grpo"]["long"]
        self.assertEqual(x["delta"], 1/40)
        self.assertEqual(x["delta_by_seed"][str(groups["clean"]["seeds"][2])], 1/8)
        self.assertEqual(x["net_by_task"]["test-long-5"], 1)
        self.assertEqual(x["ci95"][0], 0)
        self.assertGreater(x["ci95"][1], x["delta"])

    def test_misaligned_inputs_rejected(self):
        cases = [("监督标签", lambda m, arms: m.update(supervised_actions=101)),
                 ("监督标签", lambda m, arms: arms["sft"]["seeds"]["3101"].update(labels=99)),
                 ("配对起点", lambda m, arms: arms["sft"]["seeds"]["3102"].update(pre_sft="other")),
                 ("超参", lambda m, arms: m["params"].update(epochs=1)),
                 ("划分", lambda m, arms: m["splits"].update(test="other")),
                 ("题号", lambda m, arms: arms["sft"]["test"]["by_task"].pop("test-long-3")),
                 ("监督更新", lambda m, arms: next(iter(arms["sft"]["seeds"].values())).update(updates=65)),
                 ("预算", lambda m, arms: next(iter(arms["grpo"]["seeds"].values()))["curve"][0].update(sampled=9))]
        for reason, mutate in cases:
            with self.subTest(reason=reason):
                reports = reference()
                r = reports["repair"]
                mutate(r["manifest"], r["arms"])
                with self.assertRaisesRegex(ValueError, reason):
                    script["validate"](reports)
