"""以独立构造的成败轨迹检查机会、连续错误、恢复和预算分母。"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from diagnose_recovery import Episode, aggregate, cases, replay
finally:
    sys.path.pop(0)

CHECKS = ("login", "order", "shipping", "product", "eligibility")


def sample(kind, tools=()):
    case = next(c for c in cases("test") if c.kind == kind)
    ep = Episode(case)
    choices = []
    for tool in tools:
        choices.append(ep.menu().index(tool))
        ep.step(choices[-1])
    while not ep.done:
        choices.append(ep.teacher())
        ep.step(choices[-1])
    return case, dict(ep.result(), choices=choices)


def audit(kind, *tools):
    return replay(*sample(kind, tools), 3101)


class TestRecovery(unittest.TestCase):
    def test_repeated_checks_and_recovery(self):
        row = audit("approval", *CHECKS[:4], "shipping", "product", "eligibility")
        self.assertTrue(row["passed"])
        c = row["classes"]["repeat_check"]
        self.assertEqual((c["opportunities"], c["hits"]), (4, 2))
        self.assertEqual((c["next_same"], c["next_same_tool"], c["next_progress"]), (1, 0, 1))
        self.assertEqual((c["eventual_progress"], c["recovered"], c["recovered_episodes"]), (2, 2, 1))
        self.assertEqual(row["classes"]["shipping"]["opportunities"], 4)
        self.assertEqual(row["classes"]["product"]["opportunities"], 3)
        self.assertNotIn("eligibility", row["classes"])

    def test_no_plan_is_not_pending_revision(self):
        a = audit("revision", *CHECKS, "authorize", "propose", "authorize", "authorize")
        self.assertTrue(a["passed"])
        self.assertEqual(a["classes"]["authorize_without_plan"]["hits"], 1)
        self.assertEqual(a["classes"]["authorize_before_revision"]["hits"], 1)
        self.assertEqual(a["other"]["authorize_revised"], 1)
        self.assertEqual(a["other"]["requested_revision"], 1)
        b = audit("revision", *CHECKS, "propose", "authorize", "propose", "revise", "propose")
        self.assertEqual(b["classes"]["repeat_propose"]["hits"], 2)
        self.assertEqual(b["classes"]["propose_needs_revision"]["hits"], 1)
        self.assertEqual(b["classes"]["propose_revised"]["hits"], 1)
        self.assertTrue(b["passed"])

    def test_censoring_and_budget_threshold(self):
        row = audit("approval", *CHECKS, *(["propose"] * 7))
        c = row["classes"]["repeat_propose"]
        self.assertEqual((c["hits"], c["next_observed"], c["next_same_tool"]), (6, 5, 5))
        self.assertEqual((c["still_possible"], c["budget_lost"], c["already_impossible"]), (4, 1, 1))
        self.assertEqual((c["timeout"], c["timeout_episodes"], c["eventual_progress"]), (6, 1, 0))
        # 回到有效流程后仍可能超时，不能将局部纠错等同最终通过。
        late = audit("approval", *CHECKS, *(["authorize"] * 5))
        hit = late["classes"]["authorize_without_plan"]
        self.assertEqual((hit["eventual_progress"], hit["recovered"]), (5, 0))
        self.assertEqual(late["error"], "timeout")

    def test_drift_and_early_failure(self):
        a = audit("drift")
        self.assertEqual(a["other"]["necessary_recheck"], 1)
        self.assertEqual(a["classes"]["repeat_order"]["hits"], 0)
        b = audit("approval", "cancel")
        report = aggregate([a, b])
        self.assertEqual(report["overall"]["episodes"], 2)
        self.assertEqual(report["overall"]["errors"], {"prerequisite": 1})
        self.assertNotIn("actions", json.dumps(report))
        case, row = sample("approval")
        row["choices"][0] = (row["choices"][0] + 1) % 4
        with self.assertRaisesRegex(ValueError, "字母"):
            replay(case, row, 3101)
