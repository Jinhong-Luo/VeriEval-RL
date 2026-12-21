"""不加载 tau2，不依赖实际对话或原始客户数据。"""

import json
import runpy
import unittest
from pathlib import Path

audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "audit_tau_retail.py"))
check_score = audit["check_score"]
tool_stats = audit["tool_stats"]
summary = audit["summary"]


def saved_record(db=True, checks=None):
    result = {
        "db_check": {"db_match": db, "db_reward": int(db)},
        "reward_basis": ["DB"], "reward_breakdown": {"DB": int(db)}, "reward": int(db),
    }
    if checks is not None:
        result["reward_basis"].append("NL_ASSERTION")
        result["nl_assertions"] = [{"nl_assertion": text, "met": ok} for text, ok in checks]
        result["reward_breakdown"]["NL_ASSERTION"] = int(all(ok for _, ok in checks))
        result["reward"] *= result["reward_breakdown"]["NL_ASSERTION"]
    return result


class TestTauRetailAudit(unittest.TestCase):
    def test_official_product_and_empty_assertions(self):
        for db in (True, False):
            for nl in (True, False):
                saved = saved_record(db, [("期望一", True), ("期望二", nl)])
                result = check_score("agent_stop", saved, saved["reward_basis"], ["期望一", "期望二"], db)
                self.assertEqual(result["issues"], [])
                self.assertEqual(result["passed"], db and nl)
                self.assertEqual(result["nl_checked"], 2)
        for checks in (None, []):
            saved = saved_record(checks=checks)
            self.assertTrue(check_score("user_stop", saved, saved["reward_basis"], [], True)["passed"])

    def test_omitted_or_modified_assertion_cannot_pass(self):
        for checks, marker in (([], "nl_count"), ([("OTHER", True)], "nl_text")):
            saved = saved_record(checks=checks)
            result = check_score("user_stop", saved, saved["reward_basis"], ["PRIVATE"], True)
            self.assertIn(marker, result["issues"])
            self.assertIsNone(result["passed"])
            self.assertNotIn("PRIVATE", json.dumps(result))
            self.assertNotIn("OTHER", json.dumps(result))

    def test_db_reward_and_breakdown_are_independently_checked(self):
        saved = saved_record(True, [("x", True)])
        saved["reward_breakdown"]["NL_ASSERTION"] = 0
        result = check_score("agent_stop", saved, saved["reward_basis"], ["x"], False)
        self.assertEqual(set(result["issues"]), {"db_mismatch", "nl_breakdown", "reward_mismatch"})

    def test_max_steps_skips_assertions_even_when_db_matches(self):
        result = check_score("max_steps", {"reward": 0.0}, ["DB", "NL_ASSERTION"], ["x"], True)
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["failure"], "max_steps")
        self.assertFalse(result["passed"])
        self.assertEqual(result["nl_checked"], 0)

    def test_first_error_and_no_sensitive_payload(self):
        messages = [
            {"role": "assistant", "tool_calls": [{"id": "a", "name": "PRIVATE"},
                                                 {"id": "b", "name": "cancel_pending_order"}]},
            {"role": "tool", "id": "a", "error": True, "content": "PRIVATE"},
            {"role": "tool", "id": "b", "error": True, "execution_status": "rejected"},
        ]
        result = tool_stats(messages, {"cancel_pending_order": "write"})
        self.assertEqual(result["first_error"], "unknown")
        self.assertEqual(result["tool_errors"], 2)
        self.assertEqual(result["write_attempts"], 1)
        self.assertNotIn("PRIVATE", json.dumps(result))

    def test_original_denominator_and_numeric_id_order(self):
        failed = {"reference": "write", "issues": [], "reason": "max_steps", "early_stop": True,
                  "nl_expected": 1, "failure": "max_steps", "passed": False}
        rows = [dict(failed, id="13"), dict(failed, id="2")]
        result = summary(rows)
        self.assertEqual(result["failure_ids"]["max_steps"], ["2", "13"])
        self.assertEqual(result["failed_missing_write_ids"], ["2", "13"])
        self.assertEqual(result["pass_hat_1"], 0)
        rows.append({"id": "5", "issues": ["missing"], "reference": "no_write",
                     "reason": "missing", "nl_expected": 0})
        result = summary(rows)
        self.assertEqual(result["tasks"], 3)
        self.assertEqual(result["unverified"], 1)
        self.assertIsNone(result["pass_hat_1"])


if __name__ == "__main__":
    unittest.main()
