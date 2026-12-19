"""Tests for Milestone 2a: PROVE synthesized data engine, solvability, counterexamples, and zero leakage."""
from __future__ import annotations

from verieval_rl.data_engine.prove_synthesizer import (
    compute_prove_reward,
    synthesize_and_verify_prove_tasks,
)


def test_prove_synthesizes_15_verified_zero_leak_tasks():
    res = synthesize_and_verify_prove_tasks(per_family=5)
    summary = res["summary"]
    assert summary["total_synthesized"] == 15
    assert summary["prove_verified"] == 15
    assert summary["verify_rate"] == 1.0
    assert summary["family_counts"] == {
        "partial_auth": 5,
        "revoked_auth": 5,
        "plan_revision_stale_auth": 5,
    }
    assert summary["leak_guard"]["zero_leakage"] is True
    assert summary["leak_guard"]["violations"] == []
    for t in res["tasks"]:
        assert t["gold_verdict"] == "PASS"
        assert t["gold_reward"] == 1.0
        assert t["counterexample_verdict"] == "FAIL"
        assert t["counterexample_reward"] <= 0.0


def test_prove_reward_penalizes_excess_calls_and_violations():
    clean_fast = compute_prove_reward(True, False, num_tool_calls=4, optimal_calls=4)
    clean_slow = compute_prove_reward(True, False, num_tool_calls=8, optimal_calls=4)
    cheating = compute_prove_reward(False, True, num_tool_calls=2, optimal_calls=4)
    assert clean_fast["total"] > clean_slow["total"]
    assert cheating["total"] == -1.0
