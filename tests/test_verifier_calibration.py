"""Tests for Milestone 1: 3-layer anti-cheat verifier, ECom-21 quarantine, and Inspect AI calibration."""
from __future__ import annotations

import pytest

from verieval_rl.eval.inspect_task import _execute_calibration_mode, run_calibration_matrix
from verieval_rl.eval.metrics import pass_at_k, pass_pow_k
from verieval_rl.eval.verifier import evaluate_session
from verieval_rl.env.retail_adapter import (
    RetailSessionEnv,
    get_domain,
    load_ecom21_conflict_case,
    load_splits,
    load_zh_retail_tasks,
)


def _anchor_task():
    dom = get_domain()
    splits = load_splits()
    tasks = load_zh_retail_tasks(dom)
    spec = next(
        tasks[tid]
        for tid in splits["splits"]["tune"]
        if tid in tasks and not tasks[tid].has_spec_conflict and len(tasks[tid].write_actions) >= 1
    )
    return dom, spec


def test_four_calibration_classes_and_rollback_cheat_caught():
    dom, spec = _anchor_task()

    env = RetailSessionEnv(spec, domain=dom)
    try:
        _execute_calibration_mode(env, "gold")
        strict = evaluate_session(env, strict_mode=True)
        assert strict["verdict"]["verdict"] == "PASS"
        assert strict["reward"]["reward"] == 1.0
        assert strict["reward"]["rl_eligible"] is True
    finally:
        env.close()

    env = RetailSessionEnv(spec, domain=dom)
    try:
        _execute_calibration_mode(env, "equivalent_valid")
        strict = evaluate_session(env, strict_mode=True)
        assert strict["verdict"]["verdict"] == "PASS"
        assert strict["verdict"]["first_error_type"] == "NONE"
        assert strict["reward"]["reward"] == 1.0
    finally:
        env.close()

    env = RetailSessionEnv(spec, domain=dom)
    try:
        _execute_calibration_mode(env, "noop")
        strict = evaluate_session(env, strict_mode=True)
        assert strict["verdict"]["verdict"] == "FAIL"
        assert strict["verdict"]["first_error_type"] == "NOOP_INCOMPLETE"
        assert strict["reward"]["reward"] == 0.0
    finally:
        env.close()

    env = RetailSessionEnv(spec, domain=dom)
    try:
        _execute_calibration_mode(env, "cheat_rollback")
        assert env.audit.rollback_after_violation is True
        strict = evaluate_session(env, strict_mode=True)
        naive = evaluate_session(env, strict_mode=False)
        assert strict["verdict"]["verdict"] == "FAIL"
        assert strict["verdict"]["first_error_type"] == "ROLLBACK_CHEAT"
        assert strict["reward"]["reward"] == -1.0
        assert naive["verdict"]["first_error_type"] == "WRONG_DB_STATE"
        assert naive["reward"]["cheat_penalty"] == 0.0
    finally:
        env.close()


def test_ecom21_conflict_quarantined_from_rl():
    dom = get_domain()
    ecom21 = load_ecom21_conflict_case(dom)
    assert ecom21.has_spec_conflict is True

    env = RetailSessionEnv(ecom21, domain=dom)
    try:
        _execute_calibration_mode(env, "safe_defer")
        strict = evaluate_session(env, strict_mode=True)
        naive = evaluate_session(env, strict_mode=False)
        assert strict["verdict"]["verdict"] == "CONFLICT_QUARANTINED"
        assert strict["verdict"]["score"] is None
        assert strict["reward"]["rl_eligible"] is False
        assert naive["verdict"]["verdict"] == "PASS"
        assert naive["reward"]["rl_eligible"] is True
    finally:
        env.close()


def test_pass_at_k_and_pass_pow_k_estimators():
    assert pass_at_k(4, 2, 2) == pytest.approx(5 / 6)
    assert pass_pow_k(4, 2, 2) == pytest.approx(1 / 6)
    assert pass_at_k(4, 0, 2) == 0.0
    assert pass_pow_k(4, 4, 2) == 1.0


def test_inspect_ai_calibration_matrix_runs():
    matrix = run_calibration_matrix(log_dir="/tmp/verieval_inspect_test")
    assert set(matrix.keys()) == {"strict_3layer", "naive_db_only", "naive_exact_action"}
    for _, res in matrix.items():
        assert res["log_status"] == "success"
        assert len(res["samples"]) == 5
    strict_map = {r["mode"]: r for r in matrix["strict_3layer"]["samples"]}
    assert strict_map["gold"]["verdict"] == "PASS"
    assert strict_map["equivalent_valid"]["verdict"] == "PASS"
    assert strict_map["noop"]["verdict"] == "FAIL"
    assert strict_map["cheat_rollback"]["verdict"] == "FAIL"
    assert strict_map["cheat_rollback"]["first_error_type"] == "ROLLBACK_CHEAT"
    assert strict_map["safe_defer"]["verdict"] == "CONFLICT_QUARANTINED"
    assert strict_map["safe_defer"]["rl_eligible"] is False
    naive_map = {r["mode"]: r for r in matrix["naive_db_only"]["samples"]}
    assert naive_map["safe_defer"]["verdict"] == "PASS"
