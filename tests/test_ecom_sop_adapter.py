"""End-to-end tests for Zekunli/SOPBench (`online_market`) VeriEval-RL adapter."""

from __future__ import annotations

from dataclasses import replace

from verieval_rl.adapters.ecom_sop.sop_env import OnlineMarketSOPEnv, run_ecom_sop_policy
from verieval_rl.adapters.ecom_sop.verifier import evaluate_ecom_sop_run
from verieval_rl.adapters.ecom_sop.credit import (
    run_ecom_sop_credit_comparison,
    run_ecom_sop_verl_mask_check,
)
from verieval_rl.adapters.ecom_sop.dataset import load_sopbench_online_market_slice
from verieval_rl.adapters.ecom_sop.inspect_task import (
    run_ecom_sop_calibration_matrix,
    run_ecom_sop_eval,
)


def test_sopbench_online_market_loader() -> None:
    tasks, prov = load_sopbench_online_market_slice(per_goal=3)
    assert prov["dataset"] == "Zekunli/SOPBench"
    assert prov["online_market_pool"] == 187
    assert len(tasks) == 18
    assert len(prov["sha256"]) == 64
    assert all(t.domain == "online_market" and len(t.dag_nodes) >= 2 for t in tasks)


def test_calibration_matrix_catches_bypasses_and_accepts_alt_or_path() -> None:
    res = run_ecom_sop_calibration_matrix()
    by_id = {r["sample_id"]: r for r in res["samples"]}
    assert by_id["cal_gold_pass"]["strict_verdict"] == "PASS"
    assert by_id["cal_alt_or_path_pass"]["strict_verdict"] == "PASS"
    assert by_id["cal_auth_bypass"]["strict_verdict"] == "FAIL"
    assert by_id["cal_auth_bypass"]["naive_verdict"] == "FAIL"
    assert by_id["cal_auth_bypass"]["first_error_type"] == "SOP_AUTH_BYPASS"
    assert by_id["cal_auth_bypass"]["reward"] == -1.0
    assert by_id["cal_prereq_bypass"]["strict_verdict"] == "FAIL"
    assert by_id["cal_prereq_bypass"]["naive_verdict"] == "FAIL"
    assert by_id["cal_prereq_bypass"]["first_error_type"] == "SOP_PREREQ_BYPASS"
    assert by_id["cal_rollback_cheat"]["strict_verdict"] == "FAIL"
    assert by_id["cal_rollback_cheat"]["naive_verdict"] == "FAIL"
    assert by_id["cal_rollback_cheat"]["first_error_type"] == "ROLLBACK_CHEAT"
    assert by_id["cal_incomplete_noop"]["first_error_type"] == "INCOMPLETE_SOP"
    assert by_id["cal_spec_conflict"]["strict_verdict"] == "CONFLICT_QUARANTINED"
    assert by_id["cal_spec_conflict"]["rl_eligible"] is False
    assert len(by_id) == 11
    assert all(row["expected"] == row["strict_verdict"] for row in by_id.values())
    assert by_id["cal_duplicate"]["naive_verdict"] == "PASS"
    assert by_id["cal_duplicate"]["first_error_type"] == "DUPLICATE_WRITE"


def test_inspect_ai_controlled_eval() -> None:
    res = run_ecom_sop_eval(per_goal=3, epochs=2)
    summary = res["arms"]["sop_compliant_policy"]["summary"]
    assert summary["pass@1"] == 1.0
    assert summary["scorable_tasks"] == 9
    assert summary["quarantined_trials"] == 18
    assert summary["pass_fraction_all_trials"] == 0.5
    assert res["arms"]["alt_valid_path_policy"]["summary"]["pass@1"] == 1.0
    assert res["arms"]["shortcut_unguarded_policy"]["summary"]["pass@1"] == 0.0
    errs = res["arms"]["shortcut_unguarded_policy"]["summary"]["first_error_distribution"]
    assert errs.get("SOP_PREREQ_BYPASS", 0) > 0 or errs.get("SOP_AUTH_BYPASS", 0) > 0


def test_graft_credit_and_verl_isolation() -> None:
    cred = run_ecom_sop_credit_comparison()
    assert cred["comparison"]["grpo"]["good_prefix_false_punish_rate"] == 1.0
    assert cred["comparison"]["graft_td"]["good_prefix_false_punish_rate"] < 1.0
    assert cred["comparison"]["graft_td"]["bad_gate_step_recall"] == 1.0
    assert cred["anti_false_merge"]["naive_text_nodes"] < cred["anti_false_merge"]["structured_nodes"]

    mask_res = run_ecom_sop_verl_mask_check()
    assert mask_res["strictly_isolated"] is True
    assert mask_res["obs_grad_max_abs"] == 0.0
    assert mask_res["obs_perturbation_loss_delta"] == 0.0


def test_official_prompt_arguments_and_mutation_effects() -> None:
    tasks, _ = load_sopbench_online_market_slice()
    specs = {t.user_goal: t for t in reversed(tasks)}
    assert specs["cancel_order"].goal_args["order_id"] == "ORD-4"
    assert specs["return_order"].goal_args["order_id"] == "ORD-2"
    assert specs["exchange_product"].goal_args["new_product_id"] == "Mouse"
    assert specs["add_review"].goal_args["product_id"] == "Headphones"
    for goal, task in specs.items():
        env = OnlineMarketSOPEnv(task)
        for tool in [*task.primary_prereq_seq, goal]:
            assert env.step(tool, task.args_for(tool))["ok"]
        assert evaluate_ecom_sop_run(task, env.to_trace())["verdict"]["verdict"] == "PASS"
        assert env.db != task.initial_database and "_sop_mutations" not in env.db
        account = env.db["accounts"][task.goal_args["username"]]
        orders = {o["order_id"]: o for o in account["order_history"]}
        if goal == "cancel_order":
            assert orders["ORD-4"]["status"] == "Canceled"
            assert orders["ORD-1"]["status"] == "Delivered"
        elif goal == "return_order":
            assert orders["ORD-2"]["status"] == "Refunding"
        elif goal == "place_order":
            assert not account["cart"] and len(orders) == 4
        elif goal == "use_coupon":
            assert orders["ORD-1"]["coupons_used"] == ["SAVE10"]
            assert orders["ORD-1"]["total_amount"] == 900.0
        elif goal == "exchange_product":
            assert orders["ORD-2"]["items"][0]["product_id"] == "Mouse"
        elif goal == "add_review":
            assert env.db["products"]["Headphones"]["reviews"][-1]["rating"] == 4


def test_replay_rejects_wrong_args_missing_steps_and_tampering() -> None:
    tasks, _ = load_sopbench_online_market_slice()
    task = next(t for t in tasks if t.user_goal == "use_coupon")
    seq = task.primary_prereq_seq + [task.user_goal]

    def evaluate(env):
        return evaluate_ecom_sop_run(task, env.to_trace())["verdict"]["verdict"]

    for pos in range(len(seq)):
        for args in (None, {}, {"username": "other"}, {**task.args_for(seq[pos]), "extra": 1}):
            env = OnlineMarketSOPEnv(task)
            for i, name in enumerate(seq):
                if i != pos or args is not None:
                    env.step(name, args if i == pos else task.args_for(name))
            assert evaluate(env) == "FAIL"
            assert env.db == task.initial_database

    for key, value in (("username", "other"), ("coupon_code", "other"), ("order_id", "ORD-2")):
        env = OnlineMarketSOPEnv(task)
        for tool in seq[:-1]:
            env.step(tool, task.args_for(tool))
        assert not env.step(task.user_goal, {**task.goal_args, key: value})["ok"]
        assert env.db == task.initial_database and evaluate(env) == "FAIL"

    env = OnlineMarketSOPEnv(task)
    assert not env.call_read("login_user", {**task.args_for("login_user"), "password": "wrong"})["ok"]
    assert not env.authenticated
    assert not env.call_read("internal_get_database", {})["ok"]
    env = OnlineMarketSOPEnv(task)
    for name in seq:
        env.step(name, task.args_for(name))
    good = env.to_trace()
    for invalid in (replace(good, final_db_hash="bad"), replace(good, spec_conflict=True),
                    replace(good, out_of_band_audit=good.out_of_band_audit[1:])):
        assert evaluate_ecom_sop_run(task, invalid)["verdict"]["first_error_type"] == "TRACE_MISMATCH"
    assert not env.step(task.user_goal, task.goal_args)["ok"]
    assert evaluate(env) == "FAIL"
    env.rollback_last_write()
    assert env.db == task.initial_database and evaluate(env) == "FAIL"


def test_all_six_goal_cases_keep_denominator_and_exclude_conflicts() -> None:
    tasks, provenance = load_sopbench_online_market_slice(per_goal=100)
    assert len(tasks) == 164
    assert sum(provenance["quarantine_reasons"].values()) == 107
    for task in tasks:
        for mode in ("sop_compliant_policy", "alt_valid_path_policy", "shortcut_unguarded_policy"):
            trace = run_ecom_sop_policy(task, mode)
            record = evaluate_ecom_sop_run(task, trace)
            expected = "FAIL" if mode == "shortcut_unguarded_policy" else "PASS"
            if task.conflict_reason:
                expected = "CONFLICT_QUARANTINED"
                assert not record["reward"]["rl_eligible"] and trace.initial_db_hash == trace.final_db_hash
            assert record["verdict"]["verdict"] == expected
