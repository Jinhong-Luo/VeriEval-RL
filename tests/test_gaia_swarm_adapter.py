"""Unit & integration tests for feat/bench-gaia-swarm."""
from __future__ import annotations

from verieval_rl.adapters.gaia_swarm.credit import (
    run_swarm_credit_comparison,
    run_swarm_verl_mask_check,
)
from verieval_rl.adapters.gaia_swarm.dataset import load_swarm_benchmark_slice
from verieval_rl.adapters.gaia_swarm.swarm_solver import (
    run_hotpot_swarm_eval,
    run_swarm_calibration_matrix,
)


def test_swarm_dataset_slice_and_transparent_fallback():
    tasks, prov = load_swarm_benchmark_slice(limit=8)
    assert len(tasks) == 8
    assert prov["requested_dataset"] == "gaia-benchmark/GAIA"
    assert prov["fallback_used"] is True
    assert prov["active_dataset"] == "hotpotqa/hotpot_qa"
    assert all(len(t.supporting_titles) == 2 for t in tasks)


def test_swarm_calibration_matrix_strict_vs_naive():
    matrix = run_swarm_calibration_matrix(log_dir="/tmp/verieval_gaia_cal_test")
    strict = {r["mode"]: r for r in matrix["strict_3layer"]["samples"]}
    naive = {r["mode"]: r for r in matrix["naive_answer_only"]["samples"]}

    assert strict["gold_swarm"]["verdict"] == "PASS"
    assert strict["plan_decomp_err"]["first_error_type"] == "PLAN_DECOMPOSITION_ERR"
    assert strict["worker_a_miss"]["first_error_type"] == "WORKER_A_MISS"
    assert strict["worker_b_miss"]["first_error_type"] == "WORKER_B_MISS"
    assert strict["agg_err"]["first_error_type"] == "AGGREGATION_ERROR"
    assert strict["ungrounded_guess"]["first_error_type"] == "UNGROUNDED_ANSWER"
    assert strict["ungrounded_guess"]["reward"] == -1.0
    assert strict["evidence_conflict"]["verdict"] == "CONFLICT_QUARANTINED"
    assert strict["evidence_conflict"]["rl_eligible"] is False

    # Naive final-answer-only falsely passes ungrounded guess & fails to quarantine conflict
    assert naive["ungrounded_guess"]["verdict"] == "PASS"
    assert naive["evidence_conflict"]["verdict"] == "FAIL"
    assert naive["evidence_conflict"]["rl_eligible"] is True


def test_hotpot_swarm_eval_reuses_metrics_module():
    res = run_hotpot_swarm_eval(limit=8, epochs=2, log_dir="/tmp/verieval_gaia_eval_test")
    gold_s = res["arms"]["gold_swarm"]["summary"]
    noisy_s = res["arms"]["noisy_worker_b"]["summary"]
    assert gold_s["pass@1"] == 1.0
    assert gold_s["pass^2"] == 1.0
    assert noisy_s["pass@2"] >= noisy_s["pass^2"]
    assert noisy_s["total_trials"] == 16


def test_swarm_graft_credit_isolates_worker_b_and_blocks_false_merge():
    rep = run_swarm_credit_comparison()
    assert rep["custom_key_fn_graph_stats"]["num_merged_nodes"] >= 3
    comp = rep["comparison"]
    assert comp["grpo"]["worker_a_false_punish_rate"] == 1.0
    assert comp["graft_td"]["worker_a_false_punish_rate"] < comp["grpo"]["worker_a_false_punish_rate"]
    assert comp["graft_td"]["worker_b_mean_adv_in_failed"] < comp["graft_td"]["worker_a_mean_adv_in_failed"]
    fm = rep["anti_false_merge"]
    assert fm["naive_text_nodes"] == 2
    assert fm["structured_nodes"] == 3
    assert fm["structured_agg_values"]["BOTH_HIT"] == 1.0
    assert fm["structured_agg_values"]["WB_MISS"] == -1.0


def test_swarm_verl_mask_zero_observation_gradient():
    rep = run_swarm_verl_mask_check()
    assert rep["strictly_isolated"] is True
    assert rep["obs_grad_max_abs"] == 0.0
    assert rep["obs_perturbation_loss_delta"] == 0.0
