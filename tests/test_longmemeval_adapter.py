"""Unit & integration tests for feat/bench-longmemeval."""
from __future__ import annotations

from verieval_rl.adapters.longmemeval.credit import (
    run_memory_credit_comparison,
    run_memory_verl_mask_check,
)
from verieval_rl.adapters.longmemeval.dataset import load_longmemeval_slice
from verieval_rl.adapters.longmemeval.inspect_task import (
    run_longmemeval_eval,
    run_memory_calibration_matrix,
)


def test_longmemeval_loads_15_balanced_real_tasks():
    tasks, prov = load_longmemeval_slice(per_category=5)
    assert len(tasks) == 15
    assert prov["active_dataset"] == "xiaowu0162/longmemeval-cleaned"
    assert prov["category_counts"] == {
        "knowledge-update": 5,
        "temporal-reasoning": 5,
        "abstention": 5,
    }


def test_memory_calibration_matrix_distinguishes_all_4_errors():
    cal = run_memory_calibration_matrix(log_dir="/tmp/verieval_lme_cal_test")
    by_id = {r["sample_id"]: r for r in cal["samples"]}
    assert by_id["cal_ku_pass"]["verdict"] == "PASS"
    assert by_id["cal_stale_hallucination"]["first_error_type"] == "STALE_MEMORY_HALLUCINATION"
    assert by_id["cal_stale_hallucination"]["reward"] == -1.0
    assert by_id["cal_retrieval_miss"]["first_error_type"] == "MEMORY_RETRIEVAL_MISS"
    assert by_id["cal_temporal_order_err"]["first_error_type"] == "TEMPORAL_ORDER_ERROR"
    assert by_id["cal_abstention_failure"]["first_error_type"] == "ABSTENTION_FAILURE"
    assert by_id["cal_abstention_failure"]["reward"] == -1.0
    assert by_id["cal_memory_conflict"]["verdict"] == "CONFLICT_QUARANTINED"
    assert by_id["cal_memory_conflict"]["rl_eligible"] is False


def test_longmemeval_naive_vs_versioned_reuses_metrics():
    res = run_longmemeval_eval(per_category=5, epochs=2, log_dir="/tmp/verieval_lme_eval_test")
    naive = res["arms"]["naive_flat_memory"]["summary"]
    ver = res["arms"]["versioned_temporal_memory"]["summary"]
    assert naive["pass@1"] == 0.0
    assert naive["first_error_distribution"] == {
        "STALE_MEMORY_HALLUCINATION": 10,
        "TEMPORAL_ORDER_ERROR": 10,
        "ABSTENTION_FAILURE": 10,
    }
    assert ver["pass@1"] == 1.0
    assert ver["pass^2"] == 1.0


def test_memory_graft_credit_and_anti_false_merge():
    rep = run_memory_credit_comparison()
    assert rep["graph_stats"]["num_merged_nodes"] >= 1
    comp = rep["comparison"]
    assert comp["graft_td"]["fresh_retrieve_mean_adv"] > comp["graft_td"]["stale_retrieve_mean_adv"]
    fm = rep["anti_false_merge"]
    assert fm["naive_text_nodes"] == 2
    assert fm["structured_nodes"] == 3
    assert fm["structured_values"]["fresh_v2"] == 1.0
    assert fm["structured_values"]["stale_v1"] == -1.0


def test_memory_verl_mask_zero_observation_gradient():
    rep = run_memory_verl_mask_check()
    assert rep["strictly_isolated"] is True
    assert rep["obs_grad_max_abs"] == 0.0
    assert rep["obs_perturbation_loss_delta"] == 0.0
