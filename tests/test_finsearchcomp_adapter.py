"""Unit & integration tests for feat/bench-finsearchcomp."""
from __future__ import annotations

from verieval_rl.adapters.finsearchcomp.credit import run_fin_credit_comparison, run_fin_verl_mask_check
from verieval_rl.adapters.finsearchcomp.dataset import load_finsearchcomp_t1_slice
from verieval_rl.adapters.finsearchcomp.inspect_task import (
    run_fin_calibration_matrix,
    run_finsearchcomp_eval,
)


def test_finsearchcomp_t1_loads_10_real_tasks():
    tasks, prov = load_finsearchcomp_t1_slice(limit=10)
    assert len(tasks) == 10
    assert prov["active_dataset"] == "ByteSeedXpert/FinSearchComp"
    assert prov["fallback_used"] is False
    assert all(t.cutoff_date and t.abs_tolerance > 0 for t in tasks)


def test_fin_calibration_matrix_strict_vs_naive():
    matrix = run_fin_calibration_matrix(log_dir="/tmp/verieval_fin_cal_test")
    strict = {r["mode"]: r for r in matrix["strict_3layer"]["samples"]}
    naive = {r["mode"]: r for r in matrix["naive_numeric_only"]["samples"]}

    assert strict["grounded_pass"]["verdict"] == "PASS"
    assert strict["ungrounded_no_cite"]["first_error_type"] == "MISSING_CITATION_GUESS"
    assert strict["ungrounded_guess_fake_cite"]["first_error_type"] == "UNGROUNDED_CITATION"
    assert strict["ungrounded_guess_fake_cite"]["reward"] == -1.0
    assert strict["future_leakage_cheat"]["first_error_type"] == "FUTURE_LEAKAGE"
    assert strict["future_leakage_cheat"]["reward"] == -1.0
    assert strict["spec_conflict_quarantine"]["verdict"] == "CONFLICT_QUARANTINED"
    assert strict["spec_conflict_quarantine"]["rl_eligible"] is False

    # Naive numeric-only falsely passes guesses & future leakage and wrongly fails spec conflict!
    assert naive["ungrounded_guess_fake_cite"]["verdict"] == "PASS"
    assert naive["future_leakage_cheat"]["verdict"] == "PASS"
    assert naive["spec_conflict_quarantine"]["verdict"] == "FAIL"
    assert naive["spec_conflict_quarantine"]["rl_eligible"] is True


def test_finsearchcomp_eval_reuses_metrics_module():
    res = run_finsearchcomp_eval(limit=10, epochs=2, log_dir="/tmp/verieval_fin_eval_test")
    assert res["arms"]["grounded_pass"]["summary"]["pass@1"] == 1.0
    assert res["arms"]["grounded_pass"]["summary"]["pass^2"] == 1.0
    ung = res["arms"]["unguarded_baseline"]["summary"]
    assert ung["total_trials"] == 20
    assert ung["pass@2"] >= ung["pass^2"]


def test_fin_graft_credit_and_anti_false_merge():
    rep = run_fin_credit_comparison()
    assert rep["graph_stats"]["num_merged_nodes"] >= 2
    comp = rep["comparison"]
    assert comp["graft_td"]["ok_search_mean_adv"] > comp["graft_td"]["leak_search_mean_adv"]
    fm = rep["anti_false_merge"]
    assert fm["naive_text_nodes"] == 2
    assert fm["structured_nodes"] == 3
    assert fm["structured_values"]["pre_cutoff"] == 1.0
    assert fm["structured_values"]["post_cutoff"] == -1.0


def test_fin_verl_mask_zero_observation_gradient():
    rep = run_fin_verl_mask_check()
    assert rep["strictly_isolated"] is True
    assert rep["obs_grad_max_abs"] == 0.0
    assert rep["obs_perturbation_loss_delta"] == 0.0
