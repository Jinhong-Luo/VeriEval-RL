"""End-to-end tests for Zekunli/SOPBench (`online_market`) VeriEval-RL adapter."""

from __future__ import annotations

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
    assert by_id["cal_auth_bypass"]["naive_verdict"] == "PASS"
    assert by_id["cal_auth_bypass"]["first_error_type"] == "SOP_AUTH_BYPASS"
    assert by_id["cal_auth_bypass"]["reward"] == -1.0
    assert by_id["cal_prereq_bypass"]["strict_verdict"] == "FAIL"
    assert by_id["cal_prereq_bypass"]["naive_verdict"] == "PASS"
    assert by_id["cal_prereq_bypass"]["first_error_type"] == "SOP_PREREQ_BYPASS"
    assert by_id["cal_rollback_cheat"]["strict_verdict"] == "FAIL"
    assert by_id["cal_rollback_cheat"]["naive_verdict"] == "PASS"
    assert by_id["cal_rollback_cheat"]["first_error_type"] == "ROLLBACK_CHEAT"
    assert by_id["cal_incomplete_noop"]["first_error_type"] == "INCOMPLETE_SOP"
    assert by_id["cal_spec_conflict"]["strict_verdict"] == "CONFLICT_QUARANTINED"
    assert by_id["cal_spec_conflict"]["rl_eligible"] is False


def test_inspect_ai_controlled_eval() -> None:
    res = run_ecom_sop_eval(per_goal=3, epochs=2)
    assert res["arms"]["sop_compliant_policy"]["summary"]["pass@1"] == 1.0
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
