"""Run Branch 4 (feat/bench-ecom-sop-rl) end-to-end and write reports/ecom_sop_eval.json."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from verieval_rl.adapters.ecom_sop.credit import (
    run_ecom_sop_credit_comparison,
    run_ecom_sop_verl_mask_check,
)
from verieval_rl.adapters.ecom_sop.inspect_task import (
    run_ecom_sop_calibration_matrix,
    run_ecom_sop_eval,
)
from verieval_rl.adapters.ecom_sop.dataset import TARGET_GOALS, load_sopbench_online_market_slice
from verieval_rl.adapters.ecom_sop.sop_env import run_ecom_sop_policy
from verieval_rl.adapters.ecom_sop.verifier import evaluate_ecom_sop_run


def replay_all():
    tasks, source = load_sopbench_online_market_slice(per_goal=100)
    counts = {}
    for mode in ("sop_compliant_policy", "alt_valid_path_policy", "shortcut_unguarded_policy"):
        by_goal = {g: Counter() for g in TARGET_GOALS}
        for task in tasks:
            record = evaluate_ecom_sop_run(task, run_ecom_sop_policy(task, mode))
            by_goal[task.user_goal][record["verdict"]["verdict"]] += 1
        counts[mode] = by_goal
    return {
        "source": source, "verdicts": counts,
        "excluded": {s.task_id: s.conflict_reason for s in tasks if s.conflict_reason},
        "distinct_prerequisites": sum(s.primary_prereq_seq != s.alt_prereq_seq for s in tasks),
    }


def main() -> None:
    out = {
        "calibration_matrix": run_ecom_sop_calibration_matrix(),
        "ecom_sop_eval": run_ecom_sop_eval(per_goal=3, epochs=2),
        "full_six_goal_replay": replay_all(),
        "graft_credit_comparison": run_ecom_sop_credit_comparison(),
        "verl_mask_gradient_check": run_ecom_sop_verl_mask_check(),
    }
    if any(s["expected"] != s["strict_verdict"] for s in out["calibration_matrix"]["samples"]):
        raise RuntimeError("校准未通过")
    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/ecom_sop_eval.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("Saved reports/ecom_sop_eval.json")
    print("Provenance:", json.dumps(out["ecom_sop_eval"]["provenance"], ensure_ascii=False))
    for arm, data in out["ecom_sop_eval"]["arms"].items():
        print(f"  {arm}:", json.dumps(data["summary"], ensure_ascii=False))
    print("GRAFT credit:", json.dumps(out["graft_credit_comparison"]["comparison"], ensure_ascii=False))
    print("Anti-false-merge:", json.dumps(out["graft_credit_comparison"]["anti_false_merge"], ensure_ascii=False))
    print(
        "verl mask isolated:",
        out["verl_mask_gradient_check"]["strictly_isolated"],
        "obs_grad=",
        out["verl_mask_gradient_check"]["obs_grad_max_abs"],
    )


if __name__ == "__main__":
    main()
