"""Run Branch 4 (feat/bench-ecom-sop-rl) end-to-end and write reports/ecom_sop_eval.json."""

from __future__ import annotations

import json
from pathlib import Path

from verieval_rl.adapters.ecom_sop.credit import (
    run_ecom_sop_credit_comparison,
    run_ecom_sop_verl_mask_check,
)
from verieval_rl.adapters.ecom_sop.inspect_task import (
    run_ecom_sop_calibration_matrix,
    run_ecom_sop_eval,
)


def main() -> None:
    out = {
        "calibration_matrix": run_ecom_sop_calibration_matrix(),
        "ecom_sop_eval": run_ecom_sop_eval(per_goal=3, epochs=2),
        "graft_credit_comparison": run_ecom_sop_credit_comparison(),
        "verl_mask_gradient_check": run_ecom_sop_verl_mask_check(),
    }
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
