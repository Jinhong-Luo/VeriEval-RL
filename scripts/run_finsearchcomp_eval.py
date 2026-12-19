"""Run Branch 2 (feat/bench-finsearchcomp) end-to-end and write reports/finsearchcomp_eval.json."""
from __future__ import annotations

import json
from pathlib import Path

from verieval_rl.adapters.finsearchcomp.credit import run_fin_credit_comparison, run_fin_verl_mask_check
from verieval_rl.adapters.finsearchcomp.inspect_task import (
    run_fin_calibration_matrix,
    run_finsearchcomp_eval,
)


def main() -> None:
    out = {
        "calibration_matrix": run_fin_calibration_matrix(),
        "finsearchcomp_eval": run_finsearchcomp_eval(limit=10, epochs=2),
        "graft_credit_comparison": run_fin_credit_comparison(),
        "verl_mask_gradient_check": run_fin_verl_mask_check(),
    }
    Path("reports/finsearchcomp_eval.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("Saved reports/finsearchcomp_eval.json")
    print("Provenance:", json.dumps(out["finsearchcomp_eval"]["provenance"], ensure_ascii=False))
    print("Unguarded baseline summary:", json.dumps(out["finsearchcomp_eval"]["arms"]["unguarded_baseline"]["summary"], ensure_ascii=False))
    print("Credit comparison:", json.dumps(out["graft_credit_comparison"]["comparison"], ensure_ascii=False))
    print("verl mask isolated:", out["verl_mask_gradient_check"]["strictly_isolated"], "obs_grad=", out["verl_mask_gradient_check"]["obs_grad_max_abs"])


if __name__ == "__main__":
    main()
