"""Run Branch 3 (feat/bench-longmemeval) end-to-end and write reports/longmemeval_eval.json."""
from __future__ import annotations

import json
from pathlib import Path

from verieval_rl.adapters.longmemeval.credit import (
    run_memory_credit_comparison,
    run_memory_verl_mask_check,
)
from verieval_rl.adapters.longmemeval.inspect_task import (
    run_longmemeval_eval,
    run_memory_calibration_matrix,
)


def main() -> None:
    out = {
        "calibration_matrix": run_memory_calibration_matrix(),
        "longmemeval_eval": run_longmemeval_eval(per_category=5, epochs=2),
        "graft_credit_comparison": run_memory_credit_comparison(),
        "verl_mask_gradient_check": run_memory_verl_mask_check(),
    }
    Path("reports/longmemeval_eval.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("Saved reports/longmemeval_eval.json")
    print("Provenance:", json.dumps(out["longmemeval_eval"]["provenance"], ensure_ascii=False))
    print("naive_flat_memory:", json.dumps(out["longmemeval_eval"]["arms"]["naive_flat_memory"]["summary"], ensure_ascii=False))
    print("versioned_temporal_memory:", json.dumps(out["longmemeval_eval"]["arms"]["versioned_temporal_memory"]["summary"], ensure_ascii=False))
    print("Credit comparison:", json.dumps(out["graft_credit_comparison"]["comparison"], ensure_ascii=False))
    print("verl mask isolated:", out["verl_mask_gradient_check"]["strictly_isolated"], "obs_grad=", out["verl_mask_gradient_check"]["obs_grad_max_abs"])


if __name__ == "__main__":
    main()
