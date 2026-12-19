"""Run Branch 1 (feat/bench-gaia-swarm) end-to-end and write reports/gaia_swarm_eval.json."""
from __future__ import annotations

import json
from pathlib import Path

from verieval_rl.adapters.gaia_swarm.credit import (
    run_swarm_credit_comparison,
    run_swarm_verl_mask_check,
)
from verieval_rl.adapters.gaia_swarm.swarm_solver import (
    run_hotpot_swarm_eval,
    run_swarm_calibration_matrix,
)


def main() -> None:
    out = {
        "calibration_matrix": run_swarm_calibration_matrix(),
        "hotpot_swarm_eval": run_hotpot_swarm_eval(limit=8, epochs=2),
        "graft_credit_comparison": run_swarm_credit_comparison(),
        "verl_mask_gradient_check": run_swarm_verl_mask_check(),
    }
    Path("reports/gaia_swarm_eval.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("Saved reports/gaia_swarm_eval.json")
    print("Provenance:", json.dumps(out["hotpot_swarm_eval"]["provenance"], ensure_ascii=False))
    print("Noisy arm summary:", json.dumps(out["hotpot_swarm_eval"]["arms"]["noisy_worker_b"]["summary"], ensure_ascii=False))
    print("Credit comparison:", json.dumps(out["graft_credit_comparison"]["comparison"], ensure_ascii=False))
    print("verl mask isolated:", out["verl_mask_gradient_check"]["strictly_isolated"], "obs_grad=", out["verl_mask_gradient_check"]["obs_grad_max_abs"])


if __name__ == "__main__":
    main()
