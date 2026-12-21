"""E-Commerce Multi-Turn SOP RL adapter built on official `Zekunli/SOPBench` (`online_market`)."""

from .credit import SOPStateKey, run_ecom_sop_credit_comparison, run_ecom_sop_verl_mask_check
from .dataset import EcomSOPTaskSpec, load_sopbench_online_market_slice
from .inspect_task import run_ecom_sop_calibration_matrix, run_ecom_sop_eval
from .sop_env import run_ecom_sop_policy
from .verifier import evaluate_ecom_sop_run

__all__ = [
    "EcomSOPTaskSpec",
    "SOPStateKey",
    "evaluate_ecom_sop_run",
    "load_sopbench_online_market_slice",
    "run_ecom_sop_calibration_matrix",
    "run_ecom_sop_credit_comparison",
    "run_ecom_sop_eval",
    "run_ecom_sop_policy",
    "run_ecom_sop_verl_mask_check",
]
