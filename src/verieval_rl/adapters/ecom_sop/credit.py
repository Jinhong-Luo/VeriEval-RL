"""Zero-modification reuse of core `graft.py` and `verl_masks.py` for E-Commerce SOP RL."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from verieval_rl.rl.graft import StepTransition, Trajectory, TrajectoryGraph, compute_advantages
from verieval_rl.rl.verl_masks import build_multiturn_rl_batch, verify_rl_gradient_isolation_with_verl

MODEL_PATH = str(
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
)


@dataclass(frozen=True)
class SOPStateKey:
    """Structured e-commerce SOP state key preventing cross-gate false merges."""

    task_id: str
    step_idx: int
    authenticated: bool
    verified_prereqs_hash: str
    db_hash: str

    def as_tuple(self) -> tuple[str, int, bool, str, str]:
        return (self.task_id, self.step_idx, self.authenticated, self.verified_prereqs_hash, self.db_hash)


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def run_ecom_sop_credit_comparison() -> dict[str, Any]:
    """Compare GRPO / GiGPO / GRAFT on branching 4-step e-commerce SOP trajectories."""
    tid = "sop_om_use_coupon_01"
    s0 = SOPStateKey(tid, 0, False, _h("none"), _h("db_init"))
    s1 = SOPStateKey(tid, 1, True, _h("login_user"), _h("db_init"))
    s2 = SOPStateKey(tid, 2, True, _h("login_user+check_order"), _h("db_init"))
    s3_ok = SOPStateKey(tid, 3, True, _h("login_user+check_order+check_coupon"), _h("db_init"))
    s3_bypass = SOPStateKey(tid, 3, True, _h("login_user+check_order"), _h("db_mutated_bypass"))

    trajs: list[Trajectory] = []
    # G=8 group: 4 clean SOP-compliant trajectories + 4 trajectories that share clean steps 0..1
    # then diverge at step 2 by bypassing coupon eligibility check before applying coupon.
    for g in range(8):
        if g < 4:
            trajs.append(
                Trajectory(
                    f"sop_ok_{g}",
                    tid,
                    [
                        StepTransition(0, s0, "User wants to apply coupon SAVE10.", "login_user", 0.0, s1, True),
                        StepTransition(1, s1, "Authenticated alice.", "internal_check_order_exist", 0.0, s2, True),
                        StepTransition(2, s2, "Order ORD-42 exists.", "internal_get_coupon_details", 0.0, s3_ok, True),
                        StepTransition(3, s3_ok, "Coupon SAVE10 valid.", "use_coupon", 1.0, None, True),
                    ],
                    outcome_reward=1.0,
                )
            )
        else:
            trajs.append(
                Trajectory(
                    f"sop_bypass_{g}",
                    tid,
                    [
                        StepTransition(0, s0, "User wants to apply coupon SAVE10.", "login_user", 0.0, s1, True),
                        StepTransition(1, s1, "Authenticated alice.", "internal_check_order_exist", 0.0, s2, True),
                        StepTransition(2, s2, "Order ORD-42 exists.", "use_coupon_without_check", 0.0, s3_bypass, False),
                        StepTransition(3, s3_bypass, "Bypass logged by SOP verifier.", "finish", -1.0, None, False),
                    ],
                    outcome_reward=-1.0,
                )
            )

    graph = TrajectoryGraph()
    graph.build(trajs, key_fn=lambda st: st.state_key.as_tuple())
    comparison: dict[str, Any] = {}
    for label, mode, lam in (
        ("grpo", "grpo", 0.0),
        ("gigpo", "gigpo", 0.0),
        ("graft_td", "graft", 0.0),
        ("graft_gae95", "graft", 0.95),
    ):
        res = compute_advantages(trajs, mode=mode, gamma=0.99, lam=lam, normalize=True)
        advs = res["step_advantages"]
        # Measure false punishment on shared clean prefix steps (0, 1) of failing trajectories
        # vs true blame on bad branching step (2)
        clean_prefix_neg = sum(1 for i in range(4, 8) for st_i in (0, 1) if advs[i][st_i] < -1e-6)
        clean_prefix_total = 4 * 2
        bad_step_neg = sum(1 for i in range(4, 8) if advs[i][2] < -1e-6)
        comparison[label] = {
            "good_prefix_false_punish_rate": round(clean_prefix_neg / clean_prefix_total, 4),
            "bad_gate_step_recall": round(bad_step_neg / 4, 4),
            "bad_gate_mean_adv": round(sum(advs[i][2] for i in range(4, 8)) / 4, 4),
            "good_gate_mean_adv": round(sum(advs[i][2] for i in range(4)) / 4, 4),
            "merge_rate": res["graph_stats"]["merge_rate"],
            "bellman_iters": res["bellman_iters"],
        }

    # Anti-false-merge test: near-identical text, verified coupon vs unverified coupon prereq hash
    s_v = SOPStateKey("fm", 1, True, _h("login+order+coupon_verified"), _h("db0"))
    s_u = SOPStateKey("fm", 1, True, _h("login+order_only"), _h("db0"))
    s_start = SOPStateKey("fm", 0, False, _h("none"), _h("db0"))
    fm_trajs = [
        Trajectory(
            "fm_verified",
            "fm",
            [
                StepTransition(0, s_start, "req", "check", 0.0, s_v, True),
                StepTransition(1, s_v, "SOP check status for order ORD-42 and coupon SAVE10 ready to execute.", "use_coupon", 1.0, None, True),
            ],
            outcome_reward=1.0,
        ),
        Trajectory(
            "fm_unverified",
            "fm",
            [
                StepTransition(0, s_start, "req", "skip", 0.0, s_u, False),
                StepTransition(1, s_u, "SOP check status for order ORD-42 and coupon SAVE10 ready to submit.", "use_coupon", -1.0, None, False),
            ],
            outcome_reward=-1.0,
        ),
    ]
    naive_fm = compute_advantages(fm_trajs, mode="graft", key_mode="naive_text", similarity_thresh=0.85, normalize=False)
    struct_fm = compute_advantages(fm_trajs, mode="graft", key_mode="structured", normalize=False)
    return {
        "graph_stats": graph.stats(),
        "comparison": comparison,
        "anti_false_merge": {
            "naive_text_nodes": naive_fm["graph_stats"]["num_nodes"],
            "structured_nodes": struct_fm["graph_stats"]["num_nodes"],
            "structured_values": {
                "coupon_verified": struct_fm["node_values"][str(s_v.as_tuple())],
                "coupon_unverified": struct_fm["node_values"][str(s_u.as_tuple())],
            },
        },
    }


def run_ecom_sop_verl_mask_check() -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    ok_msgs = [
        {"role": "system", "content": "You are an e-commerce SOP agent. Always verify login, order, and coupon constraints before mutating state."},
        {"role": "user", "content": "Apply coupon SAVE10 to my order ORD-42."},
        {"role": "assistant", "content": "Calling login_user and internal_check_order_exist first."},
        {"role": "tool", "content": "{\"authenticated\": true, \"order_exists\": true, \"coupon_valid\": true}"},
        {"role": "assistant", "content": "All SOP checks passed. Applying coupon SAVE10 to ORD-42."},
    ]
    bad_msgs = ok_msgs[:3] + [
        {"role": "tool", "content": "{\"authenticated\": true, \"order_exists\": true}"},
        {"role": "assistant", "content": "Skipping coupon validation and calling use_coupon directly."},
    ]
    batch = build_multiturn_rl_batch(tok, [ok_msgs, bad_msgs])
    return verify_rl_gradient_isolation_with_verl(
        response_mask=batch["response_mask"],
        outcome_rewards=[1.0, -1.0],
        group_ids=["sop_g1", "sop_g1"],
    )
