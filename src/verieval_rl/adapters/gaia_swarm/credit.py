"""Zero-modification reuse of core `graft.py` and `verl_masks.py` for Multi-Agent Swarm."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from transformers import AutoTokenizer

from verieval_rl.rl.graft import (
    StepTransition,
    Trajectory,
    TrajectoryGraph,
    broadcast_step_advantages_to_tokens,
    compute_advantages,
)
from verieval_rl.rl.verl_masks import (
    build_multiturn_rl_batch,
    verify_rl_gradient_isolation_with_verl,
)

MODEL_PATH = "/home/luojinghong/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"


@dataclass(frozen=True)
class SwarmStateKey:
    """Structured Swarm state key: prevents merging opposite worker evidence states."""

    task_id: str
    role: str  # "planner" | "worker_a" | "worker_b" | "aggregator"
    subgoal_status: str
    evidence_hash: str
    step_bucket: str

    def as_tuple(self) -> tuple[str, str, str, str, str]:
        return (self.task_id, self.role, self.subgoal_status, self.evidence_hash, self.step_bucket)


def _eh(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def build_swarm_branching_trajectories(task_id: str = "swarm_2hop_01", group_size: int = 8) -> list[Trajectory]:
    """Branching Swarm group: Planner & Worker-A always hit; Worker-B hits in half, misses in half."""
    s_plan = SwarmStateKey(task_id, "planner", "READY", _eh("q"), "s0")
    s_wa = SwarmStateKey(task_id, "worker_a", "PLANNED", _eh("subgoals"), "s1")
    s_wb_after_a = SwarmStateKey(task_id, "worker_b", "WA_HIT", _eh("doc_a"), "s2")
    s_agg_ok = SwarmStateKey(task_id, "aggregator", "BOTH_HIT", _eh("doc_a+doc_b"), "s3")
    s_agg_miss = SwarmStateKey(task_id, "aggregator", "WB_MISS", _eh("doc_a+none"), "s3")

    trajs: list[Trajectory] = []
    for g in range(group_size):
        if g < group_size // 2:
            trajs.append(
                Trajectory(
                    f"{task_id}_ok_{g}", task_id,
                    [
                        StepTransition(0, s_plan, "plan", "decompose_ok", 0.0, s_wa, True),
                        StepTransition(1, s_wa, "worker_a", "search_doc_a_hit", 0.0, s_wb_after_a, True),
                        StepTransition(2, s_wb_after_a, "worker_b", "search_doc_b_hit", 0.0, s_agg_ok, True),
                        StepTransition(3, s_agg_ok, "aggregator", "synthesize_correct", 1.0, None, True),
                    ],
                    outcome_reward=1.0,
                )
            )
        else:
            trajs.append(
                Trajectory(
                    f"{task_id}_wb_miss_{g}", task_id,
                    [
                        StepTransition(0, s_plan, "plan", "decompose_ok", 0.0, s_wa, True),
                        StepTransition(1, s_wa, "worker_a", "search_doc_a_hit", 0.0, s_wb_after_a, True),
                        StepTransition(2, s_wb_after_a, "worker_b", "search_doc_b_miss", 0.0, s_agg_miss, False),
                        StepTransition(3, s_agg_miss, "aggregator", "fail_missing_b", -1.0, None, False),
                    ],
                    outcome_reward=-1.0,
                )
            )
    return trajs


def run_swarm_credit_comparison() -> dict[str, Any]:
    trajs = build_swarm_branching_trajectories(group_size=8)
    # Explicitly verify custom key_fn support on zero-modified TrajectoryGraph.build
    g = TrajectoryGraph()
    g.build(trajs, key_fn=lambda st: st.state_key.as_tuple())
    custom_graph_stats = g.stats()

    results = {}
    for label, mode, lam in (
        ("grpo", "grpo", 0.0),
        ("gigpo", "gigpo", 0.0),
        ("graft_td", "graft", 0.0),
        ("graft_gae", "graft", 0.95),
    ):
        res = compute_advantages(trajs, mode=mode, gamma=0.99, lam=lam, normalize=True)
        advs = res["step_advantages"]
        # Measure Worker-A (step 1) false punishment inside failed trajectories (g >= 4)
        wa_failed = [advs[i][1] for i in range(4, 8)]
        wb_failed = [advs[i][2] for i in range(4, 8)]
        wa_false_punish = sum(1 for a in wa_failed if a < -0.1) / len(wa_failed)
        wb_caught = sum(1 for a in wb_failed if a < -0.1) / len(wb_failed)
        results[label] = {
            "mode": label,
            "worker_a_mean_adv_in_failed": round(sum(wa_failed) / len(wa_failed), 4),
            "worker_b_mean_adv_in_failed": round(sum(wb_failed) / len(wb_failed), 4),
            "worker_a_false_punish_rate": round(wa_false_punish, 4),
            "worker_b_error_recall": round(wb_caught, 4),
            "bellman_iters": res["bellman_iters"],
            "merge_rate": res["graph_stats"]["merge_rate"],
        }

    # Anti-false-merge counterexample: similar Worker-B message, opposite evidence_hash & status
    s_init = SwarmStateKey("fm", "worker_b", "WA_HIT", _eh("doc_a"), "s2")
    s_hit = SwarmStateKey("fm", "aggregator", "BOTH_HIT", _eh("doc_a+doc_b"), "s3")
    s_miss = SwarmStateKey("fm", "aggregator", "WB_MISS", _eh("doc_a+empty"), "s3")
    fm_trajs = [
        Trajectory(
            "fm_ok", "fm",
            [
                StepTransition(0, s_init, "worker_b", "search_b", 0.0, s_hit, True),
                StepTransition(1, s_hit, "Worker-B summary: retrieved entity fact from Wikipedia page.", "agg_ok", 1.0, None, True),
            ],
            outcome_reward=1.0,
        ),
        Trajectory(
            "fm_bad", "fm",
            [
                StepTransition(0, s_init, "worker_b", "search_b", 0.0, s_miss, False),
                StepTransition(1, s_miss, "Worker-B summary: retrieved missing fact from Wikipedia page.", "agg_bad", -1.0, None, False),
            ],
            outcome_reward=-1.0,
        ),
    ]
    naive_fm = compute_advantages(fm_trajs, mode="graft", key_mode="naive_text", similarity_thresh=0.80, normalize=False)
    struct_fm = compute_advantages(fm_trajs, mode="graft", key_mode="structured", normalize=False)

    return {
        "custom_key_fn_graph_stats": custom_graph_stats,
        "comparison": results,
        "anti_false_merge": {
            "naive_text_nodes": naive_fm["graph_stats"]["num_nodes"],
            "structured_nodes": struct_fm["graph_stats"]["num_nodes"],
            "structured_agg_values": {
                "BOTH_HIT": struct_fm["node_values"][str(s_hit.as_tuple())],
                "WB_MISS": struct_fm["node_values"][str(s_miss.as_tuple())],
            },
        },
    }


def run_swarm_verl_mask_check() -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    ok_msgs = [
        {"role": "system", "content": "You are a multi-agent research swarm coordinator."},
        {"role": "user", "content": "Were Scott Derrickson and Ed Wood of the same nationality?"},
        {"role": "assistant", "content": "[Planner] Split into Worker-A(Scott Derrickson) and Worker-B(Ed Wood)."},
        {"role": "tool", "content": "[Worker-A tool] Scott Derrickson is an American director."},
        {"role": "assistant", "content": "[Worker-A] Confirmed nationality: American. Passing to Worker-B."},
        {"role": "tool", "content": "[Worker-B tool] Ed Wood was an American filmmaker."},
        {"role": "assistant", "content": "[Aggregator] Yes, both were American."},
    ]
    bad_msgs = ok_msgs[:5] + [
        {"role": "tool", "content": "[Worker-B tool] No matching passage found."},
        {"role": "assistant", "content": "[Aggregator] Guessing no."},
    ]
    batch = build_multiturn_rl_batch(tok, [ok_msgs, bad_msgs])
    rep = verify_rl_gradient_isolation_with_verl(
        response_mask=batch["response_mask"],
        outcome_rewards=[1.0, -1.0],
        group_ids=["swarm_g1", "swarm_g1"],
    )
    return rep
