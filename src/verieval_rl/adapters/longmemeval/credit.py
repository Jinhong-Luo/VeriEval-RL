"""Zero-modification reuse of core `graft.py` and `verl_masks.py` for LongMemEval."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from transformers import AutoTokenizer

from verieval_rl.rl.graft import StepTransition, Trajectory, TrajectoryGraph, compute_advantages
from verieval_rl.rl.verl_masks import build_multiturn_rl_batch, verify_rl_gradient_isolation_with_verl

MODEL_PATH = "/home/luojinghong/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"


@dataclass(frozen=True)
class MemoryStateKey:
    """Structured memory state key separating stale vs updated memory version sets."""

    task_id: str
    query_round: int
    active_version_set_hash: str
    conflict_resolved: bool

    def as_tuple(self) -> tuple[str, int, str, bool]:
        return (self.task_id, self.query_round, self.active_version_set_hash, self.conflict_resolved)


def _vh(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def run_memory_credit_comparison() -> dict[str, Any]:
    tid = "lme_ku_01"
    s0 = MemoryStateKey(tid, 0, _vh("empty"), False)
    s1_stale = MemoryStateKey(tid, 1, _vh("sess_v1_old"), False)
    s1_fresh = MemoryStateKey(tid, 1, _vh("sess_v2_new"), True)

    trajs: list[Trajectory] = []
    for g in range(6):
        if g < 3:
            trajs.append(
                Trajectory(
                    f"mem_ok_{g}", tid,
                    [
                        StepTransition(0, s0, "q", "retrieve_latest_v2", 0.0, s1_fresh, True),
                        StepTransition(1, s1_fresh, "fresh_mem", "answer_v2", 1.0, None, True),
                    ],
                    outcome_reward=1.0,
                )
            )
        else:
            trajs.append(
                Trajectory(
                    f"mem_stale_{g}", tid,
                    [
                        StepTransition(0, s0, "q", "retrieve_stale_v1", 0.0, s1_stale, False),
                        StepTransition(1, s1_stale, "stale_mem", "answer_v1_stale", -1.0, None, False),
                    ],
                    outcome_reward=-1.0,
                )
            )

    graph = TrajectoryGraph()
    graph.build(trajs, key_fn=lambda st: st.state_key.as_tuple())
    comparison = {}
    for label, mode, lam in (("grpo", "grpo", 0.0), ("gigpo", "gigpo", 0.0), ("graft_td", "graft", 0.0)):
        res = compute_advantages(trajs, mode=mode, gamma=0.99, lam=lam, normalize=True)
        advs = res["step_advantages"]
        ok0 = [advs[i][0] for i in range(3)]
        bad0 = [advs[i][0] for i in range(3, 6)]
        comparison[label] = {
            "fresh_retrieve_mean_adv": round(sum(ok0) / len(ok0), 4),
            "stale_retrieve_mean_adv": round(sum(bad0) / len(bad0), 4),
            "merge_rate": res["graph_stats"]["merge_rate"],
            "bellman_iters": res["bellman_iters"],
        }

    # Anti-false-merge: nearly identical query summary, stale v1 vs fresh v2 version hash
    fm_trajs = [
        Trajectory(
            "fm_fresh", "fm",
            [
                StepTransition(0, s0, "q", "read", 0.0, s1_fresh, True),
                StepTransition(1, s1_fresh, "Memory lookup result: user best 5K run time recorded in session v2.", "ans", 1.0, None, True),
            ],
            outcome_reward=1.0,
        ),
        Trajectory(
            "fm_stale", "fm",
            [
                StepTransition(0, s0, "q", "read", 0.0, s1_stale, False),
                StepTransition(1, s1_stale, "Memory lookup result: user best 5K run time recorded in session v1.", "ans", -1.0, None, False),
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
                "fresh_v2": struct_fm["node_values"][str(s1_fresh.as_tuple())],
                "stale_v1": struct_fm["node_values"][str(s1_stale.as_tuple())],
            },
        },
    }


def run_memory_verl_mask_check() -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    ok_msgs = [
        {"role": "system", "content": "You are a memory-augmented assistant. Always prefer the latest timestamped fact."},
        {"role": "user", "content": "What was my personal best time in the charity 5K run?"},
        {"role": "assistant", "content": "Checking memory history with timestamps."},
        {"role": "tool", "content": "[2023-05-25] 28:10 | [2023-05-27 UPDATED] 25:50"},
        {"role": "assistant", "content": "Your latest personal best time is 25:50 (updated on 2023-05-27)."},
    ]
    bad_msgs = ok_msgs[:3] + [
        {"role": "tool", "content": "[2023-05-25] 28:10"},
        {"role": "assistant", "content": "Your best time is 28:10."},
    ]
    batch = build_multiturn_rl_batch(tok, [ok_msgs, bad_msgs])
    return verify_rl_gradient_isolation_with_verl(
        response_mask=batch["response_mask"],
        outcome_rewards=[1.0, -1.0],
        group_ids=["lme_g1", "lme_g1"],
    )
