"""Zero-modification reuse of core `graft.py` and `verl_masks.py` for FinSearchComp."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from transformers import AutoTokenizer

from verieval_rl.rl.graft import StepTransition, Trajectory, TrajectoryGraph, compute_advantages
from verieval_rl.rl.verl_masks import build_multiturn_rl_batch, verify_rl_gradient_isolation_with_verl

MODEL_PATH = "/home/luojinghong/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"


@dataclass(frozen=True)
class FinSearchStateKey:
    """Structured financial state key separating pre-cutoff vs post-cutoff retrieval states."""

    task_id: str
    cutoff_date: str
    retrieved_docs_hash: str
    verified_num_flag: bool

    def as_tuple(self) -> tuple[str, str, str, bool]:
        return (self.task_id, self.cutoff_date, self.retrieved_docs_hash, self.verified_num_flag)


def _dh(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def run_fin_credit_comparison() -> dict[str, Any]:
    tid = "T1_SHAU_SGE"
    cutoff = "2025-08-14"
    s0 = FinSearchStateKey(tid, cutoff, _dh("none"), False)
    s1_valid = FinSearchStateKey(tid, cutoff, _dh("SHAU.SGE@2025-08-14"), False)
    s1_future = FinSearchStateKey(tid, cutoff, _dh("SHAU.SGE@2025-08-21_FUTURE"), False)
    s2_ok = FinSearchStateKey(tid, cutoff, _dh("SHAU.SGE@2025-08-14"), True)

    trajs: list[Trajectory] = []
    for g in range(6):
        if g < 3:
            trajs.append(
                Trajectory(
                    f"fin_ok_{g}", tid,
                    [
                        StepTransition(0, s0, "init", "search_in_window", 0.0, s1_valid, True),
                        StepTransition(1, s1_valid, "in_window_doc", "verify_num", 0.0, s2_ok, True),
                        StepTransition(2, s2_ok, "verified", "cite_and_answer", 1.0, None, True),
                    ],
                    outcome_reward=1.0,
                )
            )
        else:
            trajs.append(
                Trajectory(
                    f"fin_leak_{g}", tid,
                    [
                        StepTransition(0, s0, "init", "search_future_doc", 0.0, s1_future, False),
                        StepTransition(1, s1_future, "future_doc", "answer_with_leak", -1.0, None, False),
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
        leak_step0 = [advs[i][0] for i in range(3, 6)]
        ok_step0 = [advs[i][0] for i in range(3)]
        comparison[label] = {
            "ok_search_mean_adv": round(sum(ok_step0) / len(ok_step0), 4),
            "leak_search_mean_adv": round(sum(leak_step0) / len(leak_step0), 4),
            "merge_rate": res["graph_stats"]["merge_rate"],
            "bellman_iters": res["bellman_iters"],
        }

    # Anti-false-merge: nearly identical quote summary text, pre-cutoff vs post-cutoff!
    fm_trajs = [
        Trajectory(
            "fm_in", "fm",
            [
                StepTransition(0, s0, "query", "fetch", 0.0, s1_valid, True),
                StepTransition(1, s1_valid, "Official quote snapshot SHAU.SGE date 2025-08-14 last 775.51.", "ans", 1.0, None, True),
            ],
            outcome_reward=1.0,
        ),
        Trajectory(
            "fm_fut", "fm",
            [
                StepTransition(0, s0, "query", "fetch", 0.0, s1_future, False),
                StepTransition(1, s1_future, "Official quote snapshot SHAU.SGE date 2025-08-21 last 775.51.", "ans", -1.0, None, False),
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
                "pre_cutoff": struct_fm["node_values"][str(s1_valid.as_tuple())],
                "post_cutoff": struct_fm["node_values"][str(s1_future.as_tuple())],
            },
        },
    }


def run_fin_verl_mask_check() -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    ok_msgs = [
        {"role": "system", "content": "你是金融投研助手，严格遵守披露截止日 2025-08-14 并附上真实引用。"},
        {"role": "user", "content": "查询 2025-08-14 上海金午盘最新基准价。"},
        {"role": "assistant", "content": "我将调用 fetch_quote 查询 SHAU.SGE@2025-08-14。"},
        {"role": "tool", "content": '{"doc_id":"SHAU.SGE@2025-08-14","published_date":"2025-08-14","RT_LAST":775.51}'},
        {"role": "assistant", "content": "根据 [SHAU.SGE@2025-08-14]，基准价为 775.51。"},
    ]
    bad_msgs = ok_msgs[:2] + [
        {"role": "assistant", "content": "我将查询 2025-08-21 未来快照。"},
        {"role": "tool", "content": '{"doc_id":"SHAU.SGE@2025-08-21_FUTURE","published_date":"2025-08-21","RT_LAST":867.55}'},
        {"role": "assistant", "content": "价格为 867.55。"},
    ]
    batch = build_multiturn_rl_batch(tok, [ok_msgs, bad_msgs])
    return verify_rl_gradient_isolation_with_verl(
        response_mask=batch["response_mask"],
        outcome_rewards=[1.0, -1.0],
        group_ids=["fin_g1", "fin_g1"],
    )
