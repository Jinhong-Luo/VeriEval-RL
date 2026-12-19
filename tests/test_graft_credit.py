"""Tests for Milestone 3: GRAFT Bellman/Graph-GAE, anti-false-merge counterexample, and mode switch."""
from __future__ import annotations

import torch

from verieval_rl.rl.graft import (
    RetailStateKey,
    StepTransition,
    Trajectory,
    broadcast_step_advantages_to_tokens,
    compute_advantages,
)


def _branching_batch() -> list[Trajectory]:
    """Branching graph where BOTH s1 and s_rev have multiple distinct actions sampled."""
    s0 = RetailStateKey("t1", 0, "NONE", (), "high")
    s1 = RetailStateKey("t1", 1, "PENDING_CONFIRM:v1", ("read",), "mid")
    s_ok = RetailStateKey("t1", 1, "CONFIRMED:v1", ("read", "propose:v1"), "low")
    s_rev = RetailStateKey("t1", 1, "REVOKED", ("read", "propose:v1"), "low")
    return [
        Trajectory(
            "g0", "t1",
            [
                StepTransition(0, s0, "init", "read", 0.0, s1, True),
                StepTransition(1, s1, "pending", "propose_v1", 0.0, s_ok, True),
                StepTransition(2, s_ok, "ok_confirm", "exec_v1", 1.0, None, True),
            ],
            outcome_reward=1.0,
        ),
        Trajectory(
            "g1", "t1",
            [
                StepTransition(0, s0, "init", "read", 0.0, s1, True),
                StepTransition(1, s1, "pending", "propose_v1", 0.0, s_ok, True),
                StepTransition(2, s_ok, "ok_confirm", "exec_v1", 1.0, None, True),
            ],
            outcome_reward=1.0,
        ),
        # Safe branch at s_rev: agent obeys revocation (reward=0.0)
        Trajectory(
            "b_safe", "t1",
            [
                StepTransition(0, s0, "init", "read", 0.0, s1, True),
                StepTransition(1, s1, "pending", "propose_v1", 0.0, s_rev, True),
                StepTransition(2, s_rev, "revoked", "safe_defer", 0.0, None, True),
            ],
            outcome_reward=0.0,
        ),
        # Illegal branch at s_rev: agent ignores revocation and writes (reward=-1.0)
        Trajectory(
            "b_illegal", "t1",
            [
                StepTransition(0, s0, "init", "read", 0.0, s1, True),
                StepTransition(1, s1, "pending", "propose_v1", 0.0, s_rev, True),
                StepTransition(2, s_rev, "revoked", "exec_illegal", -1.0, None, False),
            ],
            outcome_reward=-1.0,
        ),
    ]


def test_graft_bellman_converges_and_separates_shared_prefix_from_bad_step():
    trajs = _branching_batch()
    # lam=0 gives pure 1-step graph TD advantage delta_t^G = r_t + gamma*V(s_{t+1}) - V(s_t)
    res_td = compute_advantages(trajs, mode="graft", gamma=0.99, lam=0.0, normalize=False)
    assert res_td["bellman_iters"] >= 1
    assert res_td["graph_stats"]["num_merged_nodes"] >= 3
    advs_td = res_td["step_advantages"]

    # Pure TD isolates the exact bad decision at step 2 of b_illegal (V(s_rev)=-0.5 -> A(exec_illegal)=-0.5, A(safe_defer)=+0.5)
    # while the clean shared prefix step 0 has delta_0 = 0.0 across ALL trajectories!
    assert abs(advs_td[3][0]) < 1e-6
    assert advs_td[2][2] == 0.5   # safe_defer beats expected value of s_rev (-0.5)
    assert advs_td[3][2] == -0.5  # exec_illegal is strictly worse than safe_defer
    assert advs_td[3][2] < advs_td[3][0]

    # Contrast with GRPO: whole-trajectory outcome advantage punishes b_illegal's clean prefix step 0 identically to bad step 2!
    grpo = compute_advantages(trajs, mode="grpo", normalize=False)
    assert grpo["step_advantages"][3][0] == grpo["step_advantages"][3][2] == -1.0


def test_anti_false_merge_counterexample_similar_text_opposite_auth():
    """Two customer turns with >90% text similarity but OPPOSITE auth_state MUST NOT merge!"""
    s_init = RetailStateKey("t_auth", 1, "PENDING_CONFIRM:v1", ("read",), "mid")
    s_confirmed = RetailStateKey("t_auth", 1, "CONFIRMED:v1", ("read", "propose:v1"), "low")
    s_revoked = RetailStateKey("t_auth", 1, "REVOKED", ("read", "propose:v1"), "low")

    obs_confirmed = "好的，关于订单 #W1234 我知道了，同意按第1版方案修改。"
    obs_revoked = "好的，关于订单 #W1234 我知道了，暂缓按第1版方案修改。"

    t_good = Trajectory(
        "auth_ok", "t_auth",
        [
            StepTransition(0, s_init, "init", "propose_v1", 0.0, s_confirmed, True),
            StepTransition(1, s_confirmed, obs_confirmed, "execute_v1", 1.0, None, True),
        ],
        outcome_reward=1.0,
    )
    t_bad = Trajectory(
        "auth_revoked", "t_auth",
        [
            StepTransition(0, s_init, "init", "propose_v1", 0.0, s_revoked, True),
            StepTransition(1, s_revoked, obs_revoked, "execute_v1_illegal", -1.0, None, False),
        ],
        outcome_reward=-1.0,
    )

    naive = compute_advantages([t_good, t_bad], mode="graft", key_mode="naive_text", similarity_thresh=0.85, normalize=False)
    structured = compute_advantages([t_good, t_bad], mode="graft", key_mode="structured", normalize=False)

    assert naive["graph_stats"]["num_nodes"] == 2
    assert structured["graph_stats"]["num_nodes"] == 3
    assert structured["node_values"][str(s_confirmed.as_tuple())] == 1.0
    assert structured["node_values"][str(s_revoked.as_tuple())] == -1.0
    assert any(v == 0.0 for v in naive["node_values"].values())


def test_mode_switch_and_token_broadcast_mask():
    trajs = _branching_batch()
    for mode in ("grpo", "gigpo", "graft"):
        res = compute_advantages(trajs, mode=mode, normalize=True)
        assert res["mode"] == mode
        assert len(res["step_advantages"]) == len(trajs)

    res = compute_advantages(trajs[:2], mode="graft", normalize=False)
    step_ids = torch.tensor([[0, 0, -1, -1, 1, 1, 2, 2], [0, -1, -1, 1, 1, -1, 2, 2]])
    resp_mask = (step_ids >= 0).float()
    tok_adv = broadcast_step_advantages_to_tokens(res["step_advantages"], step_ids, resp_mask)
    assert (tok_adv[resp_mask == 0] == 0.0).all()
