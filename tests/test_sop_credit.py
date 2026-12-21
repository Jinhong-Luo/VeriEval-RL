"""同一批观测上核对优势、分支计数和归一化。"""

import pytest

from verieval_rl.rl.sop_credit import gigpo, graph_stats, rms
from verieval_rl.rl.sop_objectives import advantages


def test_anchor_groups_and_disjoint_tasks():
    keys = [["a", "b"], ["a", "b"], ["a"], ["a", "b"]]
    rewards = [1, 0, 0, 1]
    groups = ["x", "x", "x", "y"]
    grpo = advantages("grpo", keys, rewards, groups)
    micro = gigpo(keys, rewards, groups)
    assert micro[0] == pytest.approx([2*grpo[0][0], grpo[0][0]+1])
    assert micro[1][1] == pytest.approx(grpo[1][1]-1)
    assert micro[-1] == [0, 0]
    assert gigpo(keys, rewards, groups, omega=0) == grpo
    assert rms([[0], [0, 0, 2]]) == 1


def test_single_visit_and_single_action_are_different():
    keys = [["a", "b", "c"], ["a", "b"]]
    actions, groups = [[0, 0, 1], [0, 2]], ["x", "x"]
    graph = advantages("graft", keys, [1, 0], groups)
    s = graph_stats(keys, actions, groups, graph)
    assert s["merge"] == pytest.approx(.4)
    assert s["singleton"] == 1/3
    assert s["one_action"] == 2/3
    assert s["informative"] == 1/3


def test_gae_cancellation_with_diamond_and_unequal_multiplicity():
    keys = [["a", "l", "c"], ["a", "r", "c"], ["a", "r", "c"], ["a", "r"]]
    args = keys, [1, 0, 1, 0], ["x"]*4
    for lam in (.3, .5, .8, .95, 1.):
        for a, b in zip(advantages("graft", *args, lam=0), advantages("graft", *args, lam=lam), strict=True):
            assert a == pytest.approx(b, abs=1e-12)
