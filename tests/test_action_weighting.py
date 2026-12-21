"""同一父节点下两个分支，子节点动作频率分别为 3:1 和 1:3。"""

import runpy
from pathlib import Path

import pytest

script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" /
                            "check_action_weighting.py"))
contrast = script["contrast"]


def branch(side, wins, n=4):
    return [{"task": "x", "actions": [(side, "ok"), ("win" if i < wins else "lose", "")],
             "pass": i < wins} for i in range(n)]


def test_unequal_counts_leave_tail_only_with_mismatched_weights():
    # 父节点的两个动作在按动作等权时同值，后续实例均值则分别为 ±1/4。
    out = contrast(branch("left", 3) + branch("right", 1), [0, .5, 1])
    assert out["edge_level", 1] == out["edge_level", 0]
    assert out["edge_level", 0][0][::2] == [.25]*4 + [-.25]*4
    assert out["action_level", 0][1][::2] == [0.]*8
    assert out["action_level", .5][0][::2] == [.125]*4 + [-.125]*4
    assert out["action_level", 1][1][::2] == pytest.approx([1.]*4 + [-1.]*4)


def test_tail_can_disappear_after_node_normalization():
    out = contrast(branch("only", 3), [0, 1])
    assert out["action_level", 1][0][::2] == [.25]*4
    assert out["action_level", 1][1][::2] == [0.]*4


def test_balanced_counts_and_disjoint_tasks():
    other = dict(branch("left", 0, n=1)[0], task="other")
    out = contrast(branch("left", 2) + [other], [0, 1])
    assert out["action_level", 1] == out["edge_level", 0]
    assert out["edge_level", 0][1][-2:] == [0., 0.]


def test_realized_horizon_can_split_identical_edges():
    rows = branch("next", 3) + [{"task": "x", "actions": [("stop", "end")], "pass": False}]
    for row in rows:
        row["actions"].insert(0, ("read", "ok"))
    raw, z = contrast(rows, [1])["action_level", 1]
    # 同一首边，提前终止的轨迹仅纳入一层残差。完整图能看到第二层的 1/4。
    assert raw[0] == pytest.approx(.4)
    assert raw[-2] == pytest.approx(.15)
    assert script["inconsistent"](rows, z) == 5
    raw, z = contrast(rows, [1], full_graph=True)["action_level", 1]
    assert raw[0] == raw[-2]
    assert z[0] == z[-2] == 0
    assert script["inconsistent"](rows, z) == 0
