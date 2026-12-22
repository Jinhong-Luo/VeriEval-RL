"""机制、监督对齐、独立分区与统计分母。"""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from p0_menu import blind
from p1_results import decode, fixed, interval, orders, weights
from p1_train import KINDS, cases
from verieval_rl.adapters.ecom_sop.recovery import RecoveryEpisode
from verieval_rl.rl.asymmetric import estimates


def test_shared_prefix_and_branch():
    result = estimates([["start","end"]]*2, [[2,0],[2,3]], ["a"]*2, [1,0])
    assert result["grpo"][1][0] < 0
    assert result["graph"][0][0] == 0
    assert result["restore"][0][0] == result["grpo"][0][0] > 0
    assert result["restore"][1] == result["graph"][1]
    assert result["asym"][1][0] == 0
    assert result["asym"][1][1] == result["graph"][1][1] < 0
    assert result["asym"][0] == result["restore"][0]


def test_no_successful_witness_same_state_different_action():
    a = estimates([["x","y"]]*2, [[0,3],[1,2]], ["r"]*2, [1,0])
    assert a["graph"][1][0] == a["restore"][1][0] == 0
    assert a["asym"][1][0] == a["grpo"][1][0] < 0


def test_no_cross_task_witness():
    keys = [["x","y"]]*3
    a = estimates(keys, [[0,3],[1,2],[1,2]], ["a","a","b"], [1,0,1])
    assert a["asym"][1][0] < 0
    assert a["asym"][2] == [0,0]


@pytest.mark.parametrize("y", [0,1])
def test_homogeneous(y):
    a = estimates([["x"],["x"]], [[0],[1]], ["a","a"], [y,y])
    assert all(v == [[0],[0]] for v in a.values())


def test_invalid_input():
    with pytest.raises(ValueError):
        estimates([["x"]], [[]], ["a"], [0])
    with pytest.raises(ValueError):
        estimates([["x"]], [[1]], ["a"], [-1])


def test_coverage_and_disjointness():
    past = sum((cases(k) for k in ("sft","train","dev","test")), []) + blind()
    for part, n in [("dev",24), ("blind",96)]:
        new = orders(part)
        assert new == orders(part)
        for key in ("order","user","id","request"):
            assert not set(getattr(c,key) for c in new) & set(getattr(c,key) for c in past)
        assert len(set(c.order for c in new)) == len(set(c.user for c in new)) == n
        assert Counter(c.kind for c in new) == {k:n//6 for k in KINDS}
        for k in KINDS:
            for col in range(4):
                assert Counter(c.permutation[col] for c in new if c.kind == k) == dict.fromkeys(range(4), n//24)
        past += new


def test_all_orders_solvable_and_fixed_probe():
    for c in orders("dev")+orders("blind"):
        env = RecoveryEpisode(c)
        code = ""
        while not env.done:
            a = env.teacher()
            code += str(a)
            env.step(a)
        probe = fixed(c)
        assert c.limit == 12 and 8 <= len(code) == c.length <= 10
        assert len(probe.history) == len(code)-1 and int(code[-1]) == probe.teacher()
        assert decode(c, code)["success"] == 1
        with pytest.raises(ValueError):
            decode(c, code[:-1])


def test_timeout_and_attempt():
    c = orders("dev")[0]
    env = RecoveryEpisode(c)
    a = str(env.menu().index("login"))
    result = decode(c, a*c.limit)
    assert result["timeout"] == 1 and result["repeats"] == c.limit-1
    result = decode(c, str(env.menu().index("cancel")))
    assert result["rejected_write"] == result["premature"] == 1


def test_cross_bootstrap():
    v = np.array([[int(c.kind=="approval") for c in orders("blind")]]*5)
    w = weights(250)
    r = interval(v,w,True)
    assert r["pp"] == 16.6667 and r["ci95"] == [16.6667]*2
    assert r["seed_net"] == [16]*5 and r["wins"] == 5
    assert interval(-v,w)["ci95"] == [-16.6667]*2
