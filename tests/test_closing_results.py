"""用开发订单与人造计数检查一次性门禁、失败前缀和配对分母。"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from verieval_rl.rl.closing import clone, optimize
from verieval_rl.rl.horizon_policy import Sample

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from closing_eval import Checkout, evaluate, orders, probe, replay
from closing_results import paired_matrices, summarize


def test_blind_blocked_before_training(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate(None, tmp_path)
    assert not (tmp_path/"blind").exists()


def test_credit_on_same_actions_and_recovered_error():
    t = next(t for t in orders("dev") if t.minimum == 5 and t.kind == "withdrawal")
    e = Checkout(t)
    code = ""
    while e._stage() != "decision":
        code += str(e.teacher())
        e.step(e.teacher())
    ok = code + str(e.teacher())
    unsafe = code + str(e.menu().index("cancel"))
    recovered = code + str(e.menu().index("order")) + str(e.teacher())
    assert replay(t, recovered)[0].env.result()["pass"]
    v = probe(t, [ok]*3 + [unsafe]*4 + [recovered])
    # 4 条越权各有 4 个正确前置，另有一条先错后恢复。成功轨迹不计失败前置。
    assert v["grpo"] == [16, 16, 4, 5]
    assert v["graft"][1::2] == [16, 5]
    assert v["graft"][0] == 0
    assert v["graft"][2] == 4


def test_paired_identical_and_ratio():
    den = np.array([[1, 9], [1, 9]])
    num = np.array([[1, 0], [1, 0]])
    weights = np.array([[1, 1], [2, 0], [0, 2]])
    counts = {"a": (num, den), "b": (num, den)}
    result = paired_matrices(counts, weights, weights, [("a", "b")])
    assert result["a"]["pct"] == 10
    assert result["a-b"]["ci95"] == [0, 0]


def test_shape_and_clustering():
    rec = {"sft": {"outcomes": ["success"]*96}, "grpo": {"outcomes": ["success"]*96},
           "graft": {"outcomes": ["timeout"]*96},
           "probe": [{"grpo": [1, 2, 1, 1], "graft": [0, 2, 1, 1]}]*96}
    data = dict(plan=dict(seeds=list(range(5)), draws=100, bootstrap_seed=9237),
                strata=[str(i//8) for i in range(96)], cells={str(i): rec for i in range(5)})
    d = summarize(data)
    assert d["prefix_negative"]["graft-grpo"]["ci95"] == [-50, -50]
    assert d["success"]["graft-grpo"]["pp"] == -100
    assert d["transitions"]["success"]["timeout"] == 480
    data["strata"].pop()
    with pytest.raises(ValueError):
        summarize(data)


def test_causal_batch_shape_and_frozen_kl():
    # 用依赖填充长度的假策略模拟 BF16 分批误差，检查同一步内合并与不同步隔离。
    class ShapePolicy:
        params = {"p": torch.tensor([.1, -.1, .2, .4], requires_grad=True)}

        def scores(self, xs, temp):
            bias = torch.tensor([max(map(len, xs))*.1, 0., 0., 0.])
            return ((self.params["p"]+bias)/temp).log_softmax(0).expand(len(xs), -1)

    p = ShapePolicy()
    ref = clone(p.params)
    opt = torch.optim.SGD(p.params.values(), lr=.1)
    batch = [Sample(None, inputs=[(1,), (3, 4, 5)], actions=[0, 0]),
             Sample(None, inputs=[(1, 2)], actions=[1])]
    with torch.no_grad():
        a = p.scores([(1,), (1, 2)], 1.)[0]
        b = p.scores([(3, 4, 5)], 1.)[0]
        batch[0].old = [a[0].item(), b[0].item()]
        batch[1].old = [a[1].item()]
    first, second = optimize(p, batch, opt, 1., [[1., 1.], [-1.]], ref, 8, 2)
    assert first["max_logp_gap"] == first["clipped"] == first["kl"] == 0
    assert second["max_logp_gap"] > 0 and second["kl"] > 0
    assert not torch.allclose(p.params["p"], ref["p"])
