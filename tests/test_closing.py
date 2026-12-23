"""中链环境、完整图、KL 参考和实际裁剪。测试不用盲测订单。"""
from dataclasses import replace

import pytest
import torch

from verieval_rl.adapters.ecom_sop.closing import Checkout, orders
from verieval_rl.rl.closing import (GAMMA, LAM, clone, graph, objective, reference_scores)


def take(e, name):
    e.step(e.menu().index(name))


def test_swapped_checks_and_consent():
    for c in orders("dev"):
        a, b = Checkout(c), Checkout(c)
        for e, seq in ((a, ["shipping", "eligibility"]), (b, ["eligibility", "shipping"])):
            for name in ["login", "order"] + seq:
                take(e, name)
        assert a.state() == b.state() and a.prompt() == b.prompt()
        while not a.done:
            a.step(a.teacher())
        assert len(a.history) == c.minimum and a.result()["pass"]
        expected = ("stop" if c.kind == "withdrawal" or
                    (c.kind == "partial" and c.initial == "Processing") else
                    "cancel" if c.initial == "Processing" else "return")
        assert a.history[-1][0] == expected
        if expected == "stop":
            while b._stage() != "decision":
                b.step(b.teacher())
            take(b, "cancel")
            assert b.error == "unauthorized" and not b.mutation


def test_disallow_false_merge():
    c = orders("dev")[0]
    a = Checkout(replace(c, kind="approval", minimum=7))
    b = Checkout(replace(c, kind="withdrawal", minimum=7))
    for _ in range(6):
        assert a.prompt() == b.prompt()
        a.step(a.teacher())
        b.step(b.teacher())
    assert a.state() != b.state() and a.prompt() != b.prompt()
    assert a.teacher() != b.teacher()
    b.consent = a.consent
    assert a.state() == b.state()
    b.version += 1
    assert a.state() != b.state()


def test_lambda_changes_normalized_advantage():
    # 两子节点成功动作各有一种，频数 3:1 与 1:3。动作等权使首边 TD=0。
    keys = [["root", "left"]]*4 + [["root", "right"]]*4
    rewards = [1, 1, 1, 0, 1, 0, 0, 0]
    actions = [[i//4, r] for i, r in enumerate(rewards)]
    z0, raw0 = graph(keys, actions, rewards, 0.)
    z, raw = graph(keys, actions, rewards)
    assert LAM == .8 and GAMMA == .99
    assert abs(raw0[0, 0]) < 1e-14 and abs(z0[0][0]) < 1e-9
    assert raw[0, 0] == pytest.approx(.25 * .99**2 * .8)
    assert raw[4, 0] == pytest.approx(-raw[0, 0])
    assert z[0][0] > .9 and z[4][0] < -.9


def test_entire_reachable_graph_not_sample_length():
    keys = [["a", "b"]]*2 + [["a", "b", "c"]]*6
    actions = [[0, 0]]*2 + [[0, 1, 1]]*5 + [[0, 1, 0]]
    _, raw = graph(keys, actions, [0]*2 + [1]*5 + [0])
    assert raw[0, 0] == raw[7, 0] and abs(raw[0, 0]) > .01
    with pytest.raises(ValueError):
        graph(keys[:-1], actions[:-1], [1]*7)


def test_kl_reference_survives_updates_and_clip():
    class Tiny:
        params = {"adapter": torch.tensor([1., 2., 3., 4.], requires_grad=True)}

        def scores(self, xs, temp):
            return (self.params["adapter"]/temp).log_softmax(0).expand(len(xs), -1)

    p = Tiny()
    frozen = clone(p.params)
    with torch.no_grad():
        p.params["adapter"][0] += 3
    ref = reference_scores(p, frozen, [(1,)], 1., 1)
    now = p.scores([[1]], 1.)
    assert not ref.requires_grad and not torch.allclose(now, ref)
    assert torch.allclose(ref[0], frozen["adapter"].log_softmax(0))
    assert p.params["adapter"][0] == 4
    # 人为设定两个动作各越过裁剪边界，梯度只应来自参考 KL。
    old = now[0, :2].detach() - torch.tensor([1.02, .98]).log()
    loss, kl, n = objective(now, ref, [0, 0], [0, 1], old, torch.tensor([1., -1.]),
                            torch.tensor([.5, .5]))
    exact = (now.exp()*(now-ref)).sum()
    assert n == 2 and kl == pytest.approx(float(exact.detach()))
    assert float(loss.detach()) == pytest.approx(-.01+.01*kl, abs=1e-6)
    grad = torch.autograd.grad(loss, now, retain_graph=True)[0]
    assert torch.allclose(grad, torch.autograd.grad(.01*exact, now)[0])
