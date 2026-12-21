"""验证混合边界条件和合并输入后的逐轨迹梯度。"""

import pytest
import torch

from verieval_rl.rl.horizon_policy import Sample, update
from verieval_rl.rl.sop_mix import credit
from verieval_rl.rl.sop_objectives import policy_loss


def test_adaptive_falls_back_on_shared_prefix():
    args = [["a", "b"], ["a", "b"]], [[0, 1], [0, 0]], ["x"]*2, [1, 0]
    w, meta = credit("adaptive", *args)
    assert meta["alpha"] == pytest.approx(.25)
    assert meta["graph_scale"] == pytest.approx(2**.5)
    assert w[0] == pytest.approx([1, (1+2**.5)/2])
    assert credit("fixed50", *args)[0][0][0] == pytest.approx(.5)
    for mode in ("adaptive", "fixed25", "fixed50", "fixed75", "no_visits", "no_coverage"):
        assert credit(mode, *args[:-1], [0, 0])[0] == [[0, 0], [0, 0]]


def test_shared_input_gradient_matches_explicit_trajectory_loss():
    class Tiny:
        def scores(self, inputs, temperature):
            return torch.stack([p[x[0]] for x in inputs]).log_softmax(-1)

    p = torch.nn.Parameter(torch.tensor([[.1, .2], [.3, -.5]]))
    policy = Tiny()
    policy.params = {"p": p}
    a = Sample(None, [(0,), (1,)], [1, 0], [-.66, -.9])
    b = Sample(None, [(0,)], [0], [-.72])
    weights = [[.2, .1], [-.2]]
    expected = p.log_softmax(-1)
    now = torch.stack([expected[0, 1], expected[1, 0], expected[0, 0], expected[0, 1]]).view(2, 2)
    ref = policy_loss(now, torch.tensor([a.old, [b.old[0], 0.]]), torch.tensor([[.2, .1], [-.2, 0]]),
                      torch.tensor([[1, 1], [1, 0]]))
    grad, = torch.autograd.grad(ref, p)
    result = update(policy, [a, b], torch.optim.SGD([p], lr=0), weights=weights)
    torch.testing.assert_close(p.grad, grad)
    assert result["loss"] == pytest.approx(ref.item(), abs=1e-6)
    assert result["unique_inputs"] == 2
    assert result["clipped"] == pytest.approx(1/3)
