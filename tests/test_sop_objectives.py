"""受限工具决策的优势估计与梯度检查，无需模型或 GPU。"""

import math

import pytest
import torch

from verieval_rl.rl.sop_objectives import _future_gae, advantages, policy_loss


@pytest.mark.parametrize("mode", ["grpo", "graft"])
def test_task_separation_padding_and_constant_rewards(mode):
    # 两道题恰好有相同的状态名，后者全对，不能被前者的失败改变。
    keys = [["a"], ["a"], ["a"], ["a"], [], ["b"]]
    result = advantages(mode, keys, [0, 1, 1, 1, -1, 1], ["p", "p", "q", "q", "q", "z"])
    assert result[0] == pytest.approx([-1])
    assert result[1] == pytest.approx([1])
    assert result[2:] == [[0], [0], [], [0]]
    assert advantages(mode, [], [], []) == []


def test_failed_path_can_have_a_good_intercept():
    paths = [["在途", "拦截"], ["在途", "拦截"], ["在途"]]
    args = paths, [1, -1, -1], ["同题"] * 3
    grpo = advantages("grpo", *args)
    assert grpo[1] == pytest.approx([-math.sqrt(0.5)] * 2)
    for lam in (0, 0.95, 1):
        graft = advantages("graft", *args, lam=lam)
        assert graft[0] == pytest.approx([math.sqrt(0.5), 1])
        assert graft[1] == pytest.approx([math.sqrt(0.5), -1])
        assert graft[2] == pytest.approx([-math.sqrt(2)])


def test_shared_read_stays_neutral_across_different_continuations():
    paths = [["read", "decide", "held"], ["read", "decide", "held"], ["read", "decide"]]
    result = advantages("graft", paths, [1, -1, -1], ["x"] * 3)
    assert [row[0] for row in result] == [0, 0, 0]
    # 同奖励时折扣带来时长偏好，短路径优势较大。
    short, long = advantages("graft", [["a"], ["a", "b"]], [1, 1], ["x", "x"], gamma=0.5)
    assert short == pytest.approx([1])
    assert long == pytest.approx([-1, 0])


def test_multihop_mean_counts_raw_edges_and_deduplicates_reachable_nodes():
    # 用非零和残差单独检验式 (10)，防止精确 Bellman 解掩盖遗漏的多跳项。
    outgoing = {"a": [0, 1, 2], "b": [3], "c": [4], "d": [5, 6]}
    target = ["b", "b", "c", "d", "d", None, None]
    residual = [1, 2, 3, 4, 6, 7, 11]
    assert _future_gae("a", 3, outgoing, target, residual, 0.5) == pytest.approx(3.375)
    assert _future_gae("a", 1, outgoing, target, residual, 0.5) == pytest.approx(1)


def test_invalid_inputs_do_not_silently_change_the_batch():
    with pytest.raises(ValueError, match="有环"):
        advantages("graft", [["a", "a"]], [1], ["x"])
    with pytest.raises(ValueError):
        advantages("grpo", [["a"]], [], ["x"])
    with pytest.raises(ValueError):
        advantages("grpo", [["a"]], [float("nan")], ["x"])
    with pytest.raises(ValueError):
        advantages("graft", [], [], [], lam=2)
    with pytest.raises(ValueError):
        advantages("other", [], [], [])


def test_clip_sign_and_detached_targets():
    old = torch.full((1, 4), -2.0, requires_grad=True)
    new = (old.detach() + torch.tensor([[1.4, 0.6, 0.6, 1.4]]).log()).requires_grad_()
    adv = torch.tensor([[1.0, -1.0, 1.0, -1.0]], requires_grad=True)
    loss = policy_loss(new, old, adv, torch.ones_like(new))
    loss.backward()
    assert loss.item() == pytest.approx(0.1, abs=1e-6)
    assert new.grad[0].tolist() == pytest.approx([0, 0, -0.15, 0.35])
    assert old.grad is None and adv.grad is None


def test_padding_has_zero_gradient_and_trajectories_have_equal_weight():
    invalid = -math.inf
    new = torch.tensor([[-1, invalid], [-1, -1], [invalid, invalid]], requires_grad=True)
    mask = torch.tensor([[1, 0], [1, 1], [0, 0]], dtype=torch.bool)
    adv = torch.tensor([[2, math.nan], [1, 1], [math.nan, math.nan]])
    loss = policy_loss(new, new.detach(), adv, mask)
    loss.backward()
    assert loss.item() == pytest.approx(-1.5)
    torch.testing.assert_close(new.grad, torch.tensor([[-1.0, 0], [-0.25, -0.25], [0, 0]]))
    assert policy_loss(new, new, adv, torch.zeros_like(mask)).item() == 0
    with pytest.raises(ValueError):
        policy_loss(new, new, adv, mask[:, :1])
