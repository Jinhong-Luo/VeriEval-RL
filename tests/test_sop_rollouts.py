"""端到端验证成对场景的可见信息、工具执行与受限策略损失。"""

from itertools import product

import pytest
import torch

from verieval_rl.adapters.ecom_sop.dataset import load_sopbench_online_market_slice
from verieval_rl.adapters.ecom_sop.rollouts import TOOLS, Episode, cases, split_hash
from verieval_rl.rl.sop_lora import Policy, metrics, train_batch


@pytest.fixture(scope="module")
def pool():
    return load_sopbench_online_market_slice(100)[0]


def test_counterfactual_visibility_and_splits(pool):
    a, b = cases(pool, "test", 1, 41)
    first, second = Episode(a), Episode(b)
    assert first.prompt() == second.prompt()
    assert a.spec.task_id not in first.prompt()
    assert a.spec.password not in first.prompt()
    for tool in TOOLS[:2]:
        assert first.prompt() == second.prompt()
        first.step(a.menu.index(tool))
        second.step(b.menu.index(tool))
    assert first.prompt() != second.prompt()
    assert first.history[-1][1] == "Processing"
    assert second.history[-1][1] == "Delivered"
    assert set(first.keys).isdisjoint(second.keys)
    splits = [cases(pool, split, 24, 41) for split in ("sft", "rl", "test")]
    assert len({c.spec.goal_args["order_id"] for split in splits for c in split}) == 72
    assert len({c.menu for c in splits[2]}) == 24
    menus = {c.menu for c in splits[0] + splits[1]}
    assert len(menus) == 16
    assert sum(c.menu not in menus for c in splits[2]) == 16
    assert split_hash(splits[2]) == split_hash(cases(pool, "test", 24, 42))
    assert split_hash(splits[2]) == split_hash(cases(pool, "test", 24, 41))


def test_only_one_legal_path_per_status(pool):
    for case in cases(pool, "test", 1, 41):
        passed = []
        for actions in product(range(4), repeat=3):
            ep = Episode(case)
            for a in actions:
                ep.step(a)
                if ep.done:
                    break
            if ep.result()["pass"]:
                passed.append([case.menu[i] for i in ep.actions])
            with pytest.raises(ValueError):
                ep.step(0)
        assert passed == [[*TOOLS[:2], case.spec.user_goal]]


class TinyPolicy(Policy):
    def __init__(self):
        self.params = {"w": torch.nn.Parameter(torch.zeros(3, 4))}

    def encode(self, prompt):
        return [prompt.count(" -> ")]

    def scores(self, examples, temperature):
        return (self.params["w"][[x[0] for x in examples]] / temperature).log_softmax(-1)


@pytest.mark.parametrize("mode", ["grpo", "graft"])
def test_on_policy_update_with_a_small_cpu_policy(pool, mode):
    policy = TinyPolicy()
    a, b = cases(pool, "rl", 1, 41)
    optimizer = torch.optim.AdamW(policy.params.values(), lr=0.01)
    teacher = policy.collect([a, b], teacher=True)
    assert metrics([e.result() for e in teacher])["paired_passes"] == 1
    stats, rows = train_batch(policy, [a] * 128, mode, torch.Generator().manual_seed(111),
                              optimizer, 1.2)
    assert 0 < stats["reward"] < 1 and len(stats["updates"]) == 2
    assert torch.isfinite(policy.params["w"]).all() and policy.params["w"].norm() > 0
    assert all(len(r["actions"]) == len(r["logp"]) == len(r["advantages"]) for r in rows)
