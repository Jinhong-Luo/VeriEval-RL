"""冻结策略探测的分母、配对、观测与重放保护。"""

import json
import math
import runpy
from collections import Counter
from pathlib import Path

import pytest

from verieval_rl.adapters.ecom_sop.dataset import load_sopbench_online_market_slice
from verieval_rl.adapters.ecom_sop.rollouts import TOOLS, Episode, cases

probe = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "probe_sop_policy.py"))
login, query, cancel, return_order = TOOLS


@pytest.fixture(scope="module")
def batch():
    return cases(load_sopbench_online_market_slice(100)[0], "test", 24, 20261221)


def replay(case, *actions):
    ep = Episode(case)
    for name in actions:
        ep.step(case.menu.index(name))
    return json.loads(json.dumps(ep.result()))


def test_read_gain_censoring_and_early_write(batch):
    case = batch[0]
    rows = [probe["audit_episode"](case, replay(case, *actions)) for actions in (
        (login, query, cancel), (login, query, return_order), (login, query, query),
        (login, login, query), (query,), (cancel,),
    )]
    stats = probe["summarize"](rows)
    assert stats["ready"] == 3 and stats["attempt_when_ready"] == 2/3
    assert stats["censored"] == 1 and stats["delay_observed_only"] == 0
    assert stats["timeouts"] == 2 and stats["any_premature_write_count"] == 1
    assert stats["kinds"] == {"new_login": 4, "new_query": 4, "repeat_login": 1, "repeat_query": 1,
                              "invalid_read": 1, "correct_write": 1, "wrong_tool": 1, "premature_target": 1}
    assert stats["useful_per_step"] == 9/14
    assert probe["summarize"](rows[-1:])["success_when_ready"] is None
    forged = replay(case, login, query, query)
    forged["pass"] = True
    with pytest.raises(ValueError, match="判分不一致"):
        probe["audit_episode"](case, forged)


def test_fixed_prefix_visibility_and_menu_control(batch):
    fixed = list(probe["probes"](batch))
    assert Counter(row[0] for row in fixed) == dict.fromkeys(
        ["need_login", "need_query", "ready", "authorized", "revoked", "conflict"], 48)
    for i in range(0, 144, 6):
        assert fixed[i][-1] == fixed[i+3][-1]
        assert fixed[i+1][-1] == fixed[i+4][-1]
        assert fixed[i+2][-1] != fixed[i+5][-1]
    for i in range(144, len(fixed), 3):
        auth, revoked, conflict = fixed[i:i+3]
        assert auth[2] == revoked[2] == conflict[2]
        assert auth[-1].replace("granted", "revoked") == revoked[-1]
        assert auth[-1].replace("agree: yes", "agree: no") == conflict[-1]
    for state in {r[0] for r in fixed}:
        menus = [r[2] for r in fixed if r[0] == state]
        assert len(set(menus)) == 24
        for tool in menus[0]:
            assert set(Counter(m.index(tool) for m in menus).values()) == {12}
    stats = probe["score"](fixed[-1], [math.log(0.25)] * 4)
    assert stats["entropy_nats"] == pytest.approx(math.log(4))
    assert stats["p_read"] == 0.25 and stats["p_write"] == 0.5
    scores = [dict(probe["score"](r, [math.log(0.25)] * 4), seed=seed)
              for seed in probe["SEEDS"] for r in fixed]
    detail = probe["stratify_ready"](fixed, dict.fromkeys(probe["ARMS"], scores))
    assert detail["Delivered"]["grpo"]["positions"] == 72
    assert detail["Processing"]["graft_minus_grpo"]["p_read"]["delta"] == 0


def test_bootstrap_clusters_repeated_seeds():
    a = [{"pair": i, "seed": seed, "value": 0} for i in (1, 2) for seed in range(3)]
    b = [{**x, "value": x["pair"] == 1} for x in a]
    assert probe["paired"](a, b, "value") == {"delta": 0.5, "pairs": 2, "ci95": [0.0, 1.0]}
    with pytest.raises(ValueError, match="配对错位"):
        probe["paired"](a, b[::-1], "value")
