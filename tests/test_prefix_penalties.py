"""用可交换读取和可恢复的重复读取分别构造合法动作得负分的反例。"""

import importlib
import json
from pathlib import Path

import pytest

from verieval_rl.adapters.ecom_sop.horizon import Episode, cases


@pytest.mark.parametrize("tier,expected", [(0, "detour"), (1, "legal_alternative")])
def test_correct_prefix_can_lose_to_another_path(tier, expected, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    inspect_group = importlib.import_module("audit_prefix_penalties").inspect_group
    replay = importlib.import_module("ablate_sop_credit").replay
    case = cases("train")[tier]
    rows = []
    for win in (False, True):
        env = Episode(case)
        choices = []
        while not env.done:
            a = env.teacher()
            if not win and "stop" in env.menu():
                a = env.menu().index("stop")
            elif win and not tier and len(choices) == 1:
                a = env.menu().index("login")
            elif win and tier and len(choices) == 2:
                a = env.correct()[-1]
            elif not win and tier and len(choices) == 3:
                # 两条最短查询路径如果立即汇合，业务键会消除分差。
                a = env.menu().index("cancel")
            choices.append(a)
            env.step(a)
        rows.append(json.loads(json.dumps(dict(env.result(), choices=choices))))
    events = list(inspect_group(rows, [replay(case, r) for r in rows], {case.id: case}))
    assert [e["category"] for e in events if e["category"] != "nonnegative"] == [expected]


def test_confluence_can_reverse_observed_success_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    inspect_group = importlib.import_module("audit_prefix_penalties").inspect_group
    replay = importlib.import_module("ablate_sop_credit").replay
    case = cases("train")[0]
    write = "cancel" if case.initial == "Processing" else "return"
    rows = []
    for suffix in (["order", "stop"], ["order", "order", write], ["login", "order", "stop"]):
        env, choices = Episode(case), []
        for name in ["login", *suffix]:
            choices.append(env.menu().index(name))
            env.step(choices[-1])
        rows.append(json.loads(json.dumps(dict(env.result(), choices=choices))))
    events = inspect_group(rows, [replay(case, r) for r in rows], {case.id: case})
    event = next(e for e in events if e.get("turn") == 2)
    assert event["observed_successes_and_visits"] == {"login": [0, 1], "order": [1, 2]}
    assert event["successor_value"] == {"login": .5, "order": .25}
    assert event["empirical_reversal"] and event["chosen"] == "order"
