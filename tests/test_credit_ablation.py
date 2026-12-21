"""可交换读取、错误恢复、空分母和跨题批次缩放。"""

import json
import runpy
from pathlib import Path

import pytest

from verieval_rl.adapters.ecom_sop.horizon import Episode, cases
from verieval_rl.adapters.ecom_sop.rollouts import TOOLS
from verieval_rl.rl.sop_mix import credit
from verieval_rl.rl.sop_objectives import advantages

script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "ablate_sop_credit.py"))


def rollout(case, reverse=False, wrong=False, retry=False):
    env, choices = Episode(case), []
    while not env.done:
        if retry and len(choices) == 1:
            a = env.menu().index("login")
        elif wrong and env.menu()[env.teacher()] in ("return", "cancel"):
            a = env.menu().index("stop")
        else:
            a = env.correct()[-1 if reverse else 0]
        choices.append(a)
        env.step(a)
    return json.loads(json.dumps(dict(env.result(), choices=choices)))


def score(tasks, rows):
    samples = [script["replay"](c, r) for c, r in zip(tasks, rows, strict=True)]
    ref = advantages("grpo", [s[0]["prefix"] for s in samples],
                     [r["pass"] for r in rows], [c.id for c in tasks])
    for row, adv in zip(rows, ref, strict=True):
        row["advantages"] = adv
    return script["summarize"](script["grouped"](rows, samples, "grpo"))


def test_diamond_changes_credit_without_state_conflict():
    case = cases("train")[1]
    report = score([case]*2, [rollout(case), rollout(case, reverse=True, wrong=True)])
    assert report["steps"] == 10
    for mode in ("business", "hybrid"):
        g = report["graphs"][mode]
        assert (g["joins"], g["joined_steps"], g["conflicts"]) == (1, 2, 0)
        assert g["changed_vs_prefix"] == 4
    assert report["graphs"]["prefix"]["joins"] == 0
    assert report["modes"]["grpo"]["failed_prefix_neg"] == 4
    assert report["modes"]["graft"]["failed_prefix_neg"] == 0
    assert report["modes"]["graft"]["first_error_neg_rate"] == 1
    assert case.order not in json.dumps(report, allow_nan=False)


def test_first_error_stops_prefix_even_if_later_recovered():
    case = cases("train")[0]
    report = score([case]*2, [rollout(case), rollout(case, retry=True)])
    for counts in report["modes"].values():
        assert counts["success_prefix"] == 3
        assert counts["first_error"] == 1
        assert counts["failed_prefix_neg_rate"] is None
        assert counts["active"] == 0


def test_no_rms_and_balanced_modes_use_the_same_full_batch():
    paths = [["x", "y"], ["x", "y"], ["z"], ["z"]]
    inputs = dict(actions=[[1, 1], [1, 0], [0], [1]], tasks=[0, 0, 1, 1], rewards=[1, 0, 0, 1])
    modes, _ = script["estimate"]({"business": paths}, **inputs)
    ref, _ = credit("adaptive", paths, inputs["actions"], inputs["tasks"], inputs["rewards"])
    assert modes["adaptive"] == ref
    assert modes["adaptive"][0][1] > modes["no_rms"][0][1]
    assert modes["graft"][0][0] == 0
    assert modes["fixed75"][0][0] == pytest.approx(.25)


def test_historical_labels_and_replay_guard():
    row = {"task": "x", "actions": [(TOOLS[0], "ok"), (TOOLS[0], "ok"), (TOOLS[1], "ok")],
           "pass": False, "advantages": [0, 1, 0]}
    sample = script["historical"](row)
    assert sample[2] == ["failed_prefix", "first_error", ""]
    with pytest.raises(ValueError, match="原训练优势"):
        list(script["grouped"]([row], [sample], "grpo"))
