"""核验注错分母、可达性、自由执行与交叉配对。无需模型和 GPU。"""

import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    import forced_recovery as f


def test_single_injection_does_not_change_goal_or_reset_budget():
    tasks, specs = f.design()
    assert len(specs) == 80 and len(tasks) == 8
    for clean, injected in zip(specs[::2], specs[1::2], strict=True):
        assert clean["branch"] == "control" and injected == dict(clean, branch="injected")
        case = tasks[clean["task"]]
        a, b = f.start(case, clean), f.start(case, injected)
        assert a.history == b.history[:-1] and b.notice() == b.history[-1]
        assert a.correct() == b.correct() and len(a.correct()) == 1
        assert a.menu() == b.menu() and a.menu().index(clean["mistake"]) not in a.correct()
        left = case.limit - len(a.history)
        assert b.prompt().split("\n", 1)[1] == a.prompt().replace(f"left={left}.", f"left={left-1}.")
        for ep in a, b:
            while not ep.done:
                ep.step(ep.teacher())
            assert ep.result()["pass"]
    for stage in f.STAGES[:3]:
        orders = [tuple(s["prefix"][-2:]) for s in specs[::2] if s["stage"] == stage]
        assert sorted(orders.count(o) for o in set(orders)) == [4, 4]


def test_first_action_and_delayed_recovery_are_distinct():
    tasks, specs = f.design()
    spec = specs[1]
    case = tasks[spec["task"]]
    ep = f.start(case, spec)
    choices = [ep.menu().index(spec["prefix"][-1])]
    ep.step(choices[0])
    while not ep.done:
        choices.append(ep.teacher())
        ep.step(choices[-1])
    out = f.assess(case, spec, choices)
    assert out["next_same"] and not out["next_same_tool"]
    assert not out["next_progress"] and out["eventual_progress"] and out["passed"]


def test_greedy_suffix_is_not_repaired_by_teacher():
    class Stuck:
        def encode(self, text):
            return text

        def scores(self, texts, temperature):
            assert temperature == 1 and 1 <= len(texts) <= 20
            return np.eye(4)[["ABCD".index(t.splitlines()[-2].split(". authorize")[0][-1])
                              for t in texts]]

    tasks, specs = f.design()
    subset = [s for s in specs if s["stage"] == "authorize_without_plan"]
    with patch.object(f.RecoveryEpisode, "teacher", side_effect=AssertionError):
        rows = f.rollout(Stuck(), tasks, subset)
    assert len(rows) == 16
    for r in rows:
        assert r["metrics"]["next_same_tool"] and r["metrics"]["timeout"]
        assert not r["metrics"]["eventual_progress"] and not r["metrics"]["passed"]
        assert len(r["choices"]) == 12 - len(r["prefix"]) - int(r["branch"] == "injected")


def test_crossed_pairing_and_group_macro_denominators():
    data = np.zeros((2, 2, 5, 8, 5, len(f.METRICS)), dtype=np.int8)
    data[1, 1, :3, :, :, f.METRICS.index("passed")] = 1
    data[1, :, :, 0, :, f.METRICS.index("next_progress")] = 1
    weights = f.draw_weights(1000)
    np.testing.assert_allclose(weights.sum(1), 1)
    result = f.summarize(data, weights)
    assert result["all"]["counts"]["repair"]["injected"]["n"] == 200
    assert result["repeat_check"]["counts"]["repair"]["injected"]["passed"] == 120
    for stage in f.STAGES[:3]:
        assert result[stage]["counts"]["repair"]["injected"]["passed"] == 40
    assert result["all"]["paired"]["interaction"]["passed"]["delta"] == .6
    assert result["all"]["paired"]["interaction"]["next_progress"]["ci95"] == [0., 0.]
    np.testing.assert_allclose(result["equal_classes"]["paired"]["interaction"]["passed"]["ci95"],
                               [1/3, 1/3])
    bounds = result["all"]["paired"]["repair_minus_clean_injected"]["next_progress"]["ci95"]
    assert bounds[0] == 0 and bounds[1] >= .375
    data[0, 0, 0, 0, 0, 0] = -1
    with np.testing.assert_raises(ValueError):
        f.summarize(data, weights)


def test_reject_swapped_or_mismatched_training():
    frozen = {}
    for group in f.GROUPS:
        manifest = dict(recovery=group, base="base", seeds=f.SEEDS,
                        splits={"test": f.digest([asdict(c) for c in f.cases("test")])},
                        arms=dict.fromkeys(f.ARMS[1:]), params=dict(group=6), versions={},
                        supervised_actions=1441, supervision_sha256="same",
                        warm=dict(epochs=8, batch=4, lr=1e-4))
        frozen[group] = dict(manifest=manifest, model_json={})
    f.validate(frozen, "base", {})
    for key, value in (("params", {"group": 5}), ("recovery", "clean"), ("base", "other"),
                       ("supervised_actions", 1440), ("supervision_sha256", "different")):
        changed = deepcopy(frozen)
        changed["repair"]["manifest"][key] = value
        with np.testing.assert_raises(ValueError):
            f.validate(changed, "base", {})


def test_frozen_suffix_replay():
    tasks, specs = f.design()
    rows = []
    for spec in specs:
        case = tasks[spec["task"]]
        e = f.start(case, spec)
        choices = []
        while not e.done:
            choices.append(e.teacher())
            e.step(choices[-1])
        rows.append(dict(**spec, choices=choices, result=e.result(), metrics=f.assess(case, spec, choices)))
    f.check_rows(rows, tasks, specs)
    for key, v in (("metrics", {}), ("result", {}), ("choices", []), ("branch", "unknown")):
        with np.testing.assert_raises(ValueError):
            f.check_rows([dict(rows[0], **{key: v}), *rows[1:]], tasks, specs)


def test_public_cells_keep_task_seed_and_position_order():
    data = np.zeros((2, 2, 5, 8, 5, len(f.METRICS)), dtype=np.int8)
    data[1, 1, 4, 3, 2, f.METRICS.index("passed")] = 1
    cells = f.public_cells(data)
    np.testing.assert_array_equal(f.decode_cells(cells), data)
    row = cells["repair"]["injected"]["repeat_propose"]
    assert row["passed"] == "0"*17 + "1" + "0"*22
    row["passed"] = "0"*39
    with np.testing.assert_raises(ValueError):
        f.decode_cells(cells)
