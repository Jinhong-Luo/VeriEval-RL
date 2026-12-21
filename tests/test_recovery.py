"""训练前核对错误掩码、信息可见性和等预算约束。"""

import importlib
import re
from collections import Counter
from pathlib import Path

from verieval_rl.adapters.ecom_sop.horizon import Episode, cases
from verieval_rl.adapters.ecom_sop.recovery import RecoveryEpisode
from verieval_rl.rl.recovery import EVENTS, example, teach


def play(case, *tools):
    e = RecoveryEpisode(case)
    for tool in tools:
        e.step(e.menu().index(tool))
    return e


def test_same_budget_previous_error_matters():
    c = next(c for c in cases("dev") if c.kind == "approval")
    a = play(c, "login", "order", "shipping", "eligibility", "shipping")
    b = play(c, "login", "order", "eligibility", "eligibility", "shipping")
    assert Episode.prompt(a) == Episode.prompt(b)
    assert a.notice() == ("shipping", "repeat") and b.notice() is None
    assert a.prompt() != b.prompt()
    for k in ("business", "hybrid"):
        assert a.key(k) != b.key(k)
    for e in (a, b):
        e.step(e.menu().index("product"))
    assert a.prompt() == b.prompt() and a.key("business") == b.key("business")


def test_invalid_authorization_without_any_hidden_information():
    c = next(c for c in cases("train") if c.kind == "withdrawal")
    e = play(c, "login", "order", "product", "shipping", "eligibility", "authorize")
    assert e.prompt().startswith("Last call: authorize -> invalid.")
    assert "withdrawn" not in e.prompt()
    e.step(e.menu().index("propose"))
    assert e.notice() is None and "Last call" not in e.prompt()
    e.step(e.menu().index("propose"))
    assert e.notice() == ("propose", "repeat")
    e.step(e.menu().index("authorize"))
    assert e.notice() is None and e.consent == "withdrawn"


def test_pairing_and_mask(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    run = importlib.import_module("train_recovery")
    normal, repair = map(run.description, ("clean", "repair"))
    assert normal["supervision_sha256"] == repair["supervision_sha256"]
    assert normal["supervised_actions"] == repair["supervised_actions"] == 1441
    for seed in run.SEEDS:
        x, y = (d["supervision"][seed] for d in (normal, repair))
        assert x["prompt_sha256"] != y["prompt_sha256"]
        assert x["demonstrations"] == y["demonstrations"] == 264
        assert not x["injections"] and set(y["injections"]) == set(EVENTS)
        assert sum(y["injections"].values()) == 176
    batch = cases("sft")
    for e in range(11):
        class Stub:
            def encode(self, text):
                return text.splitlines()
        for r in teach(Stub(), batch, e, True):
            env = r.env
            clean, _, labels, _ = example(env.case, e, False)
            assert r.actions == labels and len(r.inputs) == len(r.actions) == env.case.length
            assert [a for a in env.history if a[1] not in ("invalid", "repeat")] == clean.history
            assert sum(x[0].startswith("Last call") for x in r.inputs) == (2 if env.case.tier == "long" else 0)


def test_fixed_decision_probes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("probe_recovery")
    rows = list(module.probes())
    assert len(rows) == 5*24*2*4
    for r in rows:
        assert r["correct"] not in r["bad"] and r["wrong"] in r["bad"]
        r["p"] = [.25]*4
    for stats in module.summary(rows).values():
        for g in stats.values():
            assert g["n"] == 48 and g["p_advance"] == .25
            assert g["by_position"] == [.25]*4


def test_prompt_differences_only_include_time_and_receipt(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    run = importlib.import_module("train_recovery")
    for seed in run.SEEDS:
        edits, counts = Counter(), Counter()
        for epoch, tasks in enumerate(run.schedule(seed)):
            for case in tasks:
                _, normal, labels, _ = example(case, epoch, False)
                _, actual, corrected, events = example(case, epoch, True)
                assert labels == corrected
                counts.update(events)
                for x, y in zip(normal, actual, strict=True):
                    notice = y.startswith("Last call: ")
                    if notice:
                        y = y.split("\n", 1)[1]
                    assert re.sub(r"left=\d+", "", x) == re.sub(r"left=\d+", "", y)
                    if notice:
                        assert y != x
                    edits["receipt" if notice else "time" if x != y else "same"] += 1
        assert edits == {"same": 1066, "time": 199, "receipt": 176}
        assert counts == {"repeat_check": 59, "authorize_without_plan": 58, "repeat_propose": 59}
