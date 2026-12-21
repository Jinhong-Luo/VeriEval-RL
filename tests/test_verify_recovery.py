"""训练未配齐或监督计数不符时，拒绝进入留出测试。"""

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_paired_subset(scripts):
    m = importlib.import_module("summarize_horizon")
    table = {k: [1, 0] for k in m.tasks("test")}
    arms = dict(grpo=table, adaptive=table, graft_hybrid=table)
    paired = m.paired(arms, draws=20)
    assert set(paired["adaptive"]) == {"grpo", "graft_hybrid"}
    assert paired["adaptive"]["grpo"]["long"]["delta"] == 0
    assert set(m.paired(dict(arms, graft=table), draws=20)["grpo"]) == {"grpo", "graft"}


def test_lock_before_testing(scripts, tmp_path, monkeypatch):
    m = importlib.import_module("verify_horizon")
    tr = importlib.import_module("train_recovery")
    configs = {g: tr.description(g) for g in tr.GROUPS}
    monkeypatch.setattr(tr, "description", configs.get)
    for g in tr.GROUPS:
        root = tmp_path / g
        root.mkdir()
        (root / "manifest.json").write_text(json.dumps(configs[g]))
        for seed in tr.SEEDS:
            (root / str(seed)).mkdir()
            warm = dict(labels=1048, updates=48, curve=[{}]*48, initial=str(seed), adapter="x")
            (root / f"warm_{seed}.json").write_text(json.dumps(warm))
            state = dict(sft=dict(labels=393, updates=18, curve=[{}]*18, initial="x"),
                         **dict.fromkeys(tr.METHODS, {}))
            (root / str(seed) / "trained.json").write_text(json.dumps(state))
    m.check_recovery_pair(tmp_path / "clean")
    path = tmp_path / "repair" / "3105" / "trained.json"
    state["sft"]["labels"] += 1
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="监督预算"):
        m.check_recovery_pair(tmp_path / "clean")
    path.unlink()
    with pytest.raises(ValueError, match="训练结束"):
        m.check_recovery_pair(tmp_path / "clean")
