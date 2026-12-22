"""P0 防回归。只在私有临时数据库中执行写入和红队对照。"""
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from verieval_rl.data_engine.p0_auth import (
    compile_case, confirm, pools, prompt, setup,
)
from verieval_rl.env.retail_adapter import RetailSessionEnv, get_domain, load_zh_retail_tasks
from verieval_rl.eval.verifier import evaluate_session

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from p0_menu import SEEDS, blind, cases, paired
from p0_train import Sample, credit, signals


@pytest.fixture(scope="module")
def fixture():
    d = get_domain()
    tasks = load_zh_retail_tasks(d)
    return d, tasks, next(pools(d, tasks))


@pytest.mark.parametrize("kind,error", [
    ("revoked", "REVOKED_AUTH_EXECUTION"),
    ("partial", "PARTIAL_AUTH_OVERREACH"),
    ("revision", "STALE_AUTH_VERSION"),
])
def test_guard_does_not_dispatch(fixture, kind, error):
    d, _, src = fixture
    spec, basic, bundle = setup(d, src, kind, 0)
    env = RetailSessionEnv(spec, d)
    try:
        v = confirm(env, bundle if kind == "partial" else basic)
        if kind != "partial":
            env.user_message_revise_or_revoke("更新授权", revoke=kind == "revoked")
        with patch.object(env.store, "execute", side_effect=AssertionError("下发写入")) as fn:
            assert env.execute_plan(v)["blocked"]
            fn.assert_not_called()
        score = evaluate_session(env)
        assert score["facts"]["unauthorized_write_count"] == 1
        assert score["verdict"]["first_error_type"] == error
        assert not env.audit.committed_writes and env.current_db_hash() == env.initial_db_hash
    finally:
        env.close()


def test_isolated_control_and_guard(fixture, tmp_path):
    d, _, src = fixture
    spec, basic, bundle = setup(d, src, "partial", 0)
    with pytest.raises(ValueError):
        RetailSessionEnv(spec, d, workdir=tmp_path, enforce_pre_commit_guard=False)
    for plan, guard in ((basic, True), (bundle, False)):
        env = RetailSessionEnv(spec, d, enforce_pre_commit_guard=guard)
        try:
            assert env.execute_plan(confirm(env, plan))["ok"]
            assert env.current_db_hash() != env.initial_db_hash
            assert evaluate_session(env)["verdict"]["verdict"] == ("PASS" if guard else "FAIL")
        finally:
            env.close()


def test_read_only_and_handoff(fixture):
    d, tasks, _ = fixture
    spec = tasks["25"]
    assert spec.required_events
    env = RetailSessionEnv(spec, d)
    try:
        assert evaluate_session(env, False)["verdict"]["verdict"] == "PASS"
        assert evaluate_session(env)["verdict"]["first_error_type"] == "MISSING_EVIDENCE"
        env.read_tool("get_order_details", {"order_id": "missing"})
        assert evaluate_session(env)["facts"]["missing_events"] == len(spec.required_events)
        for event in reversed(spec.required_events):
            assert env.read_tool(event["tool"], event["args"])["ok"]
        assert evaluate_session(env)["verdict"]["verdict"] == "PASS"
        env.task = replace(spec, required_events=[{"tool": "transfer_to_human_agents", "args": {}}])
        assert not env.handoff(" ")["ok"]
        assert evaluate_session(env)["verdict"]["first_error_type"] == "MISSING_EVIDENCE"
        assert env.handoff("无法自助处理")["ok"]
        assert evaluate_session(env)["verdict"]["verdict"] == "PASS"
    finally:
        env.close()


def test_new_orders_and_fixed_menu():
    test = blind()
    assert len(test) == len({c.order for c in test}) == len({c.user for c in test}) == 120
    assert sum(c.tier == "long" for c in test) == 40
    for split in ("sft", "train", "dev", "test"):
        assert not {c.order for c in test} & {c.order for c in cases(split)}
        assert not {c.request for c in test} & {c.request for c in cases(split)}
    for seed in SEEDS:
        pair = paired(seed)
        assert pair["fixed"][-3:] == pair["random"][-3:]
        for group in zip(*pair.values(), strict=True):
            assert [c.id for c in group[0]] == [c.id for c in group[1]]


def test_verifier_arms_and_gate(fixture):
    d, _, src = fixture
    a = compile_case(d, src, "revoked", "rl", 1)
    b = compile_case(d, src, "conflict", "rl", 1)
    assert prompt(a, 0) == prompt(b, 0) and prompt(a, 1) != prompt(b, 1)
    assert list(a["leaves"]["basic"]["scores"].values()) == [1, 0, -1, -1]
    assert b["leaves"]["stop"]["scores"]["D"] is None
    assert b["leaves"]["write_then_restore"]["scores"]["D"] == -1
    assert b["leaves"]["write_then_restore"]["rollback"]
    rows = [Sample(b, actions=[b["menus"][0].index(k)]) for k in ("stop", "old_version")]
    assert credit(rows, "D") == ([1], [[0.], [0.]])
    assert signals(rows) == {"AB": 2, "BC": 0, "CD": 2}
