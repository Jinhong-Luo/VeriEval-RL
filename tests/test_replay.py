"""合成边界用例不进入冻结轨迹的正式分母。"""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

from verieval_rl.replay.cuts import Anchor, clock, digest, plan, probes, project, prompt, verify
from verieval_rl.replay.retail import execute, same_response


def event(idx, role="assistant", **extra):
    return dict(role=role, timestamp=f"2026-01-01T00:00:{idx:02d}", turn_idx=idx,
                content="text", **extra)


def call(key):
    return dict(name="lookup", id=key, arguments={"s": 1, "a": 0}, requestor="assistant")


def reply(idx, key):
    return event(idx, "tool", id=key, requestor="assistant", error=False, execution_status="executed")


def sample():
    return [event(0), event(1, "user"), event(2, tool_calls=[call("x"), call("y")]),
            reply(3, "x"), reply(4, "y"), event(5, tool_calls=[call("z")]), reply(6, "z")]


def test_atomic_group_and_tie_break():
    ms = sample()
    ms[3]["timestamp"] = ms[4]["timestamp"] = ms[5]["timestamp"]
    assert plan(ms) == [2, 5]
    rows = [project(m) for m in ms[:5]]
    ref = Anchor(clock(ms[5]), digest(rows), digest({}))
    assert verify(dict(history=rows, snapshot={}), ref) == (True, True, True)


@pytest.mark.parametrize("case", ["backward", "missing", "duplicate", "crossed", "split",
                                  "user_call", "rejected", "unknown", "bad_index", "wrong_side"])
def test_bad_source(case):
    ms = sample()
    if case == "backward":
        ms[2]["timestamp"] = ms[0]["timestamp"]
    if case == "missing":
        ms.pop()
    if case == "duplicate":
        ms[5]["tool_calls"][0]["id"] = ms[6]["id"] = "x"
    if case == "crossed":
        ms[3]["id"], ms[4]["id"] = "y", "x"
    if case == "split":
        ms[4] = event(4, "user")
    if case == "user_call":
        ms[2]["role"] = "user"
    if case == "rejected":
        ms[3]["execution_status"] = "rejected"
    if case == "unknown":
        ms[1]["role"] = "system"
    if case == "bad_index":
        ms[1]["turn_idx"] = True
    if case == "wrong_side":
        ms[3]["requestor"] = "user"
    with pytest.raises(ValueError):
        plan(ms)


def test_no_metadata_or_label_in_input():
    ms = sample()
    ms[0].update(raw_data="future", reward_info=1, policy="future")
    ms[2]["tool_calls"][0]["debug"] = "future"
    visible = prompt(ms[:5])
    assert all("timestamp" not in m and "turn_idx" not in m for m in visible)
    assert "future" not in str(visible)
    assert visible[2]["tool_calls"][0]["arguments"] == {"a": 0, "s": 1}
    assert "z" not in [c["id"] for m in visible for c in m.get("tool_calls", [])]


def test_suffix_cannot_change_prefix():
    before = sample()
    after = copy.deepcopy(before)
    after[5]["tool_calls"][0]["arguments"] = {"hidden": True}
    after[6]["content"] = "altered"
    assert [project(m) for m in before[:5]] == [project(m) for m in after[:5]]


def test_known_rejections_and_ablation():
    ms = sample()
    h = [project(m) for m in ms[:5]]
    bundle = dict(history=h, snapshot={"a": 2})
    ref = Anchor(clock(ms[5]), digest(h), digest(bundle["snapshot"]))
    outcomes = {key: verify(case, ref) for key, case in probes(
        bundle, [project(m) for m in ms[5:]], {"a": 1})}
    assert outcomes["clean"] == outcomes["equivalent"] == (True, True, True)
    assert outcomes["empty"] == outcomes["unanswered"] == (False, False, False)
    assert outcomes["future_group"] == outcomes["late_event"] == (True, False, False)
    assert outcomes["label_in_input"] == outcomes["bad_reply"] == outcomes["wrong_db"] == (
        True, True, False)
    assert not verify(dict(bundle, reward=1), ref)[2]
    assert not verify({"history": [{}]}, ref)[2]


def test_tool_errors_and_equivalent_response():
    from types import SimpleNamespace
    a = SimpleNamespace(content='{"a":1,"b":2}', id=1, requestor="assistant", error=False)
    b = copy.copy(a)
    b.content = '{"b": 2, "a":1}'
    assert same_response(a, b)
    b.error = True
    assert not same_response(a, b)
    env = SimpleNamespace(get_response=lambda _: a)
    assert execute(env, [SimpleNamespace(name="read")], [b]) == 0


@pytest.fixture
def runner():
    path = Path(__file__).parents[1] / "scripts/run_replay.py"
    spec = importlib.util.spec_from_file_location("run_replay", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resume_refuses_drift_and_duplicate_lock(tmp_path, runner):
    with runner.locked(tmp_path):
        with pytest.raises(BlockingIOError):
            with runner.locked(tmp_path):
                pytest.fail("不应重复加锁")
    assert runner.bind(tmp_path, {"x": 1}) == runner.bind(tmp_path, {"x": 1})
    with pytest.raises(RuntimeError):
        runner.bind(tmp_path, {"x": 2})


def test_bad_checkpoint_is_not_a_success(tmp_path, runner):
    job = dict(sha="fixed", split="train", groups={"2": 2})
    result = dict(sha="fixed", split="train", task="1", rows=[dict(cut=2, group=2)])
    path = tmp_path / "session-1.json"
    pack = dict(result=result, checksum=digest(result), plan="key")
    runner.write(path, pack)
    assert runner.read(tmp_path, "key", "1", job) == result["rows"]
    result["rows"].append(dict(cut=2, group=2))
    runner.write(path, pack)
    with pytest.raises(RuntimeError):
        runner.read(tmp_path, "key", "1", job)
    pack["checksum"] = digest(result)
    runner.write(path, pack)
    with pytest.raises(RuntimeError):
        runner.read(tmp_path, "key", "1", job)
    assert json.loads(path.read_bytes()) == pack


def test_empty_groups_have_explicit_denominators():
    path = Path(__file__).parents[1] / "scripts/audit_replay.py"
    spec = importlib.util.spec_from_file_location("audit_replay", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    result = audit.complete_groups({"all": {"cuts": 1}, "train": {"cuts": 1}})
    assert result["all"]["cuts"] == result["train"]["cuts"] == 1
    assert len(result["test"]) == 10
    assert all(x == 0 for x in result["test"].values())
    assert result["prior_write"] == result["test"]
