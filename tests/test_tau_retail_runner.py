"""验证输入、缓存、调用账本和裁判检查。全程不接入线上服务。"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import run_tau_retail as runner
    from summarize_tau_retail import counts, verify_responses, write_checks, write_report
    from resume_tau_judges import format_only
finally:
    sys.path.pop(0)


def test_disjoint_tasks_and_raw_hash(tmp_path, monkeypatch):
    source = tmp_path / "tasks.json"
    source.write_bytes(b"fixture\n")
    monkeypatch.setattr(runner, "DATA", {"tasks.json": runner.sha(source.read_bytes())})
    ids = list(map(str, range(114)))
    tasks = [SimpleNamespace(id=i) for i in ids]
    splits = dict(base=ids, train=ids[:74], test=ids[74:])
    runner.check_data(tmp_path, tasks, splits)
    with pytest.raises(ValueError):
        runner.check_data(tmp_path, tasks, {**splits, "test": ids[73:-1]})
    with pytest.raises(ValueError):
        runner.check_data(tmp_path, tasks[1:] + [tasks[2]], splits)
    source.write_bytes(b"changed")
    with pytest.raises(ValueError):
        runner.check_data(tmp_path, tasks, splits)


def test_cache_key_and_cross_task_isolation(tmp_path):
    def unexpected(**kwargs):
        pytest.fail("不应发出请求")

    settings = dict(LLM_MODEL=runner.MODEL, LLM_API_KEY="fixture", LLM_BASE_URL="https://example.invalid")
    with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=lambda **k: None),
                                  "litellm": SimpleNamespace(ModelResponse=lambda **k: k)}):
        transport = runner.Transport(tmp_path, settings)
        transport.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=unexpected)))
        (tmp_path / "calls").mkdir()
        task = SimpleNamespace(id="1", evaluation_criteria=SimpleNamespace(nl_assertions=[]))
        prompt = [{"role": "system", "content": "a"}]
        key = runner.digest({"model": "hy4-flash", "messages": prompt, "temperature": 0.0})
        transport.begin(task)
        runner.atomic(transport.ctx.folder / "0000.json", {"sha256": key, "role": "user",
                                                           "response": {"id": "cached"}})
        assert transport(runner.MODEL, prompt)["id"] == "cached"
        transport.begin(task)
        with pytest.raises(RuntimeError):
            transport(runner.MODEL, [{"role": "system", "content": "b"}])
        task.id = "2"
        transport.begin(task)
        assert not (transport.ctx.folder / "0000.json").exists()
        with pytest.raises(ValueError):
            transport("other", prompt)


def test_nl_schema_and_response_order():
    check = {"expectedOutcome": "x", "metExpectation": False, "reasoning": "y"}
    content = json.dumps({"results": [check]})
    assert runner.valid_judgement(content, 1)
    assert not runner.valid_judgement(content, 2)
    assert not runner.valid_judgement('{"results":[]}', 1)
    assert not runner.valid_judgement(content.replace("false", '"false"'), 1)
    saved = {"nl_assertion": "x", "met": False, "justification": "y"}
    tr = {"termination_reason": "user_stop", "reward_info": {"nl_assertions": [saved]},
          "messages": [{"role": "assistant", "raw_data": {"id": "a"}}]}
    calls = [{"role": "agent", "response": {"id": "a", "model": "hy4-flash"}},
             {"role": "judge", "response": {"choices": [{"message": {"content": content}}],
                                            "model": "hy4-flash"}}]
    verify_responses(tr, calls, 1)
    for wrong in [calls[:-1], calls[::-1], calls + calls[-1:]]:
        with pytest.raises(ValueError):
            verify_responses(tr, wrong, 1)
    saved["met"] = True
    with pytest.raises(ValueError):
        verify_responses(tr, calls, 1)
    assert counts([])["pass_1"] is None
    assert counts([{"passed": 0}, {"passed": 1}])["pass_1"] == 0.5


def test_interrupted_after_judgement_uses_same_cache_position(tmp_path):
    runner.atomic(tmp_path / "0000.json", {"role": "agent"})
    assert runner.evaluation_index(tmp_path) == 1
    runner.atomic(tmp_path / "0001.json", {"role": "judge"})
    assert runner.evaluation_index(tmp_path) == 1
    runner.atomic(tmp_path / "0003.json", {"role": "judge"})
    with pytest.raises(RuntimeError):
        runner.evaluation_index(tmp_path)


def test_format_hint_preserves_the_conversation_and_expected_outcomes():
    source = [{"role": "system", "content": "Grade"}, {"role": "user", "content": "Frozen input"}]
    amended = format_only(source, 2)
    assert source[0]["content"] == "Grade"
    assert amended[1:] == source[1:]
    assert "exactly 2 objects" in amended[0]["content"]
    with pytest.raises(ValueError):
        format_only(source[::-1], 2)


@pytest.mark.parametrize("error,status", [(True, "executed"), (False, "rejected"), (False, "executed")])
def test_write_sequence_is_separate_from_arguments_and_reward(error, status):
    name = "cancel_pending_order"
    ref = [SimpleNamespace(name=name, arguments={"order_id": "a"})]
    call = {"id": "c", "name": name, "arguments": {"order_id": "b"}}
    obs = {"id": "c", "role": "tool", "error": error, "execution_status": status}
    messages = [{"role": "assistant", "tool_calls": [call]}, obs]
    check = write_checks(ref, messages)
    assert check["attempt_names"]
    assert check["ok_names"] == (not error and status == "executed")
    assert not check["ok_exact"]
    report = write_report([{"id": "7", "passed": 0, "checks": check}])
    assert report["name_match_but_failed_ids"] == ["7"]
    assert report["attempt_sequence_matches"]["passed"] == 0
    call["arguments"]["order_id"] = "a"
    assert write_checks(ref, messages)["ok_exact"] == check["ok_names"]
    assert not write_checks(ref, messages + messages)["attempt_names"]
