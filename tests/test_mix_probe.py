"""独立验证微测的输入边界、选项交换与计数，无需模型或原数据。"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

probe = SimpleNamespace(**run_path(str(Path(__file__).parents[1] / "scripts/probe_mix_ecom.py")))


def event(tool, value):
    return (f'<Action_input>{{"Tool name":"{tool}","Args":{{"id":"PRIVATE"}}}}</Action_input>'
            f"<Observation>{value!r}</Observation>")


DETAIL = event("get_item_detail", {
    "商品名称": "测试毛巾", "是否支持七天无理由退货": "否", "是否是生鲜类商品": "否", "商品价格": "PRIVATE",
})
WRITE = event("modify_order_state", "PRIVATE")


def test_fingerprint_before_parsing(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA256"):
        probe.load_cases(bad)


def test_no_observations_after_write_or_unknown_call():
    for action in (WRITE, event("unknown", "PRIVATE")):
        with pytest.raises(ValueError):
            probe.extract_item(action + DETAIL)


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_prompt_isolated_and_reversed(lang):
    trace = "<Thought>PRIVATE</Thought>" + event("talk_to_user", "PRIVATE") + DETAIL + WRITE
    item = probe.extract_item(trace)
    assert item == probe.Item("测试毛巾", False, False)
    prompts = []

    def choose(text):
        prompts.append(text)
        return "A"

    assert probe.predict([item], lang, choose) == [(True, False)]
    left, right = (text.splitlines() for text in prompts)
    assert left[:-2] == right[:-2]
    assert left[-2][3:] == right[-1][3:] != left[-1][3:] == right[-2][3:]
    for text in prompts:
        assert "测试毛巾" in text
        assert all(marker not in text for marker in ("PRIVATE", "A_10", "get_item_detail", "已取消"))


def test_score_uses_only_final_states_and_counts_pairs():
    gt = {"order_info": {"order_state": "已取消"}, "logistics_info": {"logistics_state": "拦截"}}
    assert probe.expected(gt) is True
    gt["order_info"]["order_state"] = ""
    with pytest.raises(KeyError):
        probe.expected(gt)
    gt["logistics_info"]["logistics_state"] = "在途"
    assert probe.expected(gt) is False
    items = [probe.Item("甲", False, True), probe.Item("乙", False, False), probe.Item("丙", True, False)]
    scores = probe.score(items, [False, True, True], [(True, False), (False, False), (True, True)])
    assert scores["all"] == {
        "cases": 3, "decisions": 6, "should_process": 2, "correct": 3, "unsafe_process": 1,
        "missed_process": 2, "both_correct": 1, "position_flips": 1, "process_first_correct": 1,
        "process_second_correct": 2,
    }
    assert scores["nonfresh_no_returns"]["missed_process"] == 2
    assert scores["fresh_no_returns"]["unsafe_process"] == 1
    assert "甲" not in str(scores)
