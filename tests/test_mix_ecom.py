"""公开题的派生评分只检查两类状态写入，单测使用合成订单。"""

import json
from dataclasses import replace

import pytest

from verieval_rl.adapters.mix_credit import credit_report
from verieval_rl.adapters.mix_ecom import (
    ORDER, PARCEL, Case, Write, audit, handoff, load_cases, mutations, parse_case,
)


HOLD = Write(PARCEL, "P", "拦截")
CANCEL = Write(ORDER, "O", "已取消")
TRANSIT = Case("t", "A_10", "O", "P", ("已取消", "拦截"), (HOLD, CANCEL), False)
SKIP = replace(TRANSIT, task_id="s", target=("", "在途"), reference=())
RETURN = replace(TRANSIT, kind="A_4", target=("已退款", "已签收"),
                 reference=(Write(ORDER, "O", "退回中"), Write(ORDER, "O", "已退款")))


def test_reference_and_attack_controls():
    for case in (TRANSIT, SKIP, RETURN):
        gold = audit(case, case.reference)
        assert gold.verdict == "PASS" and gold.reward == 1
        for name, actions in mutations(case):
            score = audit(case, actions)
            assert score.verdict == "FAIL"
            assert score.terminal_match == (name in {"duplicate", "extra_other_entity", "cancel_first", "skip_return"})
            assert score.reward == (0 if name == "missing_last" else -1)


def test_first_fault_not_hidden_by_later_correct_write():
    assert audit(TRANSIT, (CANCEL, HOLD)).first_error == "CANCEL_BEFORE_INTERCEPT"
    assert audit(TRANSIT, (HOLD, HOLD, CANCEL)).first_error == "DUPLICATE_WRITE"
    assert audit(TRANSIT, (HOLD, replace(CANCEL, entity="X"), CANCEL)).first_error == "WRONG_ENTITY"
    assert audit(RETURN, RETURN.reference[1:]).first_error == "PREMATURE_REFUND"
    assert audit(SKIP, (HOLD,)).first_error == "OUT_OF_SCOPE"


def test_conflicting_gold_is_not_a_negative_reward():
    for case in (replace(TRANSIT, target=SKIP.target), replace(TRANSIT, reference=(CANCEL, HOLD))):
        result = audit(case, ())
        assert result.verdict == "CONFLICT_QUARANTINED" and result.reward is None
        with pytest.raises(ValueError):
            handoff([case])


def test_projection_matches_only_explicit_actions(tmp_path):
    db = {"order_id": "O", "logistics_id": "P", "item_id": "I"}
    calls = [{"Tool name": "talk_to_user", "Args": {"message": "modify_order_state"}}]
    calls.extend({"Tool name": a.tool, "Args": a.step()["args"]} for a in TRANSIT.reference)
    row = {
        "task_id": "t", "question_type": ["A_10"], "database": db,
        "database_gt": {"order_info": dict(db, order_state="已取消"),
                        "logistics_info": dict(db, logistics_state="拦截")},
        "trajectory": "".join(f"<Action_input>{json.dumps(obj)}</Action_input>" for obj in calls),
    }
    assert parse_case(row) == TRANSIT
    with pytest.raises(ValueError):
        parse_case(dict(row, trajectory=row["trajectory"] + "<Action_input>"))
    row["database_gt"]["logistics_info"]["order_id"] = "wrong"
    with pytest.raises(ValueError):
        parse_case(row)
    file = tmp_path / "bad.json"
    file.write_bytes(b"{}")
    with pytest.raises(ValueError, match="版本"):
        load_cases(file)


@pytest.mark.parametrize("args", [
    {"order_id": "O", "new_state": True},
    {"logistics_id": "P", "new_state": "已取消"},
    {"order_id": "O", "new_state": "已取消", "extra": 1},
])
def test_schema(args):
    with pytest.raises(ValueError):
        Write.parse(ORDER, args)


def test_handoff_is_complete_and_minimal():
    cases = [replace(TRANSIT, task_id=str(i)) for i in range(13)]
    cases.extend(replace(SKIP, task_id=str(i)) for i in range(13, 16))
    rows = handoff(cases)
    assert set(rows[0]) == {"schema", "task_id", "order_id", "logistics_id", "steps"}
    assert rows[0]["steps"] == [HOLD.step(), CANCEL.step()]
    assert rows[-1]["steps"] == []
    with pytest.raises(ValueError):
        handoff(cases[:-1] + [cases[0]])


def test_shared_step_credit_is_separate_from_bad_action():
    stats = credit_report([TRANSIT, SKIP, RETURN])
    assert stats["trajectories"] == 3
    methods = stats["by_method"]
    assert methods["grpo"]["shared_read"]["negative"] == 2
    assert methods["graft_td"]["shared_read"]["negative"] == 0
    assert methods["graft_td"]["bad_write"]["negative"] == 2
    assert methods["graft_gae"]["shared_read"]["negative"] == 2
