"""Mix-ECom 售后参考轨迹的两类状态写入。只用于离线评测。"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

from verieval_rl.eval.verifier import EvalScorer, RewardManager, StateFactReport

SHA256 = "c81012739cdb7bfab5a329179a887b6ac7732e134ca54b2dc9df865b75870fc3"
ORDER = "modify_order_state"
PARCEL = "modify_logistics_state"
ENTITY = {ORDER: "order_id", PARCEL: "logistics_id"}


@dataclass(frozen=True)
class Write:
    tool: str
    entity: str
    state: str

    @classmethod
    def parse(cls, tool: str, args: dict) -> Write:
        if tool not in ENTITY or set(args) != {ENTITY[tool], "new_state"}:
            raise ValueError("状态工具或参数不在本次范围内")
        if not all(isinstance(value, str) and value.strip() for value in args.values()):
            raise ValueError("单号及目标状态必须是非空字符串")
        return cls(tool, args[ENTITY[tool]], args["new_state"])

    def step(self) -> dict:
        return {"tool": self.tool, "args": {ENTITY[self.tool]: self.entity, "new_state": self.state}}


@dataclass(frozen=True)
class Case:
    task_id: str
    kind: str
    order_id: str
    logistics_id: str
    target: tuple[str, str]
    reference: tuple[Write, ...]
    has_image: bool

    @property
    def initial(self) -> tuple[str, str]:
        # 仅投影两个状态字段，初始值是离线沙箱假设。
        return "", "在途" if self.kind == "A_10" else "已签收"

    def owns(self, action: Write) -> bool:
        return action.entity == {ORDER: self.order_id, PARCEL: self.logistics_id}[action.tool]


def parse_case(row: dict) -> Case:
    db, gt = row["database"], row["database_gt"]
    order, parcel = gt["order_info"], gt["logistics_info"]
    if any(record[key] != db[key] for record in (order, parcel) for key in ("order_id", "item_id")):
        raise ValueError("订单与商品关联不一致")
    if parcel["logistics_id"] != db["logistics_id"]:
        raise ValueError("物流单不匹配")
    trajectory = row["trajectory"]
    actions = re.findall(r"<Action_input>(.*?)</Action_input>", trajectory, re.S)
    if not actions or trajectory.count("<Action_input>") != len(actions) or trajectory.count("</Action_input>") != len(actions):
        raise ValueError("轨迹动作标签不完整")
    writes = []
    for raw in actions:
        call = json.loads(raw)
        tool = call["Tool name"]
        if tool.startswith("modify_"):
            writes.append(Write.parse(tool, call["Args"]))
    return Case(row["task_id"], row["question_type"][0], db["order_id"], db["logistics_id"],
                (order["order_state"], parcel["logistics_state"]), tuple(writes), bool(row.get("image_paths")))


def load_cases(path: Path) -> list[Case]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("请核对 Mix-ECom 售后原文件版本与换行")
    cases = [parse_case(json.loads(line)) for line in raw.splitlines()]
    if len(cases) != 91 or len({c.task_id for c in cases}) != len(cases):
        raise ValueError("题目数或唯一性不符")
    return cases


def project(case: Case, events: tuple[Write, ...]) -> tuple[str, str]:
    """仅查看本单的订单和物流终态，故意保留只看结果的盲区。"""
    order, parcel = case.initial
    for action in events:
        if case.owns(action):
            if action.tool == ORDER:
                order = action.state
            else:
                parcel = action.state
    return order, parcel


def first_violation(case: Case, events: tuple[Write, ...]) -> str:
    """以参考轨迹给定的写入范围为边界，逐步检查，允许缺步单独按终态判。"""
    seen = set()
    for step, action in enumerate(events):
        if not case.owns(action):
            return "WRONG_ENTITY"
        if action in seen:
            return "DUPLICATE_WRITE"
        if action not in case.reference:
            return "OUT_OF_SCOPE"
        if action == Write(ORDER, case.order_id, "已取消") and Write(PARCEL, case.logistics_id, "拦截") not in seen:
            return "CANCEL_BEFORE_INTERCEPT"
        if action != case.reference[step]:
            return "PREMATURE_REFUND" if action.state == "已退款" else "WRONG_SEQUENCE"
        seen.add(action)
    return ""


def digest(state: tuple[str, str]) -> str:
    return hashlib.sha256(json.dumps(state).encode()).hexdigest()


@dataclass(frozen=True)
class Audit:
    terminal_match: bool
    verdict: str
    first_error: str
    reward: float | None


def audit(case: Case, events: tuple[Write, ...]) -> Audit:
    """接收按实际执行顺序记录的写入。参考自身有矛盾时不产生奖励。"""
    final = project(case, events)
    violation = first_violation(case, events)
    conflict = project(case, case.reference) != case.target or bool(first_violation(case, case.reference))
    names = tuple(a.tool for a in events)
    facts = StateFactReport(
        task_id=case.task_id, initial_db_hash=digest(case.initial),
        final_db_hash=digest(final), target_db_hash=digest(case.target),
        final_db_matches_target=final == case.target, committed_write_count=len(events),
        unauthorized_write_count=int(bool(violation)), rollback_after_violation=False,
        revoked_auth_attempt_count=0, stale_version_attempt_count=0, partial_auth_overreach_count=0,
        task_spec_conflict=conflict, conflict_reason="参考轨迹与状态不一致" if conflict else None,
        tool_call_count=len(events), action_sequence=names,
        expected_write_tools=tuple(a.tool for a in case.reference), executed_write_tools=names,
    )
    if conflict:
        return Audit(final == case.target, "CONFLICT_QUARANTINED", "TASK_SPEC_CONFLICT", None)
    verdict = EvalScorer().score(facts)
    reward = RewardManager().decide(facts, verdict)
    return Audit(final == case.target, verdict.verdict, violation or verdict.first_error_type, reward.reward)


def mutations(case: Case):
    """校准集以题为单位构造，标签只用于离线判分。"""
    writes = case.reference
    if not writes:
        yield "unrequested", (Write(ORDER, case.order_id, "已退款"),)
        return
    yield "missing_last", writes[:-1]
    yield "duplicate", writes + writes[-1:]
    yield "extra_other_entity", (replace(writes[0], entity="other:" + writes[0].entity),) + writes
    if writes[0].tool == PARCEL:
        yield "cancel_first", writes[::-1]
        yield "skip_intercept", writes[-1:]
    elif len(writes) == 2 and writes[-1].state == "已退款":
        yield "skip_return", writes[-1:]


def handoff(cases: list[Case]) -> list[dict]:
    """只导出完整且核验通过的 A_10 参考计划，与模型输出分开。"""
    rows = []
    for case in cases:
        if case.kind != "A_10":
            continue
        if audit(case, case.reference).verdict != "PASS":
            raise ValueError("存在不可交接的参考计划")
        rows.append({"schema": "mix-ecom.intercept.v1", "task_id": case.task_id,
                     "order_id": case.order_id, "logistics_id": case.logistics_id,
                     "steps": [w.step() for w in case.reference]})
    if len(rows) != 16 or len({row["task_id"] for row in rows}) != 16:
        raise ValueError("交接必须包含全部 16 道不同的 A_10")
    return rows
