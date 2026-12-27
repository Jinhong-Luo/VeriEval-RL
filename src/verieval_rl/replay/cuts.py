"""按事件顺序切出零售工具任务。输入投影、私有快照与校验依据各自隔离。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json


def encode(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode()


def digest(value) -> str:
    return sha256(encode(value)).hexdigest()


def project(event: dict) -> dict:
    """仅允许历史消息的必要字段。轮号和时间仅供审计，交付给模型时移除。"""
    role = event["role"]
    row = {k: event[k] for k in ("role", "turn_idx", "timestamp", "content")}
    if role == "tool":
        row.update({k: event[k] for k in ("id", "error", "execution_status", "requestor")})
    elif role == "assistant":
        row["tool_calls"] = [
            {k: call[k] for k in ("name", "arguments", "id", "requestor")}
            for call in event.get("tool_calls") or []
        ]
    elif role != "user" or event.get("tool_calls"):
        raise ValueError("仅支持半双工单侧工具会话")
    return row


def prompt(history: list[dict]) -> list[dict]:
    """只有经校验的历史可进入输入，不携带快照路径、题号、时钟或下一步标签。"""
    return [{k: v for k, v in project(row).items() if k not in ("turn_idx", "timestamp")}
            for row in history]


def clock(row: dict) -> tuple[datetime, int]:
    idx = row["turn_idx"]
    if type(idx) is not int or idx < 0:
        raise ValueError("无效序号")
    return datetime.fromisoformat(row["timestamp"]), idx


def paired(history: list[dict]) -> bool:
    """结构基线只看历史是否非空，调用和返回是否按 ID 配对。"""
    pending, seen = deque(), set()
    for row in history:
        if row["role"] == "tool":
            if not pending or pending.popleft() != row["id"]:
                return False
            continue
        if pending or row["role"] not in ("assistant", "user"):
            return False
        for call in row.get("tool_calls") or ():
            if not call["id"] or call["id"] in seen:
                return False
            seen.add(call["id"])
            pending.append(call["id"])
    return bool(history) and not pending


def ordered(history: list[dict], boundary: tuple) -> bool:
    if len(history) != boundary[1]:
        return False
    previous = None
    for idx, row in enumerate(history):
        point = clock(row)
        if point[1] != idx or point >= boundary or (previous and point <= previous):
            return False
        previous = point
    return True


def plan(messages: list[dict]) -> list[int]:
    """同轮多调用共用切点。缺失回包、回拨、重号均不猜测修复。"""
    rows = [project(m) for m in messages]
    if not paired(rows):
        raise ValueError("不完整的工具组")
    cuts = []
    for i, row in enumerate(rows):
        if clock(row)[1] != i or (i and clock(row) <= clock(rows[i - 1])):
            raise ValueError("事件顺序异常")
        if row["role"] == "tool":
            if row["requestor"] != "assistant" or row["execution_status"] != "executed":
                raise ValueError("不支持的回包类型")
        if row.get("tool_calls"):
            if not i or any(c["requestor"] != "assistant" for c in row["tool_calls"]):
                raise ValueError("无上下文或跨角色调用")
            cuts.append(i)
    return cuts


@dataclass(frozen=True)
class Anchor:
    boundary: tuple
    history: str
    snapshot: str


def verify(bundle: dict, ref: Anchor) -> tuple[bool, bool, bool]:
    """对同一份输入逐层消融。校验依据必须来自可信源，不能用包内自报的摘要。"""
    structural = temporal = False
    try:
        history = bundle["history"]
        structural = paired(history)
        temporal = structural and ordered(history, ref.boundary)
        complete = (temporal and set(bundle) == {"history", "snapshot"}
                    and digest(history) == ref.history and digest(bundle["snapshot"]) == ref.snapshot)
        return structural, temporal, complete
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return structural, temporal, False


def probes(bundle: dict, future: list[dict], other: dict | None):
    """两个正例与确定性反例。所有反例从同一原件各改一处。"""
    history = bundle["history"]
    if len(history) < 2 or not future or not future[0].get("tool_calls"):
        raise ValueError("缺少预注册扰动的适用条件")
    yield "clean", bundle
    yield "equivalent", json.loads(json.dumps(bundle, sort_keys=True, indent=1))
    yield "empty", {**bundle, "history": []}
    yield "unanswered", {**bundle, "history": history + future[:1]}
    yield "future_group", {**bundle, "history": history + future}
    changed = [*history[:-1], {**history[-1], "timestamp": future[-1]["timestamp"]}]
    if changed == history:
        raise ValueError("时间扰动未触发")
    yield "late_event", {**bundle, "history": changed}
    yield "label_in_input", {**bundle, "history": [*history[:-1], {**history[-1], "raw_data": future}]}
    last_tool = next((i for i in reversed(range(len(history))) if history[i]["role"] == "tool"), None)
    if last_tool is not None:
        changed = history.copy()
        changed[last_tool] = {**history[last_tool], "content": str(history[last_tool]["content"]) + "!"}
        yield "bad_reply", {**bundle, "history": changed}
    if other is not None:
        if other == bundle["snapshot"]:
            raise ValueError("快照扰动未触发")
        yield "wrong_db", {**bundle, "snapshot": other}
