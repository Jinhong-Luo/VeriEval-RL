"""公开参考动作校验。使用合成轮号和时间，不读取历史模型会话或评分。"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns

from loguru import logger
logger.disable("tau2")
from tau2.data_model.message import ToolCall
from tau2.domains.retail.environment import get_environment
from tau2.domains.retail.utils import RETAIL_DB_PATH

from verieval_rl.replay.cuts import Anchor, clock, digest, encode, plan, probes, project, verify
from verieval_rl.replay.retail import FILES, restore, same_response, snapshot


def require(check):
    if not check:
        raise ValueError("公开参考动作校验失败")


def run():
    folder = Path(RETAIL_DB_PATH).parent
    for name, ref in FILES.items():
        require(sha256((folder / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == ref)
    tasks = json.loads((folder / "tasks.json").read_bytes())
    splits = json.loads((folder / "split_tasks.json").read_bytes())
    base = get_environment().tools.db.model_dump(mode="json")
    by_id = {item["id"]: item for item in tasks}
    require(len(by_id) == len(tasks) == 114 and set(by_id) == set(splits["base"]))
    for tid in sorted(by_id, key=int):
        task = by_id[tid]
        require(task["initial_state"] is None)
        actions = task["evaluation_criteria"]["actions"] or []
        calls = [ToolCall(name=a["name"], arguments=a["arguments"], id=f"call-{j}")
                 for j, a in enumerate(actions)]
        source = get_environment()
        events = []

        def add(role, **kw):
            i = len(events)
            ts = (datetime(2000, 1, 1) + timedelta(seconds=i)).isoformat()
            events.append(dict(role=role, turn_idx=i, timestamp=ts, **kw))

        add("assistant", content="Ready")
        add("user", content="Replay")
        responses = []
        for c in calls:
            add("assistant", content=None, tool_calls=[c.model_dump(mode="json")])
            answer = source.get_response(c)
            responses.append(answer)
            add("tool", content=answer.content, error=answer.error, requestor="assistant",
                id=c.id, execution_status="executed")
        require(plan(events) == list(range(2, 2 + len(calls)*2, 2)))
        tail = snapshot(source, base)
        empty = get_environment()
        first = snapshot(empty, base)
        live = get_environment()
        rows = []
        for j, c in enumerate(calls):
            i = 2 + j*2
            history = [project(m) for m in events[:i]]
            start = perf_counter_ns()
            delta = snapshot(live, base)
            bundle = json.loads(encode(dict(history=history, snapshot=delta)))
            restored = restore(bundle["snapshot"])
            us = (perf_counter_ns() - start) // 1000
            # 使用原生工具独立重放前缀，不采信包中的状态摘要。
            truth = get_environment()
            for past in calls[:j]:
                truth.get_response(past)
            ref = Anchor(clock(events[i]), digest(history), digest(snapshot(truth, base)))
            ok = restored.tools.db == truth.tools.db
            init_ok = empty.tools.db == truth.tools.db
            end_ok = source.tools.db == truth.tools.db
            other = tail if not end_ok else first if not init_ok else None
            checks = {name: list(verify(case, ref)) for name, case in
                      probes(bundle, [project(m) for m in events[i:i+2]], other)}
            observed = restored.get_response(c)
            live.get_response(c)
            rows.append(dict(step=j, initial=init_ok, final=end_ok, rebuilt=ok,
                             continued=same_response(observed, responses[j]) and restored.tools.db == live.tools.db,
                             error=bool(observed.error), us=us, checks=checks))
        yield dict(task=tid, split="train" if tid in splits["train"] else "test", rows=rows)


if __name__ == "__main__":
    output = Path(sys.argv[1])
    with output.open("x", encoding="utf8") as stream:
        for k, result in enumerate(run(), 1):
            print(json.dumps(result, sort_keys=True), file=stream, flush=True)
            if k % 10 == 0 or k == 114:
                print("reference tasks", k, flush=True)
