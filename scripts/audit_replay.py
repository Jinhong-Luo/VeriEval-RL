"""独立复算 VE-SHLAB。仅读原始会话、原生环境和断点，不导入项目切分器或汇总器。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

TRACE_SHA = "55e2d2e1cd011457167fdd79d45e43c662950ab07a44db6d97f6a6e078f6bae0"
BASE_SHA = "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765"


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def view(raw):
    result = dict(role=raw["role"], content=raw["content"])
    if raw["role"] == "assistant":
        result["tool_calls"] = [dict(name=c["name"], arguments=c["arguments"], id=c["id"],
                                     requestor=c["requestor"]) for c in raw.get("tool_calls") or []]
    if raw["role"] == "tool":
        result.update(error=raw["error"], id=raw["id"], requestor=raw["requestor"],
                      execution_status=raw["execution_status"])
    return result


def parse(text):
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text


def complete_groups(totals):
    """小试仅选 train，仍须保留 test 与无写入等空组的全零计数。"""
    fields = "cuts calls matched writes errors initial final restored next multi".split()
    return {k: {name: totals.get(k, {}).get(name, 0) for name in fields}
            for k in ("all", "train", "test", "prior_write")}


def inspect(root, traces):
    from tau2.data_model.simulation import SimulationRun
    from tau2.domains.retail.environment import get_environment, get_tasks_split
    from tau2.domains.retail.utils import RETAIL_DB_PATH
    from tau2.environment.toolkit import get_tool_types

    cfg = json.loads((root / "plan.json").read_bytes())
    source = sorted(traces.glob("*.json"))
    require(sha256(b"".join(sha256(p.read_bytes()).digest() for p in source)).hexdigest()
            == TRACE_SHA == cfg["source"], "输入已变更")
    require(sha256(Path(RETAIL_DB_PATH).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            == BASE_SHA, "基础库已变更")
    splits = get_tasks_split()
    tids = {"0", "4", "44", "59", "98"} if cfg["pilot"] else set(splits["base"])
    require(tids == set(cfg["jobs"]) and {p.name for p in root.glob("session-*.json")} ==
            {f"session-{tid}.json" for tid in tids}, "分母不符")
    base_env = get_environment()
    base = base_env.tools.db.model_dump(mode="json")
    initial = fingerprint(base)
    types = get_tool_types(base_env.tools)
    totals = defaultdict(Counter)
    probes, times = defaultdict(Counter), defaultdict(list)
    workers, positions = set(), set()
    examples = {}
    for tid in sorted(tids, key=int):
        record = json.loads((root / f"session-{tid}.json").read_bytes())
        pack = record["result"]
        workers.add(pack["pid"])
        data = (traces / f"{tid}.json").read_bytes()
        src = json.loads(data)["messages"]
        sim = SimulationRun.model_validate_json(data)
        split = "test" if tid in splits["test"] else "train"
        require(record["plan"] == fingerprint(cfg) and fingerprint(pack) == record["checksum"]
                and tid == sim.task_id == pack["task"] and pack["split"] == split
                and sha256(data).hexdigest() == pack["sha"] == cfg["jobs"][tid]["sha"], "断点冲突")
        ids = [m["turn_idx"] for m in src if m.get("tool_calls")]
        require(ids == [r["cut"] for r in pack["rows"]] and
                {str(i): len(src[i]["tool_calls"]) for i in ids} == cfg["jobs"][tid]["groups"],
                "切点重复、缺失或次序错误")
        env = get_environment()
        # 独立路径在同一会话顺序重放每组原生变更，每步拿整库与实际载荷逐字段对照。
        prior = 0
        final = None
        for row in pack["rows"]:
            i = row["cut"]
            require((tid, i) not in positions, "重复")
            positions.add((tid, i))
            expected = [view(m) for m in src[:i]]
            full = [dict(v, timestamp=src[n]["timestamp"], turn_idx=n) for n, v in enumerate(expected)]
            stamps = [(datetime.fromisoformat(m["timestamp"]), m["turn_idx"]) for m in src[:i+1]]
            require(stamps == sorted(stamps) and row["input"] == expected and
                    row["bundle"]["history"] == full and set(row["bundle"]) == {"history", "snapshot"},
                    "可见历史异常")
            gold = env.tools.db.model_dump(mode="json")
            patch = {table: {k: v for k, v in gold[table].items() if v != base[table][k]}
                     for table in gold}
            require(row["bundle"]["snapshot"] == dict(changes=patch, base=BASE_SHA),
                    "增量与真实改动不一致")
            before = fingerprint(gold)
            require(row["gold"] == before == row["restored"] and row["initial"] == initial
                    and row["prior"] == prior, "切点状态异常")
            calls = sim.messages[i].tool_calls
            size = len(calls)
            replies = sim.messages[i+1:i+1+size]
            writes = sum(types[c.name].value == "write" for c in calls)
            errors = sum(m.error is True for m in replies)
            # 使用原生工具逐个复算回包，包括工具报错。报错与复现不一致是两个概念。
            matched = 0
            for call, target in zip(calls, replies, strict=True):
                answer = env.get_response(call)
                matched += int(answer.id == target.id and answer.error == target.error
                               and answer.requestor == target.requestor and
                               fingerprint(parse(answer.content)) == fingerprint(parse(target.content)))
            after = fingerprint(env.tools.db.model_dump(mode="json"))
            require((row["group"], row["writes"], row["errors"], row["matched"]) ==
                    (size, writes, errors, matched) and row["next_db"] == after == row["after"],
                    "续执行不符")
            for label in ["all", split] + (["prior_write"] if prior else []):
                totals[label].update(dict(cuts=1, calls=size, matched=matched, writes=writes, errors=errors,
                                          initial=int(before == initial), final=int(before == row["final"]),
                                          restored=1, next=1, multi=int(size > 1)))
            if prior and before != initial:
                examples.setdefault("stale", [tid, i])
            if row["final"] != before:
                examples.setdefault("future", [tid, i])
            if matched < size:
                examples.setdefault("response_mismatch", [tid, i])
            kinds = {"clean", "equivalent", "future_group", "late_event", "label_in_input",
                     "empty", "unanswered"}
            if any(m["role"] == "tool" for m in src[:i]):
                kinds.add("bad_reply")
            if initial != before or row["final"] != before:
                kinds.add("wrong_db")
            require(set(row["checks"]) == kinds, "扰动未触发")
            for name, flags in row["checks"].items():
                require(len(flags) == 3 and all(type(flag) is bool for flag in flags), "待判")
                probes[name].update(dict(n=1, pairs=int(flags[0]), time=int(flags[1]), bound=int(flags[2])))
            for name, elapsed in row["ns"].items():
                require(type(elapsed) is int and elapsed > 0, "计时异常")
                times[name].append(elapsed)
            prior += writes
            final = after
        require(all(row["final"] == final for row in pack["rows"]), "末态不一致")
        print("checked", tid, len(positions), flush=True)
    timing = {}
    for k, v in times.items():
        v.sort()
        n = len(positions)
        require(len(v) == n, "计时缺失")
        timing[k] = dict(median_us=(v[n//2] + v[(n-1)//2]) / 2000,
                         p95_us=v[(n*95+99)//100-1] / 1000)
    result = dict(plan=fingerprint(cfg), sessions=len(tids), checks=probes, timing=timing, **complete_groups(totals))
    require(json.loads((root / "summary.json").read_bytes()) == json.loads(json.dumps(result)),
            "独立复算不符")
    return dict(ok=True, workers=len(workers), positions=len(positions), examples=examples,
                summary_sha=fingerprint(result), **result)


if __name__ == "__main__":
    from loguru import logger
    logger.disable("tau2")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = inspect(args.out, args.traces)
    destination = args.out / "audit.json"
    if destination.exists():
        require(json.loads(destination.read_bytes()) == report, "已有复算不一致")
    else:
        with destination.open("x") as f:
            json.dump(report, f, ensure_ascii=False, sort_keys=True, indent=2)
    print(json.dumps(report, ensure_ascii=False))
