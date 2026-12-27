"""固定 τ-Bench 英文 retail v2.0.0。只在内存中执行模拟工具。"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess

from .cuts import Anchor, clock, digest, encode, plan, probes, project, prompt, verify

REV = "989d3285ae669e49503324bdb9981bf14fccedeb"
FILES = {
    "tasks.json": "8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8",
    "split_tasks.json": "ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20",
    "db.json": "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765",
    "policy.md": "2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467",
}
# 原始文件名字典序，与既有两仓核验口径相同。
TRACE_SHA = "55e2d2e1cd011457167fdd79d45e43c662950ab07a44db6d97f6a6e078f6bae0"
PILOT = {"0", "4", "44", "59", "98"}
METHODS = ("pairs", "time", "bound")


def preflight(traces: Path, pilot: bool) -> dict:
    from tau2.domains.retail import environment
    from tau2.domains.retail.utils import RETAIL_DB_PATH

    upstream = Path(environment.__file__).resolve().parents[4]
    data = Path(RETAIL_DB_PATH).parent
    if data.resolve() != upstream / "data/tau2/domains/retail":
        raise ValueError("上游数据目录不匹配")
    for name, expected in FILES.items():
        if sha256((data / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError("上游数据漂移")
    subprocess.run(["git", "-C", str(upstream), "diff", "--quiet", "--ignore-cr-at-eol",
                    REV, "--", "src/tau2"], check=True)
    if any(t.initial_state is not None for t in environment.get_tasks("base")):
        raise ValueError("此适配器只支持统一初态")
    splits = environment.get_tasks_split()
    train, test = set(splits["train"]), set(splits["test"])
    paths = sorted(traces.glob("*.json"))
    if (len(train) != 74 or len(test) != 40 or train & test or set(splits["base"]) != train | test
            or {p.stem for p in paths} != train | test or not PILOT <= train):
        raise ValueError("任务划分、缺失或多余轨迹")
    hashes = {p.stem: sha256(p.read_bytes()).hexdigest() for p in paths}
    if sha256(b"".join(bytes.fromhex(h) for h in hashes.values())).hexdigest() != TRACE_SHA:
        raise ValueError("冻结日志变化")
    jobs = {}
    for tid in sorted(PILOT if pilot else train | test, key=int):
        record = json.loads((traces / f"{tid}.json").read_bytes())
        if record["task_id"] != tid or record["mode"] != "half_duplex":
            raise ValueError("轨迹标识不匹配")
        messages = record["messages"]
        # 预定分母不依赖切分器的输出。
        groups = {str(i): len(m["tool_calls"]) for i, m in enumerate(messages)
                  if m["role"] == "assistant" and m.get("tool_calls")}
        jobs[tid] = dict(sha=hashes[tid], split="train" if tid in train else "test", groups=groups)
    if not pilot and (sum(len(j["groups"]) for j in jobs.values()) != 985 or
                      sum(sum(j["groups"].values()) for j in jobs.values()) != 994):
        raise ValueError("预定位置变化")
    return jobs


def db_sha(env) -> str:
    # 字典键顺序可变，列表顺序必须保留。复算另作逐字段比较。
    return digest(env.tools.db.model_dump(mode="json"))


def snapshot(env, base: dict) -> dict:
    now = env.tools.db.model_dump(mode="json")
    if set(now) != set(base) or any(now[k].keys() != base[k].keys() for k in base):
        raise ValueError("零售固定表不允许增删实体")
    changes = {table: {key: row for key, row in records.items() if row != base[table][key]}
               for table, records in now.items()}
    return {"base": FILES["db.json"], "changes": changes}


def restore(delta: dict):
    """装载经过绑定校验的增量。固定三张表，修改行仍由上游模型校验。"""
    from tau2.domains.retail.environment import get_environment

    if delta["base"] != FILES["db.json"] or set(delta["changes"]) != {"users", "orders", "products"}:
        raise ValueError("快照与基础库不一致")
    env = get_environment()
    for table, changes in delta["changes"].items():
        records = getattr(env.tools.db, table)
        for key, row in changes.items():
            records[key] = type(records[key]).model_validate(row)
    return env


def same_response(actual, expected):
    def decode(text):
        try:
            return json.loads(text)
        except (TypeError, ValueError):
            return text
    return (actual.id == expected.id and actual.error == expected.error and
            actual.requestor == expected.requestor and
            encode(decode(actual.content)) == encode(decode(expected.content)))


def execute(env, calls, replies) -> int:
    matched = 0
    for call, reply in zip(calls, replies, strict=True):
        if call.name == "calculate":
            expr = call.arguments["expression"]
            if len(expr) > 512 or "**" in expr:
                raise ValueError("不在冻结算式范围")
        actual = env.get_response(call)
        matched += int(same_response(actual, reply))
    return matched


def replay(raw: bytes, job: dict) -> dict:
    """从冻结记录提取任务。流式执行与独立的原生严格重放走不同路径。"""
    from time import perf_counter_ns as ns
    from tau2.data_model.simulation import SimulationRun
    from tau2.domains.retail.environment import get_environment
    from tau2.environment.toolkit import get_tool_types

    if sha256(raw).hexdigest() != job["sha"]:
        raise ValueError("轨迹输入漂移")
    messages = json.loads(raw)["messages"]
    sim = SimulationRun.model_validate_json(raw)
    cuts = plan(messages)
    if set(map(str, cuts)) != set(job["groups"]):
        raise ValueError("切分遗漏")
    live = get_environment()
    writes = {name for name, kind in get_tool_types(live.tools).items() if kind.value == "write"}
    base = live.tools.db.model_dump(mode="json")
    start_db = db_sha(live)
    empty = snapshot(live, base)
    end = get_environment()
    end.set_state(None, None, sim.messages, strict=True)
    final_db = db_sha(end)
    latest = snapshot(end, base)
    rows = []
    delta = empty
    written = 0
    for i in cuts:
        # 只在封闭的历史上构造任务。未来组仅供隔离的校准和续执行使用。
        t = ns()
        history = [project(m) for m in messages[:i]]
        package = {"history": history, "snapshot": delta}
        serialized = encode(package)
        build_ns = ns() - t

        t = ns()
        oracle = get_environment()
        oracle.set_state(None, None, sim.messages[:i], strict=True)
        strict_ns = ns() - t
        gold = db_sha(oracle)
        # 校验不信任任务自带的状态。从原始日志和全新官方环境签出参考摘要。
        expected = empty if not written else snapshot(oracle, base)
        anchor = Anchor(clock(messages[i]), digest(history), digest(expected))
        package = json.loads(serialized)
        t = ns()
        if not verify(package, anchor)[-1]:
            raise ValueError("原始任务未通过校验")
        fresh = restore(package["snapshot"])
        restore_ns = ns() - t
        restored = db_sha(fresh)
        if restored != gold:
            raise ValueError("重建库与官方前缀库冲突")
        calls = sim.messages[i].tool_calls
        stop = i + 1 + len(calls)
        replies = sim.messages[i + 1:stop]
        future = [project(m) for m in messages[i:stop]]
        other = latest if final_db != gold else empty if start_db != gold else None
        results = {}
        t = ns()
        for category, example in probes(package, future, other):
            results[category] = list(verify(example, anchor))
        probes_ns = ns() - t

        matched = execute(fresh, calls, replies)
        after = db_sha(fresh)
        t = ns()
        # 顺序执行实际调用，写操作才制作新差量，错误回包也保留。
        live_matches = execute(live, calls, replies)
        count = sum(c.name in writes for c in calls)
        if count:
            delta = snapshot(live, base)
        advance_ns = ns() - t
        if live_matches != matched:
            raise ValueError("续执行与连续运行不一致")
        rows.append(dict(cut=i, group=len(calls), writes=count, prior=written, errors=sum(
            bool(r.error) for r in replies), gold=gold, initial=start_db, final=final_db,
            restored=restored, matched=matched, after=after, checks=results,
            ns=dict(build=build_ns, advance=advance_ns, strict=strict_ns, restore=restore_ns,
                    probes=probes_ns), bundle=package, input=prompt(package["history"])))
        written += count
    for i, row in enumerate(rows):
        row["next_db"] = rows[i + 1]["gold"] if i + 1 < len(rows) else final_db
    return {"rows": rows, "sha": job["sha"], "split": job["split"], "task": sim.task_id}
