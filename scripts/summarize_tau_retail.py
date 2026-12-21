"""汇总一次完整正式运行。独立核对请求、回包、轨迹及自然语言评分的对应关系。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from run_tau_retail import DATA, MODEL, SEED, sha, valid_judgement

WRITES = {
    "cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
    "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
    "return_delivered_order_items",
}


def read(path):
    return json.loads(path.read_bytes())


def require(condition, what):
    if not condition:
        raise ValueError(what)


def verify_responses(trace, records, n_assertions):
    """对齐实际返回的消息 ID，检查同题只有一次有效判分。"""
    normal = trace["termination_reason"] in ("agent_stop", "user_stop")
    need_judge = bool(normal and n_assertions)
    require(sum(r["role"] == "judge" for r in records) == int(need_judge), "裁判响应数不符")
    require(all(r["response"]["model"] == MODEL.split("/")[-1] for r in records), "返回模型不符")
    if need_judge:
        require(records[-1]["role"] == "judge", "裁判时序错误")
        answer = records[-1]["response"]["choices"][0]["message"]["content"]
        require(valid_judgement(answer, n_assertions), "裁判响应不完整")
        saved = trace["reward_info"]["nl_assertions"]
        for raw, row in zip(json.loads(answer)["results"], saved, strict=True):
            require(raw["metExpectation"] is row["met"] and raw["reasoning"] == row["justification"]
                    and raw["expectedOutcome"] == row["nl_assertion"], "保存的判分和裁判回包不符")
    expected = [(r["role"], r["response"]["id"]) for r in records if r["role"] != "judge"]
    saved = [("agent" if m["role"] == "assistant" else m["role"], m["raw_data"]["id"])
             for m in trace["messages"] if m.get("raw_data")]
    require(expected == saved, "请求序列与实际对话不符")


def counts(rows):
    passed = sum(r["passed"] for r in rows)
    return {"n": len(rows), "passed": passed, "pass_1": passed / len(rows) if rows else None}


def write_checks(reference, messages):
    """独立诊断写工具。参数逐字比较，结果不参与官方得分。"""
    requested, executed = [], []
    open_calls = {}
    for msg in messages:
        if msg["role"] == "assistant":
            for call in msg.get("tool_calls") or []:
                if call["name"] in WRITES:
                    entry = (call["name"], call["arguments"])
                    requested.append(entry)
                    open_calls[call["id"]] = entry
        if msg["role"] == "tool" and msg.get("requestor", "assistant") == "assistant":
            entry = open_calls.pop(msg["id"], None)
            if entry and not msg.get("error") and msg.get("execution_status", "executed") == "executed":
                executed.append(entry)
    gold = [(a.name, a.arguments) for a in reference if a.name in WRITES]
    expected = [name for name, _ in gold]
    attempted = [name for name, _ in requested]
    accepted = [name for name, _ in executed]
    return {
        "reference_count": len(gold),
        "attempt_count": len(requested),
        "ok_count": len(executed),
        "attempt_names": expected == attempted,
        "ok_names": expected == accepted,
        "ok_exact": json.dumps(gold, sort_keys=True) == json.dumps(executed, sort_keys=True),
    }


def write_report(rows):
    writes = [r for r in rows if r["checks"]["reference_count"]]
    return {
        "reference_calls": sum(r["checks"]["reference_count"] for r in rows),
        "attempts": sum(r["checks"]["attempt_count"] for r in rows),
        "ok_responses": sum(r["checks"]["ok_count"] for r in rows),
        "reference_tasks": counts(writes),
        "attempt_sequence_matches": counts([r for r in writes if r["checks"]["attempt_names"]]),
        "ok_sequence_matches": counts([r for r in writes if r["checks"]["ok_names"]]),
        "ok_sequence_and_args_match": counts([r for r in writes if r["checks"]["ok_exact"]]),
        "name_match_but_failed_ids": [r["id"] for r in writes if r["checks"]["attempt_names"]
                                      and not r["passed"]],
        "different_sequence_or_args_but_passed_ids": [
            r["id"] for r in writes if not r["checks"]["ok_exact"] and r["passed"]
        ],
        "no_attempt_ids": [r["id"] for r in writes if r["checks"]["attempt_count"] == 0],
    }


def official_metrics(traces, tasks):
    from tau2.data_model.simulation import Results, SimulationRun, TextRunConfig
    from tau2.metrics.agent_metrics import compute_metrics
    from tau2.runner import get_info

    cfg = TextRunConfig(domain="retail", agent="llm_agent", user="user_simulator", num_trials=1,
                        llm_agent=MODEL, llm_user=MODEL, max_steps=200, max_errors=10, seed=SEED)
    simulations = []
    for task in tasks:
        sim = SimulationRun.model_validate_json(traces[task.id].read_text())
        sim.trial = 0
        simulations.append(sim)
    info = get_info(cfg, tasks=tasks)
    result = compute_metrics(Results(info=info, tasks=tasks, simulations=simulations))
    require(result.infra_error_count == 0, "存在基础设施错误，不能声称整组完成")
    return {"pass_hat_1": float(result.pass_hat_ks[1]), "average_reward": float(result.avg_reward)}


def summarise(run, *, partial=False):
    from tau2.domains.retail.environment import get_tasks, get_tasks_split
    from tau2.domains.retail.utils import RETAIL_TASK_SET_PATH

    frozen = read(run / "manifest.json")
    # 94ba33f 为本次正式运行器。后续版本额外保护了裁判响应已保存时的恢复路径。
    require(frozen["source_sha256"] in {
        sha(Path(__file__).with_name("run_tau_retail.py").read_bytes()),
        "3d490b72df8391b27636c835848f89c09f4eb1b1704494873bce5fc410cf71df",
    }, "未知的运行器指纹")
    require(frozen["dataset"] == DATA and frozen["seed"] == SEED, "批次配置错误")
    require(all(frozen[k] == MODEL for k in ("model", "user", "judge")), "角色模型不符")
    for name, checksum in DATA.items():
        require(sha(Path(RETAIL_TASK_SET_PATH).with_name(name).read_bytes().replace(b"\r\n", b"\n"))
                == checksum, "资源指纹不符")
    splits = get_tasks_split()
    tasks = {task.id: task for task in get_tasks("base")}
    require(set(tasks) == set(frozen["task_ids"]) == set(splits["base"]) and len(tasks) == 114, "题数不符")
    traces = {p.stem: p for p in (run / "traces").glob("*.json")}
    require(set(traces) <= set(tasks), "有未知题号")
    if not partial:
        require(set(traces) == set(tasks), "本批未完整结束")
        require({p.name for p in (run / "calls").iterdir() if p.is_dir()} == set(tasks), "请求目录不符")

    billed = {role: Counter() for role in ("agent", "user", "judge")}
    statuses = Counter()
    rows = []
    digest = hashlib.sha256()
    for tid in sorted(traces, key=int):
        criteria = tasks[tid].evaluation_criteria
        ref = {a.name for a in criteria.actions or []} & WRITES
        raw = traces[tid].read_bytes()
        digest.update((tid + ":" + sha(raw) + "\n").encode())
        tr = json.loads(raw)
        require(tr["task_id"] == tid, "编号不符")
        require(tr["seed"] == SEED and sha(tr["policy"].encode()) == DATA["policy.md"], "策略或种子不符")
        pending = read(run / "pending" / f"{tid}.json")
        require({**pending, "reward_info": tr["reward_info"]} == tr, "评分前后对话变化")
        path = run / "calls" / tid
        parts = sorted(path.glob("*.json"))
        require([p.stem for p in parts] == [f"{i:04d}" for i in range(len(parts))], "回包序号不连续")
        records = [read(p) for p in parts]
        try:
            verify_responses(tr, records, len(criteria.nl_assertions or []))
        except ValueError as exc:
            raise ValueError(f"任务 {tid} 的{exc}") from exc
        attempts = [read(p) for p in path.glob("*.usage")]
        success = Counter((r["role"], r["input"], r["output"]) for r in attempts if r["status"] == "ok")
        recorded = Counter((r["role"], r["response"]["usage"]["prompt_tokens"],
                            r["response"]["usage"]["completion_tokens"]) for r in records)
        require(success == recorded, "调用账本不匹配")
        for a in attempts:
            role = billed[a["role"]]
            role["attempts"] += 1
            role["responses"] += int(a["status"] == "ok")
            role["prompt_tokens"] += a["input"]
            role["completion_tokens"] += a["output"]
            statuses[a["status"]] += 1
        s = tr["reward_info"]["reward"]
        require(s in (0, 1), "无效得分")
        rows.append({"id": tid, "passed": int(s), "writes": ref, "nl": bool(criteria.nl_assertions),
                     "checks": write_checks(criteria.actions or [], tr["messages"])})
    groups = {}
    for name, ids in splits.items():
        subset = [r for r in rows if r["id"] in ids]
        groups[name] = {
            **counts(subset),
            "nl_required": counts([r for r in subset if r["nl"]]),
            "no_nl_required": counts([r for r in subset if not r["nl"]]),
            "write_diagnostics": write_report(subset),
            "write_kinds": {k: counts([r for r in subset if len(r["writes"]) in ns])
                            for k, ns in (("none", (0,)), ("one", (1,)), ("multiple", range(2, 8)))},
            "overlapping_reference_tools": {tool: counts([r for r in subset if tool in r["writes"]])
                                            for tool in sorted(WRITES)},
        }
        if subset:
            check = official_metrics(traces, [tasks[r["id"]] for r in subset])
            require(abs(check["pass_hat_1"] - groups[name]["pass_1"]) < 1e-10, "官方统计未能复现")
            groups[name]["official_metrics"] = check
    return {
        "protocol": "tau2 2.0.0 retail base, English, custom model stack, one trial, ALL",
        "complete": not partial and len(rows) == 114,
        "trajectory_set_sha256": digest.hexdigest(),
        "context_replay_sha256": hashlib.sha256(b"".join(
            hashlib.sha256(traces[k].read_bytes()).digest() for k in sorted(traces, key=lambda x: x+".json")
        )).hexdigest(),
        "settings": {k: v for k, v in frozen.items() if k != "task_ids"},
        "role_usage": billed, "request_status": dict(statuses), "splits": groups,
        "failed_ids": [r["id"] for r in rows if not r["passed"]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = summarise(args.run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(result["splits"]["base"])
