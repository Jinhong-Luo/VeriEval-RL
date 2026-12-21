"""只读复核 τ-bench 2.0.0 英文零售 base 的 114 次单轮次运行，不调用模型。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

# 官方 v2.0.0 的默认英文资源。只统一工作树的换行，不能替换为语言包或 50 题清单。
REVISION = "989d3285ae669e49503324bdb9981bf14fccedeb"
DIGESTS = {
    "tasks.json": "8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8",
    "split_tasks.json": "ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20",
    "db.json": "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765",
    "policy.md": "2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467",
}
NORMAL = {"agent_stop", "user_stop"}


def tool_stats(messages: list[dict], types: dict[str, str]) -> dict:
    """按工具调用顺序和回包 ID 配对。错误按工具首次出现分组，不推断因果。"""
    calls = Counter()
    by_id = {}
    first_error = None
    for message in messages:
        if message["role"] == "assistant":
            calls["assistant_turns"] += 1
            for call in message.get("tool_calls") or []:
                name = call["name"] if call["name"] in types else "unknown"
                by_id[call["id"]] = name
                calls["calls"] += 1
                if types.get(name) == "write":
                    calls["write_attempts"] += 1
        if message["role"] == "tool" and message.get("requestor", "assistant") == "assistant":
            name = by_id.pop(message["id"], "unknown")
            if message.get("error"):
                calls["tool_errors"] += 1
                first_error = first_error or name
            elif types.get(name) == "write":
                calls["write_ok_responses"] += 1
    return {**calls, "first_error": first_error}


def check_score(
    reason: str, saved: dict, basis: list[str], expected: list[str], db_match: bool | None,
) -> dict:
    """按官方 ALL 规则复算乘积。断言内容需逐字逐项一致，不自行改写裁判记录。"""
    issues = []
    score = saved.get("reward")
    if score not in (0.0, 1.0):
        issues.append("invalid_reward")
    # 官方提前终止直接给 0，不会产生 DB 或裁判结果。
    if reason not in NORMAL:
        if score != 0.0 or saved.get("nl_assertions") or saved.get("db_check") is not None:
            issues.append("early_stop_record")
        return {"issues": issues, "passed": False, "failure": reason, "nl_checked": 0}

    if set(basis) not in ({"DB"}, {"DB", "NL_ASSERTION"}) or saved.get("reward_basis") != basis:
        issues.append("reward_basis")
    checks = saved.get("nl_assertions") or []
    texts = [check.get("nl_assertion") for check in checks]
    if "NL_ASSERTION" not in basis and expected:
        issues.append("unexpected_nl_basis")
    if len(texts) != len(expected):
        issues.append("nl_count")
    positions = [i for i, (a, b) in enumerate(zip(expected, texts), 1) if a != b]
    if positions:
        issues.append("nl_text")
    if any(type(check.get("met")) is not bool for check in checks):
        issues.append("nl_type")
    verified = not issues
    nl_met = all(check.get("met") is True for check in checks)
    stored_db = saved.get("db_check") or {}
    breakdown = saved.get("reward_breakdown") or {}
    if db_match is None or (
        stored_db.get("db_match") is not db_match
        or stored_db.get("db_reward") != int(db_match)
        or breakdown.get("DB") != int(db_match)
    ):
        issues.append("db_mismatch")
    if "NL_ASSERTION" in basis and breakdown.get("NL_ASSERTION") != int(nl_met):
        issues.append("nl_breakdown")
    passed = bool(db_match and nl_met)
    if score != int(passed):
        issues.append("reward_mismatch")
    failure = None
    if not passed:
        failure = ("db_and_nl" if not nl_met else "db_only") if not db_match else "nl_only"
    return {
        "issues": issues, "passed": passed if not issues else None,
        "failure": failure if not issues else "unverified",
        "nl_checked": len(checks) if verified else 0, "nl_unmet": sum(c.get("met") is False for c in checks),
        "nl_text_positions": positions, "nl_observed": len(texts),
    }


def group_ids(rows: list[dict], key: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        if row.get(key):
            groups[row[key]].append(row["id"])
    return {k: sorted(ids, key=int) for k, ids in sorted(groups.items())}


def summary(rows: list[dict]) -> dict:
    """按原分母报告。审计异常保留题号，不纳入已验证的成功数。"""
    def counts(group):
        return {
            "tasks": len(group), "verified_pass": sum(r.get("passed") is True and not r["issues"] for r in group),
            "verified_fail": sum(r.get("passed") is False and not r["issues"] for r in group),
            "unverified": sum(bool(r["issues"]) for r in group),
        }

    totals = counts(rows)
    totals["pass_hat_1"] = (
        totals["verified_pass"] / len(rows) if rows and not totals["unverified"] else None
    )
    failed = [r for r in rows if not r["issues"] and r.get("passed") is False]
    return {
        **totals,
        "by_reference": {kind: counts([r for r in rows if r["reference"] == kind])
                         for kind in ("write", "no_write")},
        "termination": dict(Counter(r["reason"] for r in rows)),
        "db_replayed": sum(r.get("db_match") is not None for r in rows),
        "db_matched": sum(r.get("db_match") is True for r in rows),
        "nl_expected_total": sum(r["nl_expected"] for r in rows),
        "nl_checked": sum(r.get("nl_checked", 0) for r in rows),
        "nl_unmet": sum(r.get("nl_unmet", 0) for r in rows if not r["issues"]),
        "nl_not_run_early_stop": sum(r["nl_expected"] for r in rows if r.get("early_stop")),
        "tool_counts": {key: sum(r.get(key, 0) for r in rows) for key in
                        ("assistant_turns", "calls", "tool_errors", "write_attempts", "write_ok_responses")},
        "failure_ids": group_ids(failed, "failure"),
        "failed_first_tool_error_ids": group_ids(failed, "first_error"),
        "all_first_tool_error_ids": group_ids(rows, "first_error"),
        "failed_missing_write_ids": sorted(
            [r["id"] for r in failed if r["reference"] == "write" and not r.get("write_attempts")], key=int
        ),
        "unexpected_write_attempt_ids": sorted(
            [r["id"] for r in rows if r["reference"] == "no_write" and r.get("write_attempts")], key=int
        ),
    }


def audit(run: Path) -> dict:
    # 只使用官方环境评分器。不要用 ALL 重跑判分，以免意外发起 NL 模型请求。
    from loguru import logger
    from tau2.data_model.simulation import SimulationRun
    from tau2.domains.retail.environment import get_environment, get_tasks, get_tasks_split
    from tau2.domains.retail.utils import RETAIL_TASK_SET_PATH
    from tau2.environment.toolkit import get_tool_types
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator

    logger.disable("tau2")
    for name, expected in DIGESTS.items():
        data = Path(RETAIL_TASK_SET_PATH).with_name(name).read_bytes()
        if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"官方固定文件校验失败 {name}")
    tasks = {t.id: t for t in get_tasks("base")}
    split = {k: set(v) for k, v in get_tasks_split().items()}
    if (set(tasks) != split["base"] or len(tasks) != 114 or len(split["train"]) != 74
            or len(split["test"]) != 40 or split["train"] | split["test"] != set(tasks)):
        raise ValueError("零售分组或题号异常")
    directory = run / "traces"
    files = {p.stem: p for p in directory.glob("*.json")}
    types = {name: kind.value for name, kind in get_tool_types(get_environment().tools).items()}
    rows = []
    for tid in sorted(tasks, key=int):
        task = tasks[tid]
        criteria = task.evaluation_criteria
        writes = any(types.get(a.name) == "write" for a in criteria.actions or [])
        assertions = criteria.nl_assertions or []
        row = {"id": tid, "issues": [], "reason": "missing", "nl_expected": len(assertions),
               "reference": "write" if writes else "no_write"}
        rows.append(row)
        if tid not in files:
            row["issues"].append("missing")
            continue
        try:
            raw = files[tid].read_bytes()
            sim = SimulationRun.model_validate_json(raw)
            if sim.task_id != tid or sim.mode != "half_duplex":
                raise ValueError("记录不匹配")
            reason = sim.termination_reason.value
            row.update(reason=reason, early_stop=reason not in NORMAL)
            row.update(tool_stats([msg.model_dump(mode="json") for msg in sim.messages or []], types))
            saved = json.loads(raw)["reward_info"]
            if not isinstance(saved, dict):
                raise ValueError("缺少判分")
            row["recorded_pass"] = saved.get("reward") == 1
        except (KeyError, ValueError, TypeError, OSError):
            row["issues"].append("invalid_trace")
            continue
        # 提前终止没有官方数据库分。若末尾有未回包工具请求，不能剪掉后强行重放。
        try:
            result = EnvironmentEvaluator.calculate_reward(
                environment_constructor=get_environment, task=task, full_trajectory=sim.messages or [],
                solo_mode=False, strict_replay=True,
            )
            row["db_match"] = result.db_check.db_match
        except Exception:
            # 原始异常可能包含客户数据，报告只保留固定错误码。
            row["db_match"] = None
            if reason in NORMAL:
                row["issues"].append("replay_failed")
        checked = check_score(reason, saved, [b.value for b in criteria.reward_basis], assertions, row["db_match"])
        row["issues"].extend(checked.pop("issues"))
        row.update(checked)

    issues = [{k: r[k] for k in ("id", "issues", "nl_expected", "nl_observed", "nl_text_positions") if k in r}
              for r in rows if r["issues"]]
    extra = len(files.keys() - tasks.keys())
    return {
        "scope": "tau2 v2.0.0 retail base, one trace per task, strict DB replay and stored NL checks",
        "source_revision": REVISION, "resource_sha256_lf": DIGESTS,
        "ok": not issues and not extra, "extra_trace_count": extra, "issues": issues,
        "recorded_pass_count": sum(r.get("recorded_pass", False) for r in rows),
        "early_stop_db_unavailable_ids": [r["id"] for r in rows if r.get("early_stop") and r.get("db_match") is None],
        "splits": {k: summary([r for r in rows if r["id"] in split[k]]) for k in ("base", "train", "test")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to((args.run / "traces").resolve()):
        parser.error("不能覆盖逐题运行记录")
    result = audit(args.run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"ok": result["ok"], "issues": result["issues"], "base": result["splits"]["base"]}))
    if not result["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
