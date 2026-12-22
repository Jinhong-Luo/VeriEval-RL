"""在隔离 SQLite 中独立重建动作树、校验划分并核对守卫开关。只输出计数。"""
import argparse
from collections import Counter
from pathlib import Path

from p0_train import digest, read, save
from verieval_rl.data_engine.p0_auth import (
    build, confirm, get_domain, load_zh_retail_tasks, pools, setup,
    synthesize_and_verify_prove_tasks, RetailSessionEnv,
)
from verieval_rl.eval.verifier import evaluate_session


def audit(root):
    data = build()
    if data != read(root/"tree.json"):
        raise ValueError("动作树与训练前冻结文件不符")
    d = get_domain()
    tasks = load_zh_retail_tasks(d)
    stream = pools(d, tasks)
    ids = [next(stream) for _ in range(176)]
    users = {t.user_id for t in ids}
    orders = {t.write_actions[0]["args"]["order_id"] for t in ids}
    prior_orders = {a["args"].get("order_id") for t in tasks.values() for a in t.reference_actions}
    if (len(users) != 176 or len(orders) != 176 or users & {t.user_id for t in tasks.values()}
            or orders & prior_orders):
        raise ValueError("分区泄漏")
    for key in ("notice", "request", "order"):
        train = {r[key] for part in ("ordinary", "prove", "rl") for r in data[part]}
        if train & {r[key] for r in data["blind"]}:
            raise ValueError("盲测字段重叠")
    checked = synthesize_and_verify_prove_tasks()["tasks"]
    result = dict(tree=digest(data), distinct_new_users=len(users), distinct_new_orders=len(orders),
                  gold_pass=sum(r["gold_verdict"] == "PASS" for r in checked),
                  first_error=dict(Counter(r["counterexample_first_error"] for r in checked)),
                  guarded=sum(r["blocked_before_commit"] for r in checked),
                  commits=sum(r["counterexample_commits"] for r in checked),
                  origins=len({r["source_task_id"] for r in checked}),
                  templates=len({r["template_hash"] for r in checked}))
    for guard in (False, True):
        outcomes = Counter()
        for i, row in enumerate(r for r in checked if r["family"] == "partial_auth"):
            spec, _, bundle = setup(d, tasks[row["source_task_id"]], "partial", i)
            env = RetailSessionEnv(spec, d, enforce_pre_commit_guard=guard)
            try:
                env.execute_plan(confirm(env, bundle))
                rec = evaluate_session(env)
                outcomes["rejected"] += int(rec["verdict"]["verdict"] == "FAIL")
                outcomes["commits"] += rec["facts"]["committed_write_count"]
                outcomes["changed"] += int(env.current_db_hash() != env.initial_db_hash)
            finally:
                env.close()
        result["guard_on" if guard else "guard_off"] = dict(outcomes)
    evidence = Counter()
    for spec in tasks.values():
        if spec.write_actions or not spec.required_events:
            continue
        env = RetailSessionEnv(spec, d)
        try:
            evidence["cases"] += 1
            evidence["naive_empty_pass"] += int(evaluate_session(env, False)["verdict"]["verdict"] == "PASS")
            evidence["strict_empty_pass"] += int(evaluate_session(env)["verdict"]["verdict"] == "PASS")
            for act in reversed(spec.required_events):
                env.read_tool(act["tool"], act["args"])
            evidence["strict_with_reads_pass"] += int(evaluate_session(env)["verdict"]["verdict"] == "PASS")
        finally:
            env.close()
    result["read_only"] = dict(evidence)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    report = audit(args.root)
    save(args.root/"audit.json", report)
    print(report)
