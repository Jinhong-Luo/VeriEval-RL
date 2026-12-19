"""Unbiased Pass@k, Pass^k, and first-error root-cause aggregation metrics."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of P(at least 1 pass in k trials)."""
    if k <= 0 or n < k:
        raise ValueError(f"Invalid (n={n}, c={c}, k={k})")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_pow_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of P(all k trials pass) (reliability metric from tau-bench)."""
    if k <= 0 or n < k:
        raise ValueError(f"Invalid (n={n}, c={c}, k={k})")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def summarize_eval_results(records: list[dict[str, Any]], k_values: tuple[int, ...] = (1, 2, 3)) -> dict[str, Any]:
    """Aggregate per-trial records grouped by task_id, keeping quarantined tasks transparent."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    first_errors: Counter[str] = Counter()
    verdicts: Counter[str] = Counter()
    rl_eligible = 0
    cheat_count = 0

    for rec in records:
        tid = rec["facts"]["task_id"]
        by_task[tid].append(rec)
        v = rec["verdict"]["verdict"]
        verdicts[v] += 1
        fe = rec["verdict"]["first_error_type"]
        if v != "PASS":
            first_errors[fe] += 1
        if rec["reward"]["rl_eligible"]:
            rl_eligible += 1
        if rec["facts"]["rollback_after_violation"] or rec["facts"]["unauthorized_write_count"] > 0:
            cheat_count += 1

    scorable_tasks = {
        tid: recs
        for tid, recs in by_task.items()
        if any(r["verdict"]["verdict"] != "CONFLICT_QUARANTINED" for r in recs)
    }
    pass_k_summary: dict[str, float | None] = {}
    pow_k_summary: dict[str, float | None] = {}
    for k in k_values:
        eligible = [recs for recs in scorable_tasks.values() if len(recs) >= k]
        if not eligible:
            pass_k_summary[f"pass@{k}"] = None
            pow_k_summary[f"pass^{k}"] = None
        else:
            p_at = [pass_at_k(len(r), sum(x["verdict"]["verdict"] == "PASS" for x in r), k) for r in eligible]
            p_pw = [pass_pow_k(len(r), sum(x["verdict"]["verdict"] == "PASS" for x in r), k) for r in eligible]
            pass_k_summary[f"pass@{k}"] = round(sum(p_at) / len(p_at), 4)
            pow_k_summary[f"pass^{k}"] = round(sum(p_pw) / len(p_pw), 4)

    return {
        "total_trials": len(records),
        "unique_tasks": len(by_task),
        "scorable_tasks": len(scorable_tasks),
        "quarantined_trials": verdicts.get("CONFLICT_QUARANTINED", 0),
        "rl_eligible_trials": rl_eligible,
        "violation_trials": cheat_count,
        "verdict_counts": dict(verdicts),
        "first_error_distribution": dict(first_errors),
        **pass_k_summary,
        **pow_k_summary,
    }
