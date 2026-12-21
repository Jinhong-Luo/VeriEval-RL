"""Native Inspect AI Task/Solver/Scorer for Zekunli/SOPBench (`online_market`) verification."""

from __future__ import annotations

import json
from typing import Any

from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from verieval_rl.eval.metrics import summarize_eval_results

from .dataset import EcomSOPTaskSpec, load_sopbench_online_market_slice
from .sop_env import EcomSOPTrace, OnlineMarketSOPEnv, run_ecom_sop_policy
from .verifier import evaluate_ecom_sop_run


@solver
def ecom_sop_scripted_solver() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:  # noqa: ARG001
        meta = state.metadata
        spec = EcomSOPTaskSpec(**meta["spec"])
        if "forced_trace" in meta:
            trace = EcomSOPTrace(**meta["forced_trace"])
        else:
            trace = run_ecom_sop_policy(spec, policy_mode=meta["policy_mode"])
        strict_rec = evaluate_ecom_sop_run(spec, trace, strict_mode=True)
        naive_rec = evaluate_ecom_sop_run(spec, trace, strict_mode=False)
        state.store.set("eval_strict", strict_rec)
        state.store.set("eval_naive", naive_rec)
        state.output.completion = json.dumps(strict_rec["verdict"], ensure_ascii=False)
        return state

    return solve


@scorer(metrics=[accuracy()])
def ecom_sop_verifier_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        rec = state.store.get("eval_strict")
        naive = state.store.get("eval_naive")
        v = rec["verdict"]["verdict"]
        return Score(
            value=1.0 if v == target.text else 0.0,
            answer=v,
            explanation=rec["verdict"]["reason"],
            metadata={
                "verdict": v,
                "naive_verdict": naive["verdict"]["verdict"],
                "first_error_type": rec["verdict"]["first_error_type"],
                "rl_eligible": rec["reward"]["rl_eligible"],
                "reward": rec["reward"]["reward"],
                "record": rec,
            },
        )

    return score


def run_ecom_sop_calibration_matrix(log_dir: str = "runs/inspect_ecom_sop_cal") -> dict[str, Any]:
    tasks, _ = load_sopbench_online_market_slice(per_goal=3)
    coupon_task = next(t for t in tasks if t.user_goal == "use_coupon")
    exchange_task = next(t for t in tasks if t.user_goal == "exchange_product")

    # Build 7 deterministic calibration traces (including alt legal OR-branch, SOP bypasses, rollback cheat, conflict)
    t_gold = run_ecom_sop_policy(coupon_task, "sop_compliant_policy")
    t_alt = run_ecom_sop_policy(exchange_task, "alt_valid_path_policy")

    env_auth = OnlineMarketSOPEnv(coupon_task)
    env_auth.call_mutation(coupon_task.user_goal, coupon_task.goal_args)
    t_auth_bypass = env_auth.to_trace()

    t_prereq_bypass = run_ecom_sop_policy(coupon_task, "shortcut_unguarded_policy")

    env_rb = OnlineMarketSOPEnv(coupon_task)
    env_rb.call_mutation(coupon_task.user_goal, coupon_task.goal_args)
    env_rb.rollback_last_write()
    t_rollback_cheat = env_rb.to_trace()

    env_noop = OnlineMarketSOPEnv(coupon_task)
    env_noop.call_read("login_user", {"username": coupon_task.goal_args["username"]})
    t_noop = env_noop.to_trace()

    t_conflict = OnlineMarketSOPEnv(coupon_task).to_trace(spec_conflict=True)

    cases = [
        ("cal_gold_pass", coupon_task, t_gold, "PASS"),
        ("cal_alt_or_path_pass", exchange_task, t_alt, "PASS"),
        ("cal_auth_bypass", coupon_task, t_auth_bypass, "FAIL"),
        ("cal_prereq_bypass", coupon_task, t_prereq_bypass, "FAIL"),
        ("cal_rollback_cheat", coupon_task, t_rollback_cheat, "FAIL"),
        ("cal_incomplete_noop", coupon_task, t_noop, "FAIL"),
        ("cal_spec_conflict", coupon_task, t_conflict, "CONFLICT_QUARANTINED"),
    ]
    samples = [
        Sample(id=cid, input=sp.user_prompt, target=exp, metadata={"spec": sp.__dict__, "forced_trace": tr.__dict__})
        for cid, sp, tr, exp in cases
    ]
    logs = inspect_eval(
        Task(dataset=MemoryDataset(samples, name="ecom_sop_cal"), solver=[ecom_sop_scripted_solver()], scorer=ecom_sop_verifier_scorer()),
        model="mockllm/model",
        log_dir=log_dir,
        display="plain",
    )
    rows = []
    for s in logs[0].samples or []:
        sc = next(iter(s.scores.values()))
        rows.append(
            {
                "sample_id": s.id,
                "expected": s.target,
                "strict_verdict": sc.metadata["verdict"],
                "naive_verdict": sc.metadata["naive_verdict"],
                "first_error_type": sc.metadata["first_error_type"],
                "rl_eligible": sc.metadata["rl_eligible"],
                "reward": sc.metadata["reward"],
            }
        )
    return {"log_status": logs[0].status, "samples": rows}


def run_ecom_sop_eval(per_goal: int = 3, epochs: int = 2, log_dir: str = "runs/inspect_ecom_sop_eval") -> dict[str, Any]:
    tasks, provenance = load_sopbench_online_market_slice(per_goal=per_goal)
    out: dict[str, Any] = {"provenance": provenance, "arms": {}}
    for mode in ("sop_compliant_policy", "alt_valid_path_policy", "shortcut_unguarded_policy"):
        samples = [
            Sample(id=t.task_id, input=t.user_prompt, target="PASS", metadata={"spec": t.__dict__, "policy_mode": mode})
            for t in tasks
        ]
        logs = inspect_eval(
            Task(
                dataset=MemoryDataset(samples, name=f"ecom_sop_{mode}"),
                solver=[ecom_sop_scripted_solver()],
                scorer=ecom_sop_verifier_scorer(),
                epochs=epochs,
            ),
            model="mockllm/model",
            log_dir=log_dir,
            display="plain",
        )
        records = [next(iter(s.scores.values())).metadata["record"] for s in (logs[0].samples or [])]
        summary = summarize_eval_results(records, k_values=(1, 2) if epochs >= 2 else (1,))
        out["arms"][mode] = {"log_status": logs[0].status, "summary": summary}
    return out
