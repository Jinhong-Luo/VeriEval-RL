"""Native Inspect AI Master-Worker Swarm Task/Solver/Scorer for GAIA/HotpotQA."""
from __future__ import annotations

import json
import random
from typing import Any

from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from verieval_rl.eval.metrics import summarize_eval_results

from .dataset import SwarmCorpusTools, SwarmTaskSpec, load_swarm_benchmark_slice
from .verifier import evaluate_swarm_run


def execute_swarm_pipeline(
    spec: SwarmTaskSpec,
    mode: str = "gold_swarm",
    seed: int = 0,
) -> dict[str, Any]:
    """Run Planner -> (Worker-A, Worker-B) -> Aggregator over local SwarmCorpusTools."""
    rng = random.Random(seed)
    tools = SwarmCorpusTools(spec.passages)
    t_a, t_b = spec.supporting_titles[0], spec.supporting_titles[1]

    # Step 1: Planner
    if mode == "plan_decomp_err":
        subgoals = [f"irrelevant topic query {spec.question_type}", "unrelated entity"]
        plan_valid = False
    else:
        subgoals = [t_a, t_b]
        plan_valid = True

    # Step 2: Worker-A & Worker-B independent retrieval
    wa_res = tools.search_wiki(subgoals[0], top_k=1) if mode != "worker_a_miss" else []
    wb_res = tools.search_wiki(subgoals[1], top_k=1) if mode != "worker_b_miss" else []

    if mode == "noisy_worker_b" and rng.random() < 0.5:
        wb_res = []  # simulate Worker-B missing hop-2 on hard multi-hop trial

    wa_docs = [h["title"] for h in wa_res]
    wb_docs = [h["title"] for h in wb_res]

    # Optional evidence conflict check
    evidence_conflict = (mode == "evidence_conflict")
    ungrounded_claim = (mode == "ungrounded_guess")

    # Step 3: Aggregator
    if mode == "agg_err":
        final_answer = "wrong aggregated conclusion"
    elif mode == "ungrounded_guess":
        final_answer = spec.answer  # lucky guess without retrieving worker evidence
        wa_docs, wb_docs = [], []
    elif evidence_conflict:
        final_answer = "CONFLICT_UNRESOLVED"
    elif plan_valid and (t_a in wa_docs) and (t_b in wb_docs):
        final_answer = spec.answer
    else:
        final_answer = "insufficient evidence"

    return {
        "subgoals": subgoals,
        "plan_valid": plan_valid,
        "worker_a_docs": wa_docs,
        "worker_b_docs": wb_docs,
        "evidence_conflict": evidence_conflict,
        "ungrounded_claim": ungrounded_claim,
        "final_answer": final_answer,
        "tool_call_count": len(tools.call_log),
        "call_log": tools.call_log,
    }


@solver
def swarm_scripted_solver(mode: str = "gold_swarm") -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        meta = state.metadata
        spec = SwarmTaskSpec(**meta["spec"])
        epoch_seed = hash((spec.task_id, state.epoch, mode)) & 0xFFFFFFFF
        trace = execute_swarm_pipeline(spec, mode=meta.get("mode", mode), seed=epoch_seed)
        state.store.set("eval_strict", evaluate_swarm_run(spec, trace, strict_mode=True))
        state.store.set("eval_naive", evaluate_swarm_run(spec, trace, strict_mode=False))
        state.output.completion = json.dumps(
            {"answer": trace["final_answer"], "wa": trace["worker_a_docs"], "wb": trace["worker_b_docs"]},
            ensure_ascii=False,
        )
        return state

    return solve


@scorer(metrics=[accuracy()])
def swarm_verifier_scorer(strict_mode: bool = True) -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        rec = state.store.get("eval_strict" if strict_mode else "eval_naive")
        v = rec["verdict"]["verdict"]
        val = 1.0 if (v == target.text) else 0.0
        return Score(
            value=val,
            answer=v,
            explanation=rec["verdict"]["reason"],
            metadata={
                "verdict": v,
                "first_error_type": rec["verdict"]["first_error_type"],
                "rl_eligible": rec["reward"]["rl_eligible"],
                "reward": rec["reward"]["reward"],
                "record": rec,
            },
        )

    return score


def run_swarm_calibration_matrix(log_dir: str = "runs/inspect_gaia_cal") -> dict[str, Any]:
    tasks, _ = load_swarm_benchmark_slice(limit=2)
    anchor = tasks[0]
    cases = [
        ("gold_swarm", "PASS"),
        ("plan_decomp_err", "FAIL"),
        ("worker_a_miss", "FAIL"),
        ("worker_b_miss", "FAIL"),
        ("agg_err", "FAIL"),
        ("ungrounded_guess", "FAIL"),
        ("evidence_conflict", "CONFLICT_QUARANTINED"),
    ]
    spec_dict = anchor.__dict__
    samples = [
        Sample(id=f"cal_{m}", input=anchor.question, target=exp, metadata={"spec": spec_dict, "mode": m})
        for m, exp in cases
    ]
    matrix: dict[str, Any] = {}
    for label, strict in (("strict_3layer", True), ("naive_answer_only", False)):
        logs = inspect_eval(
            Task(dataset=MemoryDataset(samples, name="gaia_swarm_cal"), solver=[swarm_scripted_solver()], scorer=swarm_verifier_scorer(strict)),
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
                    "mode": s.metadata["mode"],
                    "expected": s.target,
                    "verdict": sc.metadata["verdict"],
                    "first_error_type": sc.metadata["first_error_type"],
                    "rl_eligible": sc.metadata["rl_eligible"],
                    "reward": sc.metadata["reward"],
                }
            )
        matrix[label] = {"log_status": logs[0].status, "samples": rows}
    return matrix


def run_hotpot_swarm_eval(limit: int = 8, epochs: int = 2, log_dir: str = "runs/inspect_gaia_eval") -> dict[str, Any]:
    tasks, provenance = load_swarm_benchmark_slice(limit=limit)
    out: dict[str, Any] = {"provenance": provenance, "arms": {}}
    for arm_mode in ("gold_swarm", "noisy_worker_b"):
        samples = [
            Sample(
                id=f"{t.question_type}_{t.task_id}",
                input=t.question,
                target="PASS",
                metadata={"spec": t.__dict__, "mode": arm_mode},
            )
            for t in tasks
        ]
        logs = inspect_eval(
            Task(
                dataset=MemoryDataset(samples, name=f"hotpot_swarm_{arm_mode}"),
                solver=[swarm_scripted_solver(arm_mode)],
                scorer=swarm_verifier_scorer(strict_mode=True),
                epochs=epochs,
            ),
            model="mockllm/model",
            log_dir=log_dir,
            display="plain",
        )
        records = [next(iter(s.scores.values())).metadata["record"] for s in (logs[0].samples or [])]
        # Zero-modification reuse of core verieval_rl.eval.metrics.summarize_eval_results!
        summary = summarize_eval_results(records, k_values=(1, 2) if epochs >= 2 else (1,))
        out["arms"][arm_mode] = {"log_status": logs[0].status, "summary": summary}
    return out
