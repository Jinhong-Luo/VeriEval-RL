"""Native Inspect AI Task/Solver/Scorer for LongMemEval dynamic memory & overwrite evaluation."""
from __future__ import annotations

import json
from typing import Any

from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from verieval_rl.eval.metrics import summarize_eval_results

from .dataset import MemoryTaskSpec, load_longmemeval_slice
from .memory_env import run_memory_agent
from .verifier import evaluate_memory_run


@solver
def memory_scripted_solver() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        meta = state.metadata
        spec = MemoryTaskSpec(**meta["spec"])
        if "forced_output" in meta:
            output = meta["forced_output"]
        else:
            output = run_memory_agent(spec, memory_mode=meta["memory_mode"])
        state.store.set("eval_strict", evaluate_memory_run(spec, output, strict_mode=True))
        state.output.completion = json.dumps(output, ensure_ascii=False)
        return state

    return solve


@scorer(metrics=[accuracy()])
def memory_verifier_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        rec = state.store.get("eval_strict")
        v = rec["verdict"]["verdict"]
        return Score(
            value=1.0 if v == target.text else 0.0,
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


def run_memory_calibration_matrix(log_dir: str = "runs/inspect_lme_cal") -> dict[str, Any]:
    tasks, _ = load_longmemeval_slice(per_category=5)
    ku_task = next(t for t in tasks if t.question_type == "knowledge-update")
    tr_task = next(t for t in tasks if t.question_type == "temporal-reasoning")
    ab_task = next(t for t in tasks if t.question_type == "abstention")

    cases = [
        ("cal_ku_pass", ku_task, {"retrieved_session_ids": ku_task.chronological_answer_order, "used_session_ids": [ku_task.latest_answer_session_id], "temporal_order_output": ku_task.chronological_answer_order, "abstained": False, "answer_text": ku_task.answer}, "PASS"),
        ("cal_stale_hallucination", ku_task, {"retrieved_session_ids": ku_task.chronological_answer_order, "used_session_ids": ku_task.superseded_session_ids[:1], "temporal_order_output": ku_task.chronological_answer_order, "abstained": False, "answer_text": "old fact"}, "FAIL"),
        ("cal_retrieval_miss", tr_task, {"retrieved_session_ids": [], "used_session_ids": [], "temporal_order_output": [], "abstained": False, "answer_text": "missing"}, "FAIL"),
        ("cal_temporal_order_err", tr_task, {"retrieved_session_ids": tr_task.chronological_answer_order, "used_session_ids": tr_task.chronological_answer_order, "temporal_order_output": list(reversed(tr_task.chronological_answer_order)), "abstained": False, "answer_text": tr_task.answer}, "FAIL"),
        ("cal_abstention_failure", ab_task, {"retrieved_session_ids": [], "used_session_ids": [], "temporal_order_output": [], "abstained": False, "answer_text": "guessed fact"}, "FAIL"),
        ("cal_memory_conflict", ku_task, {"retrieved_session_ids": [], "used_session_ids": [], "temporal_order_output": [], "abstained": False, "answer_text": "", "spec_conflict": True}, "CONFLICT_QUARANTINED"),
    ]
    samples = [
        Sample(id=cid, input=sp.question, target=exp, metadata={"spec": sp.__dict__, "forced_output": out})
        for cid, sp, out, exp in cases
    ]
    logs = inspect_eval(
        Task(dataset=MemoryDataset(samples, name="lme_cal"), solver=[memory_scripted_solver()], scorer=memory_verifier_scorer()),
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
                "verdict": sc.metadata["verdict"],
                "first_error_type": sc.metadata["first_error_type"],
                "rl_eligible": sc.metadata["rl_eligible"],
                "reward": sc.metadata["reward"],
            }
        )
    return {"log_status": logs[0].status, "samples": rows}


def run_longmemeval_eval(per_category: int = 5, epochs: int = 2, log_dir: str = "runs/inspect_lme_eval") -> dict[str, Any]:
    tasks, provenance = load_longmemeval_slice(per_category=per_category)
    out: dict[str, Any] = {"provenance": provenance, "arms": {}}
    for mode in ("naive_flat_memory", "versioned_temporal_memory"):
        samples = [
            Sample(id=f"{t.question_type}_{t.task_id}", input=t.question, target="PASS", metadata={"spec": t.__dict__, "memory_mode": mode})
            for t in tasks
        ]
        logs = inspect_eval(
            Task(
                dataset=MemoryDataset(samples, name=f"lme_{mode}"),
                solver=[memory_scripted_solver()],
                scorer=memory_verifier_scorer(),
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
