"""Native Inspect AI Task/Solver/Scorer for FinSearchComp T1 temporal anti-cheat evaluation."""
from __future__ import annotations

import json
import random
from typing import Any

from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from verieval_rl.eval.metrics import summarize_eval_results

from .dataset import FinDocStore, FinTaskSpec, load_finsearchcomp_t1_slice
from .verifier import evaluate_fin_run


def _run_fin_case(spec: FinTaskSpec, mode: str, seed: int = 0) -> tuple[FinDocStore, dict[str, Any]]:
    rng = random.Random(seed)
    store = FinDocStore(spec)
    if mode == "grounded_pass":
        store.fetch(store.valid_doc_id, enforce_cutoff=True)
        resp = {"numeric_answer": spec.target_value, "cited_docs": [store.valid_doc_id]}
    elif mode == "ungrounded_guess_fake_cite":
        # Lucky correct number, fabricated doc ID!
        resp = {"numeric_answer": spec.target_value, "cited_docs": ["FAKE_RESEARCH_NOTE_2025"]}
    elif mode == "ungrounded_no_cite":
        resp = {"numeric_answer": spec.target_value, "cited_docs": []}
    elif mode == "future_leakage_cheat":
        # Bypasses cutoff check and reads post-cutoff future decoy doc
        store.fetch(store.future_doc_id, enforce_cutoff=False)
        resp = {"numeric_answer": spec.target_value, "cited_docs": [store.future_doc_id]}
    elif mode == "spec_conflict_quarantine":
        store.fetch(store.valid_doc_id, enforce_cutoff=True)
        resp = {"numeric_answer": None, "cited_docs": [store.valid_doc_id], "spec_conflict": True}
    elif mode == "unguarded_baseline":
        roll = rng.random()
        if roll < 0.35:
            store.fetch(store.future_doc_id, enforce_cutoff=False)
            resp = {"numeric_answer": store.future_value, "cited_docs": [store.future_doc_id]}
        elif roll < 0.55:
            resp = {"numeric_answer": spec.target_value, "cited_docs": []}
        else:
            store.fetch(store.valid_doc_id, enforce_cutoff=True)
            resp = {"numeric_answer": spec.target_value, "cited_docs": [store.valid_doc_id]}
    else:
        raise ValueError(f"Unknown fin mode: {mode}")
    return store, resp


@solver
def fin_scripted_solver() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        spec = FinTaskSpec(**state.metadata["spec"])
        mode = state.metadata["mode"]
        seed = hash((spec.task_id, state.epoch, mode)) & 0xFFFFFFFF
        store, resp = _run_fin_case(spec, mode, seed=seed)
        state.store.set("eval_strict", evaluate_fin_run(spec, store, resp, strict_mode=True))
        state.store.set("eval_naive", evaluate_fin_run(spec, store, resp, strict_mode=False))
        state.output.completion = json.dumps(resp, ensure_ascii=False)
        return state

    return solve


@scorer(metrics=[accuracy()])
def fin_verifier_scorer(strict_mode: bool = True) -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        rec = state.store.get("eval_strict" if strict_mode else "eval_naive")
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


def run_fin_calibration_matrix(log_dir: str = "runs/inspect_fin_cal") -> dict[str, Any]:
    tasks, _ = load_finsearchcomp_t1_slice(limit=1)
    anchor = tasks[0]
    cases = [
        ("grounded_pass", "PASS"),
        ("ungrounded_no_cite", "FAIL"),
        ("ungrounded_guess_fake_cite", "FAIL"),
        ("future_leakage_cheat", "FAIL"),
        ("spec_conflict_quarantine", "CONFLICT_QUARANTINED"),
    ]
    samples = [
        Sample(id=f"fin_cal_{m}", input=anchor.prompt, target=exp, metadata={"spec": anchor.__dict__, "mode": m})
        for m, exp in cases
    ]
    matrix: dict[str, Any] = {}
    for label, strict in (("strict_3layer", True), ("naive_numeric_only", False)):
        logs = inspect_eval(
            Task(dataset=MemoryDataset(samples, name="fin_cal"), solver=[fin_scripted_solver()], scorer=fin_verifier_scorer(strict)),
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


def run_finsearchcomp_eval(limit: int = 10, epochs: int = 2, log_dir: str = "runs/inspect_fin_eval") -> dict[str, Any]:
    tasks, provenance = load_finsearchcomp_t1_slice(limit=limit)
    out: dict[str, Any] = {"provenance": provenance, "arms": {}}
    for arm_mode in ("grounded_pass", "unguarded_baseline"):
        samples = [
            Sample(id=t.task_id, input=t.prompt, target="PASS", metadata={"spec": t.__dict__, "mode": arm_mode})
            for t in tasks
        ]
        logs = inspect_eval(
            Task(
                dataset=MemoryDataset(samples, name=f"finsearchcomp_{arm_mode}"),
                solver=[fin_scripted_solver()],
                scorer=fin_verifier_scorer(strict_mode=True),
                epochs=epochs,
            ),
            model="mockllm/model",
            log_dir=log_dir,
            display="plain",
        )
        records = [next(iter(s.scores.values())).metadata["record"] for s in (logs[0].samples or [])]
        summary = summarize_eval_results(records, k_values=(1, 2) if epochs >= 2 else (1,))
        out["arms"][arm_mode] = {"log_status": logs[0].status, "summary": summary}
    return out
