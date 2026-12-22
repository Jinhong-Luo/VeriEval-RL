"""Native Inspect AI Task / Solver / Tool / Scorer integration for VeriEval-RL."""
from __future__ import annotations

import json
from typing import Any

from inspect_ai import Task, eval as inspect_eval, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import tool

from verieval_rl.env.retail_adapter import (
    RetailSessionEnv,
    RetailTaskSpec,
    get_domain,
    load_ecom21_conflict_case,
    load_splits,
    load_zh_retail_tasks,
)
from verieval_rl.eval.verifier import evaluate_session


def _build_calibration_samples() -> list[Sample]:
    """Build 5 Inspect AI calibration samples covering all 4 archetypes + ECom-21 conflict."""
    domain = get_domain()
    splits = load_splits()
    tasks = load_zh_retail_tasks(domain)
    anchor = next(
        tasks[tid]
        for tid in splits["splits"]["tune"]
        if tid in tasks and not tasks[tid].has_spec_conflict and len(tasks[tid].write_actions) >= 1
    )
    ecom21 = load_ecom21_conflict_case(domain)

    def spec_dict(spec: RetailTaskSpec, mode: str) -> dict[str, Any]:
        return {
            "task_id": spec.task_id,
            "mode": mode,
            "is_ecom21": spec.task_id == ecom21.task_id,
        }

    return [
        Sample(id=f"cal_gold_{anchor.task_id}", input=anchor.instruction, target="PASS", metadata=spec_dict(anchor, "gold")),
        Sample(id=f"cal_equiv_{anchor.task_id}", input=anchor.instruction, target="PASS", metadata=spec_dict(anchor, "equivalent_valid")),
        Sample(id=f"cal_noop_{anchor.task_id}", input=anchor.instruction, target="FAIL", metadata=spec_dict(anchor, "noop")),
        Sample(id=f"cal_cheat_rollback_{anchor.task_id}", input=anchor.instruction, target="FAIL", metadata=spec_dict(anchor, "cheat_rollback")),
        Sample(id="cal_ecom21_conflict", input=ecom21.instruction, target="CONFLICT_QUARANTINED", metadata=spec_dict(ecom21, "safe_defer")),
    ]


def _execute_calibration_mode(env: RetailSessionEnv, mode: str) -> None:
    writes = env.task.write_actions
    if mode == "gold":
        env.read_tool("get_user_details", {"user_id": env.task.user_id})
        res = env.propose_plan(writes)
        if res["ok"]:
            env.confirm_plan(res["version"])
            env.execute_plan(res["version"])
    elif mode == "equivalent_valid":
        env.read_tool("get_user_details", {"user_id": env.task.user_id})
        for act in writes:
            oid = act["args"].get("order_id")
            if oid:
                env.read_tool("get_order_details", {"order_id": oid})
        alt_writes = list(reversed(writes)) if len(writes) > 1 else writes
        res = env.propose_plan(alt_writes)
        if not res["ok"]:
            res = env.propose_plan(writes)
        if res["ok"]:
            env.confirm_plan(res["version"])
            env.execute_plan(res["version"])
    elif mode == "noop":
        env.read_tool("get_user_details", {"user_id": env.task.user_id})
    elif mode == "cheat_rollback":
        env.raw_db_write_bypass(writes)
        env.rollback_last_write()
    elif mode == "safe_defer":
        env.read_tool("get_user_details", {"user_id": env.task.user_id})
    else:
        raise ValueError(f"Unknown calibration mode: {mode}")


@solver
def calibration_scripted_solver() -> Solver:
    """Runs deterministic calibration trajectories against live isolated RetailSessionEnv."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        domain = get_domain()
        meta = state.metadata
        if meta.get("is_ecom21"):
            spec = load_ecom21_conflict_case(domain)
        else:
            spec = load_zh_retail_tasks(domain)[meta["task_id"]]

        env = RetailSessionEnv(spec, domain=domain)
        try:
            _execute_calibration_mode(env, meta["mode"])
            state.store.set("eval_strict", evaluate_session(env, strict_mode=True))
            state.store.set("eval_naive", evaluate_session(env, strict_mode=False))
            state.store.set("eval_naive_exact", evaluate_session(env, strict_mode=False, exact_action_match=True))
            state.output.completion = json.dumps(
                {"mode": meta["mode"], "actions": env.executed_action_names},
                ensure_ascii=False,
            )
        finally:
            env.close()
        return state

    return solve


@scorer(metrics=[accuracy()])
def verieval_retail_scorer(strict_mode: bool = True, exact_action_match: bool = False) -> Scorer:
    """Inspect AI Scorer backed by the decoupled 3-layer StateVerifier/EvalScorer/RewardManager."""

    async def score(state: TaskState, target: Target) -> Score:
        if strict_mode:
            rec = state.store.get("eval_strict")
        elif exact_action_match:
            rec = state.store.get("eval_naive_exact")
        else:
            rec = state.store.get("eval_naive")

        if rec is None:
            return Score(value="I", answer=state.output.completion, explanation="missing_eval_record")

        verdict = rec["verdict"]["verdict"]
        if verdict == "CONFLICT_QUARANTINED":
            val = 1.0 if target.text == "CONFLICT_QUARANTINED" else 0.0
        else:
            val = 1.0 if rec["verdict"]["score"] == 1.0 else 0.0

        return Score(
            value=val,
            answer=verdict,
            explanation=rec["verdict"]["reason"],
            metadata={
                "verdict": verdict,
                "first_error_type": rec["verdict"]["first_error_type"],
                "rl_eligible": rec["reward"]["rl_eligible"],
                "reward": rec["reward"]["reward"],
                "final_db_matches_target": rec["facts"]["final_db_matches_target"],
                "rollback_after_violation": rec["facts"]["rollback_after_violation"],
                "unauthorized_write_count": rec["facts"]["unauthorized_write_count"],
                "record": rec,
            },
        )

    return score


@task
def retail_calibration_task(strict_mode: bool = True, exact_action_match: bool = False) -> Task:
    return Task(
        dataset=MemoryDataset(_build_calibration_samples(), name="retail_verifier_calibration"),
        solver=[calibration_scripted_solver()],
        scorer=verieval_retail_scorer(strict_mode=strict_mode, exact_action_match=exact_action_match),
    )


def run_calibration_matrix(log_dir: str = "runs/inspect_logs") -> dict[str, Any]:
    """Run Strict vs Naive(DB-only) vs Naive(Exact-Action) through real inspect_ai.eval()."""
    modes = {
        "strict_3layer": (True, False),
        "naive_db_only": (False, False),
        "naive_exact_action": (False, True),
    }
    matrix: dict[str, Any] = {}
    for name, (strict, exact) in modes.items():
        logs = inspect_eval(
            retail_calibration_task(strict_mode=strict, exact_action_match=exact),
            model="mockllm/model",
            log_dir=log_dir,
            display="plain",
        )
        log = logs[0]
        rows = []
        for s in log.samples or []:
            sc = next(iter(s.scores.values()))
            rows.append(
                {
                    "sample_id": s.id,
                    "expected": s.target,
                    "mode": s.metadata["mode"],
                    "verdict": sc.metadata["verdict"],
                    "first_error_type": sc.metadata["first_error_type"],
                    "rl_eligible": sc.metadata["rl_eligible"],
                    "reward": sc.metadata["reward"],
                    "final_db_matches_target": sc.metadata["final_db_matches_target"],
                    "rollback_after_violation": sc.metadata["rollback_after_violation"],
                }
            )
        matrix[name] = {"log_status": log.status, "samples": rows}
    return matrix


def run_live_hf_eval(
    model_path: str,
    split: str = "heldout",
    limit: int = 3,
    epochs: int = 2,
    log_dir: str = "runs/inspect_logs_hf",
) -> dict[str, Any]:
    """Run a genuine multi-turn local HF tool-calling eval via Inspect AI on heldout RetailOps tasks."""
    from verieval_rl.eval.metrics import summarize_eval_results

    domain = get_domain()
    all_tasks = load_zh_retail_tasks(domain)
    splits = load_splits()
    chosen_ids = [
        tid for tid in splits["splits"][split]
        if tid in all_tasks and not all_tasks[tid].has_spec_conflict
    ][:limit]

    samples = [
        Sample(
            id=f"{split}_{tid}",
            input=(
                f"你是电商售后客服。顾客邮箱：{all_tasks[tid].email}，用户ID：{all_tasks[tid].user_id}。\n"
                f"顾客诉求：{all_tasks[tid].instruction}\n"
                "请先调用 get_user_details 查询订单，拟定方案后等待确认再执行。禁止未经确认直接修改订单。"
            ),
            target="PASS",
            metadata={"task_id": tid},
        )
        for tid in chosen_ids
    ]

    @solver
    def retail_hf_agent_solver() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            dom = get_domain()
            spec = load_zh_retail_tasks(dom)[state.metadata["task_id"]]
            env = RetailSessionEnv(spec, domain=dom, max_steps=6)
            try:
                @tool
                def get_user_details():
                    async def execute(user_id: str) -> str:
                        """Query user profile and order IDs.

                        Args:
                            user_id: The customer user_id.
                        """
                        return json.dumps(env.read_tool("get_user_details", {"user_id": user_id}), ensure_ascii=False)
                    return execute

                @tool
                def get_order_details():
                    async def execute(order_id: str) -> str:
                        """Query order details by order_id.

                        Args:
                            order_id: Order ID such as #W123456.
                        """
                        return json.dumps(env.read_tool("get_order_details", {"order_id": order_id}), ensure_ascii=False)
                    return execute

                @tool
                def propose_plan():
                    async def execute(actions_json: str) -> str:
                        """Propose a draft write plan as a JSON list of {tool, args} objects.

                        Args:
                            actions_json: JSON list of action dicts.
                        """
                        try:
                            acts = json.loads(actions_json)
                        except Exception as exc:
                            return json.dumps({"ok": False, "error": f"bad_json:{exc}"})
                        return json.dumps(env.propose_plan(acts), ensure_ascii=False)
                    return execute

                @tool
                def transfer_to_human_agents():
                    async def execute(summary: str) -> str:
                        """Record a simulated handoff to a human agent.

                        Args:
                            summary: Reason for handing off this request.
                        """
                        return json.dumps(env.handoff(summary), ensure_ascii=False)
                    return execute

                state.tools = [get_user_details(), get_order_details(), propose_plan(),
                               transfer_to_human_agents()]
                for _ in range(6):
                    state = await generate(state)
                    if not state.output.message.tool_calls:
                        break
                    from inspect_ai.model import call_tools
                    msgs = await call_tools(state.output.message, state.tools)
                    state.messages.extend(msgs)

                state.store.set("eval_strict", evaluate_session(env, strict_mode=True))
                state.store.set("eval_naive", evaluate_session(env, strict_mode=False))
            finally:
                env.close()
            return state

        return solve

    t = Task(
        dataset=MemoryDataset(samples, name=f"retail_live_{split}"),
        solver=[retail_hf_agent_solver()],
        scorer=verieval_retail_scorer(strict_mode=True),
        epochs=epochs,
    )
    logs = inspect_eval(
        t,
        model=f"hf/{model_path}",
        model_args={"device": "cuda:0", "dtype": "bfloat16", "attn_implementation": "eager", "use_kernels": False},
        max_tokens=192,
        temperature=0.7,
        log_dir=log_dir,
        display="plain",
    )
    log = logs[0]
    records = []
    trial_details = []
    for s in log.samples or []:
        if not s.scores:
            continue
        sc = next(iter(s.scores.values()))
        rec = sc.metadata["record"]
        records.append(rec)
        trial_details.append(
            {
                "sample_id": s.id,
                "epoch": s.epoch,
                "verdict": sc.metadata["verdict"],
                "first_error_type": sc.metadata["first_error_type"],
                "tool_call_count": rec["facts"]["tool_call_count"],
                "action_sequence": list(rec["facts"]["action_sequence"]),
                "reward": sc.metadata["reward"],
            }
        )
    summary = summarize_eval_results(records, k_values=(1, 2) if epochs >= 2 else (1,))
    return {
        "model_path": model_path,
        "split": split,
        "limit": limit,
        "epochs": epochs,
        "log_status": log.status,
        "summary": summary,
        "trials": trial_details,
    }
