"""只续评已结束但未取得有效结构化判定的轨迹。绝不重新生成客服或用户的消息。"""

import argparse
import fcntl
import json
import os
from pathlib import Path

from run_tau_retail import DATA, MODEL, Transport, atomic, check_data
from summarize_tau_retail import require, verify_responses


def format_only(messages, count):
    """明确格式，不提供参考结论，不修改对话、断言或计分。"""
    first, *rest = messages
    if first["role"] != "system":
        raise ValueError("无法识别上游裁判指令")
    reminder = (f"\nJSON formatting: results must be an array of exactly {count} objects, "
                "one per expected outcome in input order. Copy each expectedOutcome verbatim. "
                "Use JSON boolean values for metExpectation, and a string for reasoning. "
                "Do not merge outcomes.")
    return [{**first, "content": first["content"] + reminder}, *rest]


class JudgeOnly(Transport):
    def __init__(self, *args, format_hint=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.format_hint = format_hint

    def __call__(self, model, messages, tools=None, tool_choice=None, **kwargs):
        if not self.ctx.judging or tools or len(messages) != 2:
            raise RuntimeError("禁止调用代理或用户")
        if self.format_hint:
            messages = format_only(messages, self.ctx.n_assertions)
        return super().__call__(model, messages, **kwargs)


def resume(args):
    from dotenv import dotenv_values
    from loguru import logger
    logger.remove()
    from tau2.data_model.semantic_communication import CommunicateScoring
    from tau2.data_model.simulation import SimulationRun
    from tau2.domains.retail.environment import get_tasks, get_tasks_split
    from tau2.domains.retail.utils import RETAIL_TASK_SET_PATH
    from tau2.evaluator import evaluator_nl_assertions as nl
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
    from tau2.utils import llm_utils

    root = args.run
    lock = (root / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((root / "manifest.json").read_bytes())
    require(manifest["dataset"] == DATA and manifest["judge"] == MODEL, "模型或数据不符")
    tasks = get_tasks("base")
    check_data(Path(RETAIL_TASK_SET_PATH).parent, tasks, get_tasks_split())
    transport = JudgeOnly(root, dotenv_values(args.env_file, interpolate=False), format_hint=args.format_hint)
    llm_utils.completion = transport
    nl.DEFAULT_LLM_NL_ASSERTIONS = MODEL
    nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {"temperature": 0.0}
    for task in tasks:
        file = task.id + ".json"
        pending = root / "pending" / file
        out = root / "traces" / file
        if out.exists() or not pending.is_file():
            continue
        error = root / "errors" / file
        if not error.exists() or json.loads(error.read_bytes())["stage"] != "judge":
            continue
        sim = SimulationRun.model_validate_json(pending.read_text())
        assertions = task.evaluation_criteria.nl_assertions or []
        require(sim.task_id == task.id and assertions and sim.reward_info is None, "轨迹状态不符")
        transport.begin(task)
        folder = transport.ctx.folder
        cached = [json.loads(p.read_bytes()) for p in sorted(folder.glob("*.json"))]
        require(not any(r["role"] == "judge" for r in cached), "已有判分回包，禁止再次调用")
        verify_responses(sim.model_dump(mode="json"), cached, 0)
        transport.ctx.index = len(cached)
        transport.ctx.judging = True
        atomic(root / ("resume-" + file), {"format_hint": args.format_hint, "responses_before": len(cached)})
        sim.reward_info = evaluate_simulation(
            simulation=sim, task=task, evaluation_type=EvaluationType.ALL, solo_mode=False,
            domain="retail", communicate_scoring=CommunicateScoring(),
        )
        raw = sim.model_dump(mode="json")
        records = [json.loads(p.read_bytes()) for p in sorted(folder.glob("*.json"))]
        verify_responses(raw, records, len(assertions))
        require(not out.exists(), "禁止覆盖已判分轨迹")
        atomic(out, raw)
        print("scored", task.id, len(assertions), "format_hint", args.format_hint, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--format-hint", action="store_true")
    resume(parser.parse_args())
