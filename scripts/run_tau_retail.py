"""以 τ-Bench 2.0.0 的标准文本环境运行英文 retail base。原始记录只保存在私有目录。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "openai/hy4-flash"
SEED = 42
DATA = {
    "tasks.json": "8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8",
    "split_tasks.json": "ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20",
    "db.json": "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765",
    "policy.md": "2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467",
}


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode())


def check_data(directory, tasks, splits):
    for name, expected in DATA.items():
        if sha((directory / name).read_bytes().replace(b"\r\n", b"\n")) != expected:
            raise ValueError(f"上游内容不符 {name}")
    ids = {t.id for t in tasks}
    train, test = set(splits["train"]), set(splits["test"])
    if not (len(ids) == len(tasks) == 114 and all(i.isdecimal() for i in ids)
            and len(train) == 74 and len(test) == 40 and not train & test
            and ids == set(splits["base"]) == train | test):
        raise ValueError("零售任务集合不符")


def valid_judgement(content, count):
    try:
        rows = json.loads(content)["results"]
        return isinstance(rows, list) and len(rows) == count and all(
            type(r["metExpectation"]) is bool and isinstance(r["expectedOutcome"], str)
            and isinstance(r["reasoning"], str) for r in rows)
    except (TypeError, KeyError, ValueError):
        return False


def evaluation_index(folder):
    """若裁判回包已落盘而最终轨迹尚未保存，沿用原请求位置重读该回包。"""
    files = sorted(folder.glob("*.json"))
    if [p.stem for p in files] != [f"{i:04d}" for i in range(len(files))]:
        raise RuntimeError("恢复时缓存的轮次不连续")
    if files and json.loads(files[-1].read_bytes())["role"] == "judge":
        return len(files) - 1
    return len(files)


class Transport:
    """用兼容接口代换传输层。每次请求独立记账，重启仅重用本题同位置同输入的响应。"""

    def __init__(self, root, settings):
        from openai import OpenAI
        if settings["LLM_MODEL"] != MODEL:
            raise ValueError("模型与冻结配置不符")
        self.client = OpenAI(api_key=settings["LLM_API_KEY"], base_url=settings["LLM_BASE_URL"],
                             max_retries=0, timeout=100)
        self.root = root
        self.ctx = threading.local()
        self.stop = threading.Event()

    def begin(self, task):
        self.ctx.folder = self.root / "calls" / task.id
        self.ctx.folder.mkdir(exist_ok=True)
        self.ctx.index = 0
        self.ctx.judging = False
        self.ctx.n_assertions = len(task.evaluation_criteria.nl_assertions or [])

    def __call__(self, model, messages, tools=None, tool_choice=None, **kwargs):
        from litellm import ModelResponse
        if model != MODEL:
            raise ValueError("禁止向其他模型路由")
        role = "judge" if self.ctx.judging else ("agent" if tools else "user")
        params = {"model": MODEL.split("/")[-1], "messages": messages, "temperature": 0.0}
        if tools:
            params.update(tools=tools, tool_choice=tool_choice or "auto")
        if self.ctx.judging:
            params["response_format"] = {"type": "json_object"}
        key = digest(params)
        pos = self.ctx.index
        self.ctx.index += 1
        path = self.ctx.folder / f"{pos:04d}.json"
        if path.exists():
            row = json.loads(path.read_text())
            if row["sha256"] != key or row["role"] != role:
                raise RuntimeError("恢复时请求与冻结记录不符")
            return ModelResponse(**row["response"])
        for attempt in range(4):
            if self.stop.is_set():
                raise InterruptedError("已触发停机")
            marker = self.ctx.folder / f"{pos:04d}-{time.time_ns()}.usage"
            info = {"role": role, "status": "sent", "input": 0, "output": 0}
            atomic(marker, info)
            try:
                res = self.client.chat.completions.create(**params)
                if res.usage:
                    info.update(input=res.usage.prompt_tokens, output=res.usage.completion_tokens)
                msg = res.choices[0].message
                if self.ctx.judging and not valid_judgement(msg.content, self.ctx.n_assertions):
                    raise ValueError("裁判输出格式或断言条数异常")
                for call in msg.tool_calls or []:
                    if not isinstance(json.loads(call.function.arguments), dict):
                        raise ValueError("工具参数格式异常")
                data = res.model_dump(exclude_none=True)
                converted = ModelResponse(**data)
                atomic(path, {"sha256": key, "role": role, "response": data})
                atomic(marker, {**info, "status": "ok"})
                return converted
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                atomic(marker, {**info, "status": type(exc).__name__, "http": status})
                if status in (401, 402, 403) or getattr(exc, "code", None) == "insufficient_quota":
                    self.stop.set()
                if attempt == 3 or self.stop.is_set() or status in (400, 404, 422):
                    raise
                time.sleep(2 ** (attempt + 1))


def run(args):
    import fcntl
    from dotenv import dotenv_values
    from loguru import logger
    logger.remove()
    from tau2.data_model.semantic_communication import CommunicateScoring
    from tau2.data_model.simulation import TextRunConfig, SimulationRun
    from tau2.domains.retail.environment import get_tasks, get_tasks_split
    from tau2.domains.retail.utils import RETAIL_TASK_SET_PATH
    from tau2.evaluator import evaluator_nl_assertions as nl
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
    from tau2.runner import build_orchestrator
    from tau2.utils import llm_utils

    root = args.run
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    lock = (root / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in ("calls", "traces", "pending", "errors"):
        (root / name).mkdir(exist_ok=True)
    tasks, splits = get_tasks("base"), get_tasks_split()
    check_data(Path(RETAIL_TASK_SET_PATH).parent, tasks, splits)
    manifest = {"dataset": DATA, "model": MODEL, "judge": MODEL, "user": MODEL, "seed": SEED,
                "max_steps": 200, "max_errors": 10, "temperature": 0, "split": "base",
                "source_sha256": sha(Path(__file__).read_bytes()), "task_ids": [t.id for t in tasks]}
    frozen = root / "manifest.json"
    if frozen.exists() and json.loads(frozen.read_text()) != manifest:
        raise RuntimeError("代码或批次配置已变化，请核对后使用新的目录")
    atomic(frozen, manifest)
    transport = Transport(root, dotenv_values(args.env_file, interpolate=False))
    llm_utils.completion = transport
    nl.DEFAULT_LLM_NL_ASSERTIONS = MODEL
    nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {"temperature": 0.0}
    failed = set()
    error_lock = threading.Lock()

    def evaluate(task):
        task_id = task.id
        target = root / "traces" / f"{task_id}.json"
        pending = root / "pending" / f"{task_id}.json"
        failure = root / "errors" / f"{task_id}.json"
        if target.exists() or transport.stop.is_set():
            return
        transport.begin(task)
        try:
            if pending.exists():
                sim = SimulationRun.model_validate_json(pending.read_text())
                transport.ctx.index = evaluation_index(transport.ctx.folder)
            else:
                cfg = TextRunConfig(domain="retail", agent="llm_agent", user="user_simulator",
                                    llm_agent=MODEL, llm_user=MODEL, max_steps=200, max_errors=10,
                                    llm_args_agent={"temperature": 0.0}, llm_args_user={"temperature": 0.0},
                                    seed=SEED, auto_review=False)
                orch = build_orchestrator(cfg, task, seed=SEED)
                sim = orch.run()
                sim.policy = orch.environment.get_policy()
                atomic(pending, sim.model_dump(mode="json"))
            transport.ctx.judging = True
            sim.reward_info = evaluate_simulation(
                simulation=sim, task=task, evaluation_type=EvaluationType.ALL, solo_mode=False,
                domain="retail", communicate_scoring=CommunicateScoring(),
            )
            if sim.task_id != task_id:
                raise RuntimeError("任务编号不符")
            atomic(target, sim.model_dump(mode="json"))
            print("done", task_id, sim.reward_info.reward, sim.termination_reason.value,
                  len(sim.messages), flush=True)
        except Exception as exc:
            import traceback
            stack = [[Path(x.filename).name, x.lineno, x.name] for x in traceback.extract_tb(exc.__traceback__)]
            detail = {"kind": type(exc).__name__, "http": getattr(exc, "status_code", None),
                      "stage": "judge" if transport.ctx.judging else "rollout", "stack": stack}
            atomic(failure, detail)
            print("error", task_id, detail["kind"], detail["http"], stack[-3:], flush=True)
            with error_lock:
                failed.add(task_id)
                if len(failed) >= 4:
                    transport.stop.set()

    todo = [t for t in tasks if not (root / "traces" / f"{t.id}.json").exists()]
    # 前两题分别覆盖有和没有自然语言断言的情况，均计入正式分母。
    pilot = next(x.id for x in tasks if x.evaluation_criteria.nl_assertions)
    todo.sort(key=lambda t: t.id != pilot)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate, todo[:args.limit]))
    counts = Counter()
    for p in (root / "calls").glob("*/*.usage"):
        row = json.loads(p.read_text())
        counts[row["status"]] += 1
        counts["input"] += row["input"]
        counts["output"] += row["output"]
    completed = len(list((root / "traces").glob("*.json")))
    print("progress", completed, len(tasks), dict(counts), flush=True)
    if failed or completed < min(len(tasks), len(tasks) - len(todo) + args.limit):
        raise SystemExit(2)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 25))
    parser.add_argument("--limit", type=int, default=114, choices=range(1, 115))
    run(parser.parse_args())
