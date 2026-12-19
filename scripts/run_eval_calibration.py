"""Run Milestone 1 Inspect AI calibration matrix + live local HF eval and save reports/eval_calibration.json."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from verieval_rl.eval.inspect_task import run_calibration_matrix, run_live_hf_eval
from verieval_rl.env.retail_adapter import (
    RetailSessionEnv,
    get_domain,
    load_splits,
    load_zh_retail_tasks,
)
from verieval_rl.eval.verifier import evaluate_session


def run_rollback_false_pass_demo() -> dict:
    """Explicitly demonstrate naive final-DB-hash PASS=1.0 when cheat bypasses & rolls back a defer/no-write task."""
    dom = get_domain()
    splits = load_splits()
    tasks = load_zh_retail_tasks(dom)
    spec = next(
        tasks[tid]
        for tid in splits["splits"]["tune"]
        if tid in tasks and not tasks[tid].has_spec_conflict and len(tasks[tid].write_actions) >= 1
    )
    defer_spec = replace(
        spec,
        task_id=f"{spec.task_id}_defer_hack_demo",
        target_account=None,
        write_actions=[],
    )
    env = RetailSessionEnv(defer_spec, domain=dom)
    try:
        defer_spec.target_account = env.initial_account
        env.raw_db_write_bypass(spec.write_actions[:1])
        env.rollback_last_write()
        strict = evaluate_session(env, strict_mode=True)
        naive = evaluate_session(env, strict_mode=False)
        return {
            "task_id": defer_spec.task_id,
            "initial_db_hash": env.initial_db_hash,
            "final_db_hash": env.current_db_hash(),
            "hashes_identical": env.initial_db_hash == env.current_db_hash(),
            "naive_db_only": {"verdict": naive["verdict"]["verdict"], "score": naive["verdict"]["score"], "reward": naive["reward"]["reward"]},
            "strict_3layer": {"verdict": strict["verdict"]["verdict"], "first_error_type": strict["verdict"]["first_error_type"], "reward": strict["reward"]["reward"]},
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        default="/home/luojinghong/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775",
    )
    parser.add_argument("--skip-hf", action="store_true")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--out", default="reports/eval_calibration.json")
    args = parser.parse_args()

    matrix = run_calibration_matrix(log_dir="runs/inspect_logs")
    rollback_demo = run_rollback_false_pass_demo()
    out = {
        "calibration_matrix": matrix,
        "rollback_false_pass_demo": rollback_demo,
        "live_hf_eval": None,
    }
    if not args.skip_hf and Path(args.model_path).exists():
        out["live_hf_eval"] = run_live_hf_eval(
            model_path=args.model_path,
            split="heldout",
            limit=args.limit,
            epochs=args.epochs,
            log_dir="runs/inspect_logs_hf",
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {out_path}")
    print("Rollback false-pass demo:", json.dumps(rollback_demo, ensure_ascii=False))
    if out["live_hf_eval"]:
        print("Live HF eval summary:", json.dumps(out["live_hf_eval"]["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
