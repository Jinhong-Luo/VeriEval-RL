#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
export PYTHONDONTWRITEBYTECODE=1
export TORCH_COMPILE_DISABLE=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== [1/5] Unit & integration tests ==="
.venv/bin/pytest -v

echo "=== [2/5] Inspect AI calibration matrix + live Qwen2.5-0.5B-Instruct heldout eval ==="
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/run_eval_calibration.py --limit 3 --epochs 2

echo "=== [3/5] PROVE data synthesis & verl mask audit ==="
.venv/bin/python scripts/run_prove_synthesis.py

echo "=== [4/5] GRPO vs GiGPO vs GRAFT controlled comparison ==="
.venv/bin/python scripts/run_graft_comparison.py

echo "=== [5/5] RTX 3090 1-batch GPU LoRA forward/mask/advantage/backward/reload smoke test ==="
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m verieval_rl.rl.gpu_smoke_train

echo "=== ALL REPRODUCTION STEPS PASSED ==="
