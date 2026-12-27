#!/usr/bin/env bash
# 在项目根目录运行。数据目录、解释器和输出批次由调用方显式指定。
set -euo pipefail
umask 077
: "${TAU_ROOT:?缺少固定版本 tau2 根目录}"
: "${TAU_PY:?缺少 tau2 Python 路径}"
traces=${1:?缺少历史轨迹目录}
out=${2:?缺少私有批次目录}
export TAU2_DATA_DIR="$TAU_ROOT/data" PYTHONPATH="src:$TAU_ROOT/src"
export PYTHONDONTWRITEBYTECODE=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "begin $(date -Is) $(git rev-parse HEAD)"
time "$TAU_PY" scripts/run_replay.py --traces "$traces" --out "$out" --workers 2
echo "audit $(date -Is)"
time "$TAU_PY" scripts/audit_replay.py --traces "$traces" --out "$out"
echo "complete $(date -Is)"
