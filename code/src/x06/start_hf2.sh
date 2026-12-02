#!/usr/bin/env bash
set -Eeuo pipefail
ROOT='A01_ROOT_PLACEHOLDER'
cd "$ROOT"
V="$HOME/.venvs/NCHU_5090_A01_x06_gpu"
[[ -x "$V/bin/python" && -f "$V/bin/activate_x06_cuda.sh" ]]
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=20261126 TF_USE_LEGACY_KERAS=1 WANDB_MODE=disabled WANDB_DISABLED=true TF_CPP_MIN_LOG_LEVEL=1
unset CUDA_VISIBLE_DEVICES PYTHONPATH PYTHONHOME PYTHONOPTIMIZE TF_DETERMINISTIC_OPS TF_CUDNN_DETERMINISTIC
source "$V/bin/activate_x06_cuda.sh"
# Linux-side lock persists for the whole coordinator process, including its fold subprocesses.
exec flock -n "$V/x06_a2_execution.lock" "$V/bin/python" src/x06/train_hf2.py
