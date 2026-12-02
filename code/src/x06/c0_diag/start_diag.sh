#!/usr/bin/env bash
set -Eeuo pipefail
cd 'A01_ROOT_PLACEHOLDER'
V="$HOME/.venvs/NCHU_5090_A01_x06_gpu"
if [[ ! -x "$V/bin/python" || ! -f "$V/bin/activate_x06_cuda.sh" ]]; then
    printf '%s\n' 'PREFLIGHT_FAIL=LOCKED_GPU_ENV_MISSING' 'PROJECT=NCHU_5090_A01' 'TASK=X06-C0-DIAG' 'RC=41'
    exit 41
fi
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=20261126 TF_USE_LEGACY_KERAS=1 WANDB_MODE=disabled WANDB_DISABLED=true TF_CPP_MIN_LOG_LEVEL=1
unset CUDA_VISIBLE_DEVICES PYTHONPATH PYTHONHOME PYTHONOPTIMIZE TF_DETERMINISTIC_OPS TF_CUDNN_DETERMINISTIC
source "$V/bin/activate_x06_cuda.sh" || exit 41
"$V/bin/python" src/x06/c0_diag/test_diag.py || exit 41
exec flock -n -E 41 "$V/x06_a2_execution.lock" "$V/bin/python" src/x06/c0_diag/run_diag.py
