#!/usr/bin/env bash
set -Eeuo pipefail
stage=WSL_PREFLIGHT
finish() {
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "GPU_FEASIBLE=NO"
    echo "FAILED_STAGE=$stage"
    echo "FULL_GPU_PROBE_NOT_COMPLETE=YES"
    echo "SEC_PER_EPOCH_GPU=NOT_AVAILABLE"
    echo "ETA_HOURS_100EP=NOT_AVAILABLE"
    echo "ETA_HOURS_300EP=NOT_AVAILABLE"
    echo "ETA_HOURS_1000EP=NOT_AVAILABLE"
  fi
  echo "TASK=X06-A1-GPU"
  echo "RC=$rc"
}
trap finish EXIT
ROOT="$PWD"
HERE="$ROOT/src/x06/a1gpu"
VENV="$HOME/.venvs/NCHU_5090_A01_x06_gpu"
LOCK="$ROOT/configs/X06_tf_gpu_probe.lock"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TF_USE_LEGACY_KERAS=1 WANDB_MODE=disabled WANDB_DISABLED=true TF_CPP_MIN_LOG_LEVEL=0
unset CUDA_VISIBLE_DEVICES PYTHONPATH PYTHONHOME PYTHONOPTIMIZE PIP_NO_INDEX
. /etc/os-release
printf 'WSL_DISTRO=%s\nWSL_KERNEL=%s\n' "${PRETTY_NAME:-unknown}" "$(uname -r)"
[[ "$ID" == ubuntu ]]
[[ "$(uname -r | tr '[:upper:]' '[:lower:]')" == *wsl2* ]]
[[ "$ROOT" == /mnt/c/*/NCHU_5090_A01 ]]
[[ ! -e "$LOCK" && ! -e "$VENV" && ! -e "$ROOT/outputs/X06_STAGE" ]]
echo '=== NVIDIA-SMI (WSL2) ==='
if command -v nvidia-smi >/dev/null; then nvidia-smi; else /usr/lib/wsl/lib/nvidia-smi; fi
stage=SOURCE_GATE
"$X06_BASE_PYTHON" --version
mkdir -p "$HOME/.venvs"
REQ=$(mktemp "$HOME/.venvs/x06_gpu_requirements.XXXXXX")
"$X06_BASE_PYTHON" "$HERE/source_gate.py" "$REQ"
stage=VENV_SETUP
# Ubuntu may omit ensurepip until python3-venv is installed.
if ! "$X06_BASE_PYTHON" -c 'import ensurepip' >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y python3-venv
fi
"$X06_BASE_PYTHON" -m venv "$VENV"
PY="$VENV/bin/python"
cp "$REQ" "$VENV/requirements_upstream_cuda.txt"
rm "$REQ"
stage=DEPENDENCY_RESOLUTION
"$PY" -m pip install --only-binary=:all: --report "$VENV/install_report.json" -r "$VENV/requirements_upstream_cuda.txt"
"$PY" -m pip check
"$PY" "$HERE/lock_env.py" "$VENV/install_report.json" "$LOCK"
stage=GPU_KERNEL
"$PY" "$HERE/gpu_kernel.py"
stage=INTEGRITY_SYNTHETIC_REAL_TIMING
"$PY" "$HERE/gpu_probe.py"
stage=OUTPUT_GUARD
test ! -e "$ROOT/outputs/X06_STAGE"
echo 'PRODUCTION_PREDICTIONS_SAVED=NO'
echo 'PRODUCTION_TRAINING_STARTED=NO'
echo 'GPU_FEASIBLE=YES'
