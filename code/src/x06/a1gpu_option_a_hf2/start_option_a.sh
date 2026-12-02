#!/usr/bin/env bash
set -Eeuo pipefail
ROOT='A01_ROOT_PLACEHOLDER'
cd "$ROOT"
HERE="$ROOT/src/x06/a1gpu_option_a_hf2"
ORIG="$ROOT/src/x06/a1gpu"
VENV="$HOME/.venvs/NCHU_5090_A01_x06_gpu"
PY="$VENV/bin/python"
E="$VENV/x06_option_a_retry_evidence"
PREV="$VENV/x06_option_a_evidence"
LOCK="$ROOT/configs/X06_tf_gpu_probe.lock"
stage=PRECHECK
repair_done=NO; missing=NOT_MEASURED; visible=NOT_MEASURED; matmul=NOT_RUN; feasible=NO
sec=NOT_AVAILABLE; e100=NOT_AVAILABLE; e300=NOT_AVAILABLE; e1000=NOT_AVAILABLE; owned=NO
finish(){
 rc=$?; trap - EXIT; set +e
 if [[ "$owned" == YES ]]; then
   { printf '%s\n' "TASK=X06-A1-GPU-A" "MISSING_LIBS=$missing" "REPAIR_DONE=$repair_done" "GPU_VISIBLE=$visible" "MATMUL_CHECK=$matmul" "SEC_PER_EPOCH_GPU=$sec" "ETA_HOURS_100EP=$e100" "ETA_HOURS_300EP=$e300" "ETA_HOURS_1000EP=$e1000" "GPU_FEASIBLE=$feasible" "FAILED_STAGE=$([[ $rc == 0 ]] && echo NONE || echo "$stage")" "RC=$rc"; } > "$E/status.txt"
   if ! "$PY" "$HERE/repair.py" record; then rc=1; feasible=NO; echo 'LOCK_UPDATE_FAILED=YES'; fi
 fi
 printf '%s\n' "TASK=X06-A1-GPU-A" "MISSING_LIBS=$missing" "REPAIR_DONE=$repair_done" "GPU_VISIBLE=$visible" "MATMUL_CHECK=$matmul" "SEC_PER_EPOCH_GPU=$sec" "ETA_HOURS_100EP=$e100" "ETA_HOURS_300EP=$e300" "ETA_HOURS_1000EP=$e1000" "GPU_FEASIBLE=$feasible" "RC=$rc" 'PRODUCTION_TRAINING_STARTED=NO'
 if [[ "$rc" != 0 ]]; then echo "FAILED_STAGE=$stage"; echo 'OPTION_C=CPU_FALLBACK_AWAIT_X06_A2_ORDER'; fi
 exit "$rc"
}
trap finish EXIT
. /etc/os-release
[[ "$ID" == ubuntu && "$(uname -r | tr '[:upper:]' '[:lower:]')" == *wsl2* ]]
[[ -x "$PY" && -f "$LOCK" && ! -e outputs/X06_STAGE && ! -e "$E" ]]
[[ -f "$PREV/status.txt" && -f "$PREV/tf_before.json" ]]
grep -qx 'FAILED_STAGE=READ_ONLY_DIAGNOSIS' "$PREV/status.txt"
grep -qx 'REPAIR_DONE=NO' "$PREV/status.txt"
grep -qx 'MATMUL_CHECK=NOT_RUN' "$PREV/status.txt"
[[ ! -L "$VENV" && "$(realpath "$VENV")" == "$(realpath "$HOME")/.venvs/NCHU_5090_A01_x06_gpu" ]]
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TF_USE_LEGACY_KERAS=1 WANDB_MODE=disabled WANDB_DISABLED=true TF_CPP_MIN_LOG_LEVEL=0 TF_CPP_VMODULE=dso_loader=2
unset CUDA_VISIBLE_DEVICES PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
"$PY" -c 'import sys; from pathlib import Path; assert sys.version_info[:2]==(3,11); assert Path(sys.prefix).resolve()==Path(sys.argv[1]).resolve()' "$VENV"
(cd "$ORIG" && sha256sum -c "$HERE/ORIGINAL_SHA256SUMS.txt")
echo 'db3c310291f83804f17e40ff132fbdf5e820614180e9ac55695135cf42253cfb  plan/05_Addendum_C_SOTA_estimator.md' | sha256sum -c -
mkdir "$E"; owned=YES
# Single attempt marker: no retry, no alternate build, no system changes.
stage=READ_ONLY_DIAGNOSIS
{
 echo '=== WSL NVIDIA-SMI ==='
 if command -v nvidia-smi >/dev/null; then nvidia-smi; else /usr/lib/wsl/lib/nvidia-smi; fi
 echo "LD_LIBRARY_PATH_BEFORE=${LD_LIBRARY_PATH-<unset>}"
 "$PY" -m pip list | grep -i nvidia || true
} | tee "$E/diagnosis.log"
"$PY" "$ORIG/source_gate.py" "$E/requirements_verified.txt"
cmp "$E/requirements_verified.txt" "$VENV/requirements_upstream_cuda.txt"
timeout --kill-after=10s 120s "$PY" -c 'import tensorflow as tf,json; print("TF_VERSION="+tf.__version__,flush=True); print("TF_BUILD_INFO="+json.dumps(tf.sysconfig.get_build_info(),default=str,sort_keys=True),flush=True); print("GPU_VISIBLE_BEFORE="+str(tf.config.list_physical_devices("GPU")),flush=True)' 2>&1 | tee -a "$E/diagnosis.log"
timeout --kill-after=10s 120s "$PY" "$HERE/repair.py" diagnose 2>&1 | tee "$E/dlopen.log"
missing=$(sed -n 's/^MISSING_LIBS=//p' "$E/dlopen.log" | tail -1)
echo '=== TF LOADER MESSAGES (verbatim) ==='
grep -Ei 'dlopen|dynamic library|cannot open shared object|could not load' "$E/diagnosis.log" || true
"$PY" "$HERE/repair.py" snapshot | tee -a "$E/diagnosis.log"
cmp "$PREV/tf_before.json" "$E/tf_before.json"
echo 'ORIGINAL_TF_FINGERPRINT_MATCH=YES'
stage=CUDA_WHEELS_AND_PATH
# Only declared NVIDIA wheels; preserve already-compatible versions.
if [[ -s "$E/repair_requirements.txt" ]]; then
 timeout --kill-after=15s 900s "$PY" -m pip install --only-binary=:all: --no-deps --force-reinstall --report "$E/repair_install_report.json" -r "$E/repair_requirements.txt"
else
 echo 'CUDA_WHEELS_ALREADY_MATCH=YES'
fi
"$PY" -m pip check
"$PY" "$HERE/repair.py" activate
source "$VENV/bin/activate_x06_cuda.sh"
echo "LD_LIBRARY_PATH_AFTER=$LD_LIBRARY_PATH"
repair_done=YES
stage=GPU_KERNEL
# One and only one post-repair GPU gate. Hard placement, synchronized output.
if timeout --kill-after=15s 300s "$PY" "$HERE/kernel_a.py" 2>&1 | tee "$E/kernel.log"; then
 visible=$(sed -n 's/^GPU_VISIBLE=//p' "$E/kernel.log" | tail -1)
 grep -qx 'MATMUL_CHECK=PASS' "$E/kernel.log"
 matmul=PASS
else
 rc=$?; visible=$(sed -n 's/^GPU_VISIBLE=//p' "$E/kernel.log" | tail -1); visible=${visible:-NOT_MEASURED}; matmul=FAIL; exit "${rc:-1}"
fi
stage=INTEGRITY_SYNTHETIC_REAL_TIMING
# Unchanged previous runner performs all three gates in order; no real output files.
timeout --kill-after=15s 3600s "$PY" "$ORIG/gpu_probe.py" 2>&1 | tee "$E/training.log"
grep -qx 'SYNTHETIC_TEST=PASS MATCHED=34 UNMATCHED=0' "$E/training.log"
grep -qx 'PREDICTIONS_SAVED=NO' "$E/training.log"
sec=$(sed -n 's/^SEC_PER_EPOCH_GPU=//p' "$E/training.log" | tail -1)
e100=$(sed -n 's/^ETA_HOURS_100EP=//p' "$E/training.log" | tail -1)
e300=$(sed -n 's/^ETA_HOURS_300EP=//p' "$E/training.log" | tail -1)
e1000=$(sed -n 's/^ETA_HOURS_1000EP=//p' "$E/training.log" | tail -1)
"$PY" - "$sec" "$e100" "$e300" "$e1000" <<'PY'
import sys, math
s,*etas=map(float,sys.argv[1:]); assert math.isfinite(s) and s>0
for n,e in zip((100,300,1000),etas): assert math.isclose(e,16*n*s/3600,rel_tol=2e-6,abs_tol=1e-5)
PY
stage=OUTPUT_GUARD
[[ ! -e outputs/X06_STAGE ]]
"$PY" "$HERE/repair.py" verify
feasible=YES
