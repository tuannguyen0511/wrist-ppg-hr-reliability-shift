#!/usr/bin/env bash
set -Eeuo pipefail
stage=HF1_PREFLIGHT
cleanup() {
  rc=$?
  if [[ "$rc" -ne 0 ]]; then
    echo "HF1_FAILED_STAGE=$stage"
    echo 'GPU_PROBE_COMPLETE=NO'
  fi
  echo "HF1_RC=$rc"
}
trap cleanup EXIT
ROOT='A01_ROOT_PLACEHOLDER'
cd "$ROOT"
. /etc/os-release
[[ "$ID" == ubuntu && "$(uname -r | tr '[:upper:]' '[:lower:]')" == *wsl2* ]]
HERE="$ROOT/src/x06/a1gpu"
HF="$ROOT/src/x06/a1gpu_hf1"
VENV="$HOME/.venvs/NCHU_5090_A01_x06_gpu"
[[ ! -e "$ROOT/outputs/X06_STAGE" && ! -e "$ROOT/configs/X06_tf_gpu_probe.lock" ]]
[[ -d "$VENV" && ! -L "$VENV" && -f "$VENV/pyvenv.cfg" ]]
[[ "$(realpath "$VENV")" == "$(realpath "$HOME")/.venvs/NCHU_5090_A01_x06_gpu" ]]
(cd "$HERE" && sha256sum -c "$HF/ORIGINAL_SHA256SUMS.txt")
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE PIP_NO_INDEX
"$VENV/bin/python" - "$VENV" <<'PY'
import sys, importlib.metadata as m
from pathlib import Path
assert sys.version_info[:2] == (3,14), 'NOT_FAILED_PY314_VENV'
assert Path(sys.prefix).resolve() == Path(sys.argv[1]).resolve()
for name in ('tensorflow','tensorflow-cpu','tensorflow-intel','tf-nightly','tf-keras'):
    try: m.version(name)
    except m.PackageNotFoundError: continue
    raise RuntimeError('TF_ALREADY_INSTALLED_STOP '+name)
print('FAILED_PY314_VENV_CONFIRMED=YES')
PY
EVIDENCE=$(mktemp -d "$HOME/.venvs/x06_gpu_HF1_evidence.XXXXXX")
python3 "$HERE/source_gate.py" "$EVIDENCE/requirements_verified.txt"
cmp "$VENV/requirements_upstream_cuda.txt" "$EVIDENCE/requirements_verified.txt"
cp "$VENV/pyvenv.cfg" "$EVIDENCE/pyvenv.cfg"
"$VENV/bin/python" -m pip freeze > "$EVIDENCE/pre_hf1_freeze.txt"
stage=PYTHON311_SETUP
# Use an existing 3.11 interpreter if present; otherwise bootstrap a private
# managed interpreter with pip-installed uv in the already-failed venv.
if command -v python3.11 >/dev/null 2>&1 && python3.11 -c 'import ensurepip,venv,sys; assert sys.version_info[:2]==(3,11)' ; then
  BASE=$(command -v python3.11)
  echo 'PYTHON311_SOURCE=EXISTING_WSL'
else
  "$VENV/bin/python" -m pip install --only-binary=:all: --report "$EVIDENCE/uv_install_report.json" uv
  UV="$VENV/bin/uv"
  "$UV" --version | tee "$EVIDENCE/uv_version.txt"
  export UV_PYTHON_INSTALL_DIR="$HOME/.local/share/NCHU_5090_A01_x06_gpu/python"
  "$UV" --no-config python install --no-bin 3.11
  BASE=$("$UV" --no-config python find --managed-python 3.11)
  echo 'PYTHON311_SOURCE=PRIVATE_UV_MANAGED'
fi
[[ -x "$BASE" ]]
"$BASE" -c 'import sys,ensurepip,venv; assert sys.version_info[:2]==(3,11); print("BASE_PYTHON="+sys.version.split()[0])' | tee "$EVIDENCE/python_version.txt"
[[ "$(realpath "$BASE")" != "$VENV/"* ]]
# Keep the failed configuration and install evidence; remove only this failed venv.
stage=REPLACE_FAILED_VENV
rm -rf -- "$VENV"
[[ ! -e "$VENV" ]]
export X06_BASE_PYTHON="$(realpath "$BASE")"
"$X06_BASE_PYTHON" -c 'import sys,ensurepip; assert sys.version_info[:2]==(3,11); print("ACTIVE_PYTHON="+sys.version.split()[0])'
echo "HF1_EVIDENCE=$EVIDENCE"
echo 'FAILED_PY314_VENV_REMOVED=YES'
echo 'ORIGINAL_TENSORFLOW_REQUIREMENTS_AND_GPU_GATES=UNCHANGED'
stage=ORIGINAL_GPU_PROBE
bash "$HF/start_gpu_hf1.sh"
