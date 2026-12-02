#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 TF_USE_LEGACY_KERAS=1 WANDB_MODE=disabled PIP_NO_INDEX=1
# Offline only: use existing packages or local wheelhouse.
BASE="${X06_BASE_PYTHON:-python}"
ENV="$PWD/.x06_tools/venv_a1"
if [ ! -f "$ENV/Scripts/python.exe" ]; then "$BASE" -m venv --system-site-packages "$ENV"; fi
PY="$ENV/Scripts/python.exe"
probe() { "$1" -c 'import tensorflow as t, tensorflow_probability, tf_keras, wandb; print(len(t.config.list_physical_devices("GPU")))'; }
if ! GPU=$(probe "$PY"); then
 "$PY" -m pip install --no-index --find-links "$PWD/.x06_tools/wheels" 'tensorflow==2.14.1' 'tf-keras==2.14.1' 'tensorflow-probability==0.22.1' 'numpy<2' pandas scipy scikit-learn wandb
 GPU=$(probe "$PY")
fi
if [ "$GPU" = 0 ] && command -v wsl.exe >/dev/null; then
 LIST=$(wsl.exe -l -v 2>/dev/null | tr -d '\000\r' || true)
 printf '%s\n' "$LIST"
 DIST=$(printf '%s\n' "$LIST" | awk '/Ubuntu/ && $NF==2 {sub(/^[ *]+/, ""); print $1; exit}')
 if [ -n "$DIST" ]; then
  WIN=$(cygpath -w "$PWD")
  MSYS2_ARG_CONV_EXCL='*' wsl.exe -d "$DIST" -- bash -lc 'set -e; cd "$(wslpath "$1")"; export PIP_NO_INDEX=1 TF_USE_LEGACY_KERAS=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled; V="$HOME/.venv_nchu_a01_x06"; test -x "$V/bin/python" || python3 -m venv --system-site-packages "$V"; "$V/bin/python" -c "import tensorflow, tensorflow_probability, tf_keras, wandb" || "$V/bin/python" -m pip install --no-index --find-links .x06_tools/wheels "tensorflow==2.14.1" "tf-keras==2.14.1" "tensorflow-probability==0.22.1" "numpy<2" pandas scipy scikit-learn wandb; "$V/bin/python" -u src/x06/run_a1.py' _ "$WIN"
  exit $?
 fi
fi
"$PY" -u src/x06/run_a1.py
