set -euo pipefail
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled TF_USE_LEGACY_KERAS=1
unset PIP_NO_INDEX
SRC=.x06_tools/BeliefPPG
V=.venv_x06
[ "$(git -C "$SRC" rev-parse HEAD)" = 751cf56f30244d715fdda424cd94f91817beac44 ]
echo '4ac90f9a31401bdae05e6329c086cffb8f8ac5aee25cd7eb5b80b13bd1e2bab1  .x06_tools/BeliefPPG_source.zip' | sha256sum -c -
[ ! -e "$V" ] || { echo VENV_ALREADY_EXISTS_STOP; exit 1; }
python -c 'import sys; assert sys.version_info[:2]==(3,11)'
python -m venv "$V"
PY="$V/Scripts/python.exe"
mkdir -p configs
# Resolve newest TF under upstream requirements; runtime smoke test is mandatory.
"$PY" -m pip install --report "$V/install_report.json" -r "$SRC/requirements.txt" 'wandb<0.19'
"$PY" -m pip check
"$PY" -m pip freeze > configs/X06_tf_probe.lock
"$PY" -c 'import json; from pathlib import Path; p=Path("configs/X06_tf_probe.lock"); d=json.loads(Path(".venv_x06/install_report.json").read_text()); f=p.open("a"); [f.write("# wheel "+i["metadata"]["name"]+" "+str(i.get("download_info",{}).get("archive_info",{}).get("hashes",{}))+"\n") for i in d["install"]]'
"$PY" src/x06/a1t/probe.py
