#!/usr/bin/env bash
set -euo pipefail
cd 'A01_ROOT_PLACEHOLDER'
V="$HOME/.venvs/NCHU_5090_A01_x06_gpu"
if [[ ! -f logs/X06_A2_latest_log.txt ]]; then echo 'X06_A2_NOT_LAUNCHED'; exit 0; fi
LOG=$(cat logs/X06_A2_latest_log.txt)
if flock -n "$V/x06_a2_execution.lock" true; then echo 'RUNNER_STATUS=NOT_RUNNING'; else echo 'RUNNER_STATUS=RUNNING'; fi
if [[ -f outputs/X06_STAGE/checkpoint_ledger.json ]]; then
 "$V/bin/python" - <<'PY'
import json
from pathlib import Path
p=Path('outputs/X06_STAGE')
d=json.loads((p/'checkpoint_ledger.json').read_text())
folds=sum((p/'fold_models'/f'S{i}'/'COMPLETE.json').is_file() and f'S{i}' in d for i in range(1,16))
print(f'FOLDS_COMMITTED={folds}/15 (hash verification occurs in runner)')
print('FINAL_MODEL_COMMITTED='+str('FINAL' in d and (p/'final_model/COMPLETE.json').is_file()))
PY
fi
if [[ -f outputs/X06_STAGE/progress.json ]]; then cat outputs/X06_STAGE/progress.json; fi
if [[ -f "$LOG" ]]; then echo "LOG=$LOG"; tail -n 35 "$LOG"; fi
if [[ -f outputs/X06_STAGE/handoff.json && -f outputs/X06_STAGE/SHA256SUMS.txt ]]; then echo '=== HANDOFF ==='; cat outputs/X06_STAGE/handoff.json; fi
