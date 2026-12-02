#!/usr/bin/env bash
set -Eeuo pipefail
cd 'A01_ROOT_PLACEHOLDER'
V="$HOME/.venvs/NCHU_5090_A01_x06_gpu"
[[ -x "$V/bin/python" && -f "$V/bin/activate_x06_cuda.sh" && -f configs/X06_tf_gpu_probe.lock ]]
if ! flock -n "$V/x06_a2_execution.lock" true; then echo 'X06_A2_ALREADY_RUNNING'; exit 2; fi
mkdir -p logs
LOG="$PWD/logs/NCHU_5090_A01-X06-A2_$(date +%Y%m%d_%H%M%S)_$$.log"
printf '%s\n' "$LOG" > logs/X06_A2_latest_log.txt
nohup setsid bash -c 'bash src/x06/start_a2.sh; rc=$?; printf "A01_X06_A2_RC=%s\n" "$rc"; exit "$rc"' </dev/null >"$LOG" 2>&1 &
PID=$!
printf '%s\n' "$PID" > logs/X06_A2_latest_pid.txt
printf '%s\n' "DETACHED_PID=$PID" "LOG=$LOG" 'LAUNCH_REQUESTED=YES' 'Use progress command to confirm preflight and training.'
