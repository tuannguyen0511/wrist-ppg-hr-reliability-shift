NCHU_5090_A01 X06-A2, production runner. Install only into src/x06.
No package install. The validated WSL2 venv and Option A HF2 activation script
must exist. Exact package versions, CUDA path and TF fingerprint checked.
Original adapter/integrity are loaded from src/x06/a1gpu, not changed.
Run start_a2.sh through launch_a2.sh from the project root. Launch log is in
logs/ (operational log only); all model outputs are in outputs/X06_STAGE/.
Resume: only after interruption (not GPU failure without Director decision),
rerun the same launch command. Completed fold SHA manifest and file set verified.
Incomplete scratch is discarded on resume; no intra-fold epoch recovery.
Final model uses all 15 in model development, 13 weight-training, 2 internal
validation; same validation pair as S1, locked before training.
Fresh seed per model, deterministic mode attempted. On explicit determinism
incompatibility, retry same fold in fresh process with determinism disabled;
subsequent models inherit OFF. No CPU fallback; generic GPU/other errors STOP.
Upstream loss and validation criterion are used internally but not exported.
Two online prior passes for entropy/STD, with reset to uniform state between
passes. Prior fits weight-training labels only. No held-out leakage.
Timing handoff sums elapsed wall seconds of successful model runs, including
per-fold preprocessing, inference and save/reload; excludes preflight, failed
attempts and downtime. Epoch progress file is updated after each epoch.
Sandbox mock tests exercise orchestration only. GPU runtime, actual model
serialization and predictions are checked on the PC. Do not start X06-A3 before
Director acceptance. Never distribute raw data or per-window output publicly.
