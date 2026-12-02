NCHU_5090_A01 / X06-C0-R1
Authority: Director order 2026-11-28; Amendment C2 supersedes C0 RC43 gate.
Run from the project root using the locked WSL2 GPU environment, start_c0r1.sh.
No dependency installation. No training, model modification, reference ECG parsing,
score fitting, threshold change, native A2 comparison or target inference.
Preflight uses the verified C0 source logic (original run_c0.py SHA
156c4f55c3754b05bc24547d799c810397b2e8747931785833c97fd5e684aed7),
adds exact C2 amendment SHA search in plan, and omits the old A2 reference read.
Checks Addendum C, C1, C2, 85 G2C entries, 79 stage files, source, GPU env,
prospective lock/15 pickles, and frozen fold/grid provenance. Target-derived frozen
files are read as bytes ONLY for required integrity checks; no raw target files.
Pickle deserialization inherently reads whole subject object; only wrist BVP/ACC
fields are accessed. Adapter dummy labels are solely for interface validation.
S2 bridge gate: same loaded locked fold, two calls with immediate seed reset
20261126; all three max absolute differences <= 1e-6 required. RC43 on mismatch.
No S2 gate predictions are saved. Production executes 15 x 21 draws, subject-major,
one loaded fold and preprocessed recording per subject; reset public Keras seed
immediately before every call to the unchanged HF2 decoder (batch128; continuous
prior propagation using fresh upstream PriorLayer instances for each decode).
No dropout change. PRIMARY=20261126; MC=1..20. Seed-major CSV MC output. Grid order
preserved from the two-column T03 read. Counts only; no across-draw statistics.
Expected primary 64,697 rows, MC 1,293,940 rows, 21 draws / 1,358,637 total.
Both outputs prepared outside the stage, checked for exact keys and finiteness,
then published with exclusive file creation and manifest extension (79 -> 81).
Rollback on caught publication exceptions. Abrupt kill/power failure may leave
partial publication; preserve files and request audit before any rerun. No resume
of partial computation, no auto-retry. If either output exists STOP RC41.
RC0 completed, RC41 integrity/structural failure, RC43 reproducibility gate failure,
RC1 runtime failure. Handoff counts are per seed; runtime seconds includes preflight.
Synthetic tests use actual locked source preprocessing with a surrogate decoder;
real TensorFlow/model reproducibility is tested only on PC. Amendment contents
not available in sandbox; exact SHA verified on PC using Director-supplied digests.
