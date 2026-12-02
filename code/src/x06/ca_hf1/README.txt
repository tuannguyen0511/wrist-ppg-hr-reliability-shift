EXPLORATORY_POST_G3 | NCHU_5090_A01-X06-C-A-HF1
One-time grid-zero unblinding. CPU only. No raw data or neural-model inference.

Run from NCHU_5090_A01 with the existing Windows .venv_x06 Python 3.11 environment.
Set PYTHONDONTWRITEBYTECODE=1; set thread counts to 1 and CUDA_VISIBLE_DEVICES=-1.
Run test_ca.py first. On PC the archive-only test skips (no sandbox archive needed).
Then run_ca.py performs all preflight checks and tests the partition wrapper with the
actual frozen HF6 function against independent brute force on the original mixed fixture
BEFORE reading the real regression input tables. Expected: 6 positive and 1 zero mass,
7 draws restored in original order; REAL_FROZEN_HF6_WRAPPER_VS_BRUTE_FORCE_PASS.
The entire output directory is reserved before regression. Existing directory => STOP.
Never delete it to rerun after viewing results. Report technical failures to Director.

Exact code hashes and T03/T04/HF6 manifests are anchored to the frozen release manifest
from the supplied X04 input archive. The original HF6 patch.py was not present in
sandbox archives. The production runner verifies its hash and compiles its exact
bootstrap_p90_idmap function definition in an isolated namespace to avoid executing
any patch repair/CLI code. If its interface or dependencies are incompatible, the
preflight runtime test stops RC41. No fallback and no searchsorted bootstrap.
Sandbox synthetic tests use a separate test-only dict implementation and compare to
literal subject-cluster replication. Real HF6 idmap test is pending on PC.

Frozen T04 summary_point(..., compute_ci=False) calculates the point and E1 bootstrap.
The frozen rank_keep and weighted_quantile independently verify the selected set and
E2 point. E2 uses only the frozen HF6 idmap on that fixed set, called via hf1_bootstrap.py.
The wrapper classifies each original draw as positive-mass if any drawn ID has at
least one selected finite-error window. It calls the unchanged function once per
nonempty group and scatters its returned values to their original indices. No draw
is dropped, modified or resampled. An unexpected nonfinite positive-mass result
or non-NaN zero-mass result stops; never replace function outputs. check_flags is loaded
but never called. No C-B interpretation, flags, additional scores, or MC analysis.
Source and target RNG streams use the requested SeedSequence(20261126).spawn(2),
integers default dtype, fixed numeric S1..S15 and P02..P24 order. Same-cohort draws
are shared, contrasts computed draw-wise. No extra outcome seeds.

T03 numeric source errors for Welch regression use the original err_bpm field.
Target Welch regression uses shift-0 JSON HR and paired validity and E4 UTC index.
Archived regression checks used the HF6 grid S rows as proxy for unavailable source
summary; production ALWAYS reads actual source_arm_summary.csv. Diffs are in pp/bpm.
Both plain NOT_AVAILABLE and T04 NOT_AVAILABLE; reason numeric markers decode as NaN;
unknown numeric tokens fail. Belief native/bridge HR errors use actual HR_ECG.
Target COMBINED uses frozen score_model with fitted sklearn attributes restored from
locked JSON, no fit calls. Native ENTROPY uses locked score; bridge/target -ENTROPY.
Source MAE uses equal subject weighting across ECG-valid finite HR (unranked).

Output: 36 rows: 2 scores x 2 endpoints x 9 quantities. Contrast names explicitly
identify bridge/native for cohort/total, one common device contrast. E1 values and CI
are pp; E2 bpm. rank_coverage is a fraction, shared for both endpoints of a base
quantity. n_windows/n_subjects for E1 are valid denominator; E2 selected counts.
For contrasts no single count or rank coverage exists: NOT_AVAILABLE; base counts
remain in their own rows. New zero_mass_draws column: count for each actual base E2
bootstrap; E2 contrast count is the union of zero-mass row indices of the two
operands (if both bootstraps were computed). E1 and uncomputed E2: NOT_AVAILABLE.
Unreachable E2 => NOT_AVAILABLE and explicit reason;
E1 remains estimable. Nonfinite draw CI stays unavailable (no resampling replacement).
Descriptive native/bridge MAE is stored in config.json and printed separately.
Only endpoints_zero.csv, config.json, regression_gate.json, SHA256SUMS.txt are written.
Every result table and JSON carries EXPLORATORY_POST_G3; checksum file inherits scope.
No X06_STAGE/frozen edits. Post-run checksum verification covers all four input stages.
RC41 preflight, RC44 numeric regression gate failure, RC1 technical failure, RC0 done.

HF1 installation is isolated under src/x06/ca_hf1; original CA and HF6 files stay unchanged.
The PC diagnostic established that positive-only and zero-only real HF6 calls both
match brute force; combined wrapper with the actual frozen function is still pending PC.
Sandbox tests model the mixed-batch failure with a test double, never a production fallback.
Director verified outputs/X06_C absent and explicitly authorized the pre-unblinding restart.
