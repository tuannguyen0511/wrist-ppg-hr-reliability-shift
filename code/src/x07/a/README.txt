PROJECT=NCHU_5090_A01, TASK=X07-A
ANALYSIS_CLASS=EXPLORATORY_POST_G3

Purpose: source-only technical lock of HGB_ERR under Addendum D sections 2,3,4,8.
No section 5/target evaluation. No raw-signal access, tuning, performance metric,
additional model family or performance gate. G2-D approval remains with Director.

INSTALLATION
Use the single PowerShell installation command provided with the ZIP from the
project root NCHU_5090_Research/NCHU_5090_A01. It refuses an existing src/x07/a.
The launcher checks project ID, output/report absence, package and six input hashes
before venv setup. It requires CPython 3.11.9 (the Addendum D locked environment).
If missing, STOP:PYTHON_3.11_UNAVAILABLE; if patch version differs,
STOP:PYTHON_VERSION_MISMATCH. Wheel resolution failure: STOP:BINARY_WHEEL_UNAVAILABLE.
Other installation failures: STOP:ENVIRONMENT_INSTALL_FAIL (local pip log retained).
New .venv_x07 uses the verified t03_requirements.lock, binary wheels only, no cache.
Pip installs required transitive dependencies. Explicit joblib installation is
allowed only when missing after pinned-package validation. An existing incompatible
venv is not repaired. The launcher runs pip check and the synthetic test suite,
then invokes the runner. Temporary files and installation/test logs are contained
in src/x07/a; no output directory or report is overwritten. Do not delete outputs
or rerun following a STOP; preserve evidence and consult Director.

INPUT CONTRACT
The input ZIP manifest (9/9) and full Addendum D SHA were verified at package build.
The PC runner verifies the five authorized section 2 inputs plus the lock file.
PROJECT_STATE.md is read only for the project-ID check; no frozen hash is given for it.
The runner never reads target tables or target signals. It executes the exact
hash-verified algorithms.py source (no pycache), imports its FEATURES, fit_model,
score_model and score_threshold via that module; pipeline.py is not executed.
The COMBINED reproduction uses the stored y_error_gt5 (the frozen pipeline label),
not a label recomputed from rounded err_bpm. Schema lists this field. CSV is read
with utf-8-sig, original row order, YES/NO masks, nonnumeric/nonfinite numeric cells
as NaN, unique subject/window keys. The 15 stored chosen_C values, counts and fold
membership are checked. OOF finite scores and NaN mask must match the frozen
column; tau must match 0.2284122303600185. Any reproduction failure blocks HGB.

MODEL AND TAU
Exactly the prescribed HistGradientBoostingRegressor configuration and squared
error adaptation. Fold-local SimpleImputer(median,keep_empty_features=True), no
scaling. Target log1p(stored err_bpm); score = negative prediction. No sample weights.
Each complete pass fits 15 LOSO models and one final model; repeat full pass exactly
once. Compare both full row-aligned arrays via numpy.array_equal(equal_nan=True).
Require finite predictions on all usable rows, NaN elsewhere. This is a structural
check, not a performance metric. Source coverage uses frozen score_threshold.
Only its exact TAU_TOLERANCE_UNREACHABLE RuntimeError activates the fallback.
Enumerate score>=tau achievable coverage levels, aggregating tied scores as a group,
using integer subject weights proportional to 1/n_ECGvalid(subject). Compare exact
rational distances to 0.80; accept only within 0.01. If distinct achievable levels
are exactly equidistant, choose the first in descending score-threshold order
(higher tau); both satisfy the same nearest-coverage criterion. Record tie count.
No jitter or alternate threshold rule. Other errors propagate as STOP.

OUTPUT CONTRACT
outputs/X07_A/ is created exclusively after preflight and before fitting. All files
are opened with exclusive creation; errors leave partial evidence in place.
- hgb_oof_scores.csv: exact source key order; repr(float(score)), nan for unusable.
- hgb_final_model.joblib: dict with keys imputer and model, sklearn objects.
- G2D_config.json: all get_params(), feature order, pins and actual dependency
  versions, thread settings and threadpool info, tau/coverage, fallback metadata,
  counts, input/package hashes, final prediction hash. The imputer missing_values
  NaN is represented by the JSON string "NaN" rather than nonstandard JSON NaN.
  Final prediction hash: raw regressor predictions, all source rows in original
  CSV order, NaN for unusable, canonical NaN, little-endian float64 C-order bytes.
  This does not export the prediction array or a performance statistic.
- regression_gate.json: source reproduction gate; failures before HGB record STOP.
- FILE_OPEN_AUDIT.txt: JSON lines, launcher + synthetic tests + production runner.
- SHA256SUMS.txt: five output payload hashes, exclusive creation.
- reports/NCHU_5090_A01-X07-A_REPORT.md: source technical results, no target outcomes.
Only gates, counts, tau, source coverage, status and paths are printed. Real values
are not available on the web executor. The PC handoff ends with STATUS=COMPLETE or
STOP:<code>. No final scientific lock approval is implied by technical completion.

AUDIT SCOPE AND LIMITATIONS
Python open-event hook rejects forbidden substrings case-insensitively before and
after path resolution, denies raw/shared_data/extracted components, denies project
files outside the exact input and own-file allowlist and rejects input writes.
Only necessary Python/OS/runtime files are allowed outside the project; NUL/devnull
is allowed. Temporary runtime files are confined to the package. The test log
contains nine INTENTIONAL denied synthetic-path probes, marked phase TEST, not
accesses to real datasets. Any unexpected test denial or production denial stops.
Python audit hooks cover Python open events, not native-library OS-level I/O or
separate pip/venv child processes. Those children receive only runtime paths and
the authorized requirements file, no research data argument. The audit is not a
security sandbox against hostile code. The output audit snapshot is finalized
before writing its own checksum manifest; early failures before output reservation
save audit evidence in the package directory instead of touching outputs.

VALIDATION
Synthetic tests use exact frozen algorithms.py from the supplied archive, no real
windows. Sandbox versions differ from production pins (see TEST_OUTPUT.txt).
The Windows venv/wheel installation, real 64697-row CSV SHA, real 15-fold source
reproduction, HGB tau/coverage, full-data deterministic repeat, and PC publication
cannot be verified here. All are mandatory PC checks; no fallback to sandbox
versions or relaxed tolerances. No HGB performance numbers were computed.
