PROJECT=NCHU_5090_A01, TASK=X07-B
ANALYSIS_CLASS=EXPLORATORY_POST_G3

DO NOT EXECUTE BEFORE DIRECTOR PACKAGE REVIEW. Use the existing .venv_x07.
No installation, model fitting, raw access, target threshold adaptation, or
result-dependent acceptance gate is implemented. One-time output guard:
outputs/X07_B and the report must both be absent. Never delete them for retry.

Input provenance
- Input ZIP MANIFEST_SHA256.txt: 14/14 verified in the sandbox.
- ADDENDUM_D.md SHA256 0e7ffa3750ccea06b4162bb5dcea5f35723acf3dac3933a723869ca28ae030ed.
- AUTHORIZATION.json SHA256 6e08939ee9e861781bda94d87e9cacefd66e77091248633d4d12fe121fe5200f.
- G2D_LOCKS.json SHA256 dcba191194ced251cc1e082a531cc30078002dc7f98c090a44874fa0eb64fdd2.
- The older G2-D document says target_evaluation_authorized=false. The later,
  separately hash-locked AUTHORIZATION.json explicitly authorizes one X07-B run
  and approves section 7. Both documents are verified; neither is edited.
- Exact full hashes of the eight Addendum D inputs, T03 environment lock,
  all ten G2-D files, and six frozen engine files are embedded in run_x07b.py.
- Redacted locked.py is for sandbox tests only. Production uses PC original
  SHA 4642e55a19e03ca4ff277e7c98a47b4cb769bdeb8097228d46d847cdb9f95fe3.

Execution
launch_x07b.py uses only the standard library and imports the stdlib-only
runner definitions. It starts the existing .venv_x07 interpreter, prechecks,
then runs synthetic unit tests, and only then invokes the production runner.
It installs nothing. Exact Python/dependency versions and thread settings are
required from the hash-locked G2D_config.json. CPU and single-thread limits.
--check-only: no real window table is opened and no production output folder
or report is created. It verifies all other hashes and runs synthetic tests.
The three window-table byte hashes (DaLiA, Galaxy, HGB OOF) are explicitly
DEFERRED until the full preflight. This resolves the no-window-open requirement;
all three are mandatory before production. The model file is hashed as bytes,
not deserialized. Synthetic fixtures may contain synthetic window CSVs under
temporary directories only. Precheck audit logs are exclusive files in src/x07/b.

Stage 1
Use frozen CA-HF1 load_engine, inputs, flag, num, data, point, percentile,
and HF1 partitioned_idmap. No invocation of CA preflight, belief, reg_diffs
or draws_for. Use the T04-HF6 source spawn(2)[1] and target direct seed 20261120
int16 arrays; require exact specified byte digests. Reproduce 972 grid rows
(2916 numbers), plus 12 zero-shift primary rows (36 numbers), using round-trip
reference CSV parsing. Absolute tolerance 1e-9. A failure writes the gate
record, keeps the directory and returns RC44 before deserializing HGB or
parsing HGB OOF values. Stage 0 hashes these artifacts as opaque bytes.

Stage 2/3
Join source OOF one-to-one using subject,window_i. Re-read source features with
Python float(), as in X07-A, to verify the exact final source-prediction bytes
from the locked serialized imputer and model. Predictions on usable rows are
only a technical identity check, never substituted for OOF. Score all target
rows with that model; evaluate the same HR Welch, validity and device-missing
rules. The source is constant. Both target devices share identical draw rows.
Compute learner differences on matched point estimates and draw-wise arrays
before percentiles. E1 is pp; E2 is bpm. Rank selection stays fixed during
bootstrap. For retained-at-tau, coverage is the frozen E1 subject mean, printed
as percent; P90_AT_TAU uses the actual threshold-retained set, the frozen T03
weighted_quantile and the HF6/HF1 bootstrap. It is not E2. Empty retained sets,
unreachable rank coverage or nonfinite bootstrap intervals are NOT_AVAILABLE,
not quality-based STOP gates. Grid flag evidence requires one nonzero common
sign with all intervals strictly excluding zero on that side; practical flags
also require all magnitudes >=10 pp or >=2 bpm, inclusive. No CI touching 0 passes.

Outputs (aggregate only)
endpoints_zero.csv 36 rows (3 learners x 2 endpoints x 6 quantities)
grid_81.csv 972 HGB_ERR rows; learner_diff_81.csv 972 L rows
retained_at_tau_81.csv 486 rows (2 learners x 3 arms x 81)
decision_flags.csv 12 rows (HGB_ERR and L x 2 endpoints x 3 contrasts)
regression_gate.json, config.json, FILE_OPEN_AUDIT.txt, SHA256SUMS.txt
reports/NCHU_5090_A01-X07-B_REPORT.md: all flags, zero-shift results, grid
ranges and retained-at-tau zero-shift table; full precision CSVs authoritative.
Every results row carries EXPLORATORY_POST_G3. No raw/window/subject results
are exported. HGB_ERR is not a reproduction of or comparison with Liang et al.
The approved minimum reporting rule applies whatever the outcome.

Audit scope
Production runner installs a Python open-event hook before reading preflight
files. Exact project input allowlist, forbidden path tokens on both original
and resolved paths, no writes to frozen inputs. Python/library runtime paths
are allowed for imports. The launcher performs only fixed-path project and
package checks and subprocess invocation. Python audit events are not a native
OS-level sandbox; FD opens are recorded but cannot be resolved by this hook.
Audit is frozen before its own checksum manifest is written. A technical stop
preserves available gate/audit/report evidence. No automatic retry.

Tests
TEST_OUTPUT.txt records observed sandbox output. Actual frozen algorithms,
statistics, HF6 function and wrapper were used. The supplied redacted locked.py
has one BASE path line redacted; the test-only engine-root option temporarily
substitutes its verified redacted hash in memory. It never runs on production
paths. PC default tests verify the original locked.py hash. The synthetic
end-to-end test runs all 81 points, uses a separate analytic synthetic reference,
loads a synthetic serialized HGB model and verifies outputs, manifest and audit.
The final runner publication test substitutes synthetic preflight and window
reader fixtures only; actual locked environment, real PC input hashes, model
prediction hash and regression gate cannot be tested in this sandbox.
