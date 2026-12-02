EXPLORATORY_POST_G3 | NCHU_5090_A01-X06-C-B
Run from NCHU_5090_A01 with existing Windows .venv_x06/Scripts/python.exe, CPU only.
No inference, training, raw signals, refit, threshold changes, or extra subgroups.
Do not remove outputs/X06_CB to repeat a failed/finished run. Preserve all evidence.

Dependencies: exact installed src/x06/ca_hf1/run_ca.py, test_ca.py, hf1_bootstrap.py
(hash-verified), frozen T03/T04/HF6 functions, locked derived tables. All addenda,
G2C 85 entries, stage 81, CA 3, X04_STAGE 4, T03 10, T04 14, HF6 6 checked.
Real HF6 wrapper versus brute force is retested before any C-B computations.
CA RNG draw hashes and tau are verified against CA config. Same engine point and
output_rows calls, fixed subject IDs and 2000 draws. Zero point computed first,
compared with all 36 frozen CA rows (point, CI, missingness, status, units); RC44
on numerical mismatch. No other grid point/MC/B1 computed until gate passes.
All 81 pairs have all 23 positive ECG-valid subject denominators in archived T04.
Source rows are constant and repeated in grid_81.csv (2916 rows).
MC: primary plus 20 seeds; 252 aggregate point rows and 12 summary rows. E1/E2
and cohort/total point only; no MC bootstrap or between-draw SD. Missing points
make min/max unavailable, sign consistency NO. Primary is checked at grid zero.
B1: stationary codes 1,5,8, MAIN/STEADY, native source and target. Exact Addendum B
and X04-C subject order and window_i index; stream 0/1 of seed 20261125 spawn(3).
Valid-subject IDs sorted numerically per sensitivity as X04; same draws across
scores. HF1 wrapper for E2, fixed rank set, identical CI rules. 24 aggregate rows
(including source and target and B1 contrasts). No B2. No WESAD subject-level table.
B1 flags use actual X04-C/Addendum B §5 rule: both MAIN and STEADY CIs exclude 0;
practical requires both magnitude thresholds. No additional same-sign veto added
to B1 (it is explicitly required for the C grid but not B1 in Addendum B/X04).
Grid flags require all 81 finite points of same nonzero sign and CIs on that side
of zero, plus magnitude criterion for practical. FINAL flags: both grid variants
must pass with same sign and all 21 MC points agree. Failure reason precedence:
both grid variants lack evidence => NO_EVIDENCE; discordant grid evidence/sign =>
PREPROCESSING_DEPENDENT; otherwise MC sign disagreement => MC_UNSTABLE.
Final practical requires final evidence plus practical in both variants.
32 flag rows: 5 grid contrast flags + 2 final flags + B1 flag per score/endpoint.
All outputs labeled EXPLORATORY_POST_G3; checksum manifests inherit scope.
Report lists deviations OPS-10/11/12/13 from hash-verified addendum tagged lines
(where available) plus HF1; no invented definitions. Report contains tables/flags
only, no interpretation. Bundle explicit allowlist: CB aggregates, CA aggregate
outputs, report, CB and HF1 code, frozen statistical source, checksum manifest.
No model files, prediction tables, raw data, or per-subject WESAD results.
The existing WESAD rights clearance is checked. No external data transfer except
the local aggregate review bundle copied to Downloads by the shell command.

Synthetic tests use frozen T03/T04 source with a test-only bootstrap double, not
a production fallback. Actual HF6 patch source and actual BeliefPPG prediction
tables unavailable in sandbox; actual PC HF6 brute-force gate and zero gate are
mandatory. Archive pairing test runs only in sandbox; it skips on PC. No actual
C-B outcomes are computed in sandbox. RC41 integrity/preflight, RC44 zero gate,
RC1 technical failure, RC0 complete. No automatic retries.
