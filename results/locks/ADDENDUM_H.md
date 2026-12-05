# Addendum H: correction of the PPG-DaLiA accelerometer units

Project NCHU_5090_A01. Written by the Director on 2026-12-05, before any corrected result was computed.
Approval: PI, 2026-12-05, "Duyệt Addendum H" (approval of the proposed correction; this text records it).

## 1. Defect

The PPG-DaLiA pickle files store wrist acceleration in g (median magnitude about 1.01 in S1 and S2).
`src/t03/pipeline.py` (line 236) and `src/t03b/pipeline.py` (line 25) divide it by 64 again.
GalaxyPPG E4 counts (/64), GalaxyPPG Watch5 m/s^2 (/9.80665) and WESAD counts (/64) are converted correctly.
Source models were therefore fitted on accelerometer amplitudes 64 times smaller than those they received on the target.

The defect was found from an external review after all results had been seen. Corrected target results are a
post-results correction of a unit error. They are not blind confirmatory results and must not be presented as such.

## 2. The only change

PPG-DaLiA wrist acceleration is used as stored. Everything else stays as locked: windows, features, C grid,
nested LOSO, seeds, the threshold rule (0.80 source coverage, tolerance 0.001), the Box-Cox transform code,
the CNN weights, GalaxyPPG data and processing, ECG reference, the 81 offsets, 2,000 person resamples
(seed 20261120) with the HF6 subject-index bootstrap, the margins (10 pp, 2 bpm) and the flag rules.

## 3. Steps

- H1. From the raw PPG-DaLiA pickles (read only), rebuild the 10 reliability features, Welch HR, the 13
  MOSCATO features and the CNN input spectra.
- H2. Refit with the locked code: Welch COMBINED, MOSCATO (Welch and CNN arms), CNN-arm COMBINED, and the
  source thresholds of ACC, PPG_SQI, COMBINED and MOSCATO. The CNN estimator is not retrained if its input
  spectra are unchanged (gate G1).
- H3. Apply the refitted models and thresholds to the stored GalaxyPPG window features.
- H4. Recompute source summaries, the 81-point grid (all windows and steady windows), primary endpoints,
  decision flags, opposite-polarity result, filter effect, per-participant and activity tables, risk-coverage.

## 4. Gates

A failed gate stops the run and is reported. Tolerances are not changed afterwards without a written note to the PI.

- G1. With the original division, H1 reproduces the stored DaLiA features, HR and MOSCATO features (relative
  tolerance 1e-9). Without it, A_RMS, A_SDMAX, MeanACC and Peak2peakACC are 64 times the stored values
  (relative tolerance 1e-9); all other features and Welch HR are unchanged (1e-9); CNN spectra are unchanged (1e-6).
- G2. The refit code applied to the original tables reproduces the stored out-of-fold scores (1e-8), chosen C,
  final coefficients and thresholds (1e-8) and source summary points (1e-8).
- G3. The target scoring and statistics code applied to the original models reproduces the published
  `outputs/T04_HF6` grid, endpoints and flags (values and confidence limits, 1e-8).
- G4. On corrected data, source COMBINED (both arms) out-of-fold scores, thresholds, E1 and E2 equal the
  originals (1e-6), as standardised logistic regression does not depend on feature scale. The ACC threshold is
  64 times the original and ACC source E1 and E2 are unchanged. MOSCATO may change (its Box-Cox offset is not
  scale free); old and new values are both reported.

## 5. Exploratory analyses (after gates G1 to G4 pass)

Rerun with their locked rules, only the inputs changing, each first reproducing its original numbers:
X01_HF1 (activity strata, reweighting, calibration, feature shift, oracle), X04 (WESAD), X06 (BeliefPPG scores
that use accelerometer features; BeliefPPG HR and ENTROPY are reused after checking that its preprocessing is
scale free), X07 (HGB), E01, E02, E03, then the result tables and figures. No new analysis is added.

## 6. Reporting

Every corrected result is reported, whatever its direction. The original numbers stay on file, marked as
superseded by this correction. The manuscript states the error and that it was corrected after results were
seen. Endpoint definitions and margins do not change. Any change to the claims or framing of the paper is
decided by the PI after the corrected results exist.

New files only: `src/h01/`, `outputs/H01/`, `reports/NCHU_5090_A01-H01_REPORT.md`. Existing outputs, code and
manuscripts are not overwritten.
