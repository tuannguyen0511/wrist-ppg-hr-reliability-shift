# Addendum I: threshold repair, fold models on the target, feature shift

Project NCHU_5090_A01. Written by the Director on 2026-12-05, before any number of this addendum was computed.
Approval: PI, 2026-12-05, "Duyệt, chạy đi", in reply to the proposal to run new exploratory analyses
(re-setting the threshold and recalibrating on the target, applying the fold models, a feature-shift table)
with a hash lock before running.

## 1. Status

All analyses are exploratory. They were chosen after all earlier results, including the corrected ones, had been
seen. No decision rule, margin or flag applies. Everything computed is reported, whatever its direction.
No earlier output, code or result is changed.

## 2. Inputs (read only)

- `outputs/H01/corr_root/outputs/T03` and `T03B`: corrected source window table, models, thresholds, folds.
- `outputs/H01/corr_root/outputs/T04/windows_galaxy.csv`: corrected GalaxyPPG window table.
- `outputs/H01/corr_root/outputs/T04_HF6/grid_81.csv`: corrected endpoints, used only for gate G1.
- `outputs/H01/moscato_features_corrected.csv`: source accelerometer magnitude mean (MeanACC).

Estimator arms: Welch x COMBINED (main) and CNN x COMBINED. ECG offset 0 only. Arms: S, T_E4, T_GW5.
All summaries weight participants equally.

## 3. Definitions

- ready window: device present and HR estimate finite. accepted: ready, score finite and score >= threshold.
- E1: share of ECG-valid windows accepted, per participant, then averaged.
- all-window coverage: the same over every scheduled window.
- P90@tau: P90 of |HR - HR_ECG| over accepted ECG-valid windows, weighted so that each participant with at least
  one accepted window has equal total weight.
- risk>5@tau: per participant, share of accepted ECG-valid windows with error > 5 bpm; averaged over participants
  with at least one accepted window.
- E2: the locked rank-80% P90.

## 4. Gates (a failure stops the run)

- G1. From the window tables, the frozen thresholds reproduce the corrected E1 and E2 of `grid_81.csv` at offset 0
  for S (E1 from stored out-of-fold scores), T_E4 and T_GW5, both arms (1e-8).
- G2. The 15 refitted outer-fold models of each arm, using the stored chosen C, reproduce the stored out-of-fold
  source scores (1e-8).

## 5. I1: fold models on the target

Each of the 15 outer-fold quality models is applied to both target arms with the frozen tau. For each participant,
coverage is averaged over the 15 models, then over participants. Report: E1 per target arm; cohort step (minus the
stored source E1) and device step with 95% person-bootstrap intervals (2,000 draws, seed 20261120, source and
target resampled independently, target arms paired); the range of each step over the 15 single fold models;
E2 as the mean and range over the 15 models (no interval). The CNN HR estimator is not refitted; only the quality
model changes.

## 6. I2: label-free re-anchoring of the threshold

For k in {1, 2, 4, 8}: 500 random sets of k GalaxyPPG participants (seed 20261205, the same sets for both devices,
both arms and I3); the other 23 - k participants form the evaluation set. For each device separately, tau' is the
highest score value at which the participant-weighted share of all scheduled windows of the k participants that are
ready with score >= tau' reaches 0.80. No ECG or labels are used. If fewer than 80% of windows are ready, the split
is reported as undefined. On the evaluation set report E1, all-window coverage, P90@tau and risk>5@tau for the
frozen tau and for tau'. Summary: median and 2.5th to 97.5th percentile over the 500 splits. The percentiles
describe variation over the choice of calibration participants and are not confidence intervals.

## 7. I3: recalibration with k labelled participants

Same splits. For each device, fit an unpenalised logistic regression of (error <= 5 bpm) on logit(score), score
clipped to [1e-6, 1 - 1e-6], over the ECG-valid ready windows of the k participants, each participant with equal
total weight. The recalibrated probability replaces the score and the frozen tau is kept. Same outcomes and
summary as I2. A fit with one class only is reported as undefined.

## 8. I4: feature shift

For the ten COMBINED features and MeanACC (g), over ECG-valid windows, all activities and the stationary group of
X01_HF1 (DaLiA sitting, driving, working; GalaxyPPG seated and standing tasks and rests):
participant-weighted median and quartiles per arm; standardised mean difference T_E4 - S (cohort) and
T_GW5 - T_E4 (device) with the pooled participant-weighted standard deviation of the two arms, with 95%
person-bootstrap intervals (device: paired draws).
For the final model of each arm: participant-weighted mean of coefficient x standardised feature per arm, and its
change at the cohort and device step. These sum to the change in the mean logit of P(error > 5 bpm).
MeanACC is not a model feature and gets no contribution.

## 9. Outputs

Code in `src/h03/`, outputs in `outputs/H03/`, report `reports/NCHU_5090_A01-H03_REPORT.md`. Aggregates only.
No random-ranking baseline, conformal method, isotonic fit or other score is part of this addendum.
