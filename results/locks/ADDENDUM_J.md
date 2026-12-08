# Addendum J: labelled thresholds, finer activity matching, BCa intervals, feature neutralisation

Project NCHU_5090_A01. Written by the Director on 2026-12-07, before any number of this addendum was computed.
Approval: PI, 2026-12-07 ("thêm Adendum J luôn, nói chung tôi ok hết"), in reply to the analysis of external review
round 8 (`manuscript_prep/reviews/round8_external_2026-12-07/PHAN_TICH_REVIEW_VONG8.md`).

## 1. Status
All analyses are exploratory and were chosen after all earlier results, including the corrected ones, had been seen.
No decision rule changes. Everything computed is reported, whatever its direction. No earlier output, code or result
is changed. Raw signals, HR.csv and IBI.csv are not read.

## 2. Inputs (read only)
The corrected tables used by Addendum I (`outputs/H01/corr_root/outputs/T03`, `T03B`, `T04/windows_galaxy.csv`,
`T04_HF6/grid_81.csv`) and the loading, metric, re-anchoring and split functions of `src/h03/run_h03.py`, imported
unchanged. Gates G1 and G2 of Addendum I are repeated before any computation. Definitions of ready, accepted, E1,
all-window coverage, P90@tau, risk>5@tau and E2 are those of Addendum I section 3.

## 3. J1: labelled thresholds with k target participants (review B2)
Same 500 splits per k in {1, 2, 4, 8} as Addendum I (seed 20261205), each device and estimator arm separately.
- J1a, labelled coverage target: the highest score value t such that, over the ECG-valid windows of the k
  participants, the participant-weighted share that is ready with score >= t reaches 0.80.
- J1b, labelled risk target: among candidate thresholds (every distinct finite score of the k participants' ready
  ECG-valid windows), the lowest t such that risk>5@t on the k participants is at most 0.10 and at least one window
  is accepted. Plug-in estimate; windows of one participant are correlated, so no finite-sample guarantee is claimed.
  Undefined if no candidate meets the target.
Outcomes on the evaluation participants: E1, all-window coverage, P90@tau, risk>5@tau. Summary as in Addendum I
(median, 2.5th and 97.5th percentiles over splits, number of defined splits).
- J1c, nested interval at k = 4 for the frozen threshold, label-free re-anchoring (Addendum I), J1a and J1b:
  2,000 draws (seed 20261207); each draw picks one of the 500 splits at random and resamples its evaluation
  participants with replacement; E1, P90@tau and risk>5@tau are recomputed on the resample. Report the 2.5th and
  97.5th percentiles, and the same for the paired differences (re-anchored minus frozen, J1a minus frozen,
  J1b minus frozen) within each draw.

## 4. J2: finer activity matching of the cohort step (review B6)
Welch and CNN arms, frozen tau, ECG offset 0. Two restricted comparisons of DaLiA (S) with GalaxyPPG E4 (T_E4):
- J2a, seated rest: DaLiA activity code 1 (sitting) against GalaxyPPG baseline, adaptation, rest-1 to rest-5,
  meditation-1 and meditation-2.
- J2b, low motion: in both cohorts, windows with A_RMS at or below the participant-weighted 25th percentile of
  A_RMS over DaLiA ECG-valid windows.
For each: E1 (frozen tau, ECG-valid windows of the subset) and E2 (rank-80% within the subset) for S and T_E4, the
cohort step, and 95% person-bootstrap intervals (draws of Addendum I section 5). Participants without an ECG-valid
window in a subset are dropped from that subset and counted.

## 5. J3: BCa intervals (review B7)
Welch x COMBINED, offset 0: E1 and E2 of S, T_E4, T_GW5 and the cohort, device and total steps. Bias-corrected and
accelerated intervals from the 2,000 person-bootstrap draws of Addendum I section 5 (E2 with the retained set fixed,
as in the main analysis), acceleration from the leave-one-participant-out jackknife over source and target
participants (a target participant is removed from both devices). Reported beside the percentile intervals.

## 6. J4: feature neutralisation on the target (review A3)
Final quality model of each arm, frozen tau. For each of the ten features in turn, the feature is replaced on both
target arms by its training imputation median (the value the model uses for a missing feature). Report E1 and E2
for T_E4 and T_GW5 and the device step, with the change from the unmodified score. Point values only.

## 7. Outputs
Code `src/h04/run_h04.py` (`check` | `run`); aggregate tables in `outputs/H04/` (never overwritten); report
`reports/NCHU_5090_A01-H04_REPORT.md`. Not done in this addendum: the accelerometer 1 g check and the Polar
reference check, which need raw files.
