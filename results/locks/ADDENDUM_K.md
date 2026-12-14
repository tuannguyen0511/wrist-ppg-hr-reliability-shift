# Addendum K: unit audit, motion strata, retrained scores, person-level risk rule

Project NCHU_5090_A01. Written by the Director on 2026-12-11, before any number of this addendum was computed.
Approval: PI, 2026-12-11 ("H1: bài cơ chế + Addendum K"), in reply to the analysis of external review round 9
(`manuscript_prep/reviews/round9_external_2026-12-11/PHAN_TICH_REVIEW_VONG9.md`).

## 1. Status
All analyses are exploratory and were chosen after all earlier results, including the corrected ones, had been seen.
No earlier output, code or decision rule is changed. Everything computed is reported, whatever its direction.
K1 reads raw accelerometer files (DaLiA and WESAD pickles; GalaxyPPG E4/ACC.csv and GalaxyWatch/ACC.csv) and the
timestamps of those files only. GalaxyPPG HR.csv, IBI.csv and all ECG files are not opened. No raw signal or
participant-level table leaves `outputs/H05/` in any release; released tables are aggregates.

## 2. Inputs (read only)
As Addendum J section 2, plus the raw files named in section 1. Functions of `src/h03/run_h03.py` and
`src/h04/run_h04.py` are imported unchanged. Gates G1 and G2 of Addendum I are repeated before any computation.

## 3. K1: unit audit (review A2)
For each accelerometer stream: DaLiA wrist (E4, 32 Hz), WESAD wrist (E4, 32 Hz), GalaxyPPG E4 (32 Hz) and GalaxyPPG
GW5 (25 Hz).
- Rest samples: DaLiA activity code 1 (sitting; activity at 4 Hz mapped to ACC samples); WESAD label 1 (baseline;
  label at 700 Hz mapped to ACC samples); GalaxyPPG the 8 s windows of the seated-rest set of Addendum J (J2a) in
  `T04/windows_galaxy.csv`, mapped to file samples by timestamp (E4 microseconds, GW5 milliseconds).
- Per participant: median of the vector magnitude of the raw values over rest samples; the same after the scale the
  corrected pipeline applies (DaLiA x1, WESAD and GalaxyPPG E4 /64, GW5 /9.80665); for DaLiA also after the
  pre-correction scale (/64).
- Pass rule, fixed now: every participant median after the corrected scale lies in [0.9, 1.1] g.
- Sampling rate: for the GalaxyPPG files, (n - 1) / (last - first timestamp) per file against the nominal rate.
  DaLiA and WESAD pickles carry no timestamps; their rates are nominal only.
- Resting ECG heart rate: participant median of the reference HR over the rest windows of the corrected window
  tables (DaLiA activity 1; GalaxyPPG seated rest), reported for plausibility. No pass rule.
Report the median, minimum and maximum over participants and the number of participants outside the pass range.

## 4. K2: motion strata and score distributions (review B1)
Welch and CNN arms, COMBINED, frozen tau, offset 0. Strata: five bins of A_RMS cut at the participant-weighted 20th,
40th, 60th and 80th percentiles of A_RMS over DaLiA ECG-valid windows. Each window is placed by its own A_RMS; for
the device step both GalaxyPPG arms are placed by the E4 A_RMS so that windows stay paired.
Per stratum: E1 for S, T_E4 and T_GW5 (ECG-valid windows of the stratum); E2 (rank-80% within the stratum, as
Addendum J J2); cohort step (T_E4 - S) and device step (T_GW5 - T_E4) for E1 and E2; Wasserstein-1 distance between
the participant-weighted distributions of the score over ready ECG-valid windows (S vs T_E4, T_E4 vs T_GW5),
computed from 1,000 evenly spaced quantiles. 95% intervals from the 2,000 person-bootstrap draws of Addendum I
section 5 (E2 with the retained set fixed). Participants and windows per stratum are counted; a participant with no
ECG-valid window in a stratum is dropped from that stratum.

## 5. K3: scores retrained without a feature (review B2)
Welch arm only. For each of the ten features in turn, and once with all ten (reproduction check), repeat the T03
procedure on DaLiA with that feature column removed: nested leave-one-participant-out with the inner choice of C
from the same grid, out-of-fold source scores, tau at 80% participant-weighted source coverage
(`score_threshold`), and a final model with C chosen by inner LOSO on all source participants.
Reproduction gate: with all ten features the out-of-fold scores, tau and final model must reproduce the stored ones
(largest absolute score gap <= 1e-8); otherwise stop.
Report per variant: source out-of-fold AUROC for error <= 5 bpm (ECG-valid ready windows, pooled), AUROC of the
ACC-only score on the same windows, tau, chosen C values; E1 and E2 for S (out-of-fold), T_E4 and T_GW5 (final
model at its own tau); cohort and device steps with 95% person-bootstrap intervals (draws of Addendum I section 5;
E2 with the retained set fixed).

## 6. K4: person-level risk rule (review B3)
Same device and arm combinations as Addendum J J1. New splits: 500 per k in {4, 8, 12}, seed 20261211, drawn as in
Addendum I. Candidate thresholds: 401 evenly spaced quantiles (0 to 1) of the k calibration participants' ready
ECG-valid scores. Risk at t on a participant set = mean over participants with at least one accepted ECG-valid window
of the share of those windows with error > 5 bpm (as Addendum I).
- K4a plug-in: lowest candidate with risk <= 0.10 on the k participants (as J1b, on this candidate grid).
- K4b person-level upper bound: lowest candidate whose 90th percentile of risk over 1,000 resamples of the k
  calibration participants with replacement (seed 20261212) is <= 0.10.
Outcomes on the evaluation participants: E1, P90@tau, risk>5@tau, and the share of splits whose evaluation risk
exceeds 0.10 (exceedance). Summary: median, 2.5th and 97.5th percentiles over defined splits, number defined.
A split-conformal or Learn-then-Test bound with the participant as the exchangeable unit needs at least 9
calibration participants at the 10% level; it is not computed here.

## 7. Not computed
Holm or FDR adjustment of the score-level flags (the flags of exploratory rows are removed from the manuscript
instead), a mixed model, the Polar R-peak check (it needs files this addendum does not open), re-setting outside
GalaxyPPG, a second dataset.

## 8. Outputs
Code `src/h05/run_h05.py` (`check` | `run`); tables in `outputs/H05/` (never overwritten); report
`reports/NCHU_5090_A01-H05_REPORT.md`.
