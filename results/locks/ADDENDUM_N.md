# Addendum N: external test on WildPPG (GĐ4), written before the data are opened

STATUS: LOCKED 2026-12-11. SHA-256 in `17_Addendum_N_WildPPG_external.sha256`. No WildPPG content was read
before locking.

Project NCHU_5090_A01. Written by the Director on 2026-12-11.
Approval: PI, 2026-12-11 ("Duyệt, khóa luôn").
State of the data at writing: WildPPG downloaded to `Shared_Data/raw/WildPPG_polybox_NWTuyNojU7aya1y/`
(16 participant .mat files and github_image.zip, 19,608,554,456 bytes, CC BY-NC-SA 4.0). The Director checked
all 17 SHA-256 values against `Shared_Data/checksums/WildPPG_polybox_NWTuyNojU7aya1y.sha256` (17/17 OK).
Only file names, sizes and checksums were read. No .mat file has been opened or parsed. github_image.zip is not
extracted. Everything known about the content comes from the dataset paper (Meier et al., NeurIPS 2024).

Purpose: a test whose plan, model, threshold, forecast and pass criteria are all fixed before any WildPPG value is
seen (review round 9: "not blind", B8, B9). Nothing fitted on DaLiA is refitted, re-tuned or re-thresholded.

## N0 Schema step (no values)
The Executor first lists, for every .mat file: variable and field names, shapes, dtypes, sampling-rate and unit
fields, string metadata, and the count of non-finite samples per signal. No signal statistics, no HR, no plots.
The Director maps fields to the inputs below and confirms in writing before N1 runs. If the wrist green PPG, wrist
ACC or sternum ECG is missing for a participant, that participant is excluded and listed.

## Inputs (fixed now)
- PPG: wrist (dorsal) green PPG (`ppg_g`, 128 Hz in the paper). Red and infrared are not used.
- ACC: wrist 3-axis accelerometer (128 Hz after the dataset's own resampling).
- Reference: sternum Lead I ECG (128 Hz). Cross-device alignment as released by the dataset authors.
- Windows: 8 s, 2 s stride, on a grid from the first to the last sternum ECG sample; resampled to the project's
  25 Hz common rate with the same code path as the GalaxyPPG E4 arm (Addendum H corrected version). Scheduled
  windows include those where the wrist device was off (hand washing); they count as not accepted in E1.
- ECG validity and reference HR: the project procedure used for the Polar H10 arm, unchanged except for the input
  rate. The dataset's own Pan-Tompkins HR is not used.
- ACC units (label-free rule, applied before any score is computed): for each participant, median |a| over all
  wrist samples; divisor d from {1, 9.80665, 64, 256, 512, 1024, 2048, 4096, 8192, 16384} closest to that median
  on a log scale; one dataset-wide d by majority. Pass if every participant's median |a|/d lies in [0.9, 1.1] g;
  otherwise stop and report before N1.
- Score and threshold: the frozen DaLiA Welch COMBINED model and tau = 0.228 (primary). Secondary: Welch ACC and
  Welch PPG_SQI with their frozen tau. CNN COMBINED (tau 0.450) only if the frozen checkpoint runs unchanged on
  the 25 Hz windows; otherwise reported as not run.
- Participants: all 16. Sensitivity: excluding participants with fewer than 50% ECG-valid windows.

## N1 Label-free coverage forecast (primary)
Same construction as Addendum L2: strata from the DaLiA A_RMS quintile cuts (0.0127, 0.0594, 0.1399, 0.2468 g;
K=5 primary, K=3 and K=10 sensitivity), cov_S(b) from DaLiA, target weights w_p(b) from WildPPG scheduled windows
with finite A_RMS (no ECG). Forecast = mean over p of sum_b cov_S(b) w_p(b). The forecast is computed and saved
to `outputs/H07_N/n1_forecast_only.csv` (with its SHA-256 in the run log) before the ECG reference is processed.
Observed: E1 at the frozen tau. Error = forecast minus observed. Comparator: naive forecast = source E1 (80.1%).
Uncertainty: 95% person-bootstrap of the error, resampling DaLiA and WildPPG participants, 2,000 draws,
seed 20261214.
Outcome for Welch COMBINED, K=5 (fixed now):
- PASS: |error| <= 2 pp.
- PARTIAL: |error| > 2 pp and |error| <= 0.5 x |naive error|.
- FAIL: otherwise.
Device term, reported whatever the outcome: the error after multiplying each participant's forecast by the share
of their scheduled windows with wrist output, as in L2. WildPPG uses a custom device, so a non-zero error can come
from the device as well as the cohort; the paper states this and does not separate the two.

## N2 Motion gradient (directional prediction, fixed now)
Prediction: within WildPPG, coverage in the lowest A_RMS stratum exceeds coverage in the highest stratum, with the
95% person-bootstrap interval of the difference above 0. Reported with per-stratum coverage, E2 and the
Wasserstein-1 distance between DaLiA and WildPPG score distributions in each stratum.

## N3 Transfer endpoints (descriptive)
E1 and E2 (offset 0) for WildPPG beside S, T_E4 and T_GW5; stage counts (scheduled, ECG-valid, with HR, accepted);
the difference WildPPG minus S with person-bootstrap intervals. No E/P flags.

## Outputs and rules
Code in `src/h07_n/` written by the Executor; the PI runs it. Outputs in `outputs/H07_N/`: aggregates only
(per-stratum and per-dataset rows; participant counts, no participant-level signals). WildPPG data are not
copied, redistributed or packaged. Any deviation from this plan is written to `outputs/H07_N/DECISIONS.md` and
named in the paper.

## Use of the result (fixed now)
All outcomes are reported in v15 as stated. The submission route chosen by the PI on 2026-12-11 (one more JBHI
round) does not depend on N; N changes the wording of the forecast claim:
- PASS: "the forecast met the 2 pp criterion on two of three external cohorts".
- PARTIAL: "the forecast removed most of the naive error but missed the criterion".
- FAIL: the forecast is reported as not transferring to a different device, and the claim is limited to E4.
