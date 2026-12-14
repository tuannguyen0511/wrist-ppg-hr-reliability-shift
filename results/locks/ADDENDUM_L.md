# Addendum L: independent reimplementation (L1) and label-free coverage forecast (L2)

Project NCHU_5090_A01. Written by the Director on 2026-12-11 before any number of this addendum was computed.
Approval: PI, 2026-12-11 ("Bây giờ, chạy toàn bộ, 1 lần nữa, và nếu thỏa thì nộp tiếp, không thỏa thì đổi journal ... giao cho chatbot").
Code is written by the Executor chatbot from the specifications below without access to project code (L1) or with the
listed project code only (L2); the PI runs it locally. All analyses are exploratory and follow all earlier results.
GalaxyPPG HR.csv and IBI.csv are never opened. Outputs are aggregates only.

## L1 Independent reimplementation (review A2)
Input to the Executor: the Methods text of manuscript v14 (sections II-A to II-E, no results), a data-format note, and
no project code or outputs. The Executor writes `src/h06_l1/` that, from the raw DaLiA pickles and the GalaxyPPG E4
(BVP, ACC), GalaxyWatch (PPG, ACC), PolarH10 (ECG) and Event files, computes Welch HR, the ten features, the
COMBINED score with nested LOSO on DaLiA, tau at 80% participant-weighted coverage, and E1 and E2 (offset 0) for S,
T_E4 and T_GW5, with the cohort and device steps. Reported beside the corrected project values.
Agreement criteria fixed now: every E1 level and step within 1.0 pp of the project value; every E2 level within
max(2 bpm, 10%); E2 steps of the same sign. Outcome: AGREE if all hold, otherwise DISAGREE with a list of the
largest differences and their first point of divergence (windows, ECG validity, HR, features, scores, tau).

## L2 Label-free forecast of target coverage (review A1, B1)
Strata: A_RMS cut at the participant-weighted quintiles of DaLiA ECG-valid windows (primary K=5; sensitivity K=3 and
K=10, same construction). cov_S(b): participant-weighted share of DaLiA ECG-valid windows accepted at tau in stratum b
(participants without windows in b dropped). Target weights: for each target participant p, w_p(b) = share of p's
scheduled windows with finite A_RMS that fall in b (no ECG used). Forecast = mean over p of sum_b cov_S(b) w_p(b).
Observed: E1 (ECG-valid windows) and coverage over all scheduled windows.
Targets: GalaxyPPG E4, GalaxyPPG GW5 (placed by its own A_RMS) and WESAD (corrected windows of Addendum H, X04 stage).
Scores: Welch COMBINED (primary), CNN COMBINED, Welch ACC and Welch PPG_SQI, each with its own frozen tau.
Comparator: the naive forecast equal to the source E1.
Uncertainty: 95% person-bootstrap intervals of the forecast error (forecast minus observed E1), resampling source and
target participants (2,000 draws; seeds 20261120 for DaLiA and GalaxyPPG as Addendum I, 20261213 for WESAD).
Device residual on the GW5 (label-free): observed minus forecast; the same after multiplying each participant's
forecast by the share of their windows with device output; Wasserstein-1 between source and target score
distributions within strata.
Criterion fixed now: the forecast is ADEQUATE if, for Welch COMBINED, the absolute forecast error is at most 2 pp on
both GalaxyPPG E4 and WESAD. Results are reported whatever the outcome.

## Decision after L1 and L2 (fixed now)
- L1 AGREE and L2 ADEQUATE: continue to Addendum M (device-robust score chosen on source data only) and the external
  dataset, then JBHI.
- L1 DISAGREE: find the cause before any submission.
- L2 not ADEQUATE: write v15 as a transfer-evaluation paper and change journal.
