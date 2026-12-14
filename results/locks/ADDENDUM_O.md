# Addendum O: review round 4 checks (NCHU_5090_A01)

STATUS: LOCKED 2026-12-12. Approval: PI, 2026-12-12 ("Giao chỉ thị chatbot nhé chạy thôi").
No computation before the SHA-256 of this file is recorded in plan/18_Addendum_O_round4.sha256.

All analyses here are exploratory and were specified after the GalaxyPPG, WESAD and WildPPG results were known.
They change wording only. None of them changes the locked primary analysis, the frozen models or thresholds, or
any earlier output. Outputs go to outputs/H08_O/ (new; stop if it exists), aggregate tables only (no window-,
signal- or participant-level files). Log: logs/h08_o_<YYYYMMDD>.log.

Inputs (read only): frozen models and thresholds (outputs/H01/corr_root/outputs/T03/model_final.json,
thresholds.json; T03B CNN files as loaded by src/h03/run_h03.py), the window tables loaded by run_h03.load and
run_l2.configure (DaLiA, GalaxyPPG, WESAD), the L2 cuts (outputs/H06_L2/l2_strata.csv), the WildPPG .mat files read
with the N1 functions and mapping (src/h07_n/run_n.py, MAPPING_N0). Project code is imported, not modified.
Seeds: 20261221 (bootstrap), 20261222 (splits). Bootstrap: 2,000 person draws, as in run_h03 / run_l2 unless stated.
Never open GalaxyPPG HR.csv or IBI.csv.

## Reproduction gates (stop if any fails)
G1 run_l2 reproduces l2_forecast.csv WELCH COMBINED K=5 forecasts for T_E4, T_GW5, WESAD within 1e-6.
G2 k3_variant reproduces the K3 tau and source AUROC for drops SC and SE within 1e-9 (k3_retrained_without_feature.csv).
G3 WildPPG stage A with green PPG reproduces n1_forecast.csv WELCH COMBINED K=5 forecast and observed E1 within 1e-6.
G4 The calibration slopes of O5 (point estimates) reproduce 0.99, 1.28, 0.69 (Welch) to two decimals.

## O1. Scores without SC and without SE on all targets (review B1)
Refit with run_h05.k3_variant (drop SC; drop SE), whole source procedure, then apply unchanged to GalaxyPPG E4 and
GW5, WESAD and WildPPG (green, primary polarity). For each: source and target E1, E2, the K=5 reweighting forecast,
error with 95% CI (run_l2 / N1 bootstrap) and naive error. Thresholds are the K3 thresholds; nothing is fitted on
targets.

O2 (a trained accelerometer-only control) was dropped before locking: the ACC comparison was removed from the paper.

## O3. GW5 placed by the E4 accelerometer (review B2)
K=5 reweighting forecast for T_GW5 with each GW5 window given the stratum of its paired E4 window (same row in the
Galaxy table), for WELCH COMBINED and PPG_SQI, with CI; report next to the placement by GW5 A_RMS.

## O4. WildPPG pipeline checks (review A3)
(a) Clock alignment. ECG HR recomputed on windows shifted by s = -10 to +10 s in 2 s steps (whole windows).
For each participant and s: median absolute difference between Welch HR (green) and the shifted ECG HR over
ECG-valid stratum-1 windows; separately in the first and last third of the recording. Report the distribution over
participants of the best s and of its change between thirds, and the median absolute difference at s=0 and at the
best s.
(b) Channel. E1 (frozen model and tau) and E2 with /wrist/ppg_ir/v and /wrist/ppg_r/v instead of green, primary
polarity; also stratum-1 coverage and E2.
(c) Reference. The files hold no HR or R-peak annotations (N0 schema). Report per-participant median ECG HR in
stratum-1 windows (distribution) and the share of ECG-valid windows with reference HR below 40 or above 180 bpm.
(d) Accelerometer floor. For DaLiA E4, GalaxyPPG E4, GalaxyPPG GW5, WESAD E4 and WildPPG wrist: participant-
weighted 5th, 10th and 50th percentiles of A_RMS over windows with finite A_RMS, and the share of windows below
the stratum-1 cut (0.01272683 g). The E4 file resolution (1/64 g) is stated alongside.

## O5. Calibration slope intervals (reviews C8, B7)
Slope and intercept of an unpenalized logistic regression of (error > 5 bpm) on logit(1 - score), equal weight
per participant, ECG-valid windows with HR and score; PPG-DaLiA (out-of-fold), GalaxyPPG E4, GW5; Welch and CNN.
95% person-bootstrap CIs (paired draws for the two Galaxy arms, as run_h03).

## O6. Person-level conformal risk control (review B3)
E4 and GW5, WELCH COMBINED, k = 12 calibration participants, 500 splits (seed 20261222), evaluation on the other 11.
Per-participant loss L_i(t) = share of participant i's ECG-valid windows with score >= t that have error > 5 bpm
(0 if none retained). Candidate thresholds as run_h05.candidates. Threshold: the smallest t such that for every
candidate t' >= t, (k/(k+1)) mean_i L_i(t') + 1/(k+1) <= 0.10. If none exists, the split is "no threshold".
Report: number of splits with no threshold; over all 500 splits, the share with evaluation risk > 10% counting
"no threshold" as no exceedance and, separately, as exceedance; median and 2.5/97.5 percentiles of E1 and risk
over splits with a threshold.

## Use of results
- O1: if a score without SC lowers the K=5 forecast error on both GW5 and WildPPG, it is reported as an exploratory
  candidate; otherwise the paper says it did not.
- O3: reported as a check of B2.
- O4: if (a) shows a best shift other than 0 s or drift of 4 s or more in more than 4 of 16 participants, or (b)
  gives stratum-1 E2 below 15 bpm with another channel, the WildPPG E2 statements are rewritten and the problem
  reported; WildPPG coverage results (no ECG in the forecast) stay. (c) and (d) are reported as checks.
- O5: CIs added to Fig. 3 caption or text.
- O6: added to Table V or text, replacing the "nine participants" argument.
