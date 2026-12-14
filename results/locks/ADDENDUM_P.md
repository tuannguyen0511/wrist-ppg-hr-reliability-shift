# Addendum P: last checks before IEEE Sensors Journal (NCHU_5090_A01)

STATUS: LOCKED 2026-12-13. Approval: PI, 2026-12-13 ("thực hiện lại chỉ thị"), after the Director listed the CNN run on
WildPPG, the non-cancelling error, the risk-coverage curves and the A_RMS x device model.
No computation before the SHA-256 of this file is recorded in plan/19_Addendum_P_sensors_journal.sha256.

All analyses are exploratory and post hoc: every target, WildPPG included, has been seen. Nothing here is blind.
No frozen model, threshold, locked criterion or earlier output changes. Outputs go to outputs/H09_P/ (new; stop if it
exists), aggregate tables only. Never open GalaxyPPG HR.csv or IBI.csv.
Definitions are those of Addenda L, N and O: K=5 cuts, E1, E2, participant weighting, ECG-valid windows, zero offset,
2,000 person-bootstrap draws (paired for the two GalaxyPPG arms; cuts re-estimated, models and tau fixed).
Seed 20261223.

## Gates (stop at the first FAIL)
G1 CNN path: the 7 LOSO weights of PPG-DaLiA S1 (outputs/T03B/checkpoints/cnn_loso/S1/rep00..06/best.pt) on
   outputs/T03B/checkpoints/fft_S1.npy, 7-window history, ensemble mean, reproduce HR_CNN_bpm of S1 in the corrected
   cnn_oof.csv within 0.01 bpm on every finite window.
G2 CNN score: the corrected final CNN-arm COMBINED model applied to the stored GalaxyPPG features reproduces the stored
   CNN COMBINED scores of both arms within 1e-6, and E1 at the frozen CNN tau reproduces 93.4 and 81.8 % (+-0.05).
G3 Welch path: WildPPG green PPG reproduces the N1 COMBINED K=5 forecast and observed E1 within 1e-6.
G4 O1 reproduction: the scores without SC and without SE reproduce target E1 and E2 of outputs/H08_O/o1_no_sc_se.csv
   on all four targets within 1e-6.

## P1. CNN estimator on WildPPG
The 7 frozen final CNN weights (outputs/T03B/cnn_final) and the corrected final CNN-arm COMBINED model with its frozen
tau, on the N1 windows. Input as in T03B: 4 x 1025 spectra (fft_grid) of band-passed PPG and the three accelerometer
axes at 25 Hz, history of 7 windows starting at the first window of the recording. Features: those of N1.
A window is ready if its 7 spectra are finite and it is not flat. Report E1, E2, median absolute error, coverage and E2 by
stratum, the K=5 forecast from the source CNN scores, its error with CI, and the naive error; also the share of
windows with an error above 5 bpm for Welch and CNN.

## P2. Reweighting error that cannot cancel
For each target (E4, WESAD, GW5 by its own A_RMS, GW5 by the paired E4 A_RMS, WildPPG), with Welch COMBINED, and CNN COMBINED
where available: D = sum_b W(b) |c_T(b) - c_S(b)|, with W(b) the mean over participants of the share of their ECG-valid
windows in stratum b and c the participant-mean coverage in the stratum. Report D, the signed sum, the five terms,
and bootstrap CIs. D is non-negative and biased upwards in small samples: also report D between random halves of the
source participants (500 splits, median and 95th percentile) as its value under no shift.

## P3. Risk against coverage
Selective risk = participant-mean share of retained ECG-valid windows with an error above 5 bpm, as a function of the
participant-mean coverage, threshold varied over the pooled score quantiles (200 steps). Scores: Welch COMBINED, without SC, without SE;
CNN COMBINED. Data: source (out of fold), E4, WESAD, GW5, WildPPG. Report risk at coverage 50, 70, 80 and 90 %, the area
under the curve from 10 to 100 % coverage (AURC), the differences of the two reduced scores from COMBINED with paired
CIs, and the largest coverage at which risk is at most 10 % using all labels, with CI. A participant with no retained
window at a threshold is left out of the risk mean; stop the curve where fewer than half the participants remain.

## P4. Does retention at a given A_RMS depend on the dataset or device
Window-level logistic model of retention at tau (Welch COMBINED; ECG-valid windows) on a restricted cubic spline of
log10(A_RMS) (4 knots at the source 5, 35, 65 and 95 % quantiles), an arm indicator, and their interaction, each participant with
total weight 1. Covariance from 2,000 person-bootstrap refits; Wald tests of (a) the interaction and (b) arm plus
interaction. Comparisons: E4 against GW5 (both placed by the E4 A_RMS, paired draws), source against E4, source against WESAD,
source against WildPPG. Population-averaged model; no random effects are claimed. Holm correction over the 4 tests of (b).
Also the ten stratum contrasts of Table III with Holm-adjusted bootstrap p values.

## Use of results (fixed now)
- P1: reported whatever it gives. Outcome words as in Addendum N: pass (|error| <= 2 pp), partial (at most half the naive
  error), fail. If not fail, the abstract and conclusion restrict the WildPPG finding to the Welch pipeline.
- P2: if D on E4 exceeds 2 pp, the paper says that its 0.4 pp match depends on cancellation between strata.
- P3: the score without SC is called better than COMBINED on a target only if the CI of the AURC difference is below 0.
  If it is not better on GW5 and WildPPG, the paper drops the word candidate. If no coverage of at least 20 % reaches 10 %
  risk on the GW5, the paper says the target is out of reach for this score, whatever the calibration.
- P4: if (b) is significant after Holm for E4 against GW5, the covariate-shift assumption on A_RMS is reported as
  rejected between the two sensors; otherwise the present wording is softened.
- Space: the paper stays within 9 pages.
