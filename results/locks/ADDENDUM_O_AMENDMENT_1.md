# Addendum O, amendment 1: gate G4 reference (NCHU_5090_A01)

STATUS: LOCKED 2026-12-12. Approval: PI, 2026-12-12 ("Duyệt, khóa và giao"). Amends plan/18_Addendum_O_round4.md (SHA-256 96e64b20c5b048e7ace24cb99e4b40f295518f585ce1e3b0f7af0b6d2424c828), which stays unchanged.
No computation under this amendment before its SHA-256 is recorded in plan/18a_Addendum_O_amend1.sha256.

## Reason
H08-O1 stopped at G4. The converged O5 Welch slope on GalaxyPPG E4 is 1.2742928 (Newton and L-BFGS agree to 3e-10;
23 participants, 34,938 windows). G4 asked for 1.28 to two decimals. Tracing the reference:
- The figure and manuscript value come from outputs/H02/A/corr/X01_HF1/X2_calibration.csv
  (SHA-256 ff5efa6a8cba1ad5fc8b5ea9baf2ad1aa7e86b65e23bee09e5413acc3ddde598): S 0.989050546934862,
  T_E4 1.27485565694591, T_GW5 0.694089859707835 (Welch).
- 1.27486 rounds to 1.27. The value 1.28 in the manuscript (v12 to v16) and in G4 was a rounding error by the
  Director, copied into the addendum. It is not a different analysis.
- The small remaining gap (5.7e-4 on T_E4, 4.3e-4 on S, 8e-5 on T_GW5) is consistent with the original X01_HF1 fit
  (sklearn LogisticRegression, penalty None, lbfgs, max_iter 200, default tol, weights 1/n per participant, clip
  1e-6) stopping before full convergence. Same windows, weights, clipping and model form.

## Change
G4 (replaces the G4 line of Addendum O): the O5 Welch point slopes on S, T_E4 and T_GW5 each lie within 0.005 of the
full-precision values in the X2_calibration.csv named above (verify its SHA-256 first). Nothing else changes: O1 to
O6, use rules, seeds, outputs and the rest of the gates stay as locked. O5 reports the converged estimates.

## Consequence for the manuscript
E4 slope reported as 1.27 (v16 corrected). The figure plots the source value and does not change.
