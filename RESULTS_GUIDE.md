# Results guide

**Correction notice (v1.2.0):** See [CORRECTION.md](CORRECTION.md) for the unit error, verified original and corrected values, and folder-by-folder supersession status. Use the corrected H01 tables for the affected target results from the original confirmatory analysis. They are post-results corrections, not blind confirmatory results. Legacy exploratory tables, T05 presentation tables and legacy figure-data files remain historical. Corrected exploratory tables and updated manuscript figures are supplied in v1.3.0 (see below). The table and CSV field inventory below document historical files, not corrected results.

SOURCE_SUPPORTED: stage and analysis-class descriptions from FACTS.md. OBSERVED: file inventory, row counts and column names below. No endpoint computation was performed. The original confirmatory analysis was T04_HF6 Welch × Combined; CNN rows were pre-specified secondary; X01, X04, X06 and X07 were exploratory. These analysis classifications are historical, not classifications of the corrected results. E1 and E2 are different endpoints; P90_AT_TAU is not E2.

| Result folder / stage | Analysis class / role | Main shipped files | Original stage manifest |
|---|---|---|---|
| `T03` | Source-only descriptive risk–coverage | `risk_coverage_source.csv` | No local stage SHA256SUMS supplied |
| `T04` | Target risk–coverage; comparison rows, Welch x Combined primary context; CNN secondary where applicable | `risk_coverage_galaxy.csv` | No local stage SHA256SUMS supplied |
| `T04_HF6` | Original confirmatory (affected results superseded): Welch x Combined; CNN rows pre-specified secondary; other comparison/control rows not separately classified in FACTS.md | `SUPERSESSION_LEDGER.csv`, `endpoints_primary.csv`, `grid_81.csv`, `secondary_decision_flags.csv`, `secondary_steady_grid_81.csv` | `results/T04_HF6/SHA256SUMS.txt` |
| `T05` | Presentation of T04/HF6; T1 descriptive; Welch x Combined primary; CNN rows pre-specified secondary; other comparator rows not separately classified | `tables/S1_steady_full_grid.csv`, `tables/S2_cnn_all_grid.csv`, `tables/T1_cohorts_windows.csv`, `tables/T2_primary_endpoints.csv`, `tables/T3_secondary_all_scores.csv` | No local stage SHA256SUMS supplied |
| `T05_HF2` | Exploratory presentation of X01 | `tables/S10_EXPLORATORY_POST_G3.csv`, `tables/S9_EXPLORATORY_POST_G3.csv` | No local stage SHA256SUMS supplied |
| `X01_HF1` | Exploratory post-G3 | `X1_81point_ranges.csv`, `X1_cohort_contrasts.csv`, `X1_exclusion_counts.csv`, `X1_levels.csv`, `X1_per_group_device.csv`, `X2_calibration.csv`, `X2_delta_device_paired.csv`, `X2_discrimination.csv`, `X2_reliability_10bins.csv`, `X3_feature_shift_per_group.csv`, `X3_score_ks_per_group.csv`, `X5_ranges_81.csv`, `X5_results.csv`, `X5_transfer_delta.csv` | No local stage SHA256SUMS supplied |
| `X04` | Exploratory post-G3 (WESAD stationary) | `B_contrasts.csv`, `B_sensitivity.csv`, `availability_summary.csv`, `identity_check.csv`, `numbers_ledger_X04.csv` | `results/X04/SHA256SUMS.txt` |
| `X06_C` | Exploratory post-G3 (BeliefPPG) | `endpoints_zero.csv` | `results/X06_C/SHA256SUMS.txt` |
| `X06_CB` | Exploratory post-G3 (BeliefPPG timing and WESAD) | `b1_wesad.csv`, `decision_flags.csv`, `grid_81.csv`, `mc_draws.csv`, `mc_summary.csv` | `results/X06_CB/SHA256SUMS.txt` |
| `X07_A` | Exploratory post-G3 (source-only fit; shipped regression gate/manifest only) | `regression_gate.json` | `results/X07_A/SHA256SUMS.txt` |
| `X07_B` | Exploratory post-G3 (target evaluation) | `decision_flags.csv`, `endpoints_zero.csv`, `grid_81.csv`, `learner_diff_81.csv`, `retained_at_tau_81.csv` | `results/X07_B/SHA256SUMS.txt` |
| `E01` | Exploratory, after review: wrist side, all-window coverage, mean and median error | `input_hashes.csv`, `ra_per_person_summary.csv`, `ra_wrist_difference.csv`, `ra_wrist_strata.csv`, `rb_contrasts.csv`, `rb_coverage_all_windows.csv`, `rc_error_grid_81.csv`, `rc_error_grid_range.csv`, `rc_error_zero.csv` | `results/E01/SHA256SUMS.txt` |
| `E02` | Exploratory, after review: retained-set counts | `input_hashes.csv`, `rd_e2_set_counts.csv` | `results/E02/SHA256SUMS.txt` |
| `E03` | Exploratory, after review: device step split by GW5 output | `input_hashes.csv`, `re_device_step_split.csv` | `results/E03/SHA256SUMS.txt` |
| `locks` | Scientific lock and authorization metadata; not an endpoint analysis | `NCHU_5090_A01_G2D_LOCKS.json`, `NCHU_5090_A01_X07B_AUTHORIZATION.json`, `NCHU_5090_A01_X07_FINAL_LOCKS.json` | Original source lock chain; no local stage manifest supplied |

## Corrected H01 files (v1.2.0)

| Folder | Shipped files | Role |
|---|---|---|
| `results/H01/T03/` | `thresholds.json` | Corrected source thresholds |
| `results/H01/T03B/` | `thresholds_t03b.json` | Corrected source thresholds |
| `results/H01/T04/` | `risk_coverage_galaxy.csv`, `secondary_filter_effect.csv`, `secondary_polarity.csv` | Corrected target aggregate tables |
| `results/H01/T04_HF6/` | `endpoints_primary.csv`, `grid_81.csv`, `secondary_decision_flags.csv`, `secondary_steady_decision_flags.csv`, `secondary_steady_grid_81.csv` | Corrected endpoints, grids and flags |
| `results/H01/` | `gate_G2.json`, `gate_G3.json`, `gate_G4.json` | Supplied correction verification records |
| `results/locks/` | `ADDENDUM_H.md` | Correction plan and provenance |

The corrected files are supplied byte-for-byte. The root manifest covers them. The original stage manifests remain historical records, not verification of the new H01 files. The H01 code is supplied for inspection and needs the original project layout and inputs. The legacy T05 and T05_HF2 presentation tables are superseded (not replaced) and will not be regenerated. See [T05_MAPPING.md](T05_MAPPING.md) for the corrected file locations and unavailable equivalents.

## Added in v1.3.0

| Folder | Content |
|---|---|
| `results/H02/` | Corrected exploratory tables in `X01_HF1`, `X04`, `X06_C`, `X06_CB`, `X07_A`, `X07_B`, `E01`, `E02` and `E03`, under the original released file names; `changed_flags.csv` and `aggregate_difference_summary.json` |
| `results/H03/` | Exploratory analyses specified after the corrected results (Addendum I) |
| `results/H04/` | Exploratory analyses specified after the corrected results (Addendum J) |
| `results/locks/` | `ADDENDUM_I.md` and `ADDENDUM_J.md` |
| `figures_code/v14/` | Updated manuscript figures, scripts and `FIGURE_SHA256.txt` |

All results released in v1.3.0 after the correction are post-results values, not blind confirmatory results. See [ANALYSIS_LAYERS.md](ANALYSIS_LAYERS.md) for the analysis layers and lock hashes. The supplied H02 stage manifests may reference omitted workspace files and pre-redaction hashes. Use the root release manifest for the shipped files. The v14 figure scripts expect the original project layout and scratch aggregate inputs; a complete regeneration from the public tree alone is not verified.

## Added in v1.4.0

The new files are listed below. Analysis status and lock hashes are in [ANALYSIS_LAYERS.md](ANALYSIS_LAYERS.md). H07_N contains the only blind result, the locked Welch motion prediction on WildPPG (preset criterion not met, FAIL). H05 and H06 are exploratory after corrected results; H08_O and H09_P are exploratory after the WildPPG results. The WildPPG CNN evaluation is not blind.

| File | Content |
|---|---|
| `code/src/h05/run_h05.py` | Addendum K analysis script. |
| `code/src/h06_l1/run_l1.py` | Addendum L independent reimplementation script. |
| `code/src/h06_l2/run_l2.py` | Addendum L motion-only coverage prediction script. |
| `code/src/h07_n/n0_schema.py` | Addendum N WildPPG schema inspection script. |
| `code/src/h07_n/run_n.py` | Addendum N external evaluation script. |
| `code/src/h08_o/run_o.py` | Addendum O analysis script with amendment 1 reproduction gate. |
| `code/src/h09_p/run_p_r2.py` | Addendum P analysis script; version that produced the released results. |
| `figures_code/v18/FIGURE_SHA256.txt` | SHA-256 values for the figure set. |
| `figures_code/v18/figures/fig1_design.pdf` | Study design figure, identical to v14. |
| `figures_code/v18/figures/fig2_decomposition.pdf` | Decomposition figure, identical to v14. |
| `figures_code/v18/figures/fig6_ranking_calibration.pdf` | Ranking and calibration figure, identical to v14. |
| `figures_code/v18/figures/graphical_abstract.pdf` | Graphical abstract for observed and predicted coverage. |
| `figures_code/v18/graphical_abstract.py` | Graphical abstract generation script. |
| `results/H05/k1_resting_ecg_hr.csv` | Aggregate resting ECG heart-rate summaries. |
| `results/H05/k1_unit_audit.csv` | Accelerometer scale, magnitude and sampling-rate audit summaries. |
| `results/H05/k2_motion_strata.csv` | Motion stratum boundaries, endpoints, intervals and counts. |
| `results/H05/k3_retrained_without_feature.csv` | Feature-ablation scores, source discrimination, thresholds and endpoints. |
| `results/H05/k4_person_risk_rule.csv` | Person-level risk rule split summaries and exceedance shares. |
| `results/H05/run_info.json` | Run status, gate and input/output provenance metadata. |
| `results/H06_L1/DECISIONS.md` | Implementation decisions and analysis conventions. |
| `results/H06_L1/l1_endpoints.csv` | Independent reimplementation aggregate endpoints and steps. |
| `results/H06_L1/l1_stage_counts.csv` | Aggregate stage and feature-availability counts and threshold metadata. |
| `results/H06_L2/l2_forecast.csv` | Motion-based coverage forecasts, observed coverage, errors and intervals. |
| `results/H06_L2/l2_gw5_residual.csv` | GW5 stratum forecasts, residuals and output-adjusted summaries. |
| `results/H06_L2/l2_strata.csv` | Source stratum coverage, target weights and counts. |
| `results/H06_L2/run_info.json` | Run status, gate and input/output provenance metadata. |
| `results/H07_N/DECISIONS.md` | Implementation decisions and analysis conventions. |
| `results/H07_N/forecast_lock.json` | Forecast filename, SHA-256 and pre-ECG stage record. |
| `results/H07_N/n1_forecast.csv` | External evaluation coverage forecasts, observed values, errors, intervals and outcomes. |
| `results/H07_N/n1_forecast_only.csv` | Pre-ECG forecast table and output-adjusted forecasts. |
| `results/H07_N/n2_strata.csv` | Motion-stratum coverage, error, score shift and counts. |
| `results/H07_N/n3_endpoints.csv` | Aggregate endpoints, contrasts, intervals and retained-set counts. |
| `results/H07_N/stage_counts.csv` | Aggregate scheduled, valid, available and accepted window counts. |
| `results/H08_O/DECISIONS.md` | Implementation decisions and analysis conventions. |
| `results/H08_O/o1_no_sc_se.csv` | Feature-ablation forecasts, endpoint summaries and intervals. |
| `results/H08_O/o3_gw5_e4_placement.csv` | GW5 forecasts by accelerometer placement, observed coverage and errors. |
| `results/H08_O/o4a_alignment.csv` | Aggregate alignment shift and early/late recording summaries. |
| `results/H08_O/o4b_channels.csv` | Channel-specific aggregate coverage and heart-rate error endpoints. |
| `results/H08_O/o4c_reference.csv` | ECG reference heart-rate distribution and extreme-value shares. |
| `results/H08_O/o4d_acc_floor.csv` | Acceleration magnitude percentiles, below-cut shares and resolution metadata. |
| `results/H08_O/o5_calibration.csv` | Calibration intercepts, slopes and bootstrap intervals. |
| `results/H08_O/o6_conformal.csv` | Conformal risk-rule split summaries, coverage and exceedance shares. |
| `results/H08_O/run_info.json` | Run status, gate and input/output provenance metadata. |
| `results/H09_P/DECISIONS.md` | Implementation decisions and analysis conventions. |
| `results/H09_P/p1_cnn_wildppg.csv` | Welch and CNN external endpoints, forecasts, errors, intervals and outcomes. |
| `results/H09_P/p1_strata.csv` | Welch and CNN endpoints by motion stratum. |
| `results/H09_P/p2_noncancelling.csv` | Non-cancelling and signed prediction errors, stratum terms and source half-split summaries. |
| `results/H09_P/p3_curves.csv` | Aggregate risk-coverage curve points and intervals. |
| `results/H09_P/p3_summary.csv` | Risk at selected coverage levels, area summaries, differences and attainable coverage. |
| `results/H09_P/p4_table3_holm.csv` | Stratum contrasts, bootstrap intervals and Holm-adjusted p values. |
| `results/H09_P/p4_tests.csv` | Spline Wald tests, bootstrap metadata, knots and Holm-adjusted joint p values. |
| `results/H09_P/run_info.json` | Run status, gate and input/output provenance metadata. |
| `results/locks/ADDENDUM_K.md` | Unchanged locked Addendum K protocol. |
| `results/locks/ADDENDUM_L.md` | Unchanged locked Addendum L protocol. |
| `results/locks/ADDENDUM_N.md` | Unchanged locked Addendum N protocol. |
| `results/locks/ADDENDUM_O.md` | Unchanged locked Addendum O protocol. |
| `results/locks/ADDENDUM_O_AMENDMENT_1.md` | Unchanged locked Addendum O Amendment 1 protocol. |
| `results/locks/ADDENDUM_P.md` | Unchanged locked Addendum P protocol. |

The H06_L1 run_info.json and H07_N run_info.json and schema listing are omitted because they contain participant metadata or file lists. Other run_info.json files may reference omitted inputs. The new analysis scripts require the original project layout, inputs and modules. They are supplied for inspection and cannot be run from this repository alone. The H09_P results were produced by `code/src/h09_p/run_p_r2.py`. Two earlier versions stopped on technical errors (a path error and a serialization error) before publishing results; no method, seed, model or threshold was changed. Those versions are not shipped.

The current figures are in `figures_code/v18/`. The fig1, fig2 and fig6 PDFs are byte-identical to their v14 counterparts; their scripts remain in `figures_code/v14/`. The graphical abstract is new. WildPPG-derived aggregate tables (all of `results/H07_N/`, and WildPPG rows or WildPPG-only tables in `results/H08_O/` and `results/H09_P/`) and the graphical abstract are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Observed CSV fields (literal headers; legacy tables)

- `results/T03/risk_coverage_source.csv` (328 aggregate/ledger rows): `actual_coverage`, `kept_windows`, `method`, `p90_bpm`, `reason`, `scope`, `subjects`, `target_coverage`.
- `results/T04/risk_coverage_galaxy.csv` (820 aggregate/ledger rows): `device`, `arm`, `method`, `target_coverage`, `actual_coverage`, `kept_windows`, `p90_bpm`, `reason`.
- `results/T04_HF6/SUPERSESSION_LEDGER.csv` (9746 aggregate/ledger rows): `file`, `field`, `row_key`, `old_value_or_label`, `new_value`, `original_sha256`.
- `results/T04_HF6/endpoints_primary.csv` (12 aggregate/ledger rows): `scope`, `delta_e4_s`, `delta_gw5_s`, `arm`, `method`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`, `paired_ecg_valid_windows`, `paired_subjects`, `source_subjects`, `galaxy_subjects`.
- `results/T04_HF6/grid_81.csv` (9720 aggregate/ledger rows): `scope`, `delta_e4_s`, `delta_gw5_s`, `arm`, `method`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`, `paired_ecg_valid_windows`, `paired_subjects`, `source_subjects`, `galaxy_subjects`.
- `results/T04_HF6/secondary_decision_flags.csv` (40 aggregate/ledger rows): `arm`, `method`, `endpoint`, `quantity`, `ci_excludes_zero_all_81`, `practical_threshold_all_81`, `point_min`, `point_max`, `unit`.
- `results/T04_HF6/secondary_steady_grid_81.csv` (9720 aggregate/ledger rows): `scope`, `delta_e4_s`, `delta_gw5_s`, `arm`, `method`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`, `paired_ecg_valid_windows`, `paired_subjects`, `source_subjects`, `galaxy_subjects`.
- `results/T05/tables/S1_steady_full_grid.csv` (9720 aggregate/ledger rows): `scope`, `delta_e4_s`, `delta_gw5_s`, `arm`, `method`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`, `paired_ecg_valid_windows`, `paired_subjects`, `source_subjects`, `galaxy_subjects`.
- `results/T05/tables/S2_cnn_all_grid.csv` (4860 aggregate/ledger rows): `scope`, `delta_e4_s`, `delta_gw5_s`, `arm`, `method`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`, `paired_ecg_valid_windows`, `paired_subjects`, `source_subjects`, `galaxy_subjects`.
- `results/T05/tables/T1_cohorts_windows.csv` (3 aggregate/ledger rows): `dataset`, `device`, `subjects`, `sessions`, `windows`, `ecg_valid_percent`, `device_absent_percent`, `steady_percent`.
- `results/T05/tables/T2_primary_endpoints.csv` (24 aggregate/ledger rows): `scope`, `arm`, `method`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`, `paired_ecg_valid_windows`, `paired_subjects`, `source_subjects`, `galaxy_subjects`, `ci_excludes_zero_all_81`, `practical_threshold_all_81`.
- `results/T05/tables/T3_secondary_all_scores.csv` (120 aggregate/ledger rows): `arm`, `method`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`, `paired_ecg_valid_windows`, `paired_subjects`, `source_subjects`, `galaxy_subjects`, `ci_excludes_zero_all_81`, `practical_threshold_all_81`.
- `results/T05_HF2/tables/S10_EXPLORATORY_POST_G3.csv` (24 aggregate/ledger rows): `group`, `feature`, `smd_gw5_minus_e4`, `ci_low`, `ci_high`, `n_subjects`, `n_paired_windows`, `unit`, `bootstrap_draws`, `bootstrap_seed`, `analysis_class`, `source_table`, `arm`, `method`, `ks_distance`.
- `results/T05_HF2/tables/S9_EXPLORATORY_POST_G3.csv` (18 aggregate/ledger rows): `dataset`, `arm`, `method`, `auroc`, `auroc_ci_low`, `auroc_ci_high`, `auprc`, `auprc_ci_low`, `auprc_ci_high`, `n_subjects`, `n_ecg_valid_windows`, `n_reported_windows`, `n_excluded_not_reported`, `analysis_class`, `source_table`, `slope`, `intercept`, `n_windows`, `delta_device_auroc`, `ci_low`, `ci_high`, `n_paired_reported_windows`, `device`, `auroc_min_81`, `auroc_max_81`, `n_grid`, `n_undefined_one_class`, `reason`.
- `results/X01_HF1/X1_81point_ranges.csv` (96 aggregate/ledger rows): `sensitivity`, `arm`, `level`, `endpoint`, `quantity`, `min_over_81`, `max_over_81`, `n_grid_points`, `n_subjects`, `n_valid_windows_at_zero`, `analysis_class`.
- `results/X01_HF1/X1_cohort_contrasts.csv` (24 aggregate/ledger rows): `sensitivity`, `arm`, `endpoint`, `contrast`, `value`, `ci_low`, `ci_high`, `n_source_subjects`, `n_target_subjects`, `n_source_valid_windows`, `n_target_valid_windows`, `unit`, `analysis_class`.
- `results/X01_HF1/X1_exclusion_counts.csv` (18 aggregate/ledger rows): `sensitivity`, `device`, `group`, `all_windows`, `total_windows`, `percent_of_arm`, `analysis_class`.
- `results/X01_HF1/X1_levels.csv` (120 aggregate/ledger rows): `sensitivity`, `arm`, `method`, `level`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `n_subjects`, `n_valid_windows`, `n_kept_windows`, `n_subjects_lacking_group`, `unit`, `analysis_class`.
- `results/X01_HF1/X1_per_group_device.csv` (48 aggregate/ledger rows): `sensitivity`, `arm`, `group`, `device`, `endpoint`, `value`, `n_subjects`, `n_valid_windows`, `analysis_class`.
- `results/X01_HF1/X2_calibration.csv` (6 aggregate/ledger rows): `dataset`, `arm`, `slope`, `intercept`, `n_subjects`, `n_windows`, `analysis_class`.
- `results/X01_HF1/X2_delta_device_paired.csv` (2 aggregate/ledger rows): `arm`, `delta_device_auroc`, `ci_low`, `ci_high`, `n_subjects`, `n_paired_reported_windows`, `analysis_class`.
- `results/X01_HF1/X2_discrimination.csv` (6 aggregate/ledger rows): `dataset`, `arm`, `method`, `auroc`, `auroc_ci_low`, `auroc_ci_high`, `auprc`, `auprc_ci_low`, `auprc_ci_high`, `n_subjects`, `n_ecg_valid_windows`, `n_reported_windows`, `n_excluded_not_reported`, `analysis_class`.
- `results/X01_HF1/X2_reliability_10bins.csv` (60 aggregate/ledger rows): `dataset`, `arm`, `bin`, `bin_lower`, `bin_upper`, `mean_predicted_error_probability`, `observed_error_frequency`, `n_windows`, `n_subjects`, `analysis_class`.
- `results/X01_HF1/X3_feature_shift_per_group.csv` (20 aggregate/ledger rows): `group`, `feature`, `smd_gw5_minus_e4`, `ci_low`, `ci_high`, `n_subjects`, `n_paired_windows`, `unit`, `bootstrap_draws`, `bootstrap_seed`, `analysis_class`.
- `results/X01_HF1/X3_score_ks_per_group.csv` (4 aggregate/ledger rows): `group`, `arm`, `method`, `ks_distance`, `ci_low`, `ci_high`, `n_subjects`, `n_paired_windows`, `unit`, `bootstrap_draws`, `bootstrap_seed`, `analysis_class`.
- `results/X01_HF1/X5_ranges_81.csv` (4 aggregate/ledger rows): `scenario`, `device`, `e1_min_81`, `e1_max_81`, `e2_min_81`, `e2_max_81`, `n_grid`, `n_subjects`, `analysis_class`.
- `results/X01_HF1/X5_results.csv` (8 aggregate/ledger rows): `scenario`, `device`, `endpoint`, `value`, `ci_low`, `ci_high`, `frozen_value`, `tau`, `auroc`, `auroc_ci_low`, `auroc_ci_high`, `frozen_auroc`, `frozen_auroc_ci_low`, `frozen_auroc_ci_high`, `n_subjects`, `n_ecg_valid_windows`, `n_reported_windows`, `n_kept_windows`, `analysis_class`.
- `results/X01_HF1/X5_transfer_delta.csv` (2 aggregate/ledger rows): `scenario`, `endpoint`, `delta_device`, `ci_low`, `ci_high`, `n_subjects`, `n_paired_ecg_valid_windows`, `analysis_class`.
- `results/X04/B_contrasts.csv` (40 aggregate/ledger rows): `arm`, `endpoint`, `contrast`, `delta_e4_s`, `sensitivity`, `point`, `ci_low`, `ci_high`, `n_subjects_left`, `n_subjects_right`, `n_windows_left`, `n_windows_right`, `unit`, `analysis_class`, `EVIDENCE`, `PRACTICAL`.
- `results/X04/B_sensitivity.csv` (8 aggregate/ledger rows): `arm`, `endpoint`, `contrast`, `delta_e4_s`, `sensitivity`, `point`, `ci_low`, `ci_high`, `n_subjects_left`, `n_subjects_right`, `n_windows_left`, `n_windows_right`, `unit`, `analysis_class`, `EVIDENCE`, `PRACTICAL`, `note`.
- `results/X04/availability_summary.csv` (26 aggregate/ledger rows): `arm`, `cohort`, `delta_e4_s`, `sensitivity`, `E1`, `n_subjects`, `n_windows`, `n_total`, `n_missing`, `E2`, `n_kept`, `rank_coverage`, `analysis_class`.
- `results/X04/identity_check.csv` (36 aggregate/ledger rows): `arm`, `endpoint`, `delta_e4_s`, `B1`, `B2`, `direct`, `residual`, `status`, `analysis_class`.
- `results/X04/numbers_ledger_X04.csv` (48 aggregate/ledger rows): `arm`, `endpoint`, `contrast`, `delta_e4_s`, `sensitivity`, `point`, `ci_low`, `ci_high`, `n_subjects_left`, `n_subjects_right`, `n_windows_left`, `n_windows_right`, `unit`, `analysis_class`, `EVIDENCE`, `PRACTICAL`, `source_table`, `note`.
- `results/X06_C/endpoints_zero.csv` (36 aggregate/ledger rows): `analysis_class`, `score`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`, `rank_coverage`, `n_windows`, `n_subjects`, `status`, `reason`, `zero_mass_draws`.
- `results/X06_CB/b1_wesad.csv` (24 aggregate/ledger rows): `analysis_class`, `score`, `endpoint`, `sensitivity`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`, `rank_coverage`, `n_windows`, `n_subjects`, `status`, `reason`, `zero_mass_draws`.
- `results/X06_CB/decision_flags.csv` (32 aggregate/ledger rows): `analysis_class`, `score`, `endpoint`, `contrast`, `stage`, `EVIDENCE`, `PRACTICAL`, `FINAL_EVIDENCE`, `FINAL_PRACTICAL`, `sign`, `reason`.
- `results/X06_CB/grid_81.csv` (2916 aggregate/ledger rows): `analysis_class`, `score`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`, `rank_coverage`, `n_windows`, `n_subjects`, `status`, `reason`, `zero_mass_draws`, `delta_e4_s`, `delta_gw5_s`.
- `results/X06_CB/mc_draws.csv` (252 aggregate/ledger rows): `analysis_class`, `seed`, `score`, `endpoint`, `quantity`, `value`, `unit`, `status`.
- `results/X06_CB/mc_summary.csv` (12 aggregate/ledger rows): `analysis_class`, `score`, `endpoint`, `quantity`, `draws`, `finite_draws`, `minimum`, `maximum`, `sign_consistency`, `sign`, `unit`.
- `results/X07_B/decision_flags.csv` (12 aggregate/ledger rows): `analysis_class`, `learner`, `endpoint`, `quantity`, `EVIDENCE`, `PRACTICAL`, `sign`.
- `results/X07_B/endpoints_zero.csv` (36 aggregate/ledger rows): `analysis_class`, `learner`, `delta_e4_s`, `delta_gw5_s`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`.
- `results/X07_B/grid_81.csv` (972 aggregate/ledger rows): `analysis_class`, `learner`, `delta_e4_s`, `delta_gw5_s`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`.
- `results/X07_B/learner_diff_81.csv` (972 aggregate/ledger rows): `analysis_class`, `learner`, `delta_e4_s`, `delta_gw5_s`, `endpoint`, `quantity`, `value`, `ci_low`, `ci_high`, `unit`.
- `results/X07_B/retained_at_tau_81.csv` (486 aggregate/ledger rows): `analysis_class`, `learner`, `delta_e4_s`, `delta_gw5_s`, `quantity`, `tau`, `coverage_percent`, `coverage_ci_low`, `coverage_ci_high`, `metric`, `p90_at_tau_bpm`, `ci_low`, `ci_high`, `n_valid`, `n_retained`, `n_subjects_retained`, `zero_mass_draws`.

## Provenance and regeneration limits

Original stage SHA256SUMS.txt files list original workspace copies, including omitted files and pre-redaction hashes. Verify this release using the root MANIFEST_SHA256.txt. Three whole source files were omitted by the Director during recuration, including the original X07_A G2D_config.json. F6 figure data trace to the exploratory S8 table (`T05_HF2/tables/S8_EXPLORATORY_POST_G3.csv`), which is not shipped; F6's figure data table (`figures_code/figure_data/F6.csv`) is shipped, but the F6 trace to S8 cannot be re-run from the release. F8 also has missing trace inputs S8 and S11 (`T05_HF2/S11_EXPLORATORY_POST_G3.csv`). All other shipped trace source filenames have matching aggregate tables, some under `results/<stage>/tables`; this is a filename check only, not regeneration. The original figure script expects a `data/` scratch alias and flat stage paths; no claim of unchanged execution is made. The full build/trace is NOT_VERIFIED and cannot complete with the shipped inputs alone.
