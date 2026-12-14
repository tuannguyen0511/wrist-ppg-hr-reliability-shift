# Code and aggregate results for wrist-PPG heart-rate reliability under cohort and device shift

**Correction notice (v1.2.0):** A PPG-DaLiA accelerometer unit error was found after all results had been seen. Read [CORRECTION.md](CORRECTION.md) before using any result, table or figure. Corrected target results in `results/H01/` are post-results corrections, not blind confirmatory results. Original affected results are superseded; legacy presentation tables remain historical.

**Release notice (v1.3.0):** Corrected exploratory results are in `results/H02/`; analyses specified after the corrected results are in `results/H03/` and `results/H04/`. Updated manuscript figures and their hashes are in `figures_code/v14/`. All results released in v1.3.0 after the correction are post-results values, not blind confirmatory results. See [CORRECTION.md](CORRECTION.md) and [ANALYSIS_LAYERS.md](ANALYSIS_LAYERS.md).

**Release notice (v1.4.0):** Adds aggregate results for WildPPG and Addenda K, L, N, O (with amendment 1) and P. The only blind result is the locked Welch motion prediction on WildPPG in Addendum N; its preset criterion was not met (FAIL). All other new analyses are exploratory. See [ANALYSIS_LAYERS.md](ANALYSIS_LAYERS.md) and [RESULTS_GUIDE.md](RESULTS_GUIDE.md).

SOURCE_SUPPORTED: This research repository concerns reliability of wrist-PPG heart-rate estimates under a cohort shift (PPG-DaLiA E4 to GalaxyPPG E4) and a paired device shift (GalaxyPPG E4 to Galaxy Watch 5). The original source models and thresholds were frozen before target evaluation. The corrected models and thresholds follow Addendum H after the original results had been seen. The scope also includes WESAD and an external test on WildPPG.

The release provides analysis code, original and corrected aggregate results (H01 and H02) and post-correction exploratory aggregates (H03, H04, H05, H06_L1, H06_L2, H08_O and H09_P), and the external WildPPG test (H07_N) for inspection, together with legacy figure scripts and aggregate figure-data traces, the v1.3.0 figures and the v1.4.0 figure set. E1 is coverage at the frozen threshold; E2 is P90 absolute HR error at about 80% coverage. The timing sensitivity grid has 81 points (±4 s), with 2,000 person-level bootstrap draws and 95% CIs.

## Scope and verification

A reader can (a) verify every shipped release file by hash, (b) inspect the full shipped analysis code and locked aggregate results, and (c) regenerate legacy figure data tables from shipped aggregates only where the figure scripts allow it. These figure data tables have not been updated for the correction. Re-running the full pipeline needs the original datasets, which are not shipped. Run `python tools/verify_release.py` from the repository root. OBSERVED: the release manifest covers the repository files except itself. Original stage manifests may reference omitted files and pre-redaction hashes.

Included: original code with the two accelerometer unit corrections, H01 correction code, H03 and H04 analysis code, tests, environment locks, aggregate result tables, original lock records, Addenda H, I, J, K, L, N, O (with amendment 1) and P, legacy figure scripts/traces, and the v1.3.0 and v1.4.0 figures and scripts. The new addenda are included unchanged in `results/locks/`. Excluded: raw data, window-level or subject-level tables, model weights, publisher PDFs and manuscript text. The seven CNN weight files are attached only to [release v1.0.0](https://github.com/tuannguyen0511/wrist-ppg-hr-reliability-shift/releases/tag/v1.0.0) and have not changed since. See RELEASE_ASSETS.md; weights remain outside the git tree. WESAD is NO_REDISTRIBUTION by project decision; only aggregate results and code are included. The WESAD authors' own terms are NOT_REPORTED. BeliefPPG is not vendored.

## Folder map

| Stage | Folder | Role |
|---|---|---|
| T02 (+HF1–HF4) | `code/src/t02_intake`, `t02_hf3`, `t02_hf4` | Source intake, clock and ECG checks |
| T03, T03B | `code/src/t03`, `t03b` | Source-only models, thresholds, seven CNN replicates |
| T04 (+HF6) | `code/src/t04`, `t04_hf6` | Original confirmatory evaluation and source-bootstrap CI supersession (affected results superseded by H01) |
| T05 (+HF2) | `code/src/t05`, `t05_hf2` | Presentation tables and figures from frozen results |
| X01 (+HF1) | `code/src/x01`, `x01_hf1` | Exploratory activity, calibration and oracle analyses |
| X03, X04 | `code/src/x03`, `x04` | WESAD stationary comparison |
| X06 | `code/src/x06` | Exploratory BeliefPPG scores |
| X07 | `code/src/x07/a`, `x07/b` | HGB error-regression source fit and single target evaluation |
| E01, E02, E03 (v1.1.0) | `code/src/e01`, `e02`, `e03`; `results/E01`, `E02`, `E03` | Exploratory analyses added after review: wrist side, coverage over all windows, mean and median error, retained-set counts, device step split by GW5 output |
| Manuscript figures (v1.1.0) | `figures_code/manuscript` | Legacy figure scripts |
| H01 (v1.2.0) | `code/src/h01`, `results/H01`, `results/locks/ADDENDUM_H.md` | Unit correction and post-results corrected aggregates |
| H02 (v1.3.0) | `results/H02/` | Corrected exploratory tables and change records |
| H03 and H04 (v1.3.0) | `code/src/h03`, `code/src/h04`, `results/H03/`, `results/H04/` | Exploratory analyses specified after the corrected results |
| Figures (v1.3.0) | `figures_code/v14/` | Updated manuscript figures, scripts and figure hashes |
| H05 (v1.4.0) | `code/src/h05/`, `results/H05/` | Unit audit, motion strata, feature ablation and person-level risk rule (exploratory) |
| H06_L1 and H06_L2 (v1.4.0) | `code/src/h06_l1/`, `code/src/h06_l2/`, `results/H06_L1/`, `results/H06_L2/` | Independent reimplementation and motion-only coverage prediction (exploratory) |
| H07_N (v1.4.0) | `code/src/h07_n/`, `results/H07_N/` | External WildPPG evaluation; locked Welch motion prediction is the only blind result |
| H08_O (v1.4.0) | `code/src/h08_o/`, `results/H08_O/` | Post-WildPPG exploratory sensitivity analyses |
| H09_P (v1.4.0) | `code/src/h09_p/`, `results/H09_P/` | Post-WildPPG exploratory CNN, prediction error, risk-coverage and statistical analyses |
| Figures (v1.4.0) | `figures_code/v18/` | Current figures, graphical abstract, script and hashes; v14 retained for provenance |
| Tests / configurations | `code/tests`, `code/configs` | Shipped tests and requirement locks |
| Results / figures | `results/`, `figures_code/` | Aggregate results and figure scripts/traces |

## Added in v1.1.0

The E01 to E03 scripts read saved window-level outputs of the earlier stages, which are not shipped, so they can be inspected but not re-run from this repository. They are copied unchanged and resolve paths relative to the original project layout. SHA-256 values of the three plan addenda that fixed these analyses before they ran are in `results/locks/ADDENDA_E_G_SHA256.txt`. In v1.1.0, all v1.0.0 files under `code/`, `results/` and `figures_code/` were unchanged. In v1.2.0, only the two original pipeline files were changed under `code/`; the original results and figure files remain unchanged. NOTES_ON_FROZEN_CODE.md describes the earlier frozen release. The H01 scripts require the original project inputs and layout; they are not independently executable from the aggregate-only repository.

## Data access

See [DATA_ACCESS.md](DATA_ACCESS.md) for citations and access pointers for PPG-DaLiA, GalaxyPPG, WESAD and WildPPG. Recorded dataset licences: PPG-DaLiA and GalaxyPPG CC BY 4.0; WESAD project restriction as above; WildPPG CC BY-NC-SA 4.0. WildPPG dataset access: https://polybox.ethz.ch/index.php/s/NWTuyNojU7aya1y. No WildPPG dataset files, window-level or participant-level tables are shipped.

## Licence and citation

The MIT licence covers this project's code only, not the datasets, BeliefPPG or cited papers. WildPPG-derived aggregate tables (all of `results/H07_N/`, and WildPPG rows or WildPPG-only tables in `results/H08_O/` and `results/H09_P/`) and the graphical abstract are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See LICENSE and THIRD_PARTY_NOTICES.md. Copyright holder: Quoc Tuan Nguyen Diep, Hoang Nhut Huynh and Congo Tak Shing Ching.

## How to cite

Cite this repository (see CITATION.cff). A reference to the associated journal article will be added here once it is available. Funding: NSTC 114-2221-E-005-034- and NSTC 115-2221-E-005-044-.

## Limitations

NOT_VERIFIED: the shipped code runs on another workstation unchanged. Code paths were mechanically replaced with `A01_ROOT_PLACEHOLDER`; see NOTES_ON_FROZEN_CODE.md and PATH_REPLACEMENT_MAP.csv. Original inputs and trained models are not included. The scripts expect original workspace/input layouts; using a scratch aggregate input tree may be necessary. The new analysis scripts require the original project layout, inputs and modules. They are supplied for inspection and cannot be run from this repository alone. F6 figure data trace to S8 (`T05_HF2/tables/S8_EXPLORATORY_POST_G3.csv`), which is not shipped; F6's figure data table (`figures_code/figure_data/F6.csv`) is shipped, but the F6 trace to S8 cannot be re-run from the release. F8 additionally traces to omitted S8 and S11. The complete figure rebuild and trace check are not executable from the shipped aggregates alone and were not run. See RESULTS_GUIDE.md and CORRECTION.md for supersession status. Release status: aggregate-only. To check file integrity, run `python tools/verify_release.py`.

Two frozen intake scripts (t02_intake/t02.py, t02_hf3/hf3.py) contain the address of the GalaxyPPG authors' public supplementary repository. They were used by the project's rights audit to record the repository's licence status. No code from that repository was copied, adapted or redistributed here, and the scripts are shipped unchanged (see AUTHORIZED_EXCEPTIONS.md).

GitHub owner: `tuannguyen0511` (https://github.com/tuannguyen0511). Repository: `wrist-ppg-hr-reliability-shift`.

## Release assets

See RELEASE_ASSETS.md for the sizes, SHA-256 values and loading warning of the seven CNN weight files.

