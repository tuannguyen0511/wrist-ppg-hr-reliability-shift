# Code and aggregate results for wrist-PPG heart-rate reliability under cohort and device shift

SOURCE_SUPPORTED: This research repository concerns reliability of wrist-PPG heart-rate estimates under a cohort shift (PPG-DaLiA E4 to GalaxyPPG E4) and a paired device shift (GalaxyPPG E4 to Galaxy Watch 5). The source models and threshold are frozen before target evaluation.

The release provides analysis code and locked aggregate results for inspection, together with figure scripts and aggregate figure-data traces. E1 is coverage at the frozen threshold; E2 is P90 absolute HR error at about 80% coverage. The timing sensitivity grid has 81 points (±4 s), with 2,000 person-level bootstrap draws and 95% CIs.

## Scope and verification

A reader can (a) verify every shipped release file by hash, (b) inspect the full shipped analysis code and locked aggregate results, and (c) regenerate the paper's figure data tables from shipped aggregates only where the figure scripts allow it. Re-running the full pipeline needs the original datasets, which are not shipped. Run `python tools/verify_release.py` from the repository root. OBSERVED: the release manifest covers the repository files except itself. Original stage manifests may reference omitted files and pre-redaction hashes.

Included: frozen code, tests, environment locks, aggregate result tables, original lock records and figure scripts/traces. Excluded: raw data, window-level or subject-level tables, model weights, publisher PDFs and manuscript text. Seven CNN weight files are distributed as release assets, outside the git tree; see RELEASE_ASSETS.md. WESAD is NO_REDISTRIBUTION by project decision; only aggregate results and code are included. The WESAD authors' own terms are NOT_REPORTED. BeliefPPG is not vendored.

## Folder map

| Stage | Folder | Role |
|---|---|---|
| T02 (+HF1–HF4) | `code/src/t02_intake`, `t02_hf3`, `t02_hf4` | Source intake, clock and ECG checks |
| T03, T03B | `code/src/t03`, `t03b` | Source-only models, thresholds, seven CNN replicates |
| T04 (+HF6) | `code/src/t04`, `t04_hf6` | Confirmatory evaluation and source-bootstrap CI supersession |
| T05 (+HF2) | `code/src/t05`, `t05_hf2` | Presentation tables and figures from frozen results |
| X01 (+HF1) | `code/src/x01`, `x01_hf1` | Exploratory activity, calibration and oracle analyses |
| X03, X04 | `code/src/x03`, `x04` | WESAD stationary comparison |
| X06 | `code/src/x06` | Exploratory BeliefPPG scores |
| X07 | `code/src/x07/a`, `x07/b` | HGB error-regression source fit and single target evaluation |
| E01, E02, E03 (v1.1.0) | `code/src/e01`, `e02`, `e03`; `results/E01`, `E02`, `E03` | Exploratory analyses added after review: wrist side, coverage over all windows, mean and median error, retained-set counts, device step split by GW5 output |
| Manuscript figures (v1.1.0) | `figures_code/manuscript` | Rebuilds the six figures from `results/` |
| Tests / configurations | `code/tests`, `code/configs` | Shipped tests and requirement locks |
| Results / figures | `results/`, `figures_code/` | Aggregate results and figure scripts/traces |

## Added in v1.1.0

The E01 to E03 scripts read saved window-level outputs of the earlier stages, which are not shipped, so they can be inspected but not re-run from this repository. They are copied unchanged and resolve paths relative to the original project layout. SHA-256 values of the three plan addenda that fixed these analyses before they ran are in `results/locks/ADDENDA_E_G_SHA256.txt`. All v1.0.0 files under `code/`, `results/` and `figures_code/` are unchanged.

## Data access

See [DATA_ACCESS.md](DATA_ACCESS.md) for citations and access pointers for PPG-DaLiA, GalaxyPPG and WESAD. Recorded dataset licences: PPG-DaLiA and GalaxyPPG CC BY 4.0; WESAD project restriction as above.

## Licence and citation

The MIT licence covers this project's code only, not the datasets, BeliefPPG or cited papers. See LICENSE and THIRD_PARTY_NOTICES.md. Copyright holder: Quoc Tuan Nguyen Diep, Hoang Nhut Huynh and Congo Tak Shing Ching.

## How to cite

Cite this repository (see CITATION.cff). A reference to the associated journal article will be added here once it is available. Funding: NSTC 114-2221-E-005-034- and NSTC 115-2221-E-005-044-.

## Limitations

NOT_VERIFIED: the shipped code runs on another workstation unchanged. Code paths were mechanically replaced with `A01_ROOT_PLACEHOLDER`; see NOTES_ON_FROZEN_CODE.md and PATH_REPLACEMENT_MAP.csv. Original inputs and trained models are not included. The scripts expect original workspace/input layouts; using a scratch aggregate input tree may be necessary. F6 figure data trace to S8 (`T05_HF2/tables/S8_EXPLORATORY_POST_G3.csv`), which is not shipped; F6's figure data table (`figures_code/figure_data/F6.csv`) is shipped, but the F6 trace to S8 cannot be re-run from the release. F8 additionally traces to omitted S8 and S11. The complete figure rebuild and trace check are not executable from the shipped aggregates alone and were not run. See RESULTS_GUIDE.md. Release status: aggregate-only. To check file integrity, run `python tools/verify_release.py`.

Two frozen intake scripts (t02_intake/t02.py, t02_hf3/hf3.py) contain the address of the GalaxyPPG authors' public supplementary repository. They were used by the project's rights audit to record the repository's licence status. No code from that repository was copied, adapted or redistributed here, and the scripts are shipped unchanged (see AUTHORIZED_EXCEPTIONS.md).

GitHub owner: `tuannguyen0511` (https://github.com/tuannguyen0511). Repository: `wrist-ppg-hr-reliability-shift`.

## Release assets

See RELEASE_ASSETS.md for the sizes, SHA-256 values and loading warning of the seven CNN weight files.

