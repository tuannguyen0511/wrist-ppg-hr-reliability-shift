# Code and aggregate results for wrist-PPG heart-rate reliability under cohort and device shift

SOURCE_SUPPORTED: This research repository concerns reliability of wrist-PPG heart-rate estimates under a cohort shift (PPG-DaLiA E4 to GalaxyPPG E4) and a paired device shift (GalaxyPPG E4 to Galaxy Watch 5). The source models and threshold are frozen before target evaluation.

The release provides analysis code and locked aggregate results for inspection, together with figure scripts and aggregate figure-data traces. E1 is coverage at the frozen threshold; E2 is P90 absolute HR error at about 80% coverage. The timing sensitivity grid has 81 points (±4 s), with 2,000 person-level bootstrap draws and 95% CIs. This is a preparation candidate, pending PI approval.

## Scope and verification

A reader can (a) verify every shipped release file by hash, (b) inspect the full shipped analysis code and locked aggregate results, and (c) regenerate the paper's figure data tables from shipped aggregates only where the figure scripts allow it. Re-running the full pipeline needs the original datasets, which are not shipped. Run `python tools/verify_release.py` from the repository root. OBSERVED: the release manifest covers the repository files except itself. Original stage manifests may reference omitted files and pre-redaction hashes.

Included: frozen code, tests, environment locks, aggregate result tables, original lock records and figure scripts/traces. Excluded: raw data, window-level or subject-level tables, model weights, publisher PDFs and manuscript text. Seven separately authorized CNN weight assets are planned outside the git tree; see RELEASE_ASSETS.md. WESAD is NO_REDISTRIBUTION by project decision; only aggregate results and code are included. The WESAD authors' own terms are NOT_REPORTED. BeliefPPG is not vendored.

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
| Tests / configurations | `code/tests`, `code/configs` | Shipped tests and requirement locks |
| Results / figures | `results/`, `figures_code/` | Aggregate results and figure scripts/traces |

## Data access

See [DATA_ACCESS.md](DATA_ACCESS.md) for citations and access pointers for PPG-DaLiA, GalaxyPPG and WESAD. Recorded dataset licences: PPG-DaLiA and GalaxyPPG CC BY 4.0; WESAD project restriction as above.

## Licence and citation

The MIT licence covers this project's code only, not the datasets, BeliefPPG or cited papers. See LICENSE and THIRD_PARTY_NOTICES.md. Copyright holder: Quoc Tuan Nguyen Diep, Hoang Nhut Huynh and Congo Tak Shing Ching.

## How to cite

Cite this repository (see CITATION.cff). A reference to the associated journal article will be added here once it is available. Funding: NSTC 114-2221-E-005-034- and NSTC 115-2221-E-005-044-.

## Limitations

NOT_VERIFIED: the shipped code runs on another workstation unchanged. Code paths were mechanically replaced with `A01_ROOT_PLACEHOLDER`; see NOTES_ON_FROZEN_CODE.md and PATH_REPLACEMENT_MAP.csv. Original inputs and trained models are not included. The scripts expect original workspace/input layouts; using a scratch aggregate input tree may be necessary. F6 figure data trace to S8 (`T05_HF2/tables/S8_EXPLORATORY_POST_G3.csv`), which is not shipped; F6's figure data table (`figures_code/figure_data/F6.csv`) is shipped, but the F6 trace to S8 cannot be re-run from the release. F8 additionally traces to omitted S8 and S11. The complete figure rebuild and trace check are not executable from the shipped aggregates alone and were not run. See RESULTS_GUIDE.md. Release status: aggregate-only. See HANDOFF-independent checks: run `python tools/verify_release.py`.

Two frozen intake scripts (t02_intake/t02.py, t02_hf3/hf3.py) contain the address of the GalaxyPPG authors' public supplementary repository. They were used by the project's rights audit to record the repository's licence status. No code from that repository was copied, adapted or redistributed here, and the scripts are shipped unchanged (see AUTHORIZED_EXCEPTIONS.md).

GitHub owner: `tuannguyen0511` (https://github.com/tuannguyen0511). Repository: `wrist-ppg-hr-reliability-shift`.

## Release assets (after PI approval; planned command only)

From the verified external asset directory, see RELEASE_ASSETS.md for the seven asset hashes and loading warning.

```text
gh release create v1.0.0 --title "v1.0.0 - frozen code, aggregate results and CNN weights" cnn_final_rep00_best.pt cnn_final_rep01_best.pt cnn_final_rep02_best.pt cnn_final_rep03_best.pt cnn_final_rep04_best.pt cnn_final_rep05_best.pt cnn_final_rep06_best.pt --repo tuannguyen0511/wrist-ppg-hr-reliability-shift
```
