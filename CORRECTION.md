# Correction release v1.2.0

## Unit error and timing

The PPG-DaLiA pickle files store wrist acceleration in g. `code/src/t03/pipeline.py` and `code/src/t03b/pipeline.py` divided these values by 64 again. Source models were therefore fitted on accelerometer amplitudes 64 times too small relative to the target data. The correction uses the stored acceleration values without the additional division.

The error was found on 2026-12-05, after all results had been seen. The correction followed [Addendum H](results/locks/ADDENDUM_H.md) (SHA-256: `f10f05a99a2c3ca83b3c66768241cd7b6c3712a2f059146ade6257688596d338`). Corrected target results are post-results corrections, not blind confirmatory results.

## Scope

Unaffected: Welch and CNN heart rate and errors, ECG reference, PPG_SQI, and all PPG-DaLiA results of COMBINED, ACC and PPG_SQI. MOSCATO source results changed negligibly. BeliefPPG heart rate and entropy are unaffected.

Affected: every GalaxyPPG result of scores that use accelerometer features (COMBINED, ACC, MOSCATO, HGB and BeliefPPG combined), and the WESAD comparison.

## Verified original and corrected values

Welch x COMBINED at zero offset. S denotes PPG-DaLiA E4, E4 denotes GalaxyPPG E4, and GW5 denotes GalaxyPPG Galaxy Watch 5. Values are rounded to one decimal place. Coverage is in percent, coverage differences in percentage points (pp), and P90 absolute heart-rate error and its differences in bpm.

| Quantity | Original | Corrected | Corrected 95% CI |
|---|---:|---:|---:|
| Coverage at frozen threshold: S (%) | 80.1 | 80.1 | |
| Coverage at frozen threshold: E4 (%) | 61.4 | 92.5 | |
| Coverage at frozen threshold: GW5 (%) | 55.8 | 84.8 | |
| Coverage cohort step (pp) | -18.7 | +12.4 | 9.0 to 15.7 |
| Coverage device step (pp) | -5.6 | -7.7 | -9.1 to -6.4 |
| P90 at 80% rank: S (bpm) | 44.1 | 44.1 | |
| P90 at 80% rank: E4 (bpm) | 5.0 | 4.6 | |
| P90 at 80% rank: GW5 (bpm) | 12.8 | 17.3 | |
| P90 cohort step (bpm) | -39.1 | -39.5 | -56.7 to -29.4 |
| P90 device step (bpm) | +7.8 | +12.7 | 5.7 to 22.7 |

Sources: [original endpoints](results/T04_HF6/endpoints_primary.csv) and [corrected endpoints](results/H01/T04_HF6/endpoints_primary.csv). Confidence intervals shown are the corrected intervals for the steps specified in the correction record.

## Status of existing result and figure folders

The corrected results from the original confirmatory analysis are in `results/H01/`. They are post-results corrections. The original files remain unchanged for provenance. For a mixed folder, superseded status applies at the folder level; it does not imply that every individual value changed. Exploratory results (X01_HF1, X04, X06, X07, E01, E02, E03) and the T05 tables and figures have not yet been corrected.

| Folder | Status | Replacement or scope |
|---|---|---|
| `figures_code/figure_data/` | superseded (replacement pending) | Legacy figure-data tables have not been corrected. |
| `figures_code/manuscript/` | superseded (replacement pending) | Legacy figure scripts and aggregate figure inputs have not been updated for the correction. |
| `figures_code/scripts/` | superseded (replacement pending) | Legacy presentation scripts have not been updated for corrected results. |
| `results/E01/` | superseded (replacement pending) | Exploratory results have not been corrected. |
| `results/E02/` | superseded (replacement pending) | Exploratory results have not been corrected. |
| `results/E03/` | superseded (replacement pending) | Exploratory results have not been corrected. |
| `results/T03/` | unaffected | Shipped source-only risk-coverage for NONE, COMBINED, ACC and PPG_SQI; corrected thresholds are in `results/H01/T03/`. |
| `results/T04/` | superseded (replacement path) | `results/H01/T04/risk_coverage_galaxy.csv`; additional corrected polarity and filter-effect tables are in the same folder. |
| `results/T04_HF6/` | superseded (replacement path) | `results/H01/T04_HF6/` for corrected endpoints, grids and decision flags. Original supersession ledger and audit are historical records. |
| `results/T05/` | superseded (replacement pending) | Presentation tables have not been corrected. |
| `results/T05/tables/` | superseded (replacement pending) | Presentation tables have not been corrected. |
| `results/T05_HF2/` | superseded (replacement pending) | Exploratory presentation tables have not been corrected. |
| `results/T05_HF2/tables/` | superseded (replacement pending) | Exploratory presentation tables have not been corrected. |
| `results/X01_HF1/` | superseded (replacement pending) | Exploratory results have not been corrected. |
| `results/X04/` | superseded (replacement pending) | WESAD comparison has not been corrected. |
| `results/X06_C/` | superseded (replacement pending) | Mixed BeliefPPG score results; BeliefPPG heart rate and entropy are unaffected. |
| `results/X06_CB/` | superseded (replacement pending) | Mixed BeliefPPG score and WESAD results have not been corrected; BeliefPPG heart rate and entropy are unaffected. |
| `results/X07_A/` | superseded (replacement pending) | HGB source-fit records are historical; corrected exploratory release pending. |
| `results/X07_B/` | superseded (replacement pending) | HGB target evaluation has not been corrected. |
| `results/locks/` | unaffected | Historical lock records remain as records of the original analyses; `ADDENDUM_H.md` records the correction. Locks do not validate corrected target results as blind confirmatory. |

## New correction folders

These folders contain the newly supplied correction artifacts, not legacy results. They are current replacements; the term unaffected in the table below means that no further replacement is specified in this release, not that their values are unchanged from the original results.

| Folder | Status | Content |
|---|---|---|
| `results/H01/` | unaffected (new correction artifacts) | Corrected results and gate records. |
| `results/H01/T03/` | unaffected (new correction artifacts) | Corrected source thresholds. |
| `results/H01/T03B/` | unaffected (new correction artifacts) | Corrected source thresholds. |
| `results/H01/T04/` | unaffected (new correction artifacts) | Corrected target risk-coverage, polarity and filter-effect tables. |
| `results/H01/T04_HF6/` | unaffected (new correction artifacts) | Corrected primary endpoints, all-window and steady-window grids, and decision flags. |

The H01 scripts in `code/src/h01/` are supplied unchanged. They require the original project inputs and layout, which are not distributed in this repository. The repository is aggregate-only. Check file integrity with `python tools/verify_release.py`; this check does not reproduce the analyses.
