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

The corrected results from the original confirmatory analysis are in `results/H01/`. They are post-results corrections. The original files remain unchanged for provenance. For a mixed folder, superseded status applies at the folder level; it does not imply that every individual value changed. Corrected exploratory tables are now supplied in `results/H02/` under the original stage and table names. Legacy T05 presentation tables remain superseded; the updated manuscript figures are supplied in `figures_code/v14/`.

| Folder | Status | Replacement or scope |
|---|---|---|
| `figures_code/figure_data/` | superseded (updated figures available) | Legacy figure-data tables remain unchanged. See `figures_code/v14/` for the updated manuscript figures and supplied scripts; the legacy scratch inputs are not replaced. |
| `figures_code/manuscript/` | superseded (updated figures available) | Legacy figure scripts and aggregate figure inputs remain unchanged. See `figures_code/v14/` for the updated manuscript figures and supplied scripts; the legacy scratch inputs are not replaced. |
| `figures_code/scripts/` | superseded (updated figures available) | Legacy presentation scripts remain unchanged. See `figures_code/v14/` for the updated manuscript figures and supplied scripts; the legacy scratch inputs are not replaced. |
| `results/E01/` | superseded (replacement path) | `results/H02/E01/` for the corrected released artifacts. |
| `results/E02/` | superseded (replacement path) | `results/H02/E02/` for the corrected released artifacts. |
| `results/E03/` | superseded (replacement path) | `results/H02/E03/` for the corrected released artifacts. |
| `results/T03/` | unaffected | Shipped source-only risk-coverage for NONE, COMBINED, ACC and PPG_SQI; corrected thresholds are in `results/H01/T03/`. |
| `results/T04/` | superseded (replacement path) | `results/H01/T04/risk_coverage_galaxy.csv`; additional corrected polarity and filter-effect tables are in the same folder. |
| `results/T04_HF6/` | superseded (replacement path) | `results/H01/T04_HF6/` for corrected endpoints, grids and decision flags. Original supersession ledger and audit are historical records. |
| `results/T05/` | superseded (not replaced) | Legacy tables will not be regenerated. See [T05_MAPPING.md](T05_MAPPING.md) for corrected file locations and unavailable equivalents. |
| `results/T05/tables/` | superseded (not replaced) | Legacy tables will not be regenerated. See [T05_MAPPING.md](T05_MAPPING.md) for corrected file locations and unavailable equivalents. |
| `results/T05_HF2/` | superseded (not replaced) | Legacy tables will not be regenerated. See [T05_MAPPING.md](T05_MAPPING.md) for corrected file locations and unavailable equivalents. |
| `results/T05_HF2/tables/` | superseded (not replaced) | Legacy tables will not be regenerated. See [T05_MAPPING.md](T05_MAPPING.md) for corrected file locations and unavailable equivalents. |
| `results/X01_HF1/` | superseded (replacement path) | `results/H02/X01_HF1/` for the corrected released artifacts. |
| `results/X04/` | superseded (replacement path) | `results/H02/X04/` for the corrected released artifacts. |
| `results/X06_C/` | superseded (replacement path) | `results/H02/X06_C/` for the corrected released artifacts. BeliefPPG heart rate and entropy are unaffected. |
| `results/X06_CB/` | superseded (replacement path) | `results/H02/X06_CB/` for the corrected released artifacts. BeliefPPG heart rate and entropy are unaffected. |
| `results/X07_A/` | superseded (replacement path) | `results/H02/X07_A/` for the corrected released artifacts. Historical source-fit records are preserved; the corrected public regression gate and provenance manifest are supplied. |
| `results/X07_B/` | superseded (replacement path) | `results/H02/X07_B/` for the corrected released artifacts. |
| `results/locks/` | unaffected | Historical lock records remain as records of the original analyses; `ADDENDUM_H.md` records the correction. Addenda I and J record exploratory analyses specified after the corrected results. Locks do not validate corrected target results as blind confirmatory. |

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

## Release v1.3.0

Corrected exploratory results are now released: `results/H02/` holds the corrected versions of the X01_HF1, X04, X06, X07 and E01 to E03 tables that were released before, under the same file names. `results/H03/` (Addendum I) and `results/H04/` (Addendum J) hold analyses specified after the corrected results. The manuscript figures and their SHA-256 values are in `figures_code/v14/`. `ANALYSIS_LAYERS.md` lists every analysis layer with its lock hash. The legacy folders listed above as superseded remain unchanged for provenance. All results released in v1.3.0 after the correction are post-results values, not blind confirmatory results.

## Release v1.4.0

H05 through H09_P use corrected data only. Addenda K and L are exploratory and were specified after the corrected results. Addendum N was locked before the WildPPG data files were opened; the Welch motion prediction was written and hashed before the ECG was read. This is the only blind result, and its preset criterion was not met (FAIL). Addenda O (with amendment 1) and P are exploratory after the WildPPG results; the WildPPG CNN evaluation is not blind. The E4 calibration slope is 1.27. See `results/H08_O/o5_calibration.csv` and `results/H02/X01_HF1/X2_calibration.csv`. Historical results and v14 figures remain unchanged.
