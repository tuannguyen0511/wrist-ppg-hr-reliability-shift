# Notes on frozen code

OBSERVED: all 301 curated files under code/, results/ and figures_code/ are byte-identical to the v3 input. SOURCE_SUPPORTED: Director mechanically replaced original workspace paths with `A01_ROOT_PLACEHOLDER`; users must point the code at their local workspace. No Executor replacements were made. Stage-internal PACKAGE_SHA256SUMS and stage result SHA256SUMS refer to original workspace copies, including omitted inputs. The release root manifest is authoritative for the staged bytes. `COPY_LIST.csv` and `PATH_REPLACEMENT_MAP.csv` preserve Director provenance.

| File from replacement map | Replacement count | Status |
|---|---:|---|
| `code/src/t02_hf3/hf3.py` | 3 | shipped |
| `code/src/t04/locked.py` | 1 | shipped |
| `code/src/t04/hotfix_history/HF4_locked.py` | 1 | shipped |
| `code/src/x06/launch_a2.sh` | 1 | shipped |
| `code/src/x06/launch_hf2.sh` | 1 | shipped |
| `code/src/x06/progress_a2.sh` | 1 | shipped |
| `code/src/x06/start_a2.sh` | 1 | shipped |
| `code/src/x06/start_hf2.sh` | 1 | shipped |
| `code/src/x06/a1gpu/README.txt` | 1 | shipped |
| `code/src/x06/a1gpu_hf1/resume_hf1.sh` | 1 | shipped |
| `code/src/x06/a1gpu_option_a/start_option_a.sh` | 1 | shipped |
| `code/src/x06/a1gpu_option_a_hf2/start_option_a.sh` | 1 | shipped |
| `code/src/x06/b1/start_b1.sh` | 1 | shipped |
| `code/src/x06/b2/start_b2.sh` | 1 | shipped |
| `code/src/x06/c0/start_c0.sh` | 1 | shipped |
| `code/src/x06/c0r1/start_c0r1.sh` | 1 | shipped |
| `code/src/x06/c0_diag/start_diag.sh` | 1 | shipped |
| `results/X07_A/G2D_config.json` | 3 | omitted in v3 |
| `results/X07_B/config.json` | 3 | shipped |

The map retains the omitted `results/X07_A/G2D_config.json` entry. Its original hash remains in the G2-D lock and X07_A/SHA256SUMS.txt still lists it. The X07_B config has a release-copy hash after path replacement; this does not alter original lock records. Other two omitted files: T03/source_arm_summary.csv and T05_HF2/tables/S8_EXPLORATORY_POST_G3.csv. No private row or model is reconstructed.

SOURCE_SUPPORTED: Python 3.11.9, scikit-learn 1.6.1, NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, joblib 1.6.0 (X07); X06 scikit-learn 1.5.2. See code/configs/*.lock. T04/X07 use seed 20261120 (source spawn index 1; target direct seed); X06 seed 20261126. NOT_VERIFIED: runtime portability and original pipeline reproduction. Tests under code/tests are shipped but were not re-run by the Executor. Some frozen scripts require local rights approval and contain workstation-specific/generic test paths; review before use. No original scripts were executed during release preparation.

## Release inventory

RELEASE_FILE_LIST.csv lists each release-tree path, its size and staged SHA-256, category and input source path. The inventory lists itself and MANIFEST_SHA256.txt with explicit self-reference exceptions: the two mutually dependent hashes and sizes cannot be populated consistently in a single in-tree ledger. The root manifest hashes RELEASE_FILE_LIST.csv; the outer ZIP checksum manifest hashes both files. The repository root was renamed in GH03. The inventory records the previous GH02 release path and the current release path; the former root uses percent-encoded underscore (%5F) to distinguish historical provenance from live metadata. Original curated input paths are unchanged. The 19 path-map entries comprise 17 code files and two result configurations, one of which is omitted in v3; 18 entries correspond to shipped files.

No PDFs are shipped, so the ignore rule for PDFs has no exceptions.

Two frozen intake scripts (t02_intake/t02.py, t02_hf3/hf3.py) contain the address of the GalaxyPPG authors' public supplementary repository. They were used by the project's rights audit to record the repository's licence status. No code from that repository was copied, adapted or redistributed here, and the scripts are shipped unchanged (see AUTHORIZED_EXCEPTIONS.md).
