# Analysis layers

Every analysis, the layer it belongs to, the file that locked it (SHA-256 of the lock file in the project, date of that file) and whether it was rerun after the accelerometer correction. Hashes were set inside the project and are not an external registration; they do not prove the order of events to a third party.

| Analysis | Layer | Lock file SHA-256 | File date | Rerun after correction |
|---|---|---|---|---|
| Planned analysis (plan v3, gate G1) | planned | `a687e628c23cae09c7ada8157de920032c98f25c0ff09424a09bd32c30f9c6d0` | 2026-11-20 | yes (H01) |
| Addendum A (X01, exploratory) | exploratory, after first results | `005bdd18b648c4fd5f414963037d1d20ec4dfb3ddd6485d07de5185dc7abe49d` | 2026-11-23 | yes (H02) |
| Addendum B (WESAD, X04) | exploratory, after first results | `9433daeee1e48168288345d7d6a2f6904128f57224ef6b74f4fcdb12c6377bad` | 2026-11-25 | yes (H02) |
| Addendum C, C1, C2 (BeliefPPG, X06) | exploratory, after first results | `db3c310291f83804f17e40ff132fbdf5e820614180e9ac55695135cf42253cfb` | 2026-11-25 | yes (H02) |
| Addendum D (HGB, X07) | exploratory, after first results | `0e7ffa3750ccea06b4162bb5dcea5f35723acf3dac3933a723869ca28ae030ed` | 2026-11-30 | yes (H02) |
| Addenda E, F (review analyses E01 to E03) | exploratory, after first results | `221ade4108454eca4966712ffd4ae5d046e8daf386802b40bcad920a14e33052` | 2026-12-04 | yes (H02) |
| Addendum H (accelerometer unit correction) | correction | `f10f05a99a2c3ca83b3c66768241cd7b6c3712a2f059146ade6257688596d338` | 2026-12-05 | not applicable |
| Addendum I (H03: folds, re-setting, feature shift) | exploratory, after corrected results | `1226c9900284697c3463392a852eaf90e293fe329b0128ff06aef2b447a8d9b9` | 2026-12-05 | run on corrected data only |
| Addendum J (H04: labelled thresholds, activity matching, BCa, feature neutralisation) | exploratory, after corrected results | `a9fe4cd1baf65ced1d98f5b4d1ba6848ae90b6d550ee5c70e18ca7eeae2f96c2` | 2026-12-07 | run on corrected data only |
| Addendum K (H05: unit audit, motion strata, feature ablation, person-level risk rule) | exploratory, after corrected results | `0ba2ad62833e241c4515a01fe2722aedae29f97d0cf1498b819fb608f2bf7228` | 2026-12-11 | run on corrected data only |
| Addendum L (H06_L1 and H06_L2: independent reimplementation and motion-only coverage prediction) | exploratory, after corrected results | `7122ad6fa3ff092be57810bd59e92a0e5314abbe0ca29c611a89e522127ee902` | 2026-12-11 | run on corrected data only |
| Addendum N (H07_N: external WildPPG evaluation) | only blind result: locked Welch motion prediction; preset criterion not met (FAIL) | `0d10d67ee9fbb69a2897cb4212a0d08f690ecd0a17bb1a8c6791f3e7e0269890` | 2026-12-11 | run on corrected data only |
| Addendum O (H08_O: sensitivity analyses) | exploratory, after WildPPG results | `96e64b20c5b048e7ace24cb99e4b40f295518f585ce1e3b0f7af0b6d2424c828` | 2026-12-12 | run on corrected data only |
| Addendum O amendment 1 (H08_O: one reproduction gate) | exploratory, after WildPPG results | `37c5355bfa5127a346e85f96b98dca7e973fed9c088f920866c7ad833c5a63fc` | 2026-12-12 | run on corrected data only |
| Addendum P (H09_P: CNN on WildPPG, non-cancelling prediction error, risk-coverage, spline test, Holm adjustment) | exploratory, after WildPPG results; CNN not blind | `220bcaa06fdd19e34b2fc1f87ccf311324a4729b957e041b936bb7f1e7b6bc27` | 2026-12-13 | run on corrected data only |

Addendum N was locked before the WildPPG data files were opened. The Welch motion prediction was written to file and hashed in `results/H07_N/forecast_lock.json` before the ECG was read. Addenda K, L, N, O (with amendment 1) and P are included unchanged in `results/locks/`.

Values before and after the correction: `CORRECTION.md` (primary endpoints), `results/H02/changed_flags.csv` and `results/H02/aggregate_difference_summary.json` (exploratory tables). Corrected exploratory tables are in `results/H02/` under the folder name of the original analysis.
