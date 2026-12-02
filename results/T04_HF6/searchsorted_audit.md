# HF6 static order-dependent lookup audit

Frozen `src/t04/` modules were inspected by AST. No module was edited.

| File:line | Operation | Verdict | Reason |
|---|---|---|---|
| `src/t04/statistics.py:22` | `np.searchsorted(ids,s)` | FIX | numeric-order S1..S15 did not satisfy searchsorted subject lookup; use explicit ID->original draw-index dict in HF6 |
| `src/t04/signals.py:192` | `np.searchsorted(t,start)` | PASS | ECG peaks are explicitly sorted in extract_ecg; search by UTC time, not subjects |
| `src/t04/signals.py:192` | `np.searchsorted(t,end)` | PASS | ECG peaks are explicitly sorted in extract_ecg; search by UTC time, not subjects |
| `src/t04/signals.py:142` | `np.searchsorted(grid,t25[0],side='left')` | PASS | grid is arithmetically increasing in UTC; lookup targets ordered time positions, not subjects |
| `src/t04/signals.py:142` | `np.searchsorted(grid,t25[-1],side='right')` | PASS | grid is arithmetically increasing in UTC; lookup targets ordered time positions, not subjects |
| `src/t04/locked.py:176` | `np.searchsorted(np.cumsum(w),q,side='left')` | PASS | search cumulative weighted CDF generated on sorted errors, not subject IDs |

Other order-dependent subject or sample operations:
- `statistics.py:24`: `np.argsort(v, kind="stable")` sorts errors and applies the identical permutation to mapped subject indices; **PASS**.
- `statistics.py:57`: numeric source IDs `S1..S15` define the unchanged draw-index order; **PASS**, no reordering.
- `pipeline.py:335`: `PAIR_SUBS=P02..P24`, Galaxy draws are indexed in this fixed numerical order; **PASS**, no change.
- `locked.py:168`: `sorted(np.unique(sub))` creates an internal, consistent local ID/weight mapping for a weighted point quantile; **PASS**, no cross-array draw-index lookup.
- `signals.py:186`: ECG peaks sorted in UTC before the time lookup; **PASS**.
- No other `np.searchsorted` calls exist in frozen `src/t04/` modules at the verified SHA-256 versions.
- HF6 replaces only the subject-index lookup in `bootstrap_p90` at runtime for derived calculations.
