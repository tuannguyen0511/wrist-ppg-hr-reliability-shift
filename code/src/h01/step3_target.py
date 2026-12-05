"""H3/H4: apply source models to stored GalaxyPPG window features and recompute the target statistics.

`orig` uses the original models and must reproduce the published numbers (gate G3).
`corr` uses outputs/H01/corr_root and writes the corrected tables.
"""
import copy
import json
import math

import numpy as np
import pandas as pd

from common_h01 import ROOT, OUT, NA, check_lock, check_frozen, need, new_file, sha, sys

mode = sys.argv[1]
need(mode in ('orig', 'corr'), 'MODE')
check_lock()
check_frozen('T03', 'T03B', 'T04', 'T04_HF6')

for p in ('src/t04_hf6', 'src/t03', 'src/t04'):  # src/t04 must end up first
    sys.path.insert(0, str(ROOT / p))
for name in ('statistics', 'pipeline'):
    sys.modules.pop(name, None)
import statistics as st  # noqa: E402
import pipeline as pl  # noqa: E402
from patch import bootstrap_p90_idmap  # noqa: E402

need(st.__file__.replace('\\', '/').endswith('src/t04/statistics.py'), 'WRONG_STATISTICS_MODULE')
need(pl.__file__.replace('\\', '/').endswith('src/t04/pipeline.py'), 'WRONG_PIPELINE_MODULE')
st.bootstrap_p90 = bootstrap_p90_idmap  # the same runtime replacement as T04-HF6
pl.bootstrap_p90 = bootstrap_p90_idmap

if mode == 'corr':
    need(json.loads((OUT / 'gate_G3.json').read_text())['status'] == 'PASS', 'G3_NOT_PASSED')
    need(json.loads((OUT / 'gate_G4.json').read_text())['status'] == 'PASS', 'G4_NOT_PASSED')
    model_root = OUT / 'corr_root'
else:
    model_root = ROOT


def load(rel):
    return json.loads((model_root / 'outputs' / rel).read_text('utf8'))


models = dict(m03=load('T03/model_final.json'), t03tau=load('T03/thresholds.json'),
              mb=load('T03B/models_cnn_arm.json'), tb=load('T03B/thresholds_t03b.json'))

stored_primary, stored_spol = [], []
for sub in pl.PAIR_SUBS:
    cp = ROOT / 'outputs/T04/checkpoints' / (sub + '.json')
    need(json.loads(cp.with_name(cp.name + '.manifest.json').read_text())['sha256'] == sha(cp), 'CHECKPOINT_HASH ' + sub)
    payload = json.loads(cp.read_text('utf8'))
    stored_primary += payload['primary']
    stored_spol += payload['spol']
need(len(stored_primary) == 71318 and len(stored_spol) == 35659, 'CHECKPOINT_ROWS')

primary, spol = copy.deepcopy(stored_primary), copy.deepcopy(stored_spol)
pl.apply_scores(primary, models, 'primary')
pl.apply_scores(spol, models, 'spol')

source = st.source_data(model_root)
left, right = pl.table_paired(primary)
calc = OUT / f'calc_{mode}'
need(not calc.exists(), 'CALC_EXISTS')
(calc / 'all').mkdir(parents=True)
(calc / 'steady').mkdir()
grid, spol_summary, _, _ = pl.grid_statistics(left, right, spol, source, models, calc / 'all', scope='ALL')
sl = left[left.steady].reset_index(drop=True)
sr = right[right.steady].reset_index(drop=True)
steady, _, _, _ = pl.grid_statistics(sl, sr, spol, source, models, calc / 'steady', scope='STEADY')
secondary = pl.optional_secondary(left, right, grid, models, calc)
groups, curves, availability = st.secondary_group_tables(left, right, source, models)


def flag_table(g):
    rows = []
    for arm in ('WELCH', 'CNN'):
        for meth in pl.METHODS:
            for e, thr in (('E1', 10.), ('E2', 2.)):
                for q in ('delta_cohort', 'delta_device'):
                    y = g[(g.arm == arm) & (g.method == meth) & (g.endpoint == e) & (g.quantity == q)]
                    a, b = st.check_flags(y.value.to_numpy(float), y.ci_low.to_numpy(float), y.ci_high.to_numpy(float), thr)
                    rows.append(dict(arm=arm, method=meth, endpoint=e, quantity=q, ci_excludes_zero_all_81=a,
                                     practical_threshold_all_81=b, point_min=y.value.min(), point_max=y.value.max(),
                                     unit='pp' if e == 'E1' else 'bpm'))
    return pd.DataFrame(rows)


def csv(frame):
    return frame.replace([np.inf, -np.inf], np.nan).to_csv(index=False, na_rep=NA, float_format='%.12g', lineterminator='\n')


zero = grid[(grid.delta_e4_s == 0) & (grid.delta_gw5_s == 0) & (grid.arm == 'WELCH') & (grid.method == 'COMBINED')]
tables = {'T04_HF6/grid_81.csv': grid, 'T04_HF6/secondary_steady_grid_81.csv': steady,
          'T04_HF6/endpoints_primary.csv': zero, 'T04_HF6/secondary_decision_flags.csv': flag_table(grid),
          'T04_HF6/secondary_steady_decision_flags.csv': flag_table(steady),
          'T04/secondary_polarity.csv': spol_summary, 'T04/secondary_filter_effect.csv': secondary,
          'T04/secondary_per_subject_activity.csv': groups, 'T04/risk_coverage_galaxy.csv': curves,
          'T04/secondary_window_availability.csv': availability}

if mode == 'corr':
    for name, frame in tables.items():
        new_file('corr_root/outputs/' + name, csv(frame))
    windows = pd.DataFrame(pl.recode(primary))
    new_file('corr_root/outputs/T04/windows_galaxy.csv',
             windows.to_csv(index=False, lineterminator='\n', na_rep=pl.NA, float_format='%.12g'))
    print('CORR_TARGET_DONE')
    sys.exit(0)


# ---------------- gate G3 ----------------
def number(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else math.nan
    except (TypeError, ValueError):
        return math.nan


report = {}
bad_scores = 0
worst_score = 0.0
for new_rows, old_rows in ((primary, stored_primary), (spol, stored_spol)):
    for a, b in zip(new_rows, old_rows):
        for k in b:
            if k.startswith('score_'):
                x, y = number(a[k]), number(b[k])
                if math.isnan(x) != math.isnan(y):
                    bad_scores += 1
                elif not math.isnan(x):
                    worst_score = max(worst_score, abs(x - y))
            elif k.startswith('kept_') and bool(a[k]) != bool(b[k]):
                bad_scores += 1
report['stored_score_max_gap'] = worst_score
report['stored_score_or_kept_mismatches'] = bad_scores


def compare(new, path):
    """Compare a recomputed table with the published CSV, cell by cell."""
    old = pd.read_csv(path, dtype=str, keep_default_na=False)
    new = pd.read_csv(__import__('io').StringIO(csv(new)), dtype=str, keep_default_na=False)
    if len(old) != len(new):
        return dict(rows=[len(old), len(new)], mismatches=-1)
    worst, wrong = 0.0, []
    for col in old.columns:
        if col == 'reason':
            continue
        if col not in new:
            wrong.append(col + ':absent')
            continue
        for i, (a, b) in enumerate(zip(old[col], new[col])):
            x, y = number(a), number(b)
            if math.isnan(x) and math.isnan(y):
                if a != b and not (a.startswith(NA) and b.startswith(NA)):
                    wrong.append(f'{col}:{i}:{a}!={b}')
            elif math.isnan(x) or math.isnan(y):
                wrong.append(f'{col}:{i}:{a}!={b}')
            else:
                gap = abs(x - y) / max(1.0, abs(x))
                worst = max(worst, gap)
                if gap > 1e-8:
                    wrong.append(f'{col}:{i}:{a}!={b}')
    return dict(rows=len(old), mismatches=len(wrong), max_gap=worst, first=wrong[:5])


published = {k: k for k in tables if k != 'T04_HF6/secondary_steady_decision_flags.csv'}
for name in published:
    report[name] = compare(tables[name], ROOT / 'outputs' / name)
ok = bad_scores == 0 and worst_score <= 1e-8 and all(v['mismatches'] == 0 for k, v in report.items() if isinstance(v, dict))
new_file('gate_G3.json', json.dumps(dict(status='PASS' if ok else 'FAIL', report=report), indent=1))
print(json.dumps(report, indent=1))
need(ok, 'G3_FAIL')
print('G3_PASS')
