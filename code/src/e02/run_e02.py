"""NCHU_5090_A01 E02: R-D of plan/10_Addendum_F_review_round2.md (locked). Counts only.

Run once: .venv_x07/Scripts/python.exe -B -X utf8 src/e02/run_e02.py <addendum sha256>
"""
import hashlib, importlib.util, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / 'src/t04'))
sys.path.append(str(ROOT / 'src/t03'))
from locked import rank_keep, weighted_quantile

spec = importlib.util.spec_from_file_location('t04_statistics', ROOT / 'src/t04/statistics.py')
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)

OUT = ROOT / 'outputs/E02'
ADDENDUM = ROOT / 'plan/10_Addendum_F_review_round2.md'
log = []


def say(text):
    print(text, flush=True)
    log.append(text)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate(name, got, want, tol):
    ok = abs(got - want) <= tol
    say(f'GATE {name}: got {got:.6f} want {want:.6f} {"PASS" if ok else "FAIL"}')
    if not ok:
        raise SystemExit('REGRESSION_GATE_FAIL ' + name)


if sha(ADDENDUM) != sys.argv[1]:
    raise SystemExit('ADDENDUM_HASH_MISMATCH')
if OUT.exists():
    raise SystemExit('E02_ALREADY_RUN')

source = st.source_data(ROOT)
g = pd.read_csv(ROOT / 'outputs/T04/windows_galaxy.csv', low_memory=False)
key = ['subject', 'session_index', 'window_i']
left = g[g.device == 'e4'].sort_values(key).reset_index(drop=True)
right = g[g.device == 'galaxy'].sort_values(key).reset_index(drop=True)
assert (left[key].to_numpy() == right[key].to_numpy()).all()
sub = left.subject.to_numpy(dtype=str)
order_time = left.t_start_utc_ms.to_numpy(float)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def at_zero(table):
    shifts = [json.loads(s) for s in table.ecg_shift_results_json]
    return np.array([bool(x['0'][0]) for x in shifts]), np.array([num(x['0'][1]) for x in shifts])


va, ha = at_zero(left)
vb, hb = at_zero(right)
paired = va & vb

rows, gates = [], []
for est in ('WELCH', 'CNN'):
    for score in ('NONE', 'COMBINED'):
        for who in ('S', 'T_E4', 'T_GW5'):
            if who == 'S':
                x = source[est]
                s = np.asarray(x['subject'], dtype=str)
                valid = np.asarray(x['valid'], bool)
                missing = np.asarray(x['missing'], bool)
                sc = np.asarray(x['scores'][score], float)
                order = x['indices']
                err = np.asarray(x['error'], float)
            else:
                table, href = (left, ha) if who == 'T_E4' else (right, hb)
                s, valid, order = sub, paired, order_time
                hr = pd.to_numeric(table['HR_PPG_welch' if est == 'WELCH' else 'HR_CNN'], errors='coerce').to_numpy(float)
                missing = ~np.isfinite(hr) | ~table.device_present.astype(str).str.lower().eq('true').to_numpy()
                sc = pd.to_numeric(table[f'score_{est}_{score}'], errors='coerce').to_numpy(float)
                err = np.abs(hr - href)
            keep, cov = rank_keep(sc, s, order, valid, missing, .8)
            people = sorted(set(s[valid]))
            with_any = len(set(s[keep]))
            rows.append(dict(estimator=est, score=score, arm=who, offset='0,0', ecg_valid_windows=int(valid.sum()),
                             eligible_windows=int((valid & ~missing & np.isfinite(sc)).sum()),
                             retained_windows=int(keep.sum()), achieved_coverage=round(float(cov), 10),
                             people=len(people), people_with_retained=with_any, people_with_none=len(people) - with_any))
            if est == 'WELCH' and score == 'COMBINED':
                gates.append((who, int(keep.sum()), weighted_quantile(err[keep], s[keep], .9)))

for who, n, p90 in gates:
    if who == 'S':
        gate('source_kept', n, 50075, 0)
    gate('P90_' + who, p90, {'S': 44.091, 'T_E4': 5.017, 'T_GW5': 12.777}[who], 5e-4)

OUT.mkdir(parents=True)
pd.DataFrame(rows).to_csv(OUT / 'rd_e2_set_counts.csv', index=False)
inputs = ['outputs/T03/windows_dalia.csv', 'outputs/T03/source_arm_summary.csv', 'outputs/T03B/cnn_oof.csv',
          'outputs/T04/windows_galaxy.csv', 'plan/10_Addendum_F_review_round2.md']
pd.DataFrame([dict(path=p, sha256=sha(ROOT / p)) for p in inputs]).to_csv(OUT / 'input_hashes.csv', index=False)
say('SCRIPT_SHA256 ' + sha(__file__))
say('E02_COMPLETE')
(OUT / 'run_log.txt').write_text('\n'.join(log) + '\n', encoding='utf-8')
files = sorted(p for p in OUT.iterdir() if p.name != 'SHA256SUMS.txt')
(OUT / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files), encoding='utf-8')
print(pd.DataFrame(rows).to_string(index=False))
