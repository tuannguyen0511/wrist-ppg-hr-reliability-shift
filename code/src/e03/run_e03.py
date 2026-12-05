"""NCHU_5090_A01 E03: R-E of plan/11_Addendum_G_output_split.md (locked).

Run once: .venv_x07/Scripts/python.exe -B -X utf8 src/e03/run_e03.py <addendum sha256>
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/E03'
ADDENDUM = ROOT / 'plan/11_Addendum_G_output_split.md'
SEED, NB = 20261120, 2000
PAIR = np.array([f'P{i:02}' for i in range(2, 25)])
TAU = {'WELCH': 0.2284122303600185, 'CNN': 0.4502288417296061}
WANT = {('WELCH', 'ecg_valid'): (61.396374747, 55.763701164), ('CNN', 'ecg_valid'): (63.019966785, 54.540217060),
        ('WELCH', 'all_windows'): (60.694578024, 55.190130989), ('CNN', 'all_windows'): (62.301670955, 53.988279910)}
log = []


def say(text):
    print(text, flush=True)
    log.append(text)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate(name, got, want, tol):
    ok = abs(got - want) <= tol
    say(f'GATE {name}: got {got:.9f} want {want:.9f} {"PASS" if ok else "FAIL"}')
    if not ok:
        raise SystemExit('REGRESSION_GATE_FAIL ' + name)


if sha(ADDENDUM) != sys.argv[1]:
    raise SystemExit('ADDENDUM_HASH_MISMATCH')
if OUT.exists():
    raise SystemExit('E03_ALREADY_RUN')

g = pd.read_csv(ROOT / 'outputs/T04/windows_galaxy.csv', low_memory=False)
key = ['subject', 'session_index', 'window_i']
left = g[g.device == 'e4'].sort_values(key).reset_index(drop=True)
right = g[g.device == 'galaxy'].sort_values(key).reset_index(drop=True)
assert (left[key].to_numpy() == right[key].to_numpy()).all()
sub = left.subject.to_numpy(dtype=str)
assert sorted(set(sub)) == list(PAIR)


def valid_at_zero(table):
    return np.array([bool(json.loads(s)['0'][0]) for s in table.ecg_shift_results_json])


paired = valid_at_zero(left) & valid_at_zero(right)
gate('paired_ecg_valid_windows', float(paired.sum()), 34938, 0)


def arm(table, est):
    hr = pd.to_numeric(table['HR_PPG_welch' if est == 'WELCH' else 'HR_CNN'], errors='coerce').to_numpy(float)
    present = table.device_present.astype(str).str.lower().eq('true').to_numpy()
    sc = pd.to_numeric(table[f'score_{est}_COMBINED'], errors='coerce').to_numpy(float)
    has = present & np.isfinite(hr) & np.isfinite(sc)
    return has, has & (sc >= TAU[est])


draws = np.random.default_rng(SEED).integers(0, 23, size=(NB, 23), dtype=np.int16)


def summarise(vec):
    ok = np.isfinite(vec)
    m = np.nanmean if not ok.all() else np.mean
    lo, hi = np.quantile(m(vec[draws], axis=1), [.025, .975])
    return float(m(vec)), float(lo), float(hi), int(ok.sum())


rows = []
for est in ('WELCH', 'CNN'):
    has4, acc4 = arm(left, est)
    has5, acc5 = arm(right, est)
    for den, mask in (('ecg_valid', paired), ('all_windows', np.ones(len(sub), bool))):
        people = {k: [] for k in ('coverage_E4', 'coverage_GW5', 'contrast', 'from_missing', 'from_output',
                                  'share_no_GW5_output', 'E4_accept_where_GW5_no_output', 'within_output')}
        for a in PAIR:
            m = mask & (sub == a)
            n = m.sum()
            d = acc5[m].astype(float) - acc4[m].astype(float)
            miss = ~has5[m]
            both = has4[m] & has5[m]
            people['coverage_E4'].append(100 * acc4[m].mean())
            people['coverage_GW5'].append(100 * acc5[m].mean())
            people['contrast'].append(100 * d.sum() / n)
            people['from_missing'].append(100 * d[miss].sum() / n)
            people['from_output'].append(100 * d[~miss].sum() / n)
            assert abs(d.sum() / n - d[miss].sum() / n - d[~miss].sum() / n) <= 1e-9
            people['share_no_GW5_output'].append(100 * miss.mean())
            people['E4_accept_where_GW5_no_output'].append(100 * acc4[m][miss].mean() if miss.any() else np.nan)
            people['within_output'].append(100 * d[both].mean() if both.any() else np.nan)
        vec = {k: np.array(v, float) for k, v in people.items()}
        gate(f'{est}_{den}_E4', float(vec['coverage_E4'].mean()), WANT[est, den][0], 1e-6)
        gate(f'{est}_{den}_GW5', float(vec['coverage_GW5'].mean()), WANT[est, den][1], 1e-6)
        n_missing = int((mask & ~has5).sum())
        for k, v in vec.items():
            value, lo, hi, n_people = summarise(v)
            rows.append(dict(estimator=est, denominator=den, quantity=k, value=value, ci_low=lo, ci_high=hi,
                             n_people=n_people, windows_in_denominator=int(mask.sum()),
                             windows_no_GW5_output=n_missing,
                             unit='pp' if k in ('contrast', 'from_missing', 'from_output', 'within_output') else 'pct'))

OUT.mkdir(parents=True)
pd.DataFrame(rows).to_csv(OUT / 're_device_step_split.csv', index=False)
inputs = ['outputs/T04/windows_galaxy.csv', 'plan/11_Addendum_G_output_split.md']
pd.DataFrame([dict(path=p, sha256=sha(ROOT / p)) for p in inputs]).to_csv(OUT / 'input_hashes.csv', index=False)
say('SCRIPT_SHA256 ' + sha(__file__))
say('E03_COMPLETE')
(OUT / 'run_log.txt').write_text('\n'.join(log) + '\n', encoding='utf-8')
files = sorted(p for p in OUT.iterdir() if p.name != 'SHA256SUMS.txt')
(OUT / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files), encoding='utf-8')
print(pd.DataFrame(rows).to_string(index=False))
