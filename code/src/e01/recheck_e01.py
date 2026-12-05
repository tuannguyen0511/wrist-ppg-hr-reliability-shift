"""Second implementation of the E01 point estimates. Imports no project module.

Welch and CNN x COMBINED, ECG offset 0. Compares against outputs/E01 and writes recheck_log.txt.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/E01'
META = ROOT.parent / 'Shared_Data/extracted/GalaxyPPG_zenodo14635823/Dataset/Meta.csv'
TAU = {'WELCH': 0.2284122303600185, 'CNN': 0.4502288417296061}

g = pd.read_csv(ROOT / 'outputs/T04/windows_galaxy.csv', low_memory=False)
g['valid'] = g.ecg_valid.astype(str).str.lower() == 'true'
both = g[g.valid].groupby(['subject', 'session_index', 'window_i']).size()
g = g.join((both == 2).rename('paired'), on=['subject', 'session_index', 'window_i'])
g['paired'] = g.paired.eq(True)
for c in ('HR_PPG_welch', 'HR_CNN', 'HR_ECG_bpm', 'score_WELCH_COMBINED', 'score_CNN_COMBINED'):
    g[c] = pd.to_numeric(g[c], errors='coerce')
g['present'] = g.device_present.astype(str).str.lower() == 'true'
meta = pd.read_csv(META, encoding='utf-8-sig').set_index('UID')


def keep80(d, est):
    """Person-weighted global rank among ECG-valid windows, closest to 80 %."""
    hr = d['HR_PPG_welch' if est == 'WELCH' else 'HR_CNN']
    sc = d[f'score_{est}_COMBINED']
    elig = d.paired & hr.notna() & d.present & sc.notna()
    nvalid = d[d.paired].groupby('subject').size()
    t = d[elig].assign(w=lambda x: 1 / x.subject.map(nvalid) / len(nvalid), s=sc[elig], hr=hr[elig])
    t = t.sort_values(['s', 't_start_utc_ms', 'subject'], ascending=[False, True, True], kind='stable')
    cum = t.w.cumsum().to_numpy()
    t = t.iloc[:int(np.argmin(np.abs(cum - .8))) + 1]
    return t.assign(err=(t.hr - t.HR_ECG_bpm).abs())


def wq(t, q):
    t = t.sort_values('err', kind='stable')
    n = t.groupby('subject').err.size()
    w = (1 / t.subject.map(n)) / len(n)
    return float(t.err.to_numpy()[np.searchsorted(w.cumsum().to_numpy(), q)])


bad = []
lines = []


def cmp(label, mine, ref, tol=1e-8):
    ok = abs(mine - ref) <= tol
    lines.append(f'{label}: recheck {mine:.6f} E01 {ref:.6f} {"MATCH" if ok else "MISMATCH"}')
    if not ok:
        bad.append(label)


ra = pd.read_csv(OUT / 'ra_wrist_strata.csv')
rb = pd.read_csv(OUT / 'rb_coverage_all_windows.csv')
rc = pd.read_csv(OUT / 'rc_error_zero.csv')
for est in ('WELCH', 'CNN'):
    for dev, arm in (('e4', 'T_E4'), ('galaxy', 'T_GW5')):
        d = g[g.device == dev].copy()
        hr = d['HR_PPG_welch' if est == 'WELCH' else 'HR_CNN']
        d['acc'] = (d.present & hr.notna() & (d[f'score_{est}_COMBINED'] >= TAU[est])).astype(float)
        for name, sel in (('accepted_all_windows', d.acc == d.acc), ('accepted_among_ecg_valid', d.paired),
                          ('accepted_among_ecg_invalid', ~d.paired)):
            mine = 100 * d[sel].groupby('subject').acc.mean().mean()
            ref = rb[(rb.estimator == est) & (rb.arm == arm) & (rb.quantity == name)].value_pct.iloc[0]
            cmp(f'RB {est} {arm} {name}', mine, ref)
        t = keep80(d, est)
        for metric, mine in (('MAE', float(t.groupby('subject').err.mean().mean())), ('medAE', wq(t, .5))):
            ref = rc[(rc.estimator == est) & (rc.score == 'COMBINED') & (rc.metric == metric) &
                     (rc.quantity == arm)].value_bpm.iloc[0]
            cmp(f'RC {est} {arm} {metric}', mine, ref)
        if est == 'WELCH':
            for side in ('R', 'L'):
                members = [s for s in t.subject.unique() if meta.GalaxyWatch[s].strip() == side]
                e1 = 100 * d[d.paired & d.subject.isin(members)].groupby('subject').acc.mean().mean()
                for ep, mine in (('E1', e1), ('E2', wq(t[t.subject.isin(members)], .9))):
                    ref = ra[(ra.stratum == side) & (ra.endpoint == ep) & (ra.quantity == arm)].value.iloc[0]
                    cmp(f'RA {side} {arm} {ep}', mine, ref)

s = pd.read_csv(ROOT / 'outputs/T03/windows_dalia.csv', low_memory=False)
valid = s.ecg_valid.astype(str).str.upper() == 'YES'
acc = valid & (s.ppg_missing.astype(str).str.upper() != 'YES') & (pd.to_numeric(s.score_COMBINED, errors='coerce') >= TAU['WELCH'])
for name, vec in (('accepted_all_windows_lower', acc), ('accepted_all_windows_upper', acc | ~valid)):
    ref = rb[(rb.estimator == 'WELCH') & (rb.arm == 'S') & (rb.quantity == name)].value_pct.iloc[0]
    cmp(f'RB WELCH S {name}', 100 * vec.groupby(s.subject).mean().mean(), ref)

lines.append(f'TOTAL {len(lines)} comparisons, {len(bad)} MISMATCH')
(OUT / 'recheck_log.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines[-1:] + bad))
