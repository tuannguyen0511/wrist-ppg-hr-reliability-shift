"""H1 and gate G1: rebuild DaLiA features from raw pickles, with and without the extra /64."""
import json
import pickle

import numpy as np
import pandas as pd
from scipy import signal

from common_h01 import ROOT, SHARED, IDS, NA, check_lock, check_frozen, need, new_file, sha, sys

sys.path.insert(0, str(ROOT / 'src/t03'))
sys.path.insert(0, str(ROOT / 'src/t03b'))
import algorithms as alg  # noqa: E402
from common import MOS_NAMES  # noqa: E402
from features import subject_fft, subject_moscato  # noqa: E402

SCALED = ['A_RMS', 'A_SDMAX', 'Peak2peakACC', 'MeanACC']

check_lock()
check_frozen('T03', 'T03B')
base = pd.read_csv(ROOT / 'outputs/T03/windows_dalia.csv', na_values=[NA])
mos = pd.read_csv(ROOT / 'outputs/T03B/moscato_features.csv', na_values=[NA])
need(np.array_equal(base.subject, mos.subject) and np.array_equal(base.window_i, mos.window_i), 'ROW_ORDER')
missing = base.ppg_missing.astype(str).str.upper().eq('YES') | base.ppg_missing.astype(str).str.upper().eq('TRUE')


def window_features(bvp25, acc25, n):
    sos = signal.butter(4, [.5, 4.0], fs=25, btype='bandpass', output='sos')
    filtered = signal.sosfiltfilt(sos, bvp25)
    hr, rows = np.empty(n), np.empty((n, len(alg.FEATURES)))
    for i in range(n):
        h, f = alg.ppg_hr_features(filtered[50 * i:50 * i + 200], acc25[50 * i:50 * i + 200])
        hr[i] = h
        rows[i] = [f[k] for k in alg.FEATURES]
    return hr, rows


def worst(new, old, rtol, atol, label):
    """Largest |new-old| beyond the tolerance rule; NaN positions must agree."""
    new, old = np.asarray(new, float), np.asarray(old, float)
    need(np.array_equal(np.isnan(new), np.isnan(old)), 'NAN_PATTERN ' + label)
    ok = ~np.isnan(old)
    gap = np.abs(new[ok] - old[ok])
    need(bool(np.all(gap <= atol + rtol * np.abs(old[ok]))), f'G1_MISMATCH {label} max_gap={gap.max() if gap.size else 0}')
    return float(np.max(gap / np.maximum(np.abs(old[ok]), 1.0))) if gap.size else 0.0


fixed = base.copy()
fixed_mos = mos.copy()
gate = {}
raw_median = {}
for sid in IDS:
    pkl = SHARED / 'extracted/PPG-DaLiA_UCI495/inner_data/PPG_FieldStudy' / sid / (sid + '.pkl')
    with pkl.open('rb') as fh:
        wrist = pickle.load(fh, encoding='latin1')['signal']['wrist']
    bvp25 = alg.resample25(np.asarray(wrist['BVP'], float).ravel(), 64)
    raw = np.asarray(wrist['ACC'], float)
    raw_median[sid] = float(np.median(np.linalg.norm(raw, axis=1)))
    need(0.8 < raw_median[sid] < 1.2, f'RAW_ACC_NOT_IN_G {sid} {raw_median[sid]}')
    idx = np.flatnonzero(base.subject.to_numpy() == sid)
    n = len(idx)
    need(np.array_equal(base.window_i.to_numpy()[idx], np.arange(n)), 'WINDOW_INDEX ' + sid)
    out = {}
    for tag, acc in (('old', raw / 64.), ('new', raw)):
        acc25 = alg.resample25(acc, 32)
        hr, feat = window_features(bvp25, acc25, n)
        out[tag] = dict(hr=hr, feat=feat,
                        mos=pd.DataFrame(subject_moscato(bvp25, acc25, n), columns=MOS_NAMES),
                        fft=subject_fft(bvp25, acc25, n))
    old, new = out['old'], out['new']
    stored_fft = np.load(ROOT / f'outputs/T03B/checkpoints/fft_{sid}.npy', allow_pickle=False)
    g = {}
    g['hr_old'] = worst(old['hr'], base.HR_PPG.to_numpy()[idx], 1e-9, 1e-12, sid + ' HR old')
    g['hr_new'] = worst(new['hr'], base.HR_PPG.to_numpy()[idx], 1e-9, 1e-12, sid + ' HR new')
    for j, name in enumerate(alg.FEATURES):
        stored = base[name].to_numpy(float)[idx]
        worst(old['feat'][:, j], stored, 1e-9, 1e-12, f'{sid} {name} old')
        worst(new['feat'][:, j], stored * (64. if name in SCALED else 1.), 1e-9, 1e-12, f'{sid} {name} new')
    for name in MOS_NAMES:
        stored = mos[name].to_numpy(float)[idx]
        worst(old['mos'][name], stored, 1e-9, 1e-12, f'{sid} {name} old')
        worst(new['mos'][name], stored * (64. if name in SCALED else 1.), 1e-9, 1e-12, f'{sid} {name} new')
    for tag in ('old', 'new'):
        gap = float(np.max(np.abs(out[tag]['fft'].astype(float) - stored_fft.astype(float))))
        need(gap <= 1e-6, f'G1_SPECTRA {sid} {tag} {gap}')
        g['fft_' + tag] = gap
    gate[sid] = g
    for j, name in enumerate(alg.FEATURES):
        if name in SCALED:
            fixed.loc[idx, name] = new['feat'][:, j]
    for name in SCALED:
        if name in MOS_NAMES:
            fixed_mos.loc[idx, name] = new['mos'][name].to_numpy()
    print('G1_SUBJECT_PASS', sid, n, 'raw_median_g=%.4f' % raw_median[sid], g, flush=True)

fixed['score_ACC'] = -fixed.A_RMS
new_file('dalia_windows_corrected.csv', fixed.to_csv(index=False, na_rep=NA, float_format='%.17g', lineterminator='\n'))
new_file('moscato_features_corrected.csv', fixed_mos.to_csv(index=False, na_rep=NA, float_format='%.17g', lineterminator='\n'))
new_file('gate_G1.json', json.dumps(dict(status='PASS', addendum_sha256=sha(ROOT / 'plan/12_Addendum_H_acc_units.md'),
                                         raw_acc_median_magnitude_g=raw_median, per_subject_max_gap=gate), indent=1))
print('G1_PASS')
