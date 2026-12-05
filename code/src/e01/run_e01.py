"""NCHU_5090_A01 E01: R-A, R-B, R-C of plan/09_Addendum_E_review_round1.md (locked).

Reads saved outputs only. No raw signal, no model, no threshold change.
Run with the project venv:  .venv_x07/Scripts/python.exe -B -X utf8 src/e01/run_e01.py
"""
import hashlib, importlib.util, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / 'src/t04'))          # for `locked`
sys.path.append(str(ROOT / 'src/t03'))          # for `algorithms`
from locked import rank_keep, weighted_quantile

spec = importlib.util.spec_from_file_location('t04_statistics', ROOT / 'src/t04/statistics.py')
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)

ADDENDUM = ROOT / 'plan/09_Addendum_E_review_round1.md'
ADDENDUM_SHA = '221ade4108454eca4966712ffd4ae5d046e8daf386802b40bcad920a14e33052'
OUT = ROOT / 'outputs/E01'
META = ROOT.parent / 'Shared_Data/extracted/GalaxyPPG_zenodo14635823/Dataset/Meta.csv'
SEED, NB = 20261120, 2000
PAIR = np.array([f'P{i:02}' for i in range(2, 25)])
SRC = np.array([f'S{i}' for i in range(1, 16)])
SCORES = ['NONE', 'ACC', 'PPG_SQI', 'COMBINED', 'MOSCATO_ADAPT']
TAU = {'WELCH': 0.2284122303600185, 'CNN': 0.4502288417296061}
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


def ci(x):
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        return np.nan, np.nan
    return tuple(float(v) for v in np.quantile(x, [.025, .975]))


def boot_quantile(values, sub, keep, ids, draws, q):
    """Person-weighted quantile for each person resample; mask fixed. Same rule as bootstrap_p90."""
    v = np.asarray(values, float)
    keep = keep & np.isfinite(v)
    v, s = v[keep], sub[keep]
    order = np.argsort(v, kind='stable')
    v, s = v[order], s[order]
    idx = np.searchsorted(ids, s) if list(ids) == sorted(ids) else np.array([list(ids).index(a) for a in s])
    k, n = len(ids), len(v)
    den = np.bincount(idx, minlength=k).astype(float)
    prefix = np.stack([np.cumsum(idx == j) for j in range(k)])
    counts = np.stack([(draws == j).sum(axis=1) for j in range(k)], axis=1)
    weights = np.divide(counts, den[None, :], out=np.zeros(counts.shape, float), where=den[None, :] > 0)
    mass = (counts * (den[None, :] > 0)).sum(axis=1).astype(float)
    lo = np.zeros(len(draws), int)
    hi = np.full(len(draws), n - 1)
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        cond = np.sum(weights * prefix[:, mid].T, axis=1) >= q * mass
        hi = np.where(cond, mid, hi)
        lo = np.where(cond, lo, mid + 1)
    return v[lo]


def per_person(values, sub, mask, ids):
    """Mean of `values` within each person over `mask`; NaN if the person has no row."""
    return np.array([np.mean(values[(sub == a) & mask]) if np.any((sub == a) & mask) else np.nan for a in ids])


def mean_and_ci(vec, draws):
    return float(np.mean(vec)), ci(np.mean(vec[draws], axis=1))


def row(rows, **kw):
    rows.append(kw)


# ---------------------------------------------------------------- inputs
if sha(ADDENDUM) != ADDENDUM_SHA:
    raise SystemExit('ADDENDUM_HASH_MISMATCH')
if (OUT / 'run_log.txt').exists():
    raise SystemExit('E01_ALREADY_RUN: outputs/E01/run_log.txt exists')

source = st.source_data(ROOT)
g = pd.read_csv(ROOT / 'outputs/T04/windows_galaxy.csv', low_memory=False)
key = ['subject', 'session_index', 'window_i']
left = g[g.device == 'e4'].sort_values(key).reset_index(drop=True)
right = g[g.device == 'galaxy'].sort_values(key).reset_index(drop=True)
assert (left[key].to_numpy() == right[key].to_numpy()).all()
sub = left.subject.to_numpy(dtype=str)
assert sorted(set(sub)) == list(PAIR)
order_time = left.t_start_utc_ms.to_numpy(float)
shift_l = [json.loads(s) for s in left.ecg_shift_results_json]
shift_r = [json.loads(s) for s in right.ecg_shift_results_json]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def shifted(shifts, d):
    valid = np.array([bool(x[str(d)][0]) for x in shifts])
    hr = np.array([num(x[str(d)][1]) for x in shifts])
    return valid, hr


def arm(table, estimator, score):
    hr = pd.to_numeric(table['HR_PPG_welch' if estimator == 'WELCH' else 'HR_CNN'], errors='coerce').to_numpy(float)
    present = table.device_present.astype(str).str.lower().eq('true').to_numpy()
    sc = pd.to_numeric(table[f'score_{estimator}_{score}'], errors='coerce').to_numpy(float)
    return dict(hr=hr, present=present, missing=~np.isfinite(hr) | ~present, score=sc)


va, ha = shifted(shift_l, 0)
vb, hb = shifted(shift_r, 0)
paired = va & vb

# draw streams, identical to the locked grid analysis
tdraw = np.random.default_rng(SEED).integers(0, 23, size=(NB, 23), dtype=np.int16)
sdraw = np.random.default_rng(np.random.SeedSequence(SEED).spawn(2)[1]).integers(0, 15, size=(NB, 15), dtype=np.int16)

# ---------------------------------------------------------------- regression gate
gate('paired_ecg_valid_windows', float(paired.sum()), 34938, 0)
sd = source['WELCH']
gate('dalia_ecg_valid_windows', float(sd['valid'].sum()), 62445, 0)
ssub = np.asarray(sd['subject'], dtype=str)
ssc = np.asarray(sd['scores']['COMBINED'], float)
s_e1 = per_person((~sd['missing'] & (ssc >= TAU['WELCH'])).astype(float), ssub, sd['valid'], SRC)
gate('E1_source', 100 * s_e1.mean(), 80.0812, 5e-4)
e1 = {}
for name, table, want in (('E4', left, 61.3964), ('GW5', right, 55.7637)):
    a = arm(table, 'WELCH', 'COMBINED')
    kept = ~a['missing'] & np.isfinite(a['score']) & (a['score'] >= TAU['WELCH'])
    e1[name] = per_person(kept.astype(float), sub, paired, PAIR)
    gate('E1_' + name, 100 * e1[name].mean(), want, 5e-4)
    assert (kept == table.kept_WELCH_COMBINED.astype(str).str.lower().eq('true').to_numpy()).all()


def retained(estimator, score, who, d=0):
    """Rank-80% mask and absolute error for one arm, as in E2."""
    if who == 'S':
        x = source[estimator]
        s = np.asarray(x['subject'], dtype=str)
        keep, _ = rank_keep(x['scores'][score], s, x['indices'], x['valid'], x['missing'], .8)
        return keep, np.asarray(x['error'], float), s, SRC, sdraw
    (v1, h1), (v2, h2) = d
    table, href = (left, h1) if who == 'T_E4' else (right, h2)
    a = arm(table, estimator, score)
    keep, _ = rank_keep(a['score'], sub, order_time, v1 & v2, a['missing'], .8)
    return keep, np.abs(a['hr'] - href), sub, PAIR, tdraw


zero = ((va, ha), (vb, hb))
mask = {w: retained('WELCH', 'COMBINED', w, zero) for w in ('S', 'T_E4', 'T_GW5')}


def mae(err, s, keep, ids):
    return per_person(err, s, keep & np.isfinite(err), ids)


keep, err, s, ids, _ = mask['S']
gate('source_kept', float(keep.sum()), 50075, 0)
gate('source_P90', weighted_quantile(err[keep], s[keep], .9), 44.091, 5e-4)
gate('source_MAE', float(mae(err, s, keep, ids).mean()), 13.581, 5e-4)
gate('source_medAE', weighted_quantile(err[keep], s[keep], .5), 3.016, 5e-4)
for w, want in (('T_E4', 5.017), ('T_GW5', 12.777)):
    keep, err, s, ids, _ = mask[w]
    gate('P90_' + w, weighted_quantile(err[keep], s[keep], .9), want, 5e-4)

x4 = pd.read_csv(ROOT / 'outputs/X01_HF1/X4_per_subject_delta.csv').set_index('subject').loc[list(PAIR)]
# X4 per-person E2 ranks 80% within each person (scope SUBJECT_x), not with the pooled E2 mask
say('NOTE first attempt stopped at this gate before any output: it used the pooled mask for the X4 per-person P90')
for name, table, href in (('e4', left, ha), ('gw5', right, hb)):
    z = arm(table, 'WELCH', 'COMBINED')
    err = np.abs(z['hr'] - href)
    p90, kept_n = [], []
    for a in PAIR:
        keep, _ = rank_keep(z['score'], sub, order_time, paired & (sub == a), z['missing'], .8)
        p90.append(weighted_quantile(err[keep], sub[keep], .9))
        kept_n.append(int(keep.sum()))
    gate(f'X4_e1_{name}_maxabs', float(np.max(np.abs(100 * e1[name.upper()] - x4[f'e1_{name}_pp']))), 0, 1e-6)
    gate(f'X4_e2_{name}_maxabs', float(np.max(np.abs(np.array(p90) - x4[f'e2_{name}_bpm']))), 0, 1e-6)
    assert (np.array(kept_n) == x4[f'n_kept_windows_{name}'].to_numpy()).all()

# the generic quantile bootstrap must reproduce the locked P90 bootstrap
for w in ('S', 'T_E4', 'T_GW5'):
    keep, err, s, ids, draws = mask[w]
    order_ids = np.array(ids)
    if w == 'S':                      # bootstrap_p90 uses searchsorted on ids: give both a sorted copy
        perm = np.argsort(order_ids)
        sorted_ids = order_ids[perm]
        remap = np.argsort(perm)[draws]
    else:
        sorted_ids, remap = order_ids, draws
    mine = boot_quantile(err, s, keep, sorted_ids, remap, .9)
    ref = st.bootstrap_p90(err, s, keep, sorted_ids, remap)
    gate(f'bootstrap_q90_{w}_maxabs', float(np.max(np.abs(mine - ref))), 0, 1e-12)

OUT.mkdir(parents=True, exist_ok=True)

inputs = ['outputs/T03/windows_dalia.csv', 'outputs/T03/source_arm_summary.csv', 'outputs/T03/thresholds.json',
          'outputs/T03B/cnn_oof.csv', 'outputs/T03B/moscato_oof_scores.csv', 'outputs/T03B/thresholds_t03b.json',
          'outputs/T03B/source_arm_summary_t03b.csv', 'outputs/T04/windows_galaxy.csv',
          'outputs/X01_HF1/X4_per_subject_delta.csv']
pd.DataFrame([dict(path=p, sha256=sha(ROOT / p)) for p in inputs] +
             [dict(path='GalaxyPPG/Dataset/Meta.csv', sha256=sha(META))] +
             [dict(path='plan/09_Addendum_E_review_round1.md', sha256=ADDENDUM_SHA)]
             ).to_csv(OUT / 'input_hashes.csv', index=False)

# ---------------------------------------------------------------- R-A
meta = pd.read_csv(META, encoding='utf-8-sig').set_index('UID').loc[list(PAIR)]
wrist = meta.GalaxyWatch.astype(str).str.strip().to_numpy()
streams = np.random.SeedSequence(SEED).spawn(2)
rows, boot_delta, point_delta = [], {}, {}
for k, side in enumerate(('R', 'L')):
    members = PAIR[wrist == side]
    n = len(members)
    draws = np.random.default_rng(streams[k]).integers(0, n, size=(NB, n))
    pick = np.isin(PAIR, members)
    # E1
    a, b = 100 * e1['E4'][pick], 100 * e1['GW5'][pick]
    for q, vec in (('T_E4', a), ('T_GW5', b), ('delta_device', b - a)):
        val, (lo, hi) = mean_and_ci(vec, draws)
        row(rows, stratum=side, n_people=n, endpoint='E1', quantity=q, value=val, ci_low=lo, ci_high=hi, unit='pp')
    boot_delta[side, 'E1'] = np.mean((b - a)[draws], axis=1)
    point_delta[side, 'E1'] = float(np.mean(b - a))
    # E2, primary mask restricted to the stratum
    bp, pt = {}, {}
    for w in ('T_E4', 'T_GW5'):
        keep, err, s, _, _ = mask[w]
        inside = keep & np.isin(s, members)
        pt[w] = weighted_quantile(err[inside], s[inside], .9)
        bp[w] = boot_quantile(err, s, inside, members, draws, .9)
        lo, hi = ci(bp[w])
        row(rows, stratum=side, n_people=n, endpoint='E2', quantity=w, value=pt[w], ci_low=lo, ci_high=hi, unit='bpm')
    boot_delta[side, 'E2'] = bp['T_GW5'] - bp['T_E4']
    point_delta[side, 'E2'] = pt['T_GW5'] - pt['T_E4']
    lo, hi = ci(boot_delta[side, 'E2'])
    row(rows, stratum=side, n_people=n, endpoint='E2', quantity='delta_device', value=point_delta[side, 'E2'],
        ci_low=lo, ci_high=hi, unit='bpm')
pd.DataFrame(rows).to_csv(OUT / 'ra_wrist_strata.csv', index=False)

diff = []
for ep, unit in (('E1', 'pp'), ('E2', 'bpm')):
    lo, hi = ci(boot_delta['R', ep] - boot_delta['L', ep])
    row(diff, endpoint=ep, quantity='delta_device_R_minus_L', value=point_delta['R', ep] - point_delta['L', ep],
        ci_low=lo, ci_high=hi, unit=unit)
pd.DataFrame(diff).to_csv(OUT / 'ra_wrist_difference.csv', index=False)

pp = []
for side in ('R', 'L'):
    sel = x4.index.isin(PAIR[wrist == side])
    for ep, col in (('E1', 'delta_device_e1_pp'), ('E2', 'delta_device_e2_bpm')):
        v = x4.loc[sel, col].to_numpy(float)
        row(pp, stratum=side, endpoint=ep, n_people=len(v), median=float(np.median(v)), minimum=float(v.min()),
            maximum=float(v.max()), n_above_zero=int((v > 0).sum()))
pd.DataFrame(pp).to_csv(OUT / 'ra_per_person_summary.csv', index=False)
say('R-A done')

# ---------------------------------------------------------------- R-B
cov_rows, contrast_rows = [], []
for est in ('WELCH', 'CNN'):
    store = {}
    for who, table, valid in (('T_E4', left, paired), ('T_GW5', right, paired)):
        a = arm(table, est, 'COMBINED')
        has = a['present'] & np.isfinite(a['hr']) & np.isfinite(a['score'])
        acc = has & (a['score'] >= TAU[est])
        every = np.ones(len(sub), bool)
        parts = {'ecg_valid': (valid.astype(float), every), 'device_present': (a['present'].astype(float), every),
                 'hr_and_score_finite': (has.astype(float), every), 'accepted_all_windows': (acc.astype(float), every),
                 'accepted_among_ecg_valid': (acc.astype(float), valid),
                 'accepted_among_ecg_invalid': (acc.astype(float), ~valid)}
        for name, (vals, m) in parts.items():
            vec = per_person(vals, sub, m, PAIR)
            ok = np.isfinite(vec)
            if ok.all():
                val, (lo, hi) = mean_and_ci(100 * vec, tdraw)
            else:                      # people without such a window drop out of that draw
                val = float(np.nanmean(100 * vec))
                lo, hi = ci(np.nanmean(100 * vec[tdraw], axis=1))
            store[who, name] = 100 * vec
            row(cov_rows, estimator=est, arm=who, quantity=name, value_pct=val, ci_low=lo, ci_high=hi,
                n_people=int(ok.sum()), n_windows=int(m.sum()), kind='estimate')
        d = store[who, 'accepted_all_windows'] - store[who, 'accepted_among_ecg_valid']
        val, (lo, hi) = mean_and_ci(d, tdraw)
        row(cov_rows, estimator=est, arm=who, quantity='all_minus_ecg_valid_pp', value_pct=val, ci_low=lo, ci_high=hi,
            n_people=23, n_windows=len(sub), kind='estimate')
    # source: bounds only
    x = source[est]
    s = np.asarray(x['subject'], dtype=str)
    sc = np.asarray(x['scores']['COMBINED'], float)
    valid = np.asarray(x['valid'], bool)
    miss = np.asarray(x['missing'], bool)
    acc_valid = valid & ~miss & np.isfinite(sc) & (sc >= TAU[est])
    every = np.ones(len(s), bool)
    vec_valid = 100 * per_person(valid.astype(float), s, every, SRC)
    lower = 100 * per_person(acc_valid.astype(float), s, every, SRC)
    upper = 100 * per_person((acc_valid | ~valid).astype(float), s, every, SRC)
    among = 100 * per_person(acc_valid.astype(float), s, valid, SRC)
    for name, vec, kind in (('ecg_valid', vec_valid, 'estimate'), ('accepted_all_windows_lower', lower, 'bound'),
                            ('accepted_all_windows_upper', upper, 'bound'), ('accepted_among_ecg_valid', among, 'estimate')):
        val, (lo, hi) = mean_and_ci(vec, sdraw)
        row(cov_rows, estimator=est, arm='S', quantity=name, value_pct=val, ci_low=lo, ci_high=hi, n_people=15,
            n_windows=len(s), kind=kind)
    store['S', 'lower'], store['S', 'upper'] = float(lower.mean()), float(upper.mean())
    t_e4 = store['T_E4', 'accepted_all_windows']
    t_gw = store['T_GW5', 'accepted_all_windows']
    val, (lo, hi) = mean_and_ci(t_gw - t_e4, tdraw)
    row(contrast_rows, estimator=est, contrast='delta_device_all_windows', value_pp=val, ci_low=lo, ci_high=hi,
        bound_low=np.nan, bound_high=np.nan)
    for cname, t in (('delta_cohort_all_windows', t_e4), ('delta_total_all_windows', t_gw)):
        row(contrast_rows, estimator=est, contrast=cname, value_pp=np.nan, ci_low=np.nan, ci_high=np.nan,
            bound_low=float(t.mean()) - store['S', 'upper'], bound_high=float(t.mean()) - store['S', 'lower'])
pd.DataFrame(cov_rows).to_csv(OUT / 'rb_coverage_all_windows.csv', index=False)
pd.DataFrame(contrast_rows).to_csv(OUT / 'rb_contrasts.csv', index=False)
say('R-B done')

# ---------------------------------------------------------------- R-C
locked_src = source['summary']
rows = []
for est in ('WELCH', 'CNN'):
    for score in SCORES:
        point, boot = {}, {}
        for who in ('S', 'T_E4', 'T_GW5'):
            keep, err, s, ids, draws = retained(est, score, who, zero)
            vec = mae(err, s, keep, ids)
            point[who, 'MAE'] = float(vec.mean())
            boot[who, 'MAE'] = np.mean(vec[draws], axis=1)
            point[who, 'medAE'] = weighted_quantile(err[keep], s[keep], .5)
            perm = np.argsort(ids)
            boot[who, 'medAE'] = boot_quantile(err, s, keep, np.asarray(ids)[perm], np.argsort(perm)[draws], .5)
        ref = locked_src[(locked_src.arm == est) & (locked_src.method == score) & (locked_src.scope == 'ALL')].iloc[0]
        gate(f'source_MAE_{est}_{score}', point['S', 'MAE'], float(ref.mae_bpm), 1e-6)
        gate(f'source_medAE_{est}_{score}', point['S', 'medAE'], float(ref.median_absolute_error_bpm), 1e-6)
        for metric in ('MAE', 'medAE'):
            quantities = [(w, point[w, metric], boot[w, metric]) for w in ('S', 'T_E4', 'T_GW5')]
            for cname, a, b in (('delta_cohort', 'S', 'T_E4'), ('delta_device', 'T_E4', 'T_GW5'),
                                ('delta_total', 'S', 'T_GW5')):
                quantities.append((cname, point[b, metric] - point[a, metric], boot[b, metric] - boot[a, metric]))
            for q, val, draws_ in quantities:
                lo, hi = ci(draws_)
                row(rows, estimator=est, score=score, metric=metric, quantity=q, value_bpm=val, ci_low=lo, ci_high=hi)
pd.DataFrame(rows).to_csv(OUT / 'rc_error_zero.csv', index=False)

grid = []
for est in ('WELCH', 'CNN'):
    src_keep = retained(est, 'COMBINED', 'S')
    keep, err, s, ids, _ = src_keep
    src_val = {'MAE': float(mae(err, s, keep, ids).mean()), 'medAE': weighted_quantile(err[keep], s[keep], .5)}
    for d4 in range(-4, 5):
        for d5 in range(-4, 5):
            d = (shifted(shift_l, d4), shifted(shift_r, d5))
            val = {}
            for who in ('T_E4', 'T_GW5'):
                keep, err, s, ids, _ = retained(est, 'COMBINED', who, d)
                val[who, 'MAE'] = float(mae(err, s, keep, ids).mean())
                val[who, 'medAE'] = weighted_quantile(err[keep], s[keep], .5)
            for metric in ('MAE', 'medAE'):
                a, b, c = src_val[metric], val['T_E4', metric], val['T_GW5', metric]
                for q, v in (('T_E4', b), ('T_GW5', c), ('delta_cohort', b - a), ('delta_device', c - b),
                             ('delta_total', c - a)):
                    row(grid, estimator=est, metric=metric, delta_e4_s=d4, delta_gw5_s=d5, quantity=q, value_bpm=v)
grid = pd.DataFrame(grid)
grid.to_csv(OUT / 'rc_error_grid_81.csv', index=False)
grid.groupby(['estimator', 'metric', 'quantity']).value_bpm.agg(['min', 'max', 'count']).reset_index().to_csv(
    OUT / 'rc_error_grid_range.csv', index=False)
say('R-C done')

say('SCRIPT_SHA256 ' + sha(__file__))
(OUT / 'run_log.txt').write_text('\n'.join(log) + '\n', encoding='utf-8')
files = sorted(p for p in OUT.iterdir() if p.is_file() and p.name != 'SHA256SUMS.txt')
(OUT / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files), encoding='utf-8')
say('E01_COMPLETE')
