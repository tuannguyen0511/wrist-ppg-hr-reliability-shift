"""H05 (Addendum K): unit audit, motion strata, retrained scores without a feature, person-level risk rule.

`check` runs the self-test, gates G1/G2 of Addendum I and the K3 reproduction gate; writes nothing.
`run` repeats them and writes tables under outputs/H05 (never overwrites).
"""
import hashlib
import importlib.util
import json
import pathlib
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.dont_write_bytecode = True
ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


h03 = _load('run_h03', ROOT / 'src/h03/run_h03.py')
h04 = _load('run_h04', ROOT / 'src/h04/run_h04.py')
alg = h03.alg
need = h03.need

ADDENDUM = ROOT / 'plan/15_Addendum_K_mechanism_audit.md'
ADDENDUM_SHA = '0ba2ad62833e241c4515a01fe2722aedae29f97d0cf1498b819fb608f2bf7228'
SHARED = ROOT.parent / 'Shared_Data/extracted'
OUT = ROOT / 'outputs/H05'
NA = 'NOT_AVAILABLE'
FEATS = h03.FEATS
SPLIT_SEED, RES_SEED, N_SPLIT, KS4, N_RES, N_CAND = 20261211, 20261212, 500, (4, 8, 12), 1000, 401
SEATED = h04.SEATED_GALAXY


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [.025, .975])] if len(x) else [np.nan, np.nan]


def wquant(v, sub, ids, ps):
    """participant-weighted quantiles (each participant total weight 1/len(ids))"""
    groups = [v[(sub == a) & np.isfinite(v)] for a in ids]
    groups = [g for g in groups if len(g)]
    vals = np.concatenate(groups)
    w = np.concatenate([np.full(len(g), 1 / (len(groups) * len(g))) for g in groups])
    o = np.argsort(vals, kind='stable')
    cum = np.cumsum(w[o])
    return [float(vals[o][min(np.searchsorted(cum, p, side='left'), len(vals) - 1)]) for p in ps]


# ---------------- K1 unit audit ----------------
def mag(a):
    a = np.asarray(a, float)
    return np.sqrt((a ** 2).sum(1))


def k1_dalia():
    rows = []
    for i in range(1, 16):
        p = SHARED / f'PPG-DaLiA_UCI495/inner_data/PPG_FieldStudy/S{i}/S{i}.pkl'
        with p.open('rb') as f:
            r = pickle.load(f, encoding='latin1')
        acc = np.asarray(r['signal']['wrist']['ACC'], float)
        act = np.asarray(r['activity']).ravel()
        idx = np.minimum(np.arange(len(acc)) // 8, len(act) - 1)
        m = mag(acc[act[idx] == 1])
        need(len(m) > 0, f'K1_DALIA_NO_REST S{i}')
        med = float(np.median(m))
        rows.append(dict(stream='DaLiA_wrist_E4', subject=f'S{i}', n_rest_samples=len(m), raw_median=med,
                         scale='x1', g_corrected=med, g_precorrection=med / 64, fs_nominal=32, fs_measured=np.nan))
    return rows


def k1_wesad():
    rows = []
    for p in sorted((SHARED / 'WESAD_ICMI2018').rglob('S*.pkl')):
        with p.open('rb') as f:
            r = pickle.load(f, encoding='latin1')
        acc = np.asarray(r['signal']['wrist']['ACC'], float)
        lab = np.asarray(r['label']).ravel()
        idx = np.minimum((np.arange(len(acc)) * 700 // 32).astype(int), len(lab) - 1)
        m = mag(acc[lab[idx] == 1])
        need(len(m) > 0, 'K1_WESAD_NO_REST ' + p.stem)
        med = float(np.median(m))
        rows.append(dict(stream='WESAD_wrist_E4', subject=p.stem, n_rest_samples=len(m), raw_median=med, scale='/64',
                         g_corrected=med / 64, g_precorrection=np.nan, fs_nominal=32, fs_measured=np.nan))
    need(len(rows) == 15, 'K1_WESAD_COUNT')
    return rows


def k1_galaxy():
    g = pd.read_csv(h03.CORR / 'T04/windows_galaxy.csv', usecols=['subject', 'device', 'activity', 't_start_utc_ms'],
                    low_memory=False)
    g = g[(g.device == 'e4') & g.activity.astype(str).isin(SEATED)]
    rows = []
    base = SHARED / 'GalaxyPPG_zenodo14635823/Dataset'
    for subj, d in g.groupby('subject'):
        starts = np.sort(d.t_start_utc_ms.to_numpy(float))
        for stream, rel, tdiv, scale, div, fs in (('GalaxyPPG_E4', 'E4/ACC.csv', 1000.0, '/64', 64.0, 32),
                                                  ('GalaxyPPG_GW5', 'GalaxyWatch/ACC.csv', 1.0, '/9.80665', 9.80665, 25)):
            f = pd.read_csv(base / subj / rel, usecols=['x', 'y', 'z', 'timestamp'])
            ts = f.timestamp.to_numpy(float) / tdiv  # ms
            k = np.searchsorted(starts, ts, side='right') - 1
            inside = (k >= 0) & (ts < starts[np.maximum(k, 0)] + 8000)
            m = mag(f[['x', 'y', 'z']].to_numpy(float)[inside])
            need(len(m) > 0, f'K1_GALAXY_NO_REST {subj} {stream}')
            med = float(np.median(m))
            fsm = (len(ts) - 1) / ((ts.max() - ts.min()) / 1000)
            rows.append(dict(stream=stream, subject=subj, n_rest_samples=len(m), raw_median=med, scale=scale,
                             g_corrected=med / div, g_precorrection=np.nan, fs_nominal=fs, fs_measured=fsm))
    return rows


def k1_hr():
    d = pd.read_csv(h03.CORR / 'T03/windows_dalia.csv', usecols=['subject', 'activity', 'ecg_valid', 'HR_ECG'],
                    low_memory=False)
    d = d[(h03.num(d.activity) == 1) & h03.flag(d.ecg_valid)]
    g = pd.read_csv(h03.CORR / 'T04/windows_galaxy.csv', usecols=['subject', 'device', 'activity', 'ecg_valid',
                                                                  'HR_ECG_bpm'], low_memory=False)
    g = g[(g.device == 'e4') & g.activity.astype(str).isin(SEATED)]
    g = g[h03.flag(g.ecg_valid)]
    rows = []
    for name, frame, col in (('DaLiA_ECG', d, 'HR_ECG'), ('GalaxyPPG_PolarH10_ECG', g, 'HR_ECG_bpm')):
        med = frame.groupby('subject')[col].apply(lambda s: float(np.nanmedian(h03.num(s))))
        rows.append(dict(signal=name, n_participants=len(med), median=float(med.median()), min=float(med.min()),
                         max=float(med.max())))
    return pd.DataFrame(rows)


def k1():
    per = pd.DataFrame(k1_dalia() + k1_wesad() + k1_galaxy())
    rows = []
    for stream, d in per.groupby('stream', sort=False):
        g = d.g_corrected.to_numpy()
        rows.append(dict(stream=stream, scale=d.scale.iloc[0], n_participants=len(d), g_median=np.median(g),
                         g_min=g.min(), g_max=g.max(), n_outside_0p9_1p1=int(((g < .9) | (g > 1.1)).sum()),
                         precorrection_g_median=np.median(d.g_precorrection) if d.g_precorrection.notna().any()
                         else np.nan, raw_median_of_medians=np.median(d.raw_median), fs_nominal=d.fs_nominal.iloc[0],
                         fs_measured_min=d.fs_measured.min(), fs_measured_max=d.fs_measured.max()))
    summ = pd.DataFrame(rows)
    return summ, k1_hr(), bool((summ.n_outside_0p9_1p1 == 0).all())


# ---------------- K2 motion strata ----------------
def e1_groups(a, arm, score, tau, mask, ids):
    """per-participant E1 share (nan if absent) and rank-80% error groups within mask"""
    x = a[arm]
    acc = x['ready'] & np.isfinite(score) & (np.nan_to_num(score, nan=-np.inf) >= tau)
    base = a['valid'] & mask
    e1 = np.array([np.mean(acc[base & (a['sub'] == p)]) if np.any(base & (a['sub'] == p)) else np.nan for p in ids])
    try:
        sel, _ = alg.rank_keep(score, a['sub'], a['idx'], base, ~x['ready'], .8)
    except RuntimeError as e:  # fewer than 80% of the stratum's ECG-valid windows are ready: E2 undefined
        need('RANK_COVERAGE_UNREACHABLE' in str(e), str(e))
        return e1, [np.array([]) for _ in ids]
    return e1, [x['err'][sel & (a['sub'] == p)] for p in ids]


def score_groups(a, arm, score, mask, ids):
    x = a[arm]
    m = a['valid'] & mask & x['ready'] & np.isfinite(score)
    return [score[m & (a['sub'] == p)] for p in ids]


GRID = (np.arange(1000) + .5) / 1000


def qfun(groups, counts):
    use = [(g, c) for g, c in zip(groups, counts) if c > 0 and len(g)]
    v = np.concatenate([g for g, _ in use])
    w = np.concatenate([np.full(len(g), c / len(g)) for g, c in use])
    o = np.argsort(v, kind='stable')
    cum = np.cumsum(w[o]) / w.sum()
    return v[o][np.minimum(np.searchsorted(cum, GRID, side='left'), len(v) - 1)]


def w1(g1, c1, g2, c2):
    return float(np.mean(np.abs(qfun(g1, c1) - qfun(g2, c2))))


def k2(s, t, tau):
    ds, dt = h03.boot_draws()
    cs, ct = h04.counts(ds, 15), h04.counts(dt, 23)
    j = FEATS.index('A_RMS')
    cuts = wquant(s['X'][s['valid'], j], s['sub'][s['valid']], s['ids'], (.2, .4, .6, .8))
    edges = np.r_[-np.inf, cuts, np.inf]
    e4, gw = t['T_E4'], t['T_GW5']
    rows = []
    for b in range(5):
        lo_, hi_ = edges[b], edges[b + 1]
        ms = (s['X'][:, j] > lo_) & (s['X'][:, j] <= hi_)
        mt = (e4['X'][:, j] > lo_) & (e4['X'][:, j] <= hi_)
        for arm in h03.ARMS:
            res = {}
            for name, a, m, ids in (('S', s, ms, s['ids']), ('T_E4', e4, mt, e4['ids']), ('T_GW5', gw, mt, gw['ids'])):
                sc = a[arm]['score']
                res[name] = e1_groups(a, arm, sc, tau[arm], m, ids) + (score_groups(a, arm, sc, m, ids),)
            (es, gs, ss), (ee, ge, se), (eg, gg, sg) = res['S'], res['T_E4'], res['T_GW5']
            one_s, one_t = np.ones(15), np.ones(23)
            p = lambda g, c: h04.p90_counts(g, c)  # noqa: E731
            b_es, b_ee, b_eg = (np.nanmean(es[ds], 1), np.nanmean(ee[dt], 1), np.nanmean(eg[dt], 1))
            b_dev = np.nanmean((eg - ee)[dt], 1)
            pts = {
                'E1_S': (100 * np.nanmean(es), 100 * b_es), 'E1_T_E4': (100 * np.nanmean(ee), 100 * b_ee),
                'E1_T_GW5': (100 * np.nanmean(eg), 100 * b_eg),
                'E1_delta_cohort': (100 * (np.nanmean(ee) - np.nanmean(es)), 100 * (b_ee - b_es)),
                'E1_delta_device': (100 * np.nanmean(eg - ee), 100 * b_dev)}
            ps_ = np.array([p(gs, c) for c in cs])
            pe_ = np.array([p(ge, c) for c in ct])
            pg_ = np.array([p(gg, c) for c in ct])
            pts.update({'E2_S': (p(gs, one_s), ps_), 'E2_T_E4': (p(ge, one_t), pe_), 'E2_T_GW5': (p(gg, one_t), pg_),
                        'E2_delta_cohort': (p(ge, one_t) - p(gs, one_s), pe_ - ps_),
                        'E2_delta_device': (p(gg, one_t) - p(ge, one_t), pg_ - pe_),
                        'W1_cohort': (w1(ss, one_s, se, one_t), np.array([w1(ss, a, se, c) for a, c in zip(cs, ct)])),
                        'W1_device': (w1(se, one_t, sg, one_t), np.array([w1(se, c, sg, c) for c in ct]))})
            n = dict(S_participants=int(np.isfinite(es).sum()), T_participants=int(np.isfinite(ee).sum()),
                     S_windows=int((s['valid'] & ms).sum()), T_windows=int((e4['valid'] & mt).sum()))
            for q, (v, bt) in pts.items():
                lo, hi = ci(bt)
                rows.append(dict(stratum=b + 1, a_rms_low_g=lo_, a_rms_high_g=hi_, arm=arm, quantity=q, value=v,
                                 ci_low=lo, ci_high=hi, **n))
            print('K2_DONE stratum', b + 1, arm, flush=True)
    return pd.DataFrame(rows)


# ---------------- K3 retrained without a feature ----------------
def _source_arrays():
    src = h03.read(h03.CORR / 'T03/windows_dalia.csv')
    sub = src.subject.to_numpy(str)
    X = np.column_stack([h03.num(src[f]) for f in FEATS])
    valid = h03.flag(src.ecg_valid)
    missing = h03.flag(src.ppg_missing)
    err = h03.num(src.err_bpm)
    usable = valid & ~missing
    y = np.where(usable, np.nan_to_num(err) > 5, 0).astype(int)
    return sub, X, valid, missing, usable, y, err


def k3_variant(drop):
    """drop: feature name or 'NONE'. Returns OOF scores, tau, final model, chosen Cs."""
    sub, X, valid, missing, usable, y, _ = _source_arrays()
    cols = [i for i, f in enumerate(FEATS) if f != drop]
    Xv = X[:, cols]
    oof = np.full(len(sub), np.nan)
    cs = []
    for sid in h03.SRC_IDS:
        tr, te = usable & (sub != sid), usable & (sub == sid)
        c, _ = alg.inner_loso_c(Xv[tr], y[tr], sub[tr], alg.C_GRID)
        model = alg.fit_model(Xv[tr], y[tr], c)
        oof[te] = alg.score_model(model, Xv[te])
        cs.append(c)
    tau, _ = alg.score_threshold(oof, sub, valid, missing)
    c_final, _ = alg.inner_loso_c(Xv[usable], y[usable], sub[usable], alg.C_GRID)
    final = alg.fit_model(Xv[usable], y[usable], c_final)
    print('K3_VARIANT_DONE', drop, flush=True)
    return drop, oof, tau, final, cols, cs, c_final


def k3_fit_all(drops):
    with ProcessPoolExecutor(max_workers=min(11, len(drops))) as ex:
        return {r[0]: r[1:] for r in ex.map(k3_variant, drops)}


def k3_gate(s, t, fits):
    oof, tau, final, cols, _, _ = fits['NONE']
    sub, X, valid, missing, usable, y, err = _source_arrays()
    gap = float(np.max(np.abs(oof[usable] - s['WELCH']['score'][usable])))
    stored_tau = json.loads((h03.CORR / 'T03/thresholds.json').read_text())['COMBINED']['tau']
    gap_tau = abs(tau - stored_tau)
    gap_t = max(float(np.nanmax(np.abs(alg.score_model(final, t[n]['X'][:, cols]) - t[n]['WELCH']['score'])))
                for n in ('T_E4', 'T_GW5'))
    worst = max(gap, gap_tau, gap_t)
    need(worst <= 1e-8, f'K3_REPRODUCTION_FAIL oof={gap} tau={gap_tau} target={gap_t}')
    return worst


def e2_groups(a, arm, score, ids):
    x = a[arm]
    sel, _ = alg.rank_keep(score, a['sub'], a['idx'], a['valid'], ~x['ready'], .8)
    return [x['err'][sel & (a['sub'] == p)] for p in ids]


def k3_table(s, t, fits):
    ds, dt = h03.boot_draws()
    cs, ct = h04.counts(ds, 15), h04.counts(dt, 23)
    sub, X, valid, missing, usable, y, err = _source_arrays()
    good = (err[usable] <= 5).astype(int)
    auc_acc = roc_auc_score(good, -X[usable, FEATS.index('A_RMS')])
    rows = []
    for drop, (oof, tau, final, cols, c_folds, c_final) in fits.items():
        auc = roc_auc_score(good, oof[usable])
        vec, grp = {}, {}
        vec['S'] = h03.e1_vector(s, 'WELCH', oof, tau)[0]
        grp['S'] = e2_groups(s, 'WELCH', oof, s['ids'])
        for n in ('T_E4', 'T_GW5'):
            sc = alg.score_model(final, t[n]['X'][:, cols])
            vec[n] = h03.e1_vector(t[n], 'WELCH', sc, tau)[0]
            grp[n] = e2_groups(t[n], 'WELCH', sc, t[n]['ids'])
        one_s, one_t = np.ones(15), np.ones(23)
        e2 = {'S': (h04.p90_counts(grp['S'], one_s), np.array([h04.p90_counts(grp['S'], c) for c in cs]))}
        for n in ('T_E4', 'T_GW5'):
            e2[n] = (h04.p90_counts(grp[n], one_t), np.array([h04.p90_counts(grp[n], c) for c in ct]))
        e1 = {'S': (100 * vec['S'].mean(), 100 * vec['S'][ds].mean(1))}
        for n in ('T_E4', 'T_GW5'):
            e1[n] = (100 * vec[n].mean(), 100 * vec[n][dt].mean(1))
        q = {'E1_S': e1['S'], 'E1_T_E4': e1['T_E4'], 'E1_T_GW5': e1['T_GW5'],
             'E1_delta_cohort': (e1['T_E4'][0] - e1['S'][0], e1['T_E4'][1] - e1['S'][1]),
             'E1_delta_device': (100 * (vec['T_GW5'] - vec['T_E4']).mean(), 100 * (vec['T_GW5'] - vec['T_E4'])[dt].mean(1)),
             'E2_S': e2['S'], 'E2_T_E4': e2['T_E4'], 'E2_T_GW5': e2['T_GW5'],
             'E2_delta_cohort': (e2['T_E4'][0] - e2['S'][0], e2['T_E4'][1] - e2['S'][1]),
             'E2_delta_device': (e2['T_GW5'][0] - e2['T_E4'][0], e2['T_GW5'][1] - e2['T_E4'][1])}
        for name, (v, bt) in q.items():
            lo, hi = ci(bt)
            rows.append(dict(dropped=drop, source_oof_auroc=auc, acc_only_auroc=auc_acc, tau=tau, C_final=c_final,
                             C_folds=' '.join(str(c) for c in c_folds), quantity=name, value=v, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


# ---------------- K4 person-level risk rule ----------------
def k4_splits(ids):
    rng = np.random.default_rng(SPLIT_SEED)
    out = {}
    for k in KS4:
        out[k] = []
        for _ in range(N_SPLIT):
            cal = sorted(rng.choice(len(ids), size=k, replace=False))
            c = [ids[i] for i in cal]
            out[k].append((c, [p for p in ids if p not in c]))
    return out


def risk_matrix(a, arm, score, people, cand):
    """per participant x candidate: share of accepted ECG-valid windows with error > 5 (nan if none accepted)"""
    x = a[arm]
    r = np.full((len(people), len(cand)), np.nan)
    for i, p in enumerate(people):
        rows = a['rows'][p]
        m = rows[a['valid'][rows] & x['ready'][rows] & np.isfinite(score[rows])]
        sv = score[m]
        bad = x['err'][m] > 5
        o = np.argsort(sv, kind='stable')
        sv, bad = sv[o], bad[o]
        cb = np.r_[np.cumsum(bad[::-1])[::-1], 0]  # bad among indices >= j
        j = np.searchsorted(sv, cand, side='left')
        n_acc = len(sv) - j
        with np.errstate(invalid='ignore', divide='ignore'):
            r[i] = np.where(n_acc > 0, cb[j] / n_acc, np.nan)
    return r


def candidates(a, arm, score, people):
    x = a[arm]
    v = []
    for p in people:
        rows = a['rows'][p]
        m = rows[a['valid'][rows] & x['ready'][rows] & np.isfinite(score[rows])]
        v.append(score[m])
    v = np.concatenate(v)
    return np.quantile(v, np.linspace(0, 1, N_CAND)) if len(v) else None


def plugin_rule(r, cand):
    defined = np.isfinite(r)
    n = defined.sum(0)
    risk = np.where(n > 0, np.nansum(r, 0) / np.maximum(n, 1), np.nan)
    ok = np.flatnonzero((n > 0) & (risk <= .10))
    return float(cand[ok[0]]) if len(ok) else None


def ucb_rule(r, cand, rng):
    k = r.shape[0]
    draws = rng.integers(0, k, (N_RES, k))
    c = np.stack([(draws == j).sum(1) for j in range(k)], 1).astype(float)
    defined = np.isfinite(r).astype(float)
    num_ = c @ np.nan_to_num(r)
    den = c @ defined
    with np.errstate(invalid='ignore', divide='ignore'):
        risk = np.where(den > 0, num_ / den, np.inf)
    q90 = np.quantile(risk, .9, axis=0)
    ok = np.flatnonzero(q90 <= .10)
    return float(cand[ok[0]]) if len(ok) else None


def k4(t, tau):
    plan = k4_splits(t['T_E4']['ids'])
    rng = np.random.default_rng(RES_SEED)
    rows = []
    for name, _ in h03.DEVICES:
        a = t[name]
        a['rows'] = {p: np.flatnonzero(a['sub'] == p) for p in a['ids']}
        for arm in h03.ARMS:
            score = a[arm]['score']
            for k in KS4:
                res = {'frozen': [], 'plugin_risk': [], 'person_ucb_risk': []}
                for cal, ev in plan[k]:
                    res['frozen'].append(h03.outcomes(a, arm, score, tau[arm], ev))
                    cand = candidates(a, arm, score, cal)
                    if cand is None:
                        continue
                    r = risk_matrix(a, arm, score, cal, cand)
                    for method, thr in (('plugin_risk', plugin_rule(r, cand)), ('person_ucb_risk', ucb_rule(r, cand, rng))):
                        if thr is not None:
                            res[method].append(dict(h03.outcomes(a, arm, score, thr, ev), threshold=thr))
                for method, lst in res.items():
                    frame = pd.DataFrame(lst)
                    exceed = float(np.mean(frame.risk_gt5.to_numpy(float) > 10)) if len(frame) else np.nan
                    for col in frame.columns:
                        v = frame[col].to_numpy(float)
                        v = v[np.isfinite(v)]
                        q = np.quantile(v, [.5, .025, .975]) if len(v) else [np.nan] * 3
                        rows.append(dict(device=name, arm=arm, k=k, method=method, outcome=col, median=q[0], p2_5=q[1],
                                         p97_5=q[2], n_splits_defined=len(v), exceedance_share=exceed))
                print('K4_DONE', name, arm, k, flush=True)
    return pd.DataFrame(rows)


# ---------------- self-test ----------------
def selftest():
    # risk matrix and rules on a toy case: low scores bad
    a = dict(sub=np.array(['a'] * 10 + ['b'] * 10), valid=np.ones(20, bool), ids=['a', 'b'])
    a['rows'] = {p: np.flatnonzero(a['sub'] == p) for p in a['ids']}
    score = np.tile(np.arange(1, 11) / 11, 2)
    err = np.tile(np.r_[np.full(5, 9.0), np.zeros(5)], 2)
    a['WELCH'] = dict(ready=np.ones(20, bool), err=err, score=score)
    cand = np.arange(1, 11) / 11
    r = risk_matrix(a, 'WELCH', score, ['a', 'b'], cand)
    need(np.allclose(r[0], [.5, 4 / 9, 3 / 8, 2 / 7, 1 / 6, 0, 0, 0, 0, 0]), 'TEST_RISKMAT')
    need(abs(plugin_rule(r, cand) - 6 / 11) < 1e-12, 'TEST_PLUGIN')
    need(abs(plugin_rule(r, cand) - h04.labelled_risk(a, 'WELCH', score, ['a', 'b'])) < 1e-12, 'TEST_PLUGIN_EQ_J1B')
    need(abs(ucb_rule(r, cand, np.random.default_rng(0)) - 6 / 11) < 1e-12, 'TEST_UCB_IDENTICAL_PEOPLE')
    # wasserstein: shift by 1 gives 1
    g = [np.linspace(0, 1, 1001)]
    need(abs(w1(g, [1], [g[0] + 1], [1]) - 1) < 1e-9, 'TEST_W1')
    need(abs(wquant(np.arange(100.0), np.zeros(100), [0.0], (.5,))[0] - 49) < 1e-9, 'TEST_WQUANT')
    need(abs(np.median(mag(np.array([[0.6, 0.8, 0.0]]))) - 1) < 1e-12, 'TEST_MAG')


def write(name, frame):
    p = OUT / name
    need(not p.exists(), 'OUTPUT_EXISTS ' + name)
    p.write_bytes(frame.to_csv(index=False, na_rep=NA, float_format='%.10g', lineterminator='\n').encode())
    print('WROTE', name, sha(p), flush=True)


def main(mode):
    need(mode in ('check', 'run'), 'MODE')
    need(sha(ADDENDUM) == ADDENDUM_SHA, 'ADDENDUM_HASH_CHANGED')
    selftest()
    print('SELFTEST_PASS', flush=True)
    s, t, tau = h03.load()
    print('G1_PASS worst gap', h03.gate_g1(s, t, tau), flush=True)
    g2 = {arm: h03.fold_models(s, arm)[1] for arm in h03.ARMS}
    need(max(g2.values()) <= 1e-8, 'G2_FAIL')
    print('G2_PASS', g2, flush=True)
    drops = ['NONE'] + (FEATS if mode == 'run' else [])
    fits = k3_fit_all(drops)
    g3 = k3_gate(s, t, fits)
    print('K3_GATE_PASS', g3, flush=True)
    if mode == 'check':
        return
    need(not OUT.exists(), 'OUTPUT_FOLDER_EXISTS')
    OUT.mkdir(parents=True)
    summ, hr, k1_pass = k1()
    write('k1_unit_audit.csv', summ)
    write('k1_resting_ecg_hr.csv', hr)
    print('K1_PASS_RULE', k1_pass, flush=True)
    write('k3_retrained_without_feature.csv', k3_table(s, t, fits))
    write('k2_motion_strata.csv', k2(s, t, tau))
    write('k4_person_risk_rule.csv', k4(t, tau))
    inputs = [ADDENDUM, pathlib.Path(__file__).resolve(), ROOT / 'src/h03/run_h03.py', ROOT / 'src/h04/run_h04.py',
              h03.CORR / 'T03/windows_dalia.csv', h03.CORR / 'T03B/cnn_oof.csv', h03.CORR / 'T04/windows_galaxy.csv',
              h03.CORR / 'T03/model_final.json', h03.CORR / 'T03/thresholds.json']
    info = dict(status='COMPLETE', gate_G2=g2, gate_K3_reproduction=g3, k1_pass_rule=k1_pass, tau=tau,
                inputs={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
                outputs={p.name: sha(p) for p in sorted(OUT.glob('*.csv'))})
    (OUT / 'run_info.json').write_bytes((json.dumps(info, indent=1) + '\n').encode())
    print('H05_COMPLETE')


if __name__ == '__main__':
    main(sys.argv[1])
