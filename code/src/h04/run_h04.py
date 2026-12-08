"""H04 (Addendum J): labelled thresholds, finer activity matching, BCa intervals, feature neutralisation.

`check` runs the self-test and gates G1/G2 of Addendum I and writes nothing.
`run` repeats them and writes aggregate tables under outputs/H04 (never overwrites).
"""
import hashlib
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.dont_write_bytecode = True
ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('run_h03', ROOT / 'src/h03/run_h03.py')
h03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h03)
alg = h03.alg

ADDENDUM = ROOT / 'plan/14_Addendum_J_review_round8.md'
ADDENDUM_SHA = 'a9fe4cd1baf65ced1d98f5b4d1ba6848ae90b6d550ee5c70e18ca7eeae2f96c2'
H03_SHA = None  # recorded, not enforced (H03 code is read-only and already run)
OUT = ROOT / 'outputs/H04'
NA = 'NOT_AVAILABLE'
ALPHA, NEST_SEED, N_NEST = 0.10, 20261207, 2000
SEATED_GALAXY = {'baseline', 'adaptation', 'meditation-1', 'meditation-2', *(f'rest-{i}' for i in range(1, 6))}
need = h03.need


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


# ---------------- J1 thresholds ----------------
def _cal_values(a, arm, score, people, valid_only):
    x = a[arm]
    vals, w = [], []
    for p in people:
        i = a['rows'][p]
        if valid_only:
            i = i[a['valid'][i]]
        z = np.where(x['ready'][i] & np.isfinite(score[i]), score[i], -np.inf)
        vals.append(z)
        w.append(np.full(len(i), 1 / (len(people) * len(i))))
    return np.concatenate(vals), np.concatenate(w)


def labelled_coverage(a, arm, score, people):
    v, w = _cal_values(a, arm, score, people, True)
    order = np.argsort(-v, kind='stable')
    k = int(np.searchsorted(np.cumsum(w[order]), .8 - 1e-12, side='left'))
    t = v[order][min(k, len(v) - 1)]
    return float(t) if np.isfinite(t) else None


def labelled_risk(a, arm, score, people, alpha=ALPHA):
    x = a[arm]
    per, cands = [], []
    for p in people:
        i = a['rows'][p]
        m = i[a['valid'][i] & x['ready'][i] & np.isfinite(score[i])]
        s = np.sort(score[m])
        bad = np.sort(score[m][x['err'][m] > 5])
        per.append((s, bad))
        cands.append(score[m])
    c = np.unique(np.concatenate(cands)) if cands else np.array([])
    if not len(c):
        return None
    n_acc = np.array([len(s) - np.searchsorted(s, c, side='left') for s, _ in per])
    n_bad = np.array([len(b) - np.searchsorted(b, c, side='left') for _, b in per])
    with np.errstate(invalid='ignore', divide='ignore'):
        share = np.where(n_acc > 0, n_bad / np.maximum(n_acc, 1), np.nan)
    any_acc = (n_acc > 0).any(axis=0)
    risk = np.where(any_acc, np.nanmean(np.where(n_acc > 0, share, np.nan), axis=0) if True else 0, np.inf)
    ok = any_acc & (risk <= alpha + 1e-12)
    if not ok.any():
        return None
    return float(c[np.flatnonzero(ok)[0]])  # c ascending: first ok = lowest threshold


# ---------------- generic weighted P90 with draw counts ----------------
def p90_counts(groups, counts):
    """groups: list of per-participant error arrays (aligned with counts); participants with count 0 or no errors drop."""
    use = [(g, c) for g, c in zip(groups, counts) if c > 0 and len(g)]
    if not use:
        return np.nan
    v = np.concatenate([g for g, _ in use])
    w = np.concatenate([np.full(len(g), c / len(g)) for g, c in use])
    w = w / w.sum()
    order = np.argsort(v, kind='stable')
    cum = np.cumsum(w[order])
    return float(v[order][min(np.searchsorted(cum, .9, side='left'), len(v) - 1)])


def per_person(a, arm, score, tau, people):
    """per-participant E1 share, accepted-window errors and risk>5 for the listed participants"""
    x = a[arm]
    acc = x['ready'] & np.isfinite(score) & (np.nan_to_num(score, nan=-np.inf) >= tau)
    out = {}
    for p in set(people):
        i = a['rows'][p]
        v = a['valid'][i]
        e = x['err'][i][acc[i] & v]
        out[p] = (acc[i][v].mean(), e, np.mean(e > 5) if len(e) else np.nan)
    return out


def summarize_people(stats, people):
    e1 = 100 * np.mean([stats[p][0] for p in people])
    groups = [stats[p][1] for p in people]
    p90 = h03.alg_p90([g for g in groups if len(g)]) if any(len(g) for g in groups) else np.nan
    r = [stats[p][2] for p in people if np.isfinite(stats[p][2])]
    return e1, p90, 100 * np.mean(r) if r else np.nan


def j1(t, tau):
    plan = h03.splits(t['T_E4']['ids'])
    rows, nested = [], []
    for name, _dev in h03.DEVICES:
        a = t[name]
        a['rows'] = {p: np.flatnonzero(a['sub'] == p) for p in a['ids']}
        for arm in h03.ARMS:
            score = a[arm]['score']
            keep4 = []
            for k in h03.KS:
                res = {'labelled_coverage': [], 'labelled_risk': []}
                for cal, ev in plan[k]:
                    th = {'frozen': tau[arm], 'reanchor_label_free': h03.reanchor(a, arm, score, cal),
                          'labelled_coverage': labelled_coverage(a, arm, score, cal),
                          'labelled_risk': labelled_risk(a, arm, score, cal)}
                    for m in ('labelled_coverage', 'labelled_risk'):
                        if th[m] is not None:
                            res[m].append(dict(h03.outcomes(a, arm, score, th[m], ev), threshold=th[m]))
                    if k == 4:
                        keep4.append((th, ev))
                for method, lst in res.items():
                    frame = pd.DataFrame(lst)
                    for col in frame.columns:
                        v = frame[col].to_numpy(float)
                        v = v[np.isfinite(v)]
                        q = np.quantile(v, [.5, .025, .975]) if len(v) else [np.nan] * 3
                        rows.append(dict(device=name, arm=arm, k=k, method=method, outcome=col, median=q[0], p2_5=q[1],
                                         p97_5=q[2], n_splits_defined=len(v)))
            nested.extend(j1c(a, arm, score, keep4, name))
            print('J1_DONE', name, arm, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(nested)


def j1c(a, arm, score, keep4, name):
    methods = ('frozen', 'reanchor_label_free', 'labelled_coverage', 'labelled_risk')
    usable = [(th, ev) for th, ev in keep4 if all(th[m] is not None for m in methods)]
    rng = np.random.default_rng(NEST_SEED)
    cache = {}
    draws = {m: [] for m in methods}
    for _ in range(N_NEST):
        j = int(rng.integers(len(usable)))
        th, ev = usable[j]
        pick = [ev[i] for i in rng.integers(0, len(ev), len(ev))]
        for m in methods:
            key = (j, m)
            if key not in cache:
                cache[key] = per_person(a, arm, score, th[m], ev)
            draws[m].append(summarize_people(cache[key], pick))
    rows = []
    base = np.array(draws['frozen'])
    for m in methods:
        d = np.array(draws[m])
        for i, out in enumerate(('E1', 'p90_at_tau', 'risk_gt5')):
            lo, hi = np.nanquantile(d[:, i], [.025, .975])
            row = dict(device=name, arm=arm, k=4, method=m, outcome=out, ci_low=lo, ci_high=hi,
                       n_splits_used=len(usable), n_draws=N_NEST)
            if m != 'frozen':
                dlo, dhi = np.nanquantile(d[:, i] - base[:, i], [.025, .975])
                row.update(diff_vs_frozen_ci_low=dlo, diff_vs_frozen_ci_high=dhi)
            rows.append(row)
    return rows


# ---------------- J2 finer activity matching ----------------
def subset_vectors(a, arm, tau, mask, ids):
    x = a[arm]
    score = x['score']
    acc = x['ready'] & np.isfinite(score) & (np.nan_to_num(score, nan=-np.inf) >= tau)
    base = a['valid'] & mask
    e1 = np.array([np.mean(acc[base & (a['sub'] == p)]) if np.any(base & (a['sub'] == p)) else np.nan for p in ids])
    present = np.isfinite(e1)
    sel, _ = alg.rank_keep(score, a['sub'], a['idx'], base, ~x['ready'], .8)
    groups = [x['err'][sel & (a['sub'] == p)] for p in ids]
    return e1, groups, present


def j2(s, t, tau):
    ds, dt = h03.boot_draws()
    q25 = h03.wstats(s['X'][s['valid'], h03.FEATS.index('A_RMS')], s['sub'][s['valid']], s['ids'])[2][0]
    e4 = t['T_E4']
    subsets = {
        'seated_rest': (np.isin(h03.num(pd.Series(s['activity'])), [1]),
                        np.isin(e4['activity'], list(SEATED_GALAXY))),
        'low_motion': (s['X'][:, h03.FEATS.index('A_RMS')] <= q25, e4['X'][:, h03.FEATS.index('A_RMS')] <= q25),
    }
    rows = []
    for name, (ms, mt) in subsets.items():
        for arm in h03.ARMS:
            es, gs, ps = subset_vectors(s, arm, tau[arm], ms, s['ids'])
            et, gt, pt = subset_vectors(e4, arm, tau[arm], mt, e4['ids'])
            n = dict(S_participants=int(ps.sum()), T_E4_participants=int(pt.sum()),
                     S_windows=int((s['valid'] & ms).sum()), T_E4_windows=int((e4['valid'] & mt).sum()))
            b_es = np.nanmean(es[ds], 1) * 100
            b_et = np.nanmean(et[dt], 1) * 100
            cs, ct = counts(ds, len(s['ids'])), counts(dt, len(e4['ids']))
            p_s = np.array([p90_counts(gs, c) for c in cs])
            p_t = np.array([p90_counts(gt, c) for c in ct])
            pts = {'E1_S': (100 * np.nanmean(es), b_es), 'E1_T_E4': (100 * np.nanmean(et), b_et),
                   'E1_delta_cohort': (100 * (np.nanmean(et) - np.nanmean(es)), b_et - b_es),
                   'E2_S': (p90_counts(gs, np.ones(len(gs))), p_s), 'E2_T_E4': (p90_counts(gt, np.ones(len(gt))), p_t)}
            pts['E2_delta_cohort'] = (pts['E2_T_E4'][0] - pts['E2_S'][0], p_t - p_s)
            for q, (v, b) in pts.items():
                lo, hi = np.nanquantile(b, [.025, .975])
                rows.append(dict(subset=name, arm=arm, quantity=q, value=v, ci_low=lo, ci_high=hi, a_rms_q25_g=q25, **n))
    return pd.DataFrame(rows)


def counts(draws, n):
    return np.stack([(draws == j).sum(1) for j in range(n)], 1)


# ---------------- J3 BCa ----------------
def bca(theta, boot, jack, level=.95):
    boot = boot[np.isfinite(boot)]
    z0 = norm.ppf(np.clip(np.mean(boot < theta) + 0.5 * np.mean(boot == theta), 1e-10, 1 - 1e-10))
    d = np.mean(jack) - jack
    a = np.sum(d ** 3) / (6 * np.sum(d ** 2) ** 1.5) if np.sum(d ** 2) > 0 else 0.0
    out = []
    for q in ((1 - level) / 2, 1 - (1 - level) / 2):
        z = norm.ppf(q)
        out.append(float(np.quantile(boot, norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))))))
    return out, float(z0), float(a)


def j3(s, t, tau):
    arm = 'WELCH'
    ds, dt = h03.boot_draws()
    cs, ct = counts(ds, 15), counts(dt, 23)
    vec, grp = {}, {}
    for name, a in (('S', s), ('T_E4', t['T_E4']), ('T_GW5', t['T_GW5'])):
        vec[name] = 100 * h03.e1_vector(a, arm, a[arm]['score'], tau[arm])[0]
        x = a[arm]
        sel, _ = alg.rank_keep(x['score'], a['sub'], a['idx'], a['valid'], ~x['ready'], .8)
        grp[name] = [x['err'][sel & (a['sub'] == p)] for p in a['ids']]

    def stat(q, ws, wt):
        e1 = {'S': np.sum(vec['S'] * ws) / ws.sum(), 'T_E4': np.sum(vec['T_E4'] * wt) / wt.sum(),
              'T_GW5': np.sum(vec['T_GW5'] * wt) / wt.sum()}
        e2 = {'S': p90_counts(grp['S'], ws), 'T_E4': p90_counts(grp['T_E4'], wt), 'T_GW5': p90_counts(grp['T_GW5'], wt)}
        out = {}
        for ep, d in (('E1', e1), ('E2', e2)):
            out[ep + '_S'], out[ep + '_T_E4'], out[ep + '_T_GW5'] = d['S'], d['T_E4'], d['T_GW5']
            out[ep + '_delta_cohort'] = d['T_E4'] - d['S']
            out[ep + '_delta_device'] = d['T_GW5'] - d['T_E4']
            out[ep + '_delta_total'] = d['T_GW5'] - d['S']
        return out[q]

    qs = [f'{e}_{q}' for e in ('E1', 'E2') for q in ('S', 'T_E4', 'T_GW5', 'delta_cohort', 'delta_device', 'delta_total')]
    one_s, one_t = np.ones(15), np.ones(23)
    rows = []
    for q in qs:
        theta = stat(q, one_s, one_t)
        boot = np.array([stat(q, cs[b], ct[b]) for b in range(len(cs))])
        jack = []
        uses_s = q.endswith('_S') or 'cohort' in q or 'total' in q
        uses_t = not q.endswith('_S')
        if uses_s:
            for j in range(15):
                w = one_s.copy(); w[j] = 0
                jack.append(stat(q, w, one_t))
        if uses_t:
            for j in range(23):
                w = one_t.copy(); w[j] = 0
                jack.append(stat(q, one_s, w))
        (lo, hi), z0, acc = bca(theta, boot, np.array(jack))
        plo, phi = np.quantile(boot[np.isfinite(boot)], [.025, .975])
        rows.append(dict(arm=arm, quantity=q, value=theta, percentile_low=plo, percentile_high=phi, bca_low=lo,
                         bca_high=hi, z0=z0, acceleration=acc))
    return pd.DataFrame(rows)


# ---------------- J4 feature neutralisation ----------------
def final_specs():
    m03 = json.loads((h03.CORR / 'T03/model_final.json').read_text())
    mc = json.loads((h03.CORR / 'T03B/models_cnn_arm.json').read_text())['cnn_combined']
    return dict(WELCH=(m03['impute_medians'], m03['scaler_mean'], m03['scaler_scale'], m03['coefficients'][0],
                       m03['intercept'][0], m03['classes']),
                CNN=(mc['transform']['imputation_medians'], mc['transform']['scaler_mean'],
                     mc['transform']['scaler_scale'], mc['coef'][0], mc['intercept'][0], mc['classes']))


def p_good(X, spec, replace=None):
    imp, mean, scale, coef, icpt, classes = (np.array(v, float) if i < 4 else v for i, v in enumerate(spec))
    need(list(classes) == [0, 1], 'CLASS_ORDER')
    Z = np.where(np.isfinite(X), X, imp)
    if replace is not None:
        Z = Z.copy(); Z[:, replace] = imp[replace]
    logit_bad = icpt + ((Z - mean) / scale) @ coef
    return 1 / (1 + np.exp(logit_bad))


def j4(t, tau):
    rows, gap = [], 0.0
    for arm, spec in final_specs().items():
        base = {}
        for name, _ in h03.DEVICES:
            a = t[name]
            sc = p_good(a['X'], spec)
            stored = a[arm]['score']
            f = np.isfinite(stored)
            gap = max(gap, float(np.max(np.abs(sc[f] - stored[f]))))
            base[name] = (100 * h03.e1_vector(a, arm, sc, tau[arm])[0].mean(), h03.e2_point(a, arm, sc))
        for j, feat in enumerate(['NONE'] + h03.FEATS):
            res = {}
            for name, _ in h03.DEVICES:
                a = t[name]
                sc = p_good(a['X'], spec, None if feat == 'NONE' else j - 1)
                res[name] = (100 * h03.e1_vector(a, arm, sc, tau[arm])[0].mean(), h03.e2_point(a, arm, sc))
            for i, ep in enumerate(('E1', 'E2')):
                e4, gw = res['T_E4'][i], res['T_GW5'][i]
                rows.append(dict(arm=arm, neutralised=feat, endpoint=ep, T_E4=e4, T_GW5=gw, delta_device=gw - e4,
                                 change_T_E4=e4 - base['T_E4'][i], change_T_GW5=gw - base['T_GW5'][i],
                                 change_delta_device=(gw - e4) - (base['T_GW5'][i] - base['T_E4'][i])))
    need(gap <= 1e-8, f'J4_SCORE_REPRODUCTION {gap}')
    return pd.DataFrame(rows), gap


# ---------------- self-test ----------------
def selftest():
    a = dict(sub=np.array(['a'] * 10 + ['b'] * 10), valid=np.ones(20, bool), ids=['a', 'b'])
    a['rows'] = {p: np.flatnonzero(a['sub'] == p) for p in a['ids']}
    score = np.tile(np.arange(1, 11) / 11, 2)
    err = np.tile(np.r_[np.full(5, 9.0), np.zeros(5)], 2)  # low scores bad
    a['WELCH'] = dict(ready=np.ones(20, bool), err=err, score=score)
    need(abs(labelled_coverage(a, 'WELCH', score, ['a', 'b']) - 3 / 11) < 1e-12, 'TEST_LABCOV')
    # risk <= 0.10: accepting score >= 6/11 gives 0 bad; >= 5/11 gives 1/6 bad -> lowest ok is 6/11
    need(abs(labelled_risk(a, 'WELCH', score, ['a', 'b']) - 6 / 11) < 1e-12, 'TEST_LABRISK')
    need(labelled_risk(dict(a, WELCH=dict(a['WELCH'], err=np.full(20, 9.0))), 'WELCH', score, ['a']) is None,
         'TEST_LABRISK_UNDEFINED')
    need(p90_counts([np.array([1.0, 2, 3, 4]), np.array([50.0])], [1, 1]) ==
         alg.weighted_quantile(np.array([1.0, 2, 3, 4, 50]), np.array(['a'] * 4 + ['b']), .9), 'TEST_P90C')
    rng = np.random.default_rng(1)
    x = rng.normal(size=4000)
    boot = np.array([rng.choice(x, len(x)).mean() for _ in range(2000)])
    jack = np.array([(x.sum() - v) / (len(x) - 1) for v in x])
    (lo, hi), _, acc = bca(x.mean(), boot, jack)
    plo, phi = np.quantile(boot, [.025, .975])
    need(abs(acc) < .01 and abs(lo - plo) < .01 and abs(hi - phi) < .01, 'TEST_BCA')


def main(mode):
    need(mode in ('check', 'run'), 'MODE')
    need(sha(ADDENDUM) == ADDENDUM_SHA, 'ADDENDUM_HASH_CHANGED')
    selftest()
    print('SELFTEST_PASS', flush=True)
    s, t, tau = h03.load()
    src = pd.read_csv(h03.CORR / 'T03/windows_dalia.csv', usecols=['activity'], low_memory=False)
    s['activity'] = src.activity.to_numpy()
    gal = pd.read_csv(h03.CORR / 'T04/windows_galaxy.csv', usecols=['device', 'activity'], low_memory=False)
    t['T_E4']['activity'] = gal[gal.device == 'e4'].activity.astype(str).to_numpy()
    print('G1_PASS worst gap', h03.gate_g1(s, t, tau), flush=True)
    g2 = {}
    for arm in h03.ARMS:
        g2[arm] = h03.fold_models(s, arm)[1]
        need(g2[arm] <= 1e-8, f'G2_FAIL {arm}')
    print('G2_PASS', g2, flush=True)
    if mode == 'check':
        return
    need(not OUT.exists(), 'OUTPUT_FOLDER_EXISTS')
    OUT.mkdir(parents=True)
    j4tab, gap4 = j4(t, tau)
    write('j4_feature_neutralisation.csv', j4tab)
    write('j3_bca.csv', j3(s, t, tau))
    write('j2_activity_matching.csv', j2(s, t, tau))
    j1tab, j1nest = j1(t, tau)
    write('j1_labelled_thresholds.csv', j1tab)
    write('j1c_nested_k4.csv', j1nest)
    inputs = [ADDENDUM, pathlib.Path(__file__).resolve(), ROOT / 'src/h03/run_h03.py',
              h03.CORR / 'T03/windows_dalia.csv', h03.CORR / 'T03B/cnn_oof.csv', h03.CORR / 'T04/windows_galaxy.csv',
              h03.CORR / 'T03/model_final.json', h03.CORR / 'T03B/models_cnn_arm.json']
    info = dict(status='COMPLETE', gate_G2=g2, j4_score_reproduction_gap=gap4, tau=tau,
                inputs={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
                outputs={p.name: sha(p) for p in sorted(OUT.glob('*.csv'))})
    (OUT / 'run_info.json').write_bytes((json.dumps(info, indent=1) + '\n').encode())
    print('H04_COMPLETE')


def write(name, frame):
    p = OUT / name
    need(not p.exists(), 'OUTPUT_EXISTS ' + name)
    p.write_bytes(frame.to_csv(index=False, na_rep=NA, float_format='%.10g', lineterminator='\n').encode())
    print('WROTE', name, sha(p), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
