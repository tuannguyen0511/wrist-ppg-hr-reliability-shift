"""H03 (Addendum I): threshold repair, fold models on the target, feature shift.

`check` runs a synthetic self-test and gates G1 and G2 and writes nothing.
`run` repeats them and writes aggregate tables under outputs/H03 (never overwrites).
"""
import hashlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.dont_write_bytecode = True
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src/t03'))
sys.path.insert(0, str(ROOT / 'src/t03b'))
import algorithms as alg  # noqa: E402
from modeling import TrainOnlyTransform, logistic_fit, p_good  # noqa: E402

ADDENDUM = ROOT / 'plan/13_Addendum_I_repair_folds_features.md'
ADDENDUM_SHA = '1226c9900284697c3463392a852eaf90e293fe329b0128ff06aef2b447a8d9b9'
CORR = ROOT / 'outputs/H01/corr_root/outputs'
OUT = ROOT / 'outputs/H03'
NA = 'NOT_AVAILABLE'
FEATS = list(alg.FEATURES)
ARMS = ('WELCH', 'CNN')
DEVICES = (('T_E4', 'e4'), ('T_GW5', 'galaxy'))
SRC_IDS = [f'S{i}' for i in range(1, 16)]
STAT_DALIA = {1, 5, 8}  # sitting, driving, working (X01_HF1)
STAT_GALAXY = {'baseline', 'adaptation', 'meditation-1', 'meditation-2', 'keyboard-typing', 'mobile-typing',
               'screen-reading', 'standing', 'tsst-prep', 'tsst-speech', 'ssst-prep', 'ssst-sing',
               *(f'rest-{i}' for i in range(1, 6))}
B, BOOT_SEED, SPLIT_SEED, N_SPLIT, KS = 2000, 20261120, 20261205, 500, (1, 2, 4, 8)


def need(ok, why):
    if not ok:
        raise SystemExit('H03_STOP: ' + why)


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def num(series):
    return pd.to_numeric(series, errors='coerce').to_numpy(float)


def flag(series):
    t = series.astype(str).str.upper()
    need(set(t) <= {'YES', 'NO', 'TRUE', 'FALSE'}, 'FLAG_VALUES ' + str(series.name))
    return t.isin(['YES', 'TRUE']).to_numpy()


def read(p):
    return pd.read_csv(p, low_memory=False)


# ---------------- loading ----------------
def load():
    src = read(CORR / 'T03/windows_dalia.csv')
    cnn = read(CORR / 'T03B/cnn_oof.csv')
    gal = read(CORR / 'T04/windows_galaxy.csv')
    need(np.array_equal(src.subject.to_numpy(str), cnn.subject.to_numpy(str)), 'CNN_ORDER')
    sub = src.subject.to_numpy(str)
    valid = flag(src.ecg_valid)
    s = dict(sub=sub, valid=valid, X=np.column_stack([num(src[f]) for f in FEATS]), idx=num(src.window_i),
             stationary=np.isin(num(src.activity).astype(int), list(STAT_DALIA)), ids=SRC_IDS)
    mos = read(ROOT / 'outputs/H01/moscato_features_corrected.csv')
    need(len(mos) == len(src), 'MOSCATO_LENGTH')
    s['MeanACC'] = num(mos.MeanACC)
    ck = np.full(len(src), np.nan)
    for user in SRC_IDS:
        m = (sub == user) & valid
        payload = json.loads((CORR / f'T03B/checkpoints/cnn_combined/{user}.json').read_text('utf8'))
        need(len(payload['score']) == int(m.sum()), 'CNN_CHECKPOINT_SIZE ' + user)
        ck[m] = payload['score']
    missing_w = flag(src.ppg_missing)
    s['WELCH'] = dict(score=num(src.score_COMBINED), err=num(src.err_bpm), ready=~missing_w)
    s['CNN'] = dict(score=ck, err=num(cnn.err_CNN_bpm), ready=np.isfinite(num(cnn.HR_CNN_bpm)))
    t = {}
    for name, dev in DEVICES:
        d = gal[gal.device == dev].reset_index(drop=True)
        present = num(d.device_present.astype(str).str.upper().map({'TRUE': 1, 'FALSE': 0, '1': 1, '0': 0,
                                                                    '1.0': 1, '0.0': 0})) == 1
        ecg = num(d.HR_ECG_bpm)
        a = dict(sub=d.subject.to_numpy(str), valid=flag(d.ecg_valid), X=np.column_stack([num(d[f]) for f in FEATS]),
                 idx=num(d.t_start_utc_ms), stationary=d.activity.astype(str).isin(STAT_GALAXY).to_numpy(),
                 MeanACC=num(d.MeanACC), key=list(zip(d.subject, d.session_index, d.window_i)))
        a['ids'] = sorted(set(a['sub']))
        for arm, hr in (('WELCH', 'HR_PPG_welch'), ('CNN', 'HR_CNN')):
            est = num(d[hr])
            a[arm] = dict(score=num(d[f'score_{arm}_COMBINED']), err=np.abs(est - ecg), ready=present & np.isfinite(est),
                          kept=flag(d[f'kept_{arm}_COMBINED']))
        t[name] = a
    need(t['T_E4']['key'] == t['T_GW5']['key'] and t['T_E4']['ids'] == t['T_GW5']['ids'], 'PAIRING')
    need(len(t['T_E4']['ids']) == 23, 'TARGET_SUBJECTS')
    th = json.loads((CORR / 'T03/thresholds.json').read_text())
    tb = json.loads((CORR / 'T03B/thresholds_t03b.json').read_text())
    tau = dict(WELCH=th['COMBINED']['tau'], CNN=tb['CNN']['COMBINED']['tau'])
    return s, t, tau


# ---------------- metrics ----------------
def per_subject_share(hit, base, sub, ids):
    return np.array([np.sum(hit & (sub == a)) / np.sum(base & (sub == a)) for a in ids])


def e1_vector(a, arm, score, tau):
    x = a[arm]
    acc = x['ready'] & np.isfinite(score) & (np.nan_to_num(score, nan=-np.inf) >= tau)
    return per_subject_share(acc & a['valid'], a['valid'], a['sub'], a['ids']), acc


def e2_point(a, arm, score):
    x = a[arm]
    sel, _ = alg.rank_keep(score, a['sub'], a['idx'], a['valid'], ~x['ready'], .8)
    return alg.weighted_quantile(x['err'][sel], a['sub'][sel], .9)


def outcomes(a, arm, score, tau, people):
    """E1, all-window coverage, P90 and error share >5 bpm among accepted, on the listed participants."""
    x = a[arm]
    acc = x['ready'] & np.isfinite(score) & (np.nan_to_num(score, nan=-np.inf) >= tau)
    cov, allcov, risk, errs, who = [], [], [], [], []
    for p in people:
        i = a['rows'][p]
        v = a['valid'][i]
        ok = acc[i]
        cov.append(ok[v].mean())
        allcov.append(ok.mean())
        e = x['err'][i][ok & v]
        if len(e):
            risk.append(np.mean(e > 5))
            errs.append(e)
            who.append(np.full(len(e), p))
    p90 = alg_p90(errs) if errs else np.nan
    return dict(E1=100 * np.mean(cov), all_window=100 * np.mean(allcov), p90_at_tau=p90,
                risk_gt5=100 * np.mean(risk) if risk else np.nan)


def alg_p90(groups):
    """weighted_quantile for a list of per-participant error arrays (equal total weight per participant)."""
    v = np.concatenate(groups)
    w = np.concatenate([np.full(len(g), 1 / (len(groups) * len(g))) for g in groups])
    order = np.argsort(v, kind='stable')
    cum = np.cumsum(w[order])
    return float(v[order][min(np.searchsorted(cum, .9, side='left'), len(v) - 1)])


def reanchor(a, arm, score, people):
    """Highest score value whose participant-weighted all-window coverage reaches 0.80; None if unreachable."""
    x = a[arm]
    vals, w = [], []
    for p in people:
        i = a['rows'][p]
        z = np.where(x['ready'][i] & np.isfinite(score[i]), score[i], -np.inf)
        vals.append(z)
        w.append(np.full(len(i), 1 / (len(people) * len(i))))
    v, w = np.concatenate(vals), np.concatenate(w)
    order = np.argsort(-v, kind='stable')
    k = int(np.searchsorted(np.cumsum(w[order]), .8 - 1e-12, side='left'))
    tau = v[order][min(k, len(v) - 1)]
    return float(tau) if np.isfinite(tau) else None


def recalibrate(a, arm, score, people):
    x = a[arm]
    zs, ys, ws = [], [], []
    for p in people:
        i = a['rows'][p]
        m = i[a['valid'][i] & x['ready'][i] & np.isfinite(score[i])]
        if not len(m):
            continue
        s = np.clip(score[m], 1e-6, 1 - 1e-6)
        zs.append(np.log(s / (1 - s)))
        ys.append((x['err'][m] <= 5).astype(int))
        ws.append(np.full(len(m), 1 / len(m)))
    z, y, w = np.concatenate(zs), np.concatenate(ys), np.concatenate(ws)
    if len(set(y)) < 2:
        return None
    w = w * len(w) / w.sum()
    m = LogisticRegression(penalty=None, solver='lbfgs', max_iter=10000, tol=1e-10).fit(z[:, None], y, sample_weight=w)
    need(m.n_iter_[0] < 10000, 'RECAL_NO_CONVERGENCE')
    out = np.full(len(score), np.nan)
    f = np.isfinite(score)
    s = np.clip(score[f], 1e-6, 1 - 1e-6)
    out[f] = 1 / (1 + np.exp(-(m.intercept_[0] + m.coef_[0, 0] * np.log(s / (1 - s)))))
    return out


# ---------------- fold models ----------------
def fold_models(s, arm):
    """Refit the 15 outer folds with the stored chosen C; return scorers and the largest OOF gap (gate G2)."""
    X, sub = s['X'], s['sub']
    x = s[arm]
    if arm == 'WELCH':
        folds = json.loads((CORR / 'T03/loso_folds.json').read_text())
        eligible = s['valid'] & x['ready']
    else:
        folds = json.loads((CORR / 'T03B/models_cnn_arm.json').read_text())['cnn_combined_folds']
        eligible = s['valid']
    y = np.where(eligible, np.nan_to_num(x['err']) > 5, 0).astype(int)
    scorers, gap = [], 0.0
    for fold in folds:
        user, c = fold['held_out'], fold['chosen_C']
        tr, te = eligible & (sub != user), eligible & (sub == user)
        if arm == 'WELCH':
            model = alg.fit_model(X[tr], y[tr], c)
            scorer = (lambda m: lambda z: alg.score_model(m, z))(model)
        else:
            prep = TrainOnlyTransform(False).fit(X[tr])
            model = logistic_fit(prep.transform(X[tr]), y[tr], c)
            scorer = (lambda q, m: lambda z: p_good(m, q.transform(z)))(prep, model)
        stored = x['score'][te]
        need(np.isfinite(stored).all(), 'STORED_OOF_MISSING ' + user)
        gap = max(gap, float(np.max(np.abs(scorer(X[te]) - stored))))
        scorers.append(scorer)
    need(len(scorers) == 15, 'FOLD_COUNT')
    return scorers, gap


# ---------------- gates ----------------
def gate_g1(s, t, tau):
    g = read(CORR / 'T04_HF6/grid_81.csv')
    g = g[(g.delta_e4_s == 0) & (g.delta_gw5_s == 0) & (g.method == 'COMBINED')]
    gaps = {}
    for arm in ARMS:
        for name, a in (('S', s), ('T_E4', t['T_E4']), ('T_GW5', t['T_GW5'])):
            vec, acc = e1_vector(a, arm, a[arm]['score'], tau[arm])
            for e, got in (('E1', 100 * vec.mean()), ('E2', e2_point(a, arm, a[arm]['score']))):
                ref = g[(g.arm == arm) & (g.endpoint == e) & (g.quantity == name)]
                need(len(ref) == 1, f'G1_REFERENCE {arm} {name} {e}')
                gaps[f'{arm}_{name}_{e}'] = abs(got - float(ref.value.iloc[0]))
            if name != 'S':
                need(np.array_equal(acc, a[arm]['kept']), f'G1_KEPT_MISMATCH {arm} {name}')
    worst = max(gaps.values())
    need(worst <= 1e-8, 'G1_FAIL ' + json.dumps(gaps))
    return worst


def selftest():
    a = dict(sub=np.array(['a'] * 10 + ['b'] * 10), valid=np.ones(20, bool), ids=['a', 'b'])
    a['rows'] = {p: np.flatnonzero(a['sub'] == p) for p in a['ids']}
    score = np.tile(np.arange(1, 11) / 11, 2)
    a['WELCH'] = dict(ready=np.ones(20, bool), err=np.tile(np.arange(10.0), 2), score=score)
    t = reanchor(a, 'WELCH', score, ['a', 'b'])
    need(abs(t - 3 / 11) < 1e-12, 'TEST_REANCHOR')
    o = outcomes(a, 'WELCH', score, t, ['a', 'b'])
    need(abs(o['E1'] - 80) < 1e-9 and abs(o['risk_gt5'] - 50) < 1e-9 and o['p90_at_tau'] == 9, 'TEST_OUTCOMES')
    a['WELCH']['ready'] = np.arange(20) % 10 >= 3
    need(reanchor(a, 'WELCH', score, ['a']) is None, 'TEST_UNDEFINED')
    e = np.array([1.0, 2, 3, 4, 50])
    who = np.array(['a', 'a', 'a', 'a', 'b'])
    need(alg_p90([e[:4], e[4:]]) == alg.weighted_quantile(e, who, .9), 'TEST_P90')
    # recalibration recovers a known logistic relation
    rng = np.random.default_rng(0)
    n = 40000
    z = rng.normal(size=n)
    good = rng.random(n) < 1 / (1 + np.exp(-(0.5 + 2 * z)))
    b = dict(sub=np.array(['a'] * n), valid=np.ones(n, bool), rows={'a': np.arange(n)})
    sc = 1 / (1 + np.exp(-z))
    b['WELCH'] = dict(ready=np.ones(n, bool), err=np.where(good, 1.0, 20.0), score=sc)
    new = recalibrate(b, 'WELCH', sc, ['a'])
    fit = np.polyfit(z, np.log(new / (1 - new)), 1)
    need(abs(fit[0] - 2) < .08 and abs(fit[1] - .5) < .05, 'TEST_RECAL ' + str(fit))


# ---------------- analyses ----------------
def boot_draws():
    rng = np.random.default_rng(BOOT_SEED)
    return rng.integers(0, 15, (B, 15)), rng.integers(0, 23, (B, 23))


def ci(x):
    return [float(v) for v in np.quantile(x, [.025, .975])]


def i1_fold_models(s, t, tau, scorers):
    ds, dt = boot_draws()
    rows = []
    for arm in ARMS:
        src, _ = e1_vector(s, arm, s[arm]['score'], tau[arm])
        cov, e2 = {}, {}
        for name, _dev in DEVICES:
            a = t[name]
            vecs, vals = [], []
            for scorer in scorers[arm]:
                score = scorer(a['X'])
                vecs.append(e1_vector(a, arm, score, tau[arm])[0])
                vals.append(e2_point(a, arm, score))
            cov[name], e2[name] = 100 * np.array(vecs), np.array(vals)  # fold x participant
        mean = {k: v.mean(axis=0) for k, v in cov.items()}
        sv = 100 * src
        for q, point, boot, folds in (
                ('E1_T_E4', mean['T_E4'].mean(), mean['T_E4'][dt].mean(1), cov['T_E4'].mean(1)),
                ('E1_T_GW5', mean['T_GW5'].mean(), mean['T_GW5'][dt].mean(1), cov['T_GW5'].mean(1)),
                ('E1_delta_cohort', mean['T_E4'].mean() - sv.mean(), mean['T_E4'][dt].mean(1) - sv[ds].mean(1),
                 cov['T_E4'].mean(1) - sv.mean()),
                ('E1_delta_device', (mean['T_GW5'] - mean['T_E4']).mean(), (mean['T_GW5'] - mean['T_E4'])[dt].mean(1),
                 (cov['T_GW5'] - cov['T_E4']).mean(1))):
            lo, hi = ci(boot)
            rows.append(dict(arm=arm, quantity=q, value=point, ci_low=lo, ci_high=hi, fold_min=folds.min(),
                             fold_max=folds.max()))
        for q, v in (('E2_T_E4', e2['T_E4']), ('E2_T_GW5', e2['T_GW5']), ('E2_delta_device', e2['T_GW5'] - e2['T_E4']),
                     ('E2_delta_cohort', e2['T_E4'] - e2_point(s, arm, s[arm]['score']))):
            rows.append(dict(arm=arm, quantity=q, value=v.mean(), ci_low=np.nan, ci_high=np.nan, fold_min=v.min(),
                             fold_max=v.max()))
    return pd.DataFrame(rows)


def splits(ids):
    rng = np.random.default_rng(SPLIT_SEED)
    out = {}
    for k in KS:
        out[k] = []
        for _ in range(N_SPLIT):
            cal = sorted(rng.choice(len(ids), size=k, replace=False))
            c = [ids[i] for i in cal]
            out[k].append((c, [p for p in ids if p not in c]))
    return out


def i2_i3(t, tau):
    plan = splits(t['T_E4']['ids'])
    rows = []
    for name, _dev in DEVICES:
        a = t[name]
        a['rows'] = {p: np.flatnonzero(a['sub'] == p) for p in a['ids']}
        for arm in ARMS:
            score = a[arm]['score']
            for k in KS:
                res = {'frozen': [], 'reanchor_label_free': [], 'recalibrated_labelled': []}
                for cal, ev in plan[k]:
                    res['frozen'].append(outcomes(a, arm, score, tau[arm], ev))
                    t2 = reanchor(a, arm, score, cal)
                    if t2 is not None:
                        res['reanchor_label_free'].append(dict(outcomes(a, arm, score, t2, ev), threshold=t2))
                    new = recalibrate(a, arm, score, cal)
                    if new is not None:
                        res['recalibrated_labelled'].append(outcomes(a, arm, new, tau[arm], ev))
                for method, lst in res.items():
                    frame = pd.DataFrame(lst)
                    for col in frame.columns:
                        v = frame[col].to_numpy(float)
                        v = v[np.isfinite(v)]
                        q = np.quantile(v, [.5, .025, .975]) if len(v) else [np.nan] * 3
                        rows.append(dict(device=name, arm=arm, k=k, method=method, outcome=col, median=q[0],
                                         p2_5=q[1], p97_5=q[2], n_splits_defined=len(v)))
            print('I2_I3_DONE', name, arm, flush=True)
    return pd.DataFrame(rows)


def wstats(v, sub, ids):
    """participant-weighted mean, variance and quartiles of finite values; also per-participant moments"""
    groups = [v[(sub == a) & np.isfinite(v)] for a in ids]
    m1 = np.array([g.mean() if len(g) else np.nan for g in groups])
    m2 = np.array([np.mean(g ** 2) if len(g) else np.nan for g in groups])
    used = [g for g in groups if len(g)]
    vals = np.concatenate(used)
    w = np.concatenate([np.full(len(g), 1 / (len(used) * len(g))) for g in used])
    order = np.argsort(vals, kind='stable')
    cum = np.cumsum(w[order])
    q = [float(vals[order][min(np.searchsorted(cum, p), len(vals) - 1)]) for p in (.25, .5, .75)]
    return m1, m2, q


def smd(a1, a2, b1, b2, ia, ib):
    """(mean_b - mean_a) / pooled SD, for index arrays of shape (draws, n)"""
    ma, mb = np.nanmean(a1[ia], -1), np.nanmean(b1[ib], -1)
    va = np.nanmean(a2[ia], -1) - ma ** 2
    vb = np.nanmean(b2[ib], -1) - mb ** 2
    return (mb - ma) / np.sqrt((va + vb) / 2)


def i4_features(s, t):
    ds, dt = boot_draws()
    arms = dict(S=s, **t)
    levels, diffs = [], []
    for subset in ('ALL', 'STATIONARY'):
        for f in FEATS + ['MeanACC']:
            mom = {}
            for name, a in arms.items():
                v = a['MeanACC'] if f == 'MeanACC' else a['X'][:, FEATS.index(f)]
                mask = a['valid'] & (a['stationary'] if subset == 'STATIONARY' else True)
                m1, m2, q = wstats(v[mask], a['sub'][mask], a['ids'])
                mom[name] = (m1, m2)
                levels.append(dict(subset=subset, feature=f, arm=name, mean=np.nanmean(m1), q25=q[0], median=q[1],
                                   q75=q[2], n_subjects=int(np.isfinite(m1).sum()), n_windows=int(mask.sum())))
            for contrast, x, y, ix, iy in (('cohort', 'S', 'T_E4', ds, dt), ('device', 'T_E4', 'T_GW5', dt, dt)):
                n1, n2 = len(mom[x][0]), len(mom[y][0])
                point = smd(*mom[x], *mom[y], np.arange(n1), np.arange(n2))
                lo, hi = ci(smd(*mom[x], *mom[y], ix, iy))
                diffs.append(dict(subset=subset, feature=f, contrast=contrast, smd=float(point), ci_low=lo, ci_high=hi))
    return pd.DataFrame(levels), pd.DataFrame(diffs)


def i4_contributions(s, t):
    m03 = json.loads((CORR / 'T03/model_final.json').read_text())
    mc = json.loads((CORR / 'T03B/models_cnn_arm.json').read_text())['cnn_combined']
    spec = dict(WELCH=(m03['impute_medians'], m03['scaler_mean'], m03['scaler_scale'], m03['coefficients'][0],
                       m03['intercept'][0], m03['classes']),
                CNN=(mc['transform']['imputation_medians'], mc['transform']['scaler_mean'],
                     mc['transform']['scaler_scale'], mc['coef'][0], mc['intercept'][0], mc['classes']))
    rows = []
    for arm, (imp, mean, scale, coef, icpt, classes) in spec.items():
        need(list(classes) == [0, 1], 'CLASS_ORDER')
        level, logit = {}, {}
        for name, a in dict(S=s, **t).items():
            X = np.where(np.isfinite(a['X']), a['X'], np.array(imp))
            part = (X - np.array(mean)) / np.array(scale) * np.array(coef)  # log-odds of error > 5 bpm
            v = a['valid']
            level[name] = np.array([part[v & (a['sub'] == p)].mean(0) for p in a['ids']]).mean(0)
            logit[name] = icpt + level[name].sum()
        for j, f in enumerate(FEATS + ['TOTAL_MEAN_LOGIT']):
            get = (lambda n: logit[n]) if j == len(FEATS) else (lambda n: level[n][j])
            rows.append(dict(arm=arm, feature=f, S=get('S'), T_E4=get('T_E4'), T_GW5=get('T_GW5'),
                             delta_cohort=get('T_E4') - get('S'), delta_device=get('T_GW5') - get('T_E4')))
    return pd.DataFrame(rows)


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
    s, t, tau = load()
    g1 = gate_g1(s, t, tau)
    print('G1_PASS worst gap', g1, flush=True)
    scorers, g2 = {}, {}
    for arm in ARMS:
        scorers[arm], g2[arm] = fold_models(s, arm)
        need(g2[arm] <= 1e-8, f'G2_FAIL {arm} {g2[arm]}')
        print('G2_PASS', arm, g2[arm], flush=True)
    if mode == 'check':
        return
    need(not OUT.exists(), 'OUTPUT_FOLDER_EXISTS')
    OUT.mkdir(parents=True)
    write('i1_fold_models.csv', i1_fold_models(s, t, tau, scorers))
    levels, diffs = i4_features(s, t)
    write('i4_feature_levels.csv', levels)
    write('i4_feature_smd.csv', diffs)
    write('i4_logit_contributions.csv', i4_contributions(s, t))
    write('i2_i3_repair.csv', i2_i3(t, tau))
    inputs = [ADDENDUM, pathlib.Path(__file__).resolve(), CORR / 'T03/windows_dalia.csv', CORR / 'T03B/cnn_oof.csv',
              CORR / 'T04/windows_galaxy.csv', CORR / 'T03/model_final.json', CORR / 'T03/loso_folds.json',
              CORR / 'T03B/models_cnn_arm.json']
    info = dict(status='COMPLETE', gate_G1_worst_gap=g1, gate_G2_worst_gap=g2, tau=tau,
                inputs={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
                outputs={p.name: sha(p) for p in sorted(OUT.glob('*.csv'))})
    (OUT / 'run_info.json').write_bytes((json.dumps(info, indent=1) + '\n').encode())
    print('H03_COMPLETE')


if __name__ == '__main__':
    main(sys.argv[1])
