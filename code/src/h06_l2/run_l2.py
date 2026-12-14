"""Addendum L2: aggregate label-free motion-stratified coverage forecast.

Run from any directory. `check` is synthetic and read-only; `run` is gated.
Coverage columns in forecast/residual tables are percent (errors in pp).
Stratum cov_S and target_weight are fractions; score W1 is in score units.
"""
import sys
sys.dont_write_bytecode = True
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ADDENDUM = ROOT / 'plan/16_Addendum_L_reimplementation_forecast.md'
ADDENDUM_SHA = '7122ad6fa3ff092be57810bd59e92a0e5314abbe0ca29c611a89e522127ee902'
OUT = ROOT / 'outputs/H06_L2'
WESAD = ROOT / ('outputs/H02/A/work/X04/corr/workspace/NCHU_5090_Research/'
                'NCHU_5090_A01/outputs/X04_STAGE')
KS = (5, 3, 10)
SPECS = (('WELCH', 'COMBINED'), ('CNN', 'COMBINED'), ('WELCH', 'ACC'), ('WELCH', 'PPG_SQI'))
B, WSEED = 2000, 20261213
NA = 'NOT_AVAILABLE'


def need(ok, message):
    if not ok:
        raise SystemExit('L2_STOP: ' + message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def modules():
    h03 = load_module('run_h03', ROOT / 'src/h03/run_h03.py')
    h05 = load_module('run_h05', ROOT / 'src/h05/run_h05.py')
    return h03, h05


def num(x):
    return pd.to_numeric(x, errors='coerce').to_numpy(float)


def ids_ok(a):
    need(len(a['ids']) == len(set(a['ids'])) and set(a['sub']) == set(a['ids']), 'PARTICIPANT_IDS')


def same(x, y):
    return np.array_equal(x, y, equal_nan=True)


def configure(h03, s, t, tau):
    """Reuse H03 row ordering, readiness and frozen COMBINED scores."""
    src = h03.read(h03.CORR / 'T03/windows_dalia.csv')
    gal = h03.read(h03.CORR / 'T04/windows_galaxy.csv')
    th = json.loads((h03.CORR / 'T03/thresholds.json').read_text(encoding='utf8'))
    j = h03.FEATS.index('A_RMS')
    need(np.array_equal(src.subject.to_numpy(str), s['sub']) and same(num(src.window_i), s['idx']), 'SOURCE_ORDER')
    need(not src.duplicated(['subject', 'window_i']).any(), 'SOURCE_DUPLICATE_KEY')
    for a in [s, *t.values()]:
        a['motion'] = a['X'][:, j]
        ids_ok(a)
    thresholds = {('WELCH', 'COMBINED'): float(tau['WELCH']), ('CNN', 'COMBINED'): float(tau['CNN'])}
    for score in ('ACC', 'PPG_SQI'):
        thresholds[('WELCH', score)] = float(th[score]['tau'])
        s[score] = dict(score=num(src['score_' + score]), ready=s['WELCH']['ready'])
    for name, dev in h03.DEVICES:
        d = gal[gal.device == dev].reset_index(drop=True)
        a = t[name]
        key = list(zip(d.subject, d.session_index, d.window_i))
        need(key == a['key'] and len(set(key)) == len(key), 'GALAXY_ORDER_OR_DUPLICATES')
        need(same(num(d.A_RMS), a['motion']), 'GALAXY_MOTION_ORDER')
        for score in ('ACC', 'PPG_SQI'):
            a[score] = dict(score=num(d['score_WELCH_' + score]), ready=a['WELCH']['ready'])
    need(all(np.isfinite(v) for v in thresholds.values()), 'NONFINITE_TAU')
    # Read only corrected X04-stage WESAD tables. Never open raw HR/IBI files.
    w = h03.read(WESAD / 'windows_wesad_welch.csv')
    c = h03.read(WESAD / 'windows_wesad_cnn.csv')
    keys = ['subject', 'window_i']
    need(not w[keys].isna().any().any() and not c[keys].isna().any().any(), 'WESAD_MISSING_KEY')
    need(not w.duplicated(keys).any() and not c.duplicated(keys).any(), 'WESAD_DUPLICATE_KEY')
    need(len(w) == len(c), 'WESAD_ROW_COUNT')
    c = c[keys + ['HR_CNN', 'score_CNN_COMBINED', 'err_CNN', 'cnn_missing']]
    w = w.merge(c, on=keys, how='left', validate='one_to_one', indicator=True, sort=False)
    need((w['_merge'] == 'both').all(), 'WESAD_UNMATCHED_KEY')
    sub = w.subject.to_numpy(str)
    a = dict(sub=sub, ids=sorted(set(sub)), valid=h03.flag(w.ecg_valid), motion=num(w.A_RMS))
    a['WELCH'] = dict(score=num(w.score_COMBINED), ready=~h03.flag(w.ppg_missing))
    a['CNN'] = dict(score=num(w.score_CNN_COMBINED), ready=~h03.flag(w.cnn_missing))
    for score in ('ACC', 'PPG_SQI'):
        a[score] = dict(score=num(w['score_' + score]), ready=a['WELCH']['ready'])
    ids_ok(a)
    t['WESAD'] = a
    return thresholds


def key(spec):
    arm, score = spec
    return arm if score == 'COMBINED' else score


def metric(h03, a, spec, threshold):
    k = key(spec)
    e1, acc = h03.e1_vector(a, k, a[k]['score'], threshold)
    all_cov = np.array([acc[a['sub'] == p].mean() for p in a['ids']])
    need(np.isfinite(e1).all(), 'PARTICIPANT_WITHOUT_ECG_VALID_WINDOWS')
    return e1, all_cov, acc


def make_groups(a, accepts=None, source=False):
    """Sorted finite A_RMS per person; target path never reads ECG validity.

    Source cumulative accepted counts allow re-cutting bootstrap strata without
    repeatedly scanning individual windows for every score and every cut.
    """
    groups = []
    for p in a['ids']:
        m = (a['sub'] == p) & np.isfinite(a['motion'])
        if source:
            m &= a['valid']
        i = np.flatnonzero(m)
        i = i[np.argsort(a['motion'][i], kind='stable')]
        cum = None if accepts is None else np.column_stack([
            np.r_[0, np.cumsum(accepts[sp][i], dtype=np.int64)] for sp in SPECS])
        groups.append((a['motion'][i], cum))
    return groups


def source_coverage(groups, cuts):
    """Person x stratum x score coverage; empty person-strata are NaN."""
    out = []
    for x, cum in groups:
        ix = np.r_[0, np.searchsorted(x, cuts, side='right'), len(x)]
        n = np.diff(ix)
        hits = np.diff(cum[ix], axis=0)
        out.append(np.divide(hits, n[:, None], out=np.full(hits.shape, np.nan), where=n[:, None] > 0))
    return np.array(out)


def target_weights(groups, cuts):
    out = []
    for x, _ in groups:
        need(len(x) > 0, 'TARGET_PARTICIPANT_WITHOUT_FINITE_A_RMS')
        ix = np.r_[0, np.searchsorted(x, cuts, side='right'), len(x)]
        out.append(np.diff(ix) / len(x))
    return np.array(out)


def mean_defined(a, axis=0):
    n = np.isfinite(a).sum(axis=axis)
    total = np.nansum(a, axis=axis)
    return np.divide(total, n, out=np.full(np.shape(total), np.nan), where=n > 0)


def predict(cov, weights):
    """Return participant forecasts (person x score); no target labels."""
    # An unsupported stratum with zero target mass contributes exactly zero.
    return np.where(weights[:, :, None] == 0, 0., weights[:, :, None] * cov[None, :, :]).sum(axis=1)


def get_cuts(h05, values, sub, ids, ps):
    return np.array(h05.wquant(values, sub, ids, ps), dtype=float)


def bootstrap(h03, h05, s, t, sg, tg, observed):
    """Full person bootstrap: re-estimate source cuts and coverage each draw.

    Source and paired Galaxy draws exactly follow H03; WESAD draws use its seed.
    The same draws apply to all scores and K, without threshold re-estimation.
    """
    ds, dt = h03.boot_draws()
    need(ds.shape == (B, len(s['ids'])) and dt.shape == (B, len(t['T_E4']['ids'])), 'BOOT_SHAPE')
    need(len(t['T_GW5']['ids']) == dt.shape[1], 'BOOT_GW5_SHAPE')
    dw = np.random.default_rng(WSEED).integers(0, len(t['WESAD']['ids']), (B, len(t['WESAD']['ids'])))
    draws = dict(T_E4=dt, T_GW5=dt, WESAD=dw)
    errs = {(name, k): np.full((B, len(SPECS)), np.nan) for name in t for k in KS}
    m = s['valid'] & np.isfinite(s['motion'])
    v, sub = s['motion'][m], s['sub'][m]
    ps = sorted({i / k for k in KS for i in range(1, k)})
    positions = {k: [ps.index(i / k) for i in range(1, k)] for k in KS}
    for r in range(B):
        # Passing repeated IDs to H05.wquant gives each sampled occurrence equal weight.
        if not any(len(sg[i][0]) for i in ds[r]):
            continue
        ids = [s['ids'][i] for i in ds[r]]
        all_cuts = get_cuts(h05, v, sub, ids, ps)
        for k in KS:
            cuts = all_cuts[positions[k]]
            cov = mean_defined(source_coverage(sg, cuts)[ds[r]])
            for name in t:
                idx = draws[name][r]
                w = target_weights(tg[name], cuts)[idx]
                fc = predict(cov, w).mean(axis=0)
                errs[name, k][r] = 100 * (fc - observed[name][idx].mean(axis=0))
        if (r + 1) % 500 == 0:
            print(f'L2_BOOTSTRAP {r + 1}/{B}', flush=True)
    return errs


def score_groups(a, spec, low, high, source=False):
    x = a[key(spec)]
    m = (a['motion'] > low) & (a['motion'] <= high) & np.isfinite(a['motion'])
    m &= x['ready'] & np.isfinite(x['score'])
    if source:
        m &= a['valid']
    return [x['score'][m & (a['sub'] == p)] for p in a['ids']]


def analysis(h03, h05, s, t, thresholds):
    obs, allobs, accept = {}, {}, {}
    for name, a in dict(S=s, **t).items():
        triples = [metric(h03, a, sp, thresholds[sp]) for sp in SPECS]
        obs[name] = np.column_stack([x[0] for x in triples])
        allobs[name] = np.column_stack([x[1] for x in triples])
        accept[name] = {sp: x[2] for sp, x in zip(SPECS, triples)}
    sg = make_groups(s, accept['S'], source=True)
    tg = {name: make_groups(a) for name, a in t.items()}
    need(any(len(x) for x, _ in sg), 'SOURCE_NO_FINITE_VALID_MOTION')
    # Point estimates use original cohorts; no target ECG enters strata/weights.
    rows, strata, residual = [], [], []
    m = s['valid'] & np.isfinite(s['motion'])
    for k in KS:
        cuts = get_cuts(h05, s['motion'][m], s['sub'][m], s['ids'], [i/k for i in range(1, k)])
        edges = np.r_[-np.inf, cuts, np.inf]
        per_cov = source_coverage(sg, cuts)
        cov = mean_defined(per_cov)
        for name, a in t.items():
            w = target_weights(tg[name], cuts)
            fc = predict(cov, w)
            for j, (arm, score) in enumerate(SPECS):
                f = 100 * fc[:, j].mean()
                e = 100 * obs[name][:, j].mean()
                aw = 100 * allobs[name][:, j].mean()
                base = dict(target=name, arm=arm, score=score, K=k)
                rows.append(dict(**base, forecast=f, observed_E1=e, observed_all_window=aw,
                                 forecast_error=f-e, ci_low=np.nan, ci_high=np.nan,
                                 naive_error=100*obs['S'][:, j].mean()-e))
                for b in range(k):
                    strata.append(dict(**base, stratum=b+1, a_rms_low_g=edges[b], a_rms_high_g=edges[b+1],
                                       cov_S=cov[b,j], target_weight=w[:,b].mean(),
                                       n_source_participants=int(np.isfinite(per_cov[:,b,j]).sum()),
                                       n_target_participants=int((w[:,b]>0).sum())))
                if name == 'T_GW5':
                    # Label-free outcome: all scheduled windows, not E1.
                    ready = a[key((arm,score))]['ready']
                    output_share = np.array([ready[a['sub']==p].mean() for p in a['ids']])
                    adj = 100 * np.mean(fc[:,j] * output_share)
                    residual.append(dict(**base, stratum='ALL', observed_all_window=aw, forecast=f,
                                         residual=aw-f, device_output_share=output_share.mean(),
                                         forecast_adjusted=adj, residual_adjusted=aw-adj))
                    for b in range(k):
                        gs = score_groups(s, (arm,score), edges[b], edges[b+1], source=True)
                        gt = score_groups(a, (arm,score), edges[b], edges[b+1])
                        ns, nt = sum(bool(len(g)) for g in gs), sum(bool(len(g)) for g in gt)
                        distance = h05.w1(gs, np.ones(len(gs)), gt, np.ones(len(gt))) if ns and nt else np.nan
                        residual.append(dict(**base, stratum=b+1, a_rms_low_g=edges[b], a_rms_high_g=edges[b+1],
                                             W1=distance, n_source_score_participants=ns, n_target_score_participants=nt))
    errs = bootstrap(h03, h05, s, t, sg, tg, obs)
    counts = []
    for row in rows:
        j = SPECS.index((row['arm'], row['score']))
        b = errs[row['target'], row['K']][:, j]
        b = b[np.isfinite(b)]
        if len(b) and np.isfinite(row['forecast_error']):
            row['ci_low'], row['ci_high'] = np.quantile(b, [.025,.975])
        counts.append({k: row[k] for k in ('target','arm','score','K')} | {'n_draws_defined': int(len(b))})
    primary = [r for r in rows if r['K']==5 and (r['arm'],r['score'])==SPECS[0] and r['target'] in ('T_E4','WESAD')]
    need(len(primary)==2, 'PRIMARY_ROWS')
    adequate = all(np.isfinite(r['forecast_error']) and abs(r['forecast_error']) <= 2.0 for r in primary)
    return pd.DataFrame(rows), pd.DataFrame(strata), pd.DataFrame(residual), counts, adequate


def selftest(h03, h05):
    # Both source persons have 16 ECG-valid windows. Exact binary weights 1/32.
    x = np.arange(1.,17.)
    s = dict(ids=['s1','s2'], sub=np.repeat(['s1','s2'],16), motion=np.tile(x,2), valid=np.ones(32,bool))
    # Source coverage in bins (<=4, <=7, <=10, <=13, >13): 1,.5,.5,1,0.
    hit = np.r_[np.isin(x, np.r_[1:8,11:14]), np.isin(x,np.r_[1:5,8:14])]
    for sp in SPECS:
        s[key(sp)] = dict(score=hit.astype(float), ready=np.ones(32,bool))
    accept = {sp: metric(h03,s,sp,.5)[2] for sp in SPECS}
    cuts = get_cuts(h05,s['motion'],s['sub'],s['ids'],[.2,.4,.6,.8])
    sg = make_groups(s,accept,source=True)
    cv = mean_defined(source_coverage(sg,cuts))
    t = dict(ids=['t1','t2'],sub=np.array(['t1']*5+['t2']*2),
             motion=np.array([1.,1.,5.,16.,np.nan,8.,12.]), valid=np.array([1,0,1,0,0,1,0],bool))
    for sp in SPECS:
        t[key(sp)] = dict(score=np.array([1.,0.,0.,1.,1.,1.,0.]), ready=np.array([1,1,1,0,1,1,1],bool))
    w = target_weights(make_groups(t),cuts)
    f = predict(cv,w)
    need(np.array_equal(cuts,[4,7,10,13]), 'TEST_CUTS')
    need(np.allclose(cv[:,0],[1,.5,.5,1,0]),'TEST_COVERAGE')
    need(np.allclose(w,[[.5,.25,0,0,.25],[0,0,.5,.5,0]]),'TEST_WEIGHTS')
    need(np.allclose(f[:,0],[.625,.75]) and np.isclose(f.mean(),.6875),'TEST_FORECAST')
    e, aw, _ = metric(h03,t,SPECS[0],.5)
    need(np.isclose(e.mean(),.75) and np.isclose(aw.mean(),.45),'TEST_OBSERVED')
    ready = t['WELCH']['ready']
    share = np.array([ready[t['sub']==p].mean() for p in t['ids']])
    need(np.isclose((f[:,0]*share).mean(),.625),'TEST_GW5_ADJUSTED')
    # Changing target ECG-valid flags cannot affect forecasts or W1 groups.
    flipped = dict(t, valid=~t['valid'])
    need(np.array_equal(w,target_weights(make_groups(flipped),cuts)), 'TEST_LABEL_FREE')
    g = score_groups(t,SPECS[0],-np.inf,np.inf)
    g2 = score_groups(flipped,SPECS[0],-np.inf,np.inf)
    need(all(np.array_equal(a,b) for a,b in zip(g,g2)), 'TEST_LABEL_FREE_W1')
    need(np.isclose(h05.w1([np.array([.2])],[1],[np.array([.7])],[1]),.5),'TEST_W1')
    # Missing source stratum with zero target weight contributes zero, not NaN.
    need(np.isclose(predict(np.array([[.5],[np.nan]]),np.array([[1.,0.]]))[0,0],.5),'TEST_EMPTY_ZERO_MASS')
    need(np.isnan(predict(np.array([[.5],[np.nan]]),np.array([[.5,.5]]))[0,0]),'TEST_UNSUPPORTED')
    # A stratum containing windows of only one person drops the other person.
    g = [(np.array([1.,2.]), np.array([[0]*4,[1]*4,[1]*4])),
         (np.array([3.]), np.array([[0]*4,[1]*4]))]
    need(np.allclose(mean_defined(source_coverage(g,[2.])),[[.5]*4,[1.]*4]),'TEST_DROP_EMPTY_PERSON')
    print('L2_CHECK_PASS cuts=4,7,10,13 cov_S=1,0.5,0.5,1,0 forecast=68.75 observed_E1=75 observed_all_window=45 forecast_adjusted=62.5 W1=0.5',flush=True)


def input_paths(h03):
    corr = h03.CORR
    return [ADDENDUM, Path(__file__).resolve(), ROOT/'src/h03/run_h03.py', ROOT/'src/h04/run_h04.py',
            ROOT/'src/h05/run_h05.py', ROOT/'src/t03/algorithms.py', ROOT/'src/t03b/modeling.py',
            ROOT/'src/t03b/common.py', corr/'T03/windows_dalia.csv', corr/'T03B/cnn_oof.csv',
            corr/'T04/windows_galaxy.csv', ROOT/'outputs/H01/moscato_features_corrected.csv',
            corr/'T03/thresholds.json', corr/'T03B/thresholds_t03b.json', corr/'T04_HF6/grid_81.csv',
            corr/'T03/loso_folds.json', corr/'T03B/models_cnn_arm.json',
            *[corr/f'T03B/checkpoints/cnn_combined/{p}.json' for p in h03.SRC_IDS],
            WESAD/'windows_wesad_welch.csv', WESAD/'windows_wesad_cnn.csv']


def hashes(paths):
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def main(mode):
    need(mode in ('check','run'),'MODE')
    if mode == 'run':
        need(not OUT.exists() and not OUT.is_symlink(),'OUTPUT_FOLDER_EXISTS')
        need(ADDENDUM.is_file() and sha(ADDENDUM)==ADDENDUM_SHA,'ADDENDUM_HASH_CHANGED_OR_MISSING')
    h03,h05 = modules()
    selftest(h03,h05)
    if mode == 'check':
        return
    paths = input_paths(h03)
    inputs = hashes(paths)
    s,t,tau = h03.load()
    g1 = h03.gate_g1(s,t,tau)
    need(np.isfinite(g1) and g1 <= 1e-8,'G1_FAIL')
    print('G1_PASS',g1,flush=True)
    g2 = {arm:h03.fold_models(s,arm)[1] for arm in h03.ARMS}
    need(all(np.isfinite(v) and v<=1e-8 for v in g2.values()),'G2_FAIL')
    print('G2_PASS',g2,flush=True)
    thresholds = configure(h03,s,t,tau)
    forecast,strata,residual,counts,adequate = analysis(h03,h05,s,t,thresholds)
    need(len(forecast)==36 and len(strata)==216 and len(residual)==84,'OUTPUT_ROW_COUNTS')
    need(hashes(paths)==inputs,'INPUT_CHANGED_DURING_RUN')
    # Exclusive directory creation prevents overwriting any previous run.
    OUT.mkdir(parents=False,exist_ok=False)
    for name,frame in [('l2_forecast.csv',forecast),('l2_strata.csv',strata),('l2_gw5_residual.csv',residual)]:
        with (OUT/name).open('x',encoding='utf8',newline='') as f:
            frame.to_csv(f,index=False,na_rep=NA,float_format='%.12g',lineterminator='\n')
    info = dict(status='COMPLETE',criterion='ADEQUATE',ADEQUATE='yes' if adequate else 'no',
                criterion_rule='K=5 Welch COMBINED absolute forecast error <=2 pp on both T_E4 and WESAD',
                gate_G1_worst_gap=float(g1),gate_G2_worst_gap={k:float(v) for k,v in g2.items()},
                tau={f'{a}_{s}':v for (a,s),v in thresholds.items()},
                bootstrap=dict(draws=B,source_galaxy_seed=h03.BOOT_SEED,wesad_target_seed=WSEED,
                               cuts='re-estimated per source draw; tau frozen',defined_draws=counts),
                conventions=dict(coverage='percent; errors and residuals in percentage points',
                                 strata='(low, high]; cov_S and target_weight fractions; finite A_RMS only',
                                 residual='all scheduled windows; device output = H03 arm readiness; output share fraction',
                                 W1='H05 1000-point quantile grid; source ECG-valid ready finite scores; GW5 ready finite scores without ECG filter',
                                 unsupported='NOT_AVAILABLE if nonzero target weight in unsupported source stratum; CI uses defined draws only',
                                 naive_error='source E1 minus target E1 (pp)'),
                inputs=inputs,outputs={p.name:sha(p) for p in sorted(OUT.glob('*.csv'))})
    with (OUT/'run_info.json').open('x',encoding='utf8',newline='\n') as f:
        f.write(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('ADEQUATE='+info['ADEQUATE'],flush=True)
    print('L2_COMPLETE',flush=True)


if __name__=='__main__':
    need(len(sys.argv)==2,'USAGE: run_l2.py check|run')
    main(sys.argv[1])
