"""H2: refit the source models with the locked code.

`orig` refits on the original tables and compares with the stored artefacts (gate G2).
`corr` refits on the corrected tables, writes outputs/H01/corr_root and checks gate G4.
"""
import io
import json

import numpy as np
import pandas as pd

from common_h01 import ROOT, OUT, IDS, NA, check_lock, check_frozen, need, new_file, sha, sys

sys.path.insert(0, str(ROOT / 'src/t03'))
sys.path.insert(0, str(ROOT / 'src/t03b'))
import algorithms as alg  # noqa: E402
from common import MOS_NAMES, T03_NAMES  # noqa: E402
from modeling import nested_oof, summarise_source  # noqa: E402

mode = sys.argv[1]
need(mode in ('orig', 'corr'), 'MODE')
check_lock()
check_frozen('T03', 'T03B')
T03, T03B = ROOT / 'outputs/T03', ROOT / 'outputs/T03B'
if mode == 'corr':
    need(json.loads((OUT / 'gate_G1.json').read_text())['status'] == 'PASS', 'G1_NOT_PASSED')
    wpath, mpath = OUT / 'dalia_windows_corrected.csv', OUT / 'moscato_features_corrected.csv'
else:
    wpath, mpath = T03 / 'windows_dalia.csv', T03B / 'moscato_features.csv'

text = pd.read_csv(wpath, na_values=[NA])
rows = text.copy()
for c in ('ecg_valid', 'ppg_missing', 'steady'):
    need(set(text[c].astype(str)) <= {'YES', 'NO'}, 'FLAG_VALUES ' + c)
    rows[c] = text[c].eq('YES')
# activity stays float, as in the stored summaries (scope names 'ACTIVITY_0.0', ...);
# the corrected table was written with '%.17g', which drops the '.0'
rows['activity'] = rows.activity.astype(float)
text['activity'] = rows.activity.map('{:.1f}'.format)
mos = pd.read_csv(mpath, na_values=[NA])
cnn = pd.read_csv(T03B / 'cnn_oof.csv', na_values=[NA])

sub = rows.subject.to_numpy(str)
n = len(rows)
valid = rows.ecg_valid.to_numpy(bool)
missing = rows.ppg_missing.to_numpy(bool)
usable = valid & ~missing
X = rows[T03_NAMES].to_numpy(float)
M = mos[MOS_NAMES].to_numpy(float)
err_w = rows.err_bpm.to_numpy(float)
err_c = cnn.err_CNN_bpm.to_numpy(float)

# --- Welch COMBINED (T03 flow) ---
y = np.where(np.isfinite(rows.y_error_gt5.to_numpy(float)), rows.y_error_gt5.fillna(-1).to_numpy(), -1).astype(int)
oof = np.full(n, np.nan)
folds = []
for sid in IDS:
    tr, te = usable & (sub != sid), usable & (sub == sid)
    c, losses = alg.inner_loso_c(X[tr], y[tr], sub[tr], alg.C_GRID)
    oof[te] = alg.score_model(alg.fit_model(X[tr], y[tr], c), X[te])
    folds.append(dict(held_out=sid, train_subjects=[s for s in IDS if s != sid], chosen_C=c,
                      inner_subject_mean_log_loss=losses, n_train=int(tr.sum()), n_test=int(te.sum())))
    print('WELCH_COMBINED_FOLD', sid, c, flush=True)
scores_w = dict(NONE=np.ones(n), ACC=-X[:, 6], PPG_SQI=X[:, 0], COMBINED=oof)
thr_w = {}
for k in ('ACC', 'PPG_SQI', 'COMBINED'):
    tau, cov = alg.score_threshold(scores_w[k], sub, valid, missing)
    thr_w[k] = dict(tau=float(tau), subject_weighted_coverage=float(cov), target=.8, tolerance=.001)
c_final, lo = alg.inner_loso_c(X[usable], y[usable], sub[usable], alg.C_GRID)
imp, scaler, model = alg.fit_model(X[usable], y[usable], c_final)
final = np.full(n, np.nan)
final[usable] = alg.score_model((imp, scaler, model), X[usable])
final_cov = float(np.mean([np.mean(final[(sub == a) & valid] >= thr_w['COMBINED']['tau']) for a in IDS]))
m03 = dict(model_type='L2_logistic_liblinear', score='P(y=0)', C=c_final, features=list(alg.FEATURES),
           coefficients=model.coef_.tolist(), intercept=model.intercept_.tolist(), classes=model.classes_.tolist(),
           impute_medians=imp.statistics_.tolist(), scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
           tau=thr_w['COMBINED']['tau'], in_sample_coverage_at_tau=final_cov, inner_loso_subject_log_loss=lo)


# --- MOSCATO (both arms) and CNN-arm COMBINED (T03B flow) ---
def stage(feats, labels, eligible, boxcox, tag):
    kept = {}

    def save(user, score, fold):
        kept[user] = dict(score=[float(v) for v in score], fold=fold)

    out, fl, mod = nested_oof(feats, labels, sub, eligible, boxcox, checkpoint_cb=save, repeat_prefix=tag)
    return out, fl, mod, kept


y_mw = np.where(usable, (err_w > 5).astype(int), -1)
y_c = np.where(valid, (err_c > 5).astype(int), -1)
mw_oof, mw_folds, mw_model, mw_ck = stage(M, y_mw, usable, True, 'welch_moscato')
cc_oof, cc_folds, cc_model, cc_ck = stage(X, y_c, valid, False, 'cnn_combined')
mc_oof, mc_folds, mc_model, mc_ck = stage(M, y_c, valid, True, 'cnn_moscato')
none = np.zeros(n, bool)
tau, cov = alg.score_threshold(mw_oof, sub, valid, missing)
thr_m = {'MOSCATO_ADAPT': dict(tau=float(tau), subject_weighted_coverage=float(cov), target=.8, tolerance=.001)}
scores_c = dict(NONE=np.ones(n), ACC=-X[:, 6], PPG_SQI=X[:, 0], COMBINED=cc_oof, MOSCATO_ADAPT=mc_oof)
thr_c = {'NONE': {'tau': None, 'reason': 'CONSTANT_SCORE_RANK_TIES_BY_TIMESTAMP'}}
for k in ('ACC', 'PPG_SQI', 'COMBINED', 'MOSCATO_ADAPT'):
    tau, cov = alg.score_threshold(scores_c[k], sub, valid, none)
    thr_c[k] = dict(tau=float(tau), subject_weighted_coverage=float(cov), target=.8, tolerance=.001)

# --- source summaries ---
sw, cw = summarise_source(rows, 'WELCH', scores_w, err_w, missing, thr_w, alg)
sm, cm = summarise_source(rows, 'WELCH', {'MOSCATO_ADAPT': mw_oof}, err_w, missing, thr_m, alg)
sc, cc = summarise_source(rows, 'CNN', scores_c, err_c, none, thr_c, alg)
sum03 = pd.DataFrame(sw).drop(columns='arm')
sum03b = pd.DataFrame(sm + sc)

old_m03 = json.loads((T03 / 'model_final.json').read_text())
old_mb = json.loads((T03B / 'models_cnn_arm.json').read_text())
old_thr_w = json.loads((T03 / 'thresholds.json').read_text())
old_thr_b = json.loads((T03B / 'thresholds_t03b.json').read_text())
old_sum03 = pd.read_csv(T03 / 'source_arm_summary.csv', na_values=[NA])
old_sum03b = pd.read_csv(T03B / 'source_arm_summary_t03b.csv', na_values=[NA])


def old_oof(folder):
    z = np.full(n, np.nan)
    for user in IDS:
        payload = json.loads((T03B / 'checkpoints' / folder / (user + '.json')).read_text())
        z[(sub == user) & valid] = payload['score']
    return z


def gap(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    need(a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)), 'SHAPE_OR_NAN')
    return float(np.nanmax(np.abs(a - b))) if np.isfinite(a).any() else 0.0


def summary_gap(new, old, keys, methods):
    cols = ['coverage_at_tau', 'p90_bpm', 'rank_coverage', 'kept_windows', 'mae_bpm', 'median_absolute_error_bpm']
    a = new.set_index(keys)
    b = old.set_index(keys)
    b = b[b.index.get_level_values('method').isin(methods)]
    need(set(b.index) <= set(a.index), 'SUMMARY_SCOPE_MISSING')
    a = a.loc[b.index]
    return max(gap(pd.to_numeric(a[c], errors='coerce'), pd.to_numeric(b[c], errors='coerce')) for c in cols)


stored_w = pd.read_csv(T03 / 'windows_dalia.csv', na_values=[NA]).score_COMBINED.to_numpy(float)
stored_mw = pd.read_csv(T03B / 'moscato_oof_scores.csv', na_values=[NA]).score_MOSCATO_ADAPT.to_numpy(float)
gaps = dict(
    oof_welch_combined=gap(oof, stored_w),
    oof_welch_moscato=gap(mw_oof, stored_mw),
    oof_cnn_combined=gap(cc_oof, old_oof('cnn_combined')),
    oof_cnn_moscato=gap(mc_oof, old_oof('cnn_moscato')),
    tau_welch_combined=abs(thr_w['COMBINED']['tau'] - old_thr_w['COMBINED']['tau']),
    tau_welch_sqi=abs(thr_w['PPG_SQI']['tau'] - old_thr_w['PPG_SQI']['tau']),
    tau_welch_acc=abs(thr_w['ACC']['tau'] - old_thr_w['ACC']['tau']),
    tau_welch_moscato=abs(thr_m['MOSCATO_ADAPT']['tau'] - old_thr_b['WELCH']['MOSCATO_ADAPT']['tau']),
    **{'tau_cnn_' + k: abs(thr_c[k]['tau'] - old_thr_b['CNN'][k]['tau']) for k in ('ACC', 'PPG_SQI', 'COMBINED', 'MOSCATO_ADAPT')},
)
for name, new_s, old_s, keys, methods in (
        ('welch', sum03, old_sum03, ['scope', 'method'], ['NONE', 'COMBINED', 'ACC', 'PPG_SQI']),
        ('moscato_welch', sum03b, old_sum03b, ['arm', 'scope', 'method'], None),):
    if methods is None:
        for arm, ms in (('WELCH', ['MOSCATO_ADAPT']), ('CNN', ['NONE', 'ACC', 'PPG_SQI', 'COMBINED', 'MOSCATO_ADAPT'])):
            for m in ms:
                gaps[f'summary_{arm}_{m}'] = summary_gap(new_s[new_s.arm == arm], old_s[old_s.arm == arm], keys, [m])
    else:
        for m in methods:
            gaps[f'summary_WELCH_{m}'] = summary_gap(new_s, old_s, keys, [m])

chosen = dict(welch_final=c_final, welch_folds=[f['chosen_C'] for f in folds],
              welch_moscato=[f['chosen_C'] for f in mw_folds] + [mw_model['C']],
              cnn_combined=[f['chosen_C'] for f in cc_folds] + [cc_model['C']],
              cnn_moscato=[f['chosen_C'] for f in mc_folds] + [mc_model['C']])
print(json.dumps(gaps, indent=1))
print(json.dumps(chosen))

if mode == 'orig':
    for k in ('coefficients', 'intercept', 'impute_medians', 'scaler_mean', 'scaler_scale'):
        gaps['m03_' + k] = gap(m03[k], old_m03[k])
    for name, mod, folds_new in (('welch_moscato', mw_model, mw_folds), ('cnn_combined', cc_model, cc_folds),
                                 ('cnn_moscato', mc_model, mc_folds)):
        need(mod['C'] == old_mb[name]['C'], 'CHOSEN_C ' + name)
        gaps[name + '_coef'] = gap(mod['coef'], old_mb[name]['coef'])
        gaps[name + '_intercept'] = gap(mod['intercept'], old_mb[name]['intercept'])
    need(m03['C'] == old_m03['C'], 'CHOSEN_C welch')
    old_folds = json.loads((T03 / 'loso_folds.json').read_text())
    need([f['chosen_C'] for f in folds] == [f['chosen_C'] for f in old_folds], 'CHOSEN_C welch folds')
    bad = {k: v for k, v in gaps.items() if not v <= 1e-8}
    new_file('gate_G2.json', json.dumps(dict(status='PASS' if not bad else 'FAIL', gaps=gaps, failed=bad), indent=1))
    need(not bad, 'G2_FAIL ' + json.dumps(bad))
    print('G2_PASS')
    sys.exit(0)

# --- corrected artefacts, laid out like the originals so that the locked readers work unchanged ---
# The corrected refit may run alongside gate G2, but nothing is written until G2 has passed.
import time  # noqa: E402
while not (OUT / 'gate_G2.json').exists():
    time.sleep(30)
need(json.loads((OUT / 'gate_G2.json').read_text())['status'] == 'PASS', 'G2_NOT_PASSED')
base = 'corr_root/outputs/'
dumps = lambda o: json.dumps(o, indent=1) + '\n'
csv = lambda f: f.to_csv(index=False, na_rep=NA, float_format='%.17g', lineterminator='\n')
table = text.copy()
table['score_ACC'] = -X[:, 6]
table['score_COMBINED'] = oof
new_file(base + 'T03/windows_dalia.csv', csv(table))
new_file(base + 'T03/model_final.json', dumps(m03))
new_file(base + 'T03/thresholds.json', dumps(thr_w))
new_file(base + 'T03/loso_folds.json', dumps(folds))
new_file(base + 'T03/source_arm_summary.csv', csv(sum03))
new_file(base + 'T03/risk_coverage_source.csv', csv(pd.DataFrame(cw)))
new_file(base + 'T03B/moscato_features.csv', csv(mos))
new_file(base + 'T03B/moscato_oof_scores.csv',
         csv(pd.DataFrame(dict(subject=rows.subject, window_i=rows.window_i, score_MOSCATO_ADAPT=mw_oof))))
new_file(base + 'T03B/cnn_oof.csv', (T03B / 'cnn_oof.csv').read_text('utf8'))
mb = dict(old_mb)
mb.update(welch_moscato=mw_model, cnn_combined=cc_model, cnn_moscato=mc_model,
          cnn_combined_folds=cc_folds, cnn_moscato_folds=mc_folds)
new_file(base + 'T03B/models_cnn_arm.json', dumps(mb))
new_file(base + 'T03B/thresholds_t03b.json', dumps({'WELCH': thr_m, 'CNN': thr_c}))
new_file(base + 'T03B/welch_moscato_folds.json', dumps(mw_folds))
new_file(base + 'T03B/source_arm_summary_t03b.csv', csv(sum03b))
new_file(base + 'T03B/risk_coverage_t03b.csv', csv(pd.DataFrame(cm + cc)))
for folder, store in (('welch_moscato', mw_ck), ('cnn_combined', cc_ck), ('cnn_moscato', mc_ck)):
    for user, payload in store.items():
        name = f'{base}T03B/checkpoints/{folder}/{user}.json'
        new_file(name, json.dumps(payload, sort_keys=True) + '\n')
        new_file(name + '.manifest.json', json.dumps({'sha256': sha(OUT / name)}) + '\n')

invariant = {k: gaps[k] for k in ('oof_welch_combined', 'oof_cnn_combined', 'tau_welch_combined', 'tau_cnn_COMBINED',
                                  'tau_welch_sqi', 'tau_cnn_PPG_SQI', 'summary_WELCH_COMBINED', 'summary_CNN_COMBINED',
                                  'summary_WELCH_ACC', 'summary_CNN_ACC', 'summary_WELCH_PPG_SQI',
                                  'summary_CNN_PPG_SQI', 'summary_WELCH_NONE', 'summary_CNN_NONE')}
invariant['tau_acc_ratio_welch'] = abs(thr_w['ACC']['tau'] / old_thr_w['ACC']['tau'] - 64)
invariant['tau_acc_ratio_cnn'] = abs(thr_c['ACC']['tau'] / old_thr_b['CNN']['ACC']['tau'] - 64)
bad = {k: v for k, v in invariant.items() if not v <= 1e-6}
new_file('gate_G4.json', json.dumps(dict(status='PASS' if not bad else 'FAIL', checked=invariant, failed=bad,
                                         all_gaps_to_original=gaps, acc_tau=[old_thr_w['ACC']['tau'], thr_w['ACC']['tau']],
                                         chosen_C=chosen), indent=1))
need(not bad, 'G4_FAIL ' + json.dumps(bad))
print('G4_PASS')
