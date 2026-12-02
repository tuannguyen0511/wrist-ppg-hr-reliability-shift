#!/usr/bin/env python3
"""X06-A3: fidelity gate, then frozen logistic score locks. No target data."""
import csv, hashlib, importlib.util, json, math, os, re, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

SUBJECTS = [f'S{i}' for i in range(1,16)]
ALG_SHA='4393d9c3f69d7e6dee1725e8f0293e57c2052e23246ddcf6106205438af787e2'
G2_SHA='bbd5674fcf41fdb829f86babc80e8b62d0e4a48930c56299e4ebe658c5b3ff71'
ADD_SHA='db3c310291f83804f17e40ff132fbdf5e820614180e9ac55695135cf42253cfb'
MF_SHA='358f5b014c92bff966eeea8dba0fde9c5f5dcd066c4f75008a2072422699d1c1'
FEATURES=['SC','R21','SE','SK','KU','AC','A_RMS','A_SDMAX','A_SC','A_DIST']
KEY=['subject','window_i']
OOF_COLS=KEY+['HR_BELIEF','ENTROPY','STD']
NEW=['belief_oof_scores.csv','models_belief.json','thresholds_belief.json','G2C_LOCKS.json','SHA256SUMS_A2.txt']

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def check(p,h): require(sha(p)==h.lower(),'HASH_FAIL '+str(p))
def safe(base,name):
    p=Path(name.replace('\\','/'))
    require(not p.is_absolute() and '..' not in p.parts and ':' not in str(p),'UNSAFE_PATH')
    q=base/p
    require(q.resolve().is_relative_to(base.resolve()),'UNSAFE_RESOLVED_PATH')
    # Hash-only verification of G2-listed T03B locks is explicitly authorized.
    require(not any(s.lower() in ('hr.csv','ibi.csv') or 'galaxy' in s.lower() or 'wesad' in s.lower() for s in p.parts),'PROHIBITED_PATH')
    return q

def parse_sums(path):
    out={}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        h,n=line.split(maxsplit=1);n=n.lstrip('*').replace('\\','/')
        require(re.fullmatch('[0-9a-fA-F]{64}',h) and n not in out,'BAD_MANIFEST')
        out[n]=h.lower()
    return out

def verify_sums(base, path, count):
    d=parse_sums(path);require(len(d)==count,'MANIFEST_COUNT_FAIL '+str(path))
    for n,h in d.items(): check(safe(base,n),h)
    return d

def write_json(p,obj): p.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def write_sums(p,d): p.write_text(''.join(f'{h}  {n}\n' for n,h in sorted(d.items())),encoding='utf-8')
def load_alg(p):
    check(p,ALG_SHA);sp=importlib.util.spec_from_file_location('frozen_t03_algorithms',p);a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
    require(a.FEATURES==FEATURES and tuple(a.C_GRID)==(.01,.1,1.,10.),'ALGORITHM_CONFIG_FAIL');return a

def validate_folds(folds,subjects):
    require(len(folds)==len(subjects) and {f['held_out'] for f in folds}==set(subjects),'FOLD_SET_FAIL')
    for f in folds:
        require(len(f['train_subjects'])==len(subjects)-1 and set(f['train_subjects'])==set(subjects)-{f['held_out']},'FOLD_TRAIN_SET_FAIL')

def read_t03(path):
    # T03 fmt() writes NOT_AVAILABLE for None/non-finite values.
    numeric=['HR_ECG']+FEATURES
    return pd.read_csv(path,usecols=KEY+['t_start_s','ecg_valid']+numeric,
                       na_values={c:['NOT_AVAILABLE'] for c in numeric},
                       dtype={c:'float64' for c in numeric})

def merge_tables(t,b,subjects):
    require(list(b.columns)==OOF_COLS,'OOF_SCHEMA_FAIL')
    for d in (t,b):
        require(not d[KEY].isna().any().any() and not d.duplicated(KEY).any(),'KEY_FAIL')
        require(set(d.subject)==set(subjects),'SUBJECT_SET_FAIL')
        for s,g in d.groupby('subject'):
            require(np.array_equal(np.sort(g.window_i.to_numpy()),np.arange(len(g))),'WINDOW_GRID_FAIL '+s)
    require(set(t.ecg_valid.unique())<= {'YES','NO'},'ECG_VALID_ENCODING_FAIL')
    d=t.merge(b,on=KEY,how='outer',validate='one_to_one',indicator=True,sort=False)
    require((d['_merge']=='both').all(),'OOF_GRID_MISMATCH')
    d=d.drop(columns='_merge')
    require(np.array_equal(d.t_start_s.to_numpy(),2*d.window_i.to_numpy()),'TIME_GRID_FAIL')
    valid=d.ecg_valid.eq('YES').to_numpy(); missing=~np.isfinite(d.HR_BELIEF.to_numpy(dtype=float))
    require(np.isfinite(d.HR_ECG.to_numpy(dtype=float)[valid]).all(),'ECG_REFERENCE_FAIL')
    require(np.isfinite(d[['ENTROPY','STD']].to_numpy(dtype=float)[~missing]).all(),'UNCERTAINTY_FAIL')
    require(not np.isinf(d[FEATURES].to_numpy(dtype=float)).any(),'FEATURE_INFINITY_FAIL')
    return d,valid,missing

def fidelity(d,valid,missing,subjects):
    usable=valid & ~missing; subs=d.subject.to_numpy(); err=np.abs(d.HR_BELIEF.to_numpy(dtype=float)-d.HR_ECG.to_numpy(dtype=float))
    require(all(np.any(usable & (subs==s)) for s in subjects),'SUBJECT_WITHOUT_FIDELITY_WINDOWS')
    val=float(np.mean([np.mean(err[usable & (subs==s)]) for s in subjects]));require(math.isfinite(val),'FIDELITY_NONFINITE')
    return val,err

def fidelity_pass(mae):
    return math.isfinite(mae) and mae<=7.14

def serial(params,c,tau,a):
    imp,scale,m=params
    import scipy,sklearn
    return dict(model_type='L2_logistic_liblinear',score='P(y=0)',C=float(c),features=list(a.FEATURES),coefficients=m.coef_.tolist(),intercept=m.intercept_.tolist(),classes=m.classes_.tolist(),impute_medians=imp.statistics_.tolist(),scaler_mean=scale.mean_.tolist(),scaler_scale=scale.scale_.tolist(),tau=float(tau),seed=a.SEED,version=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))

def threshold(a,score,subs,valid,missing):
    # Frozen implementation returns an achieved fraction; do not emit it.
    try: tau,_=a.score_threshold(score,subs,valid,missing,coverage=.8)
    except RuntimeError as e: raise RuntimeError(str(e).split(';')[0]) from None
    require(math.isfinite(tau),'TAU_NONFINITE');return float(tau)

def fit_locks(a,d,valid,missing,err,folds,subjects):
    validate_folds(folds,subjects);subs=d.subject.to_numpy();x=d[FEATURES].to_numpy(dtype=float);usable=valid & ~missing
    y=np.full(len(d),-1,dtype=int);y[usable]=(err[usable]>5.).astype(int)
    oof=np.full(len(d),np.nan); chosen={}
    for f in folds:
        sid=f['held_out'];tr=usable & np.isin(subs,f['train_subjects']);te=usable & (subs==sid)
        require(te.any() and set(subs[tr])==set(f['train_subjects']),'OUTER_FOLD_EMPTY '+sid)
        c,_=a.inner_loso_c(x[tr],y[tr],subs[tr],a.C_GRID)
        oof[te]=a.score_model(a.fit_model(x[tr],y[tr],c),x[te]);chosen[sid]=float(c)
    require(np.isfinite(oof[usable]).all() and np.isnan(oof[~usable]).all(),'COMBINED_OOF_FAIL')
    entropy=-d.ENTROPY.to_numpy(dtype=float);entropy[missing]=np.nan
    tc=threshold(a,oof,subs,valid,missing);te=threshold(a,entropy,subs,valid,missing)
    c,_=a.inner_loso_c(x[usable],y[usable],subs[usable],a.C_GRID)
    model=serial(a.fit_model(x[usable],y[usable],c),c,tc,a)
    model['outer_chosen_C']=chosen;model['C_grid']=list(a.C_GRID);model['protocol_sha256']=ADD_SHA
    scores=d[KEY].copy();scores['score_BELIEF_COMBINED']=oof;scores['score_BELIEF_ENTROPY']=entropy
    return scores,{'BELIEF_COMBINED':model,'BELIEF_ENTROPY':{'score':'-ENTROPY','tau':te}}, {'BELIEF_COMBINED':{'tau':tc},'BELIEF_ENTROPY':{'tau':te}}

def preflight(root,stage):
    check(root/'plan/05_Addendum_C_SOTA_estimator.md',ADD_SHA)
    gpath=root/'release/NCHU_5090_A01_repro/G2_LOCKS.json';check(gpath,G2_SHA);g=read(gpath);require(len(g)==20,'G2_COUNT_FAIL')
    for n,h in g.items():check(safe(root,n),h)
    print('G2_LOCKS_PASS=20/20',flush=True)
    verify_sums(root/'outputs/T03',root/'outputs/T03/SHA256SUMS.txt',10);print('T03_SHA_PASS=10/10',flush=True)
    check(root.parent/'Shared_Data/checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv',MF_SHA)
    print('PROSPECTIVE LOCK (X06, 2026-11-25, Director-verified)',flush=True)
    a2=verify_sums(stage,stage/'SHA256SUMS.txt',71)
    for n in NEW:require(not (stage/n).exists(),'A3_OUTPUT_ALREADY_EXISTS '+n)
    actual={p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock')}
    require(actual==set(a2),'A2_STAGE_FILESET_FAIL')
    print('X06_STAGE_SHA_PASS=71/71',flush=True)
    spec=read(stage/'run_spec.json');hand=read(stage/'handoff.json');ledger=read(stage/'checkpoint_ledger.json')
    require(hand['RC']==0 and hand['FOLDS_DONE']==15 and hand['FINAL_MODEL_DONE']=='YES' and hand['MATCHED_WINDOWS']==64697 and hand['UNMATCHED_WINDOWS']==0,'A2_HANDOFF_FAIL')
    require(set(ledger)==set(SUBJECTS+['FINAL']),'CHECKPOINT_LEDGER_FAIL')
    for s,h in ledger.items():
        p=stage/('final_model' if s=='FINAL' else 'fold_models/'+s);check(p/'COMPLETE.json',h)
        m=read(p/'COMPLETE.json');require(m['fold']==s and m['run_id']==sha(stage/'run_spec.json'),'CHECKPOINT_ID_FAIL')
        for n,h2 in m['files'].items():check(safe(p,n),h2)
    check(root/'configs/X06_tf_gpu_probe.lock',spec['gpu_lock_sha256']);check(root/'outputs/T03/loso_folds.json',spec['folds_sha256']);check(root/'outputs/T03/windows_dalia.csv',spec['grid_sha256'])
    require(spec['manifest_sha256']==MF_SHA and spec['OPS']=='OPS-10 (BeliefPPG context padding = OPS-08)','RUN_SPEC_FAIL')
    prospective=read(root/'configs/X06_dalia_prospective_lock.json')
    require(prospective['label']=='PROSPECTIVE LOCK (X06, 2026-11-25, Director-verified)' and prospective['manifest_sha256']==MF_SHA and prospective['historical_anchor'] is False,'PROSPECTIVE_RECORD_FAIL')
    rec=read(stage/'hf2_recovery.json')
    for n,h in rec['s1_model_hashes'].items():check(safe(stage/'fold_models/S1',n),h)
    return a2,spec,hand

def report_text(hand,spec,mae,gate,thresholds=None,locks=None,locksha=None,problem=None):
    lines=['# NCHU_5090_A01-X06-A | BeliefPPG fidelity and G2-C lock','',f'Fidelity gate: {gate}',f'FIDELITY_MAE={mae:.12g} bpm','', '## Training provenance','- BeliefPPG commit: 751cf56f30244d715fdda424cd94f91817beac44','- Training environment: validated WSL2 RTX 5090, TensorFlow 2.21.0, CUDA build 12.5.1.',f"- GPU environment lock SHA-256: {spec['gpu_lock_sha256']}",f"- Runtime: {hand['TOTAL_HOURS']:.12g} h; {hand['TOTAL_HOURS_NOTE']}",f"- Determinism: {hand['DETERMINISM']}",f"- Matched/unmatched windows: {hand['MATCHED_WINDOWS']}/{hand['UNMATCHED_WINDOWS']}",'- OPS-10 (BeliefPPG context padding = OPS-08). Recording is one subject file.','- S1 recovered without retraining using restored best-epoch weights (epoch 70), Director accepted 2026-11-27.','- PROSPECTIVE LOCK (X06, 2026-11-25, Director-verified): '+MF_SHA,'- Fidelity: equal weight per subject, ECG-valid and finite Belief HR windows.','- Score masks: ECG validity from T03; missing HR from BeliefPPG, not Welch.','- COMBINED uses frozen T03 features, imputation, scaling, C grid and nested LOSO; final logistic model uses all 15 subjects.']
    import scipy,sklearn
    lines += [f'- A3 score-fit environment: Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}. Frozen algorithm source unchanged.']
    if thresholds:
        lines+=['','## Score locks',f"TAU_BELIEF_COMBINED={thresholds['BELIEF_COMBINED']['tau']:.17g}",f"TAU_BELIEF_ENTROPY={thresholds['BELIEF_ENTROPY']['tau']:.17g}",'G2C_LOCK_SHA='+locksha,'','## Lock hashes']+[f'- `{n}`: `{h}`' for n,h in sorted(locks.items())]
    if problem:lines+=['','Score-lock stage stopped: '+problem]
    return '\n'.join(lines)+'\n\nDIRECTOR HANDOFF (PROJECT=NCHU_5090_A01, TASK=X06-A)\n'

def main():
    root=Path.cwd();require(root.name=='NCHU_5090_A01','PROJECT_FAIL');stage=root/'outputs/X06_STAGE';report=root/'reports/NCHU_5090_A01-X06-A_REPORT.md'
    require(not report.exists(),'REPORT_ALREADY_EXISTS');a2,spec,hand=preflight(root,stage)
    a=load_alg(root/'src/t03/algorithms.py')
    t=read_t03(root/'outputs/T03/windows_dalia.csv')
    b=pd.read_csv(stage/'dalia_belief_oof.csv');d,valid,missing=merge_tables(t,b,SUBJECTS)
    require(len(d)==64697 and not missing.any(),'A2_ROW_COUNT_OR_MISSING_FAIL')
    require(all(int(spec['counts'][s])==int((d.subject==s).sum()) for s in SUBJECTS),'A2_SUBJECT_COUNT_FAIL')
    for s in SUBJECTS:
        original=pd.read_csv(stage/'fold_models'/s/'oof.csv')
        require(list(original.columns)==OOF_COLS and original[KEY].reset_index(drop=True).equals(b.loc[b.subject==s,KEY].reset_index(drop=True)) and np.array_equal(original[OOF_COLS[2:]].to_numpy(dtype=float),b.loc[b.subject==s,OOF_COLS[2:]].to_numpy(dtype=float)),'AGGREGATE_FOLD_MISMATCH '+s)
    mae,err=fidelity(d,valid,missing,SUBJECTS)
    print(f'FIDELITY_MAE={mae:.12g}',flush=True)
    if not fidelity_pass(mae):
        report.write_text(report_text(hand,spec,mae,'IMPLEMENTATION_FIDELITY_FAIL'),encoding='utf-8')
        print('FIDELITY_GATE=FAIL\nTAU_BELIEF_COMBINED=NOT_RUN\nTAU_BELIEF_ENTROPY=NOT_RUN\nG2C_LOCK_SHA=NOT_CREATED\nRC=40',flush=True);return 40
    print('FIDELITY_GATE=PASS',flush=True)
    folds=read(root/'outputs/T03/loso_folds.json')
    try:scores,models,thresholds=fit_locks(a,d,valid,missing,err,folds,SUBJECTS)
    except Exception as e:
        # No outcome/coverage values in an exception string.
        report.write_text(report_text(hand,spec,mae,'PASS',problem=type(e).__name__),encoding='utf-8');raise
    # Prepare all new files before publishing. Never alter A2 artifacts except the authorized manifest update.
    with tempfile.TemporaryDirectory(prefix='x06_a3_',dir=stage) as tmp:
        p=Path(tmp);scores.to_csv(p/NEW[0],index=False,float_format='%.17g',na_rep='');write_json(p/NEW[1],models);write_json(p/NEW[2],thresholds)
        (p/NEW[4]).write_bytes((stage/'SHA256SUMS.txt').read_bytes())
        locks={f'outputs/X06_STAGE/{n}':h for n,h in a2.items()}
        for n in (NEW[0],NEW[1],NEW[2],NEW[4]):locks[f'outputs/X06_STAGE/{n}']=sha(p/n)
        for n in ['outputs/T03/loso_folds.json','outputs/T03/SHA256SUMS.txt','outputs/T03/windows_dalia.csv','configs/X06_tf_gpu_probe.lock','configs/X06_dalia_prospective_lock.json','plan/05_Addendum_C_SOTA_estimator.md','src/t03/algorithms.py','release/NCHU_5090_A01_repro/G2_LOCKS.json','src/x06/a3/run_a3.py']:
            locks[n]=sha(root/n)
        locks['../Shared_Data/checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv']=MF_SHA
        write_json(p/NEW[3],locks);locksha=sha(p/NEW[3]);updated={**a2,**{n:sha(p/n) for n in NEW}}
        write_sums(p/'SHA256SUMS.txt',updated)
        text=report_text(hand,spec,mae,'PASS',thresholds,locks,locksha)
        (p/'report.md').write_text(text,encoding='utf-8')
        for n,h in a2.items():check(stage/n,h)
        # Roll back on ordinary exceptions; interruption recovery is explicit, not silent.
        published=[];old=(stage/'SHA256SUMS.txt').read_bytes();report_written=False
        try:
            for n in NEW:
                require(not (stage/n).exists(),'PUBLISH_COLLISION');os.replace(p/n,stage/n);published.append(n)
            os.replace(p/'SHA256SUMS.txt',stage/'SHA256SUMS.txt')
            verify_sums(stage,stage/'SHA256SUMS.txt',76)
            with report.open('x',encoding='utf-8') as f:f.write(text)
            report_written=True
        except BaseException:
            if report_written:report.unlink()
            (stage/'SHA256SUMS.txt').write_bytes(old)
            for n in published:(stage/n).unlink()
            raise
    print('TAU_BELIEF_COMBINED='+format(thresholds['BELIEF_COMBINED']['tau'],'.17g'))
    print('TAU_BELIEF_ENTROPY='+format(thresholds['BELIEF_ENTROPY']['tau'],'.17g'))
    print('G2C_LOCK_SHA='+locksha+'\nX06_STAGE_SHA_PASS=76/76\nRC=0');return 0

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:
        # Safe diagnostic: source locations only, never data values or loss statistics.
        import traceback
        for frame in traceback.extract_tb(e.__traceback__):
            print('A3_ERROR_LOCATION='+Path(frame.filename).name+':'+str(frame.lineno)+':'+frame.name,flush=True)
        # Do not print numerical losses or achieved fractions from frozen methods.
        print('A3_STOP='+type(e).__name__+': '+str(e).split(';')[0] if isinstance(e,(RuntimeError,FileNotFoundError)) else 'A3_STOP='+type(e).__name__,flush=True)
        print('TAU_BELIEF_COMBINED=NOT_LOCKED\nTAU_BELIEF_ENTROPY=NOT_LOCKED\nG2C_LOCK_SHA=NOT_CREATED\nRC=1',flush=True);sys.exit(1)
