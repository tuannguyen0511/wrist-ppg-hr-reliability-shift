"""T03 DaLiA-only source development. The G1 agreement check is a hard STOP gate.
Scientific parameters are frozen in ORDER_NCHU_5090_A01-T03.md.
"""
from __future__ import annotations
import argparse, csv, datetime as dt, hashlib, json, os, pathlib, pickle, re, sys, time, traceback, zipfile
import numpy as np
import pandas as pd
from scipy import signal
import sklearn, scipy
from algorithms import (FEATURES,C_GRID,SEED,resample25,ecg_defect_intervals,detect_rpeaks,
                        ecg_windows,ppg_hr_features,fit_model,score_model,inner_loso_c,
                        score_threshold,rank_keep,weighted_quantile,weighted_mae)

PID='NCHU_5090_A01';TASK='NCHU_5090_A01-T03'
PLAN_SHA='a687e628c23cae09c7ada8157de920032c98f25c0ff09424a09bd32c30f9c6d0'
PKL_KEYS=['signal','label','activity']; FREQ={'BVP':64,'ACC':32,'ECG':700,'activity':4}
NA='NOT_AVAILABLE'


def install_file_open_guard(opened):
    """CPython audit hook: fail closed on any attempt to open GalaxyPPG signal paths.
    Audit only project/shared file paths; never records file contents.
    """
    def handler(event,args):
        if event!='open' or not args:return
        name=args[0]
        if not isinstance(name,(str,bytes,os.PathLike)):return
        name=os.fsdecode(name)
        normal=name.replace('\\','/')
        if 'GalaxyPPG_zenodo14635823'.casefold() in normal.casefold():
            raise RuntimeError('GALAXYPPG_FILE_OPEN_ATTEMPT_BLOCKED:'+normal)
        if 'NCHU_5090_Research' in normal or 'Shared_Data' in normal:
            opened.add(normal)
    sys.addaudithook(handler)


def utc():return dt.datetime.now(dt.timezone.utc).isoformat()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        while c:=f.read(4*1024*1024):h.update(c)
    return h.hexdigest()
def jwrite(p,o):
    data=json.dumps(o,indent=2,sort_keys=True,allow_nan=False,default=json_default)+'\n'
    safe_write(p,data)
def json_default(o):
    if isinstance(o,np.integer):return int(o)
    if isinstance(o,np.floating):return float(o)
    raise TypeError(str(type(o)))
def safe_write(p,content):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.is_file():
        if p.read_bytes()!=content.encode('utf-8'):raise RuntimeError('OUTPUT_CONFLICT_NO_OVERWRITE: '+str(p))
        return
    tmp=p.with_suffix(p.suffix+'.tmp')
    if tmp.exists():raise RuntimeError('STALE_TMP_CONFLICT: '+str(tmp))
    with open(tmp,'x',encoding='utf-8',newline='') as f:f.write(content)
    os.replace(tmp,p)
def write_file_open_audit(out, opened):
    """Write a deterministic input-open audit, independent of output/checkpoint reads.

    The CPython audit hook always blocks GalaxyPPG file opens. Each resume
    re-reads checkpoints/output files; those are *generated artifacts*, not
    source inputs and must not alter the immutable input-open manifest.
    """
    input_paths = []
    for raw in opened:
        norm = raw.replace('\\', '/')
        lowered = norm.casefold()
        # Runtime-generated outputs are not source input files; their file-open
        # events are covered by the per-run log and exact output hashes.
        if '/outputs/t03/' in lowered or '/reports/' in lowered or '/logs/' in lowered:
            continue
        if 'galaxyppg_zenodo14635823' in lowered:
            raise RuntimeError('GALAXYPPG_FILE_OPEN_AUDIT_VIOLATION')
        input_paths.append(norm)
    content = '\n'.join(sorted(set(input_paths))) + '\nGALAXYPPG_OPEN_COUNT=0\n'
    safe_write(out/'FILE_OPEN_AUDIT.txt', content)
    print('T03_INPUT_FILE_OPEN_AUDIT_PASS inputs='+str(len(set(input_paths))),flush=True)


def csv_write(p,fields,rows):
    import io
    io_=io.StringIO();w=csv.DictWriter(io_,fieldnames=fields,extrasaction='ignore',lineterminator='\n')
    w.writeheader()
    for r in rows:w.writerow({k:fmt(r.get(k)) for k in fields})
    safe_write(p,io_.getvalue())
def fmt(x):
    if x is None:return NA
    if isinstance(x,(float,np.floating)) and not np.isfinite(x):return NA
    if isinstance(x,(float,np.floating)):return f'{float(x):.12g}'
    if isinstance(x,(bool,np.bool_)):return 'YES' if x else 'NO'
    return str(x)


def ctx(root,shared):
    if not(root/'PROJECT_STATE.md').is_file():raise RuntimeError('PROJECT_CONTEXT_UNVERIFIED: STATE_MISSING')
    st=(root/'PROJECT_STATE.md').read_text('utf-8')
    if PID not in st or TASK not in st or 'G1' not in st:
        raise RuntimeError('PROJECT_CONTEXT_MISMATCH: BLOCKED')
    plan=root/'plan'/'02_Ke_hoach_v3_reframe_A.md'
    if not plan.is_file() or digest(plan)!=PLAN_SHA:raise RuntimeError('FROZEN_PLAN_SHA_MISMATCH')
    if 'FROZEN G1' not in st:raise RuntimeError('G1_NOT_CONFIRMED')
    # Verify registry only, explicitly never open a GalaxyPPG signal path.
    # T02's original device_sampling.csv had a documented device-classifier defect.
    # Use its corrected HF3 derived_timeline.csv registry, not the flawed T02 CSV.
    registry=root/'outputs'/'T02_HF3'/'derived_timeline.csv'
    if not registry.is_file():raise RuntimeError('T02_HF3_DEVICE_REGISTRY_MISSING')
    with registry.open(newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    required={('e4','BVP'):64,('e4','ACC'):32,('galaxy','PPG'):25,('galaxy','ACC'):25}
    for key,rate in required.items():
        candidates=[r for r in rows if (r.get('device'),r.get('signal'))==key]
        if not candidates or any(float(r.get('declared_fs_hz','nan'))!=rate for r in candidates):
            raise RuntimeError('T02_HF3_SAMPLING_REGISTRY_MISMATCH:'+str(key))
    print('T03_T02_HF3_SAMPLING_REGISTRY_PASS (text only, no Galaxy signals opened)',flush=True)
    print('T03_CONTEXT_PASS PROJECT='+PID+' GATE=G1 PLAN_SHA256='+PLAN_SHA,flush=True)
    # Verified extracted manifest, no writes. Verify paths in the CSV and actual set.
    folder=shared/'extracted'/'PPG-DaLiA_UCI495'
    mf=shared/'checksums'/'PPG-DaLiA_UCI495_extracted_manifest.tsv'
    if not folder.is_dir() or not mf.is_file():raise RuntimeError('DALIA_EXTRACT_OR_MANIFEST_MISSING')
    with mf.open(newline='',encoding='utf-8') as f: entries=list(csv.DictReader(f,delimiter='\t'))
    if not entries:raise RuntimeError('EMPTY_EXTRACT_MANIFEST')
    listed=set()
    for item in entries:
        rel=pathlib.PurePosixPath(item['path'])
        if rel.is_absolute() or '..' in rel.parts:raise RuntimeError('UNSAFE_EXTRACT_MANIFEST')
        p=folder.joinpath(*rel.parts)
        listed.add(p.relative_to(folder).as_posix())
        if not p.is_file() or p.stat().st_size!=int(item['size_bytes']) or digest(p)!=item['sha256']:
            raise RuntimeError('EXTRACTED_MANIFEST_HASH_FAIL: '+item['path'])
    observed={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
    if observed!=listed:raise RuntimeError('EXTRACTED_MANIFEST_FILESET_MISMATCH')
    print('T03_EXTRACTED_MANIFEST_PASS files='+str(len(entries)),flush=True)
    paths=sorted([p for p in folder.rglob('*.pkl') if re.fullmatch(r'S(?:[1-9]|1[0-5])',p.stem)],key=lambda p:int(p.stem[1:]))
    if len(paths)!=15 or [p.stem for p in paths]!=[f'S{i}' for i in range(1,16)]:
        raise RuntimeError('EXPECTED_15_DALIA_PICKLES')
    return paths


def pkl_load(p,audit):
    if 'GalaxyPPG_zenodo14635823'.casefold() in str(p).casefold():raise RuntimeError('GALAXY_SIGNAL_OPEN_BLOCKED')
    audit.add(str(p.resolve()))
    with open(p,'rb') as f:r=pickle.load(f,encoding='latin1')
    if not isinstance(r,dict) or any(k not in r for k in PKL_KEYS):raise RuntimeError('DALIA_SCHEMA_MISSING: '+p.stem)
    return r


def normalized(r,subject):
    v=r['signal']; wrist=v['wrist'];chest=v['chest']
    bvp=np.asarray(wrist['BVP'],float).ravel();acc=np.asarray(wrist['ACC'],float)
    ecg=np.asarray(chest['ECG'],float).ravel()
    labels=np.asarray(r['label'],float).ravel();activity=np.asarray(r['activity']).ravel()
    if acc.ndim!=2 or acc.shape[1]!=3:raise RuntimeError('ACC_SHAPE_INVALID:'+subject)
    if len(labels)<1 or len(activity)<1 or len(bvp)<200 or len(ecg)<5600:raise RuntimeError('MISSING_DATA:'+subject)
    seconds=min(len(bvp)/64,len(acc)/32,len(ecg)/700)
    # Full simultaneous extent from 0s. Deliberately no implicit padding/cropping to force matches.
    nwin=int(np.floor((seconds-8)/2+1e-9))+1
    if nwin!=len(labels):raise RuntimeError(f'WINDOW_LABEL_COUNT_MISMATCH:{subject}:computed={nwin}:labels={len(labels)}:signal_s={seconds:.6f}')
    if not np.all(np.isfinite(labels)):
        raise RuntimeError('DALIA_LABEL_NOT_FINITE:'+subject)
    return bvp,acc,ecg,labels,activity


def steady_flags(act,nw):
    # 4-Hz sample transitions; only evidence inside known activity-recording length.
    change=np.flatnonzero(act[1:]!=act[:-1])+1
    transition=change/4.
    activity=[];steady=[]
    for i in range(nw):
        start=2*i;end=start+8
        at=int(np.floor((start+4)*4))
        activity.append(str(act[min(at,len(act)-1)]))
        steady.append(not np.any((transition>=max(0,start-30))&(transition<=end+30)))
    return activity,steady


def stage_ecg(path,out,script_sha,audit):
    subject=path.stem;cp=out/'checkpoints'/f'ecg_{subject}.json';sha=cp.with_suffix('.sha256')
    if cp.exists() or sha.exists():
        if not(cp.is_file() and sha.is_file() and digest(cp)==sha.read_text('ascii').strip()):
            raise RuntimeError('ECG_CHECKPOINT_CONFLICT:'+subject)
        doc=json.loads(cp.read_text('utf-8'))
        if doc.get('script_sha')!=script_sha or doc.get('algorithm_sha')!=digest(pathlib.Path(__file__).with_name('algorithms.py')) or doc.get('pkl_sha')!=digest(path):
            raise RuntimeError('ECG_CHECKPOINT_VERSION_MISMATCH:'+subject)
        print('T03_ECG_REUSED_VERIFIED',subject,flush=True)
        return doc['rows']
    r=pkl_load(path,audit);bvp,acc,ecg,labels,act=normalized(r,subject)
    n=len(labels);activities,steady=steady_flags(act,n)
    flat,extrema=ecg_defect_intervals(ecg)
    peaks=detect_rpeaks(ecg)
    info=ecg_windows(peaks,flat,extrema,n)
    rows=[]
    for i,(valid,reason,hr,nr) in enumerate(info):
        rows.append(dict(subject=subject,window_i=i,t_start_s=2*i,activity=activities[i],steady=steady[i],
            ecg_valid=valid,ecg_reason=reason,n_rpeaks=nr,HR_ECG=hr,label_HR=float(labels[i]),
            label_minus_HR_ECG=(float(labels[i])-hr) if valid else None,
            source_note='HARDWARE_ISSUE_PER_README' if subject=='S6' else 'NONE'))
    doc=dict(subject=subject,script_sha=script_sha,algorithm_sha=digest(pathlib.Path(__file__).with_name('algorithms.py')),pkl_sha=digest(path),rows=rows)
    jwrite(cp,doc);safe_write(sha,digest(cp)+'\n')
    print('T03_ECG_SUBJECT',subject,'windows',n,'valid',sum(x['ecg_valid'] for x in rows),flush=True)
    return rows


def agreement(rows):
    subs=sorted({r['subject'] for r in rows},key=lambda x:int(x[1:]));out=[];all_diffs=[];mas=[]
    for sub in subs:
        rs=[r for r in rows if r['subject']==sub];v=[r for r in rs if r['ecg_valid']]
        diffs=np.array([r['label_minus_HR_ECG'] for r in v],float)
        mae=float(np.mean(np.abs(diffs))) if len(diffs) else float('nan')
        bias=float(np.mean(diffs)) if len(diffs) else float('nan')
        sd=float(np.std(diffs,ddof=1)) if len(diffs)>1 else float('nan')
        mas.append(mae);all_diffs.extend(diffs.tolist())
        out.append(dict(subject=sub,n_total=len(rs),n_ecg_valid=len(v),ecg_valid_fraction=len(v)/len(rs),
                        mae_bpm=mae,bland_altman_bias_bpm=bias,
                        bland_altman_loa_low_bpm=bias-1.96*sd if np.isfinite(sd) else None,
                        bland_altman_loa_high_bpm=bias+1.96*sd if np.isfinite(sd) else None,
                        agree_mae_le_2_bpm=np.isfinite(mae) and mae<=2.0,
                        source_note='HARDWARE_ISSUE_PER_README' if sub=='S6' else 'NONE'))
    passed_subjects=sum(x['agree_mae_le_2_bpm'] for x in out)
    avg=float(np.mean(mas)) if all(np.isfinite(mas)) else float('nan')
    res=passed_subjects>=13 and np.isfinite(avg) and avg<=1.5
    return out,res,passed_subjects,avg


def stage_ppg(path,out,script_sha,audit):
    subject=path.stem;cp=out/'checkpoints'/f'features_{subject}.json';sha=cp.with_suffix('.sha256')
    if cp.exists() or sha.exists():
        if not(cp.is_file() and sha.is_file() and digest(cp)==sha.read_text('ascii').strip()):raise RuntimeError('FEATURE_CHECKPOINT_CONFLICT:'+subject)
        doc=json.loads(cp.read_text('utf-8'))
        if doc['script_sha']!=script_sha or doc.get('algorithm_sha')!=digest(pathlib.Path(__file__).with_name('algorithms.py')) or doc['pkl_sha']!=digest(path):raise RuntimeError('FEATURE_CHECKPOINT_VERSION_MISMATCH:'+subject)
        print('T03_FEATURES_REUSED_VERIFIED',subject,flush=True)
        return doc['rows']
    r=pkl_load(path,audit);bvp,acc,ecg,labels,act=normalized(r,subject)
    # Filter BVP before resampling or resample first? Locked: BVP at 25Hz band-pass 0.5-4Hz on whole session.
    bvp25=resample25(bvp,64);acc25=resample25(acc,32)  # Stored in g; see CORRECTION.md.
    sos=signal.butter(4,[.5,4.0],fs=25,btype='bandpass',output='sos')
    bvp25=signal.sosfiltfilt(sos,bvp25)
    rows=[]
    for i in range(len(labels)):
        a=50*i;b=a+200
        if b>len(bvp25) or b>len(acc25):raise RuntimeError('WINDOW_25HZ_LENGTH_MISMATCH:'+subject)
        hr,features=ppg_hr_features(bvp25[a:b],acc25[a:b])
        row=dict(subject=subject,window_i=i,HR_PPG=hr if np.isfinite(hr) else None,
                 ppg_missing=not np.isfinite(hr),**{k:features[k] if np.isfinite(features[k]) else None for k in FEATURES})
        rows.append(row)
        if i and i%3000==0:print('T03_PPG_PROGRESS',subject,f'{i}/{len(labels)}',flush=True)
    doc=dict(subject=subject,script_sha=script_sha,algorithm_sha=digest(pathlib.Path(__file__).with_name('algorithms.py')),pkl_sha=digest(path),rows=rows)
    jwrite(cp,doc);safe_write(sha,digest(cp)+'\n')
    print('T03_FEATURES_SUBJECT',subject,len(rows),flush=True)
    return rows


def boot_p90(values,subs,keep,seed,iterations=2000):
    v=np.asarray(values,float);s=np.asarray(subs,dtype=str);keep=np.asarray(keep,dtype=bool)
    good=keep&np.isfinite(v)
    vv=v[good];ss=s[good]
    ids=np.unique(ss)
    if not len(ids):return float('nan'),float('nan')
    order=np.argsort(vv,kind='stable');vv=vv[order];ss=ss[order]
    counts=np.array([np.sum(ss==id) for id in ids],dtype=float)
    lookup=np.searchsorted(ids,ss)
    rng=np.random.default_rng(seed)
    res=[]
    for _ in range(iterations):
        boot=rng.integers(0,len(ids),size=len(ids))
        cnt=np.bincount(boot,minlength=len(ids))
        w=cnt[lookup]/counts[lookup] / len(ids)
        c=np.cumsum(w)
        res.append(float(vv[min(int(np.searchsorted(c,.9,'left')),len(vv)-1)]))
    return tuple(np.quantile(res,[.025,.975]).tolist())


def report_out(root,script_sha,status,notes,metrics=None):
    out=root/'outputs'/'T03';rep=root/'reports'/f'{TASK}_REPORT.md'
    path=str(rep)
    header=f'''# EXECUTOR REPORT | {TASK}

- PROJECT_ID: {PID}
- TASK_ID: {TASK}
- TECHNICAL_STATUS: {status}
- UTC: SEE_EXECUTION_LOG (report idempotent)
- SCRIPT_SHA256: {script_sha}
- ALGORITHMS_SHA256: {digest(pathlib.Path(__file__).with_name('algorithms.py'))}
- FROZEN_PLAN_SHA256: {PLAN_SHA}
- ENVIRONMENT: Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}; OS={os.name}
- DATA: PPG-DaLiA ONLY, S1–S15; extracted checksums verified.
- GALAXYPPG_SIGNAL_FILES_OPENED: NO, file-open audit required.
- LOCKED_ITEMS_UNCHANGED: source/raw, extracted, T02/HF1-HF4, plan, state, manuscript.
- MOSCATO: DEFERRED_T03B
- AGREEMENT_GATE: {notes.get('agreement','NOT_RUN')}
- ECG_VALID_FRACTION: {notes.get('ecg_valid_fraction','NOT_RUN')}
- TAU_COMBINED: {notes.get('tau_combined','NOT_RUN')}
- TAU_ACC: {notes.get('tau_acc','NOT_RUN')}
- TAU_PPG_SQI: {notes.get('tau_sqi','NOT_RUN')}
- SOURCE_E2_P90: {notes.get('source_p90','NOT_RUN')}
- SOURCE_E2_P90_CI95: {notes.get('source_ci95','NOT_RUN')}
- REASON: {notes.get('reason','NONE')}

## Outputs

Outputs folder: `{str(out)}`

## Technical details

{json.dumps(notes,indent=2,sort_keys=True,ensure_ascii=False)}

## Director handoff

DIRECTOR HANDOFF | {TASK} | G2 DECISION REQUIRED

Project root: `{str(root)}`
Read `{path}`, `{str(out/'agreement.csv')}`, `{str(out/'windows_dalia.csv')}`, `{str(out/'model_final.json')}` if produced, `{str(out/'thresholds.json')}` if produced, and `{str(out/'FILE_OPEN_AUDIT.txt')}`.
Agreement gate: {notes.get('agreement','NOT_RUN')}.
Open decision: Review the ECG agreement STOP rule and, only if PASS and T03B comparator is complete, approve an explicit G2 lock of model, split, tau and config. If STOP, decide whether to amend detector or reorient (no automated tuning). Do not unlock T04/GalaxyPPG without G2.
'''
    safe_write(rep,header)
    return rep


def output_checksums(out):
    files=[p for p in sorted(out.iterdir()) if p.is_file() and p.name!='SHA256SUMS.txt']
    safe_write(out/'SHA256SUMS.txt',''.join(f'{digest(p)}  {p.name}\n' for p in files))
    print('T03_OUTPUT_SHA256_PASS',flush=True)


def make_bundle(root):
    out=root/'outputs'/'T03';report=root/'reports'/f'{TASK}_REPORT.md'
    base=pathlib.Path(os.environ.get('T03_SYNTHETIC_DOWNLOAD_BASE', str(pathlib.Path.home()/'Downloads')))
    bundle=base/'NCHU_5090_A01_T03_REVIEW_BUNDLE.zip'
    bundle.parent.mkdir(parents=True,exist_ok=True)
    files=[report]+[p for p in out.iterdir() if p.is_file()]
    if bundle.exists():
        with zipfile.ZipFile(bundle) as z:
            expected={('reports/' if p==report else 'outputs/T03/')+p.name:digest(p) for p in files}
            actual={name:hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}
            if actual!=expected:raise RuntimeError('REVIEW_BUNDLE_CONFLICT_NO_OVERWRITE:'+str(bundle))
        print('T03_REVIEW_BUNDLE_REUSED_VERIFIED',str(bundle),'SHA256',digest(bundle),flush=True)
        return bundle
    with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for p in files:z.write(p,arcname=('reports/' if p==report else 'outputs/T03/')+p.name)
    print('T03_REVIEW_BUNDLE_PASS',str(bundle),'SHA256',digest(bundle),flush=True)
    return bundle


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--shared',required=True)
    args=parser.parse_args();root=pathlib.Path(args.root);shared=pathlib.Path(args.shared)
    script_sha=digest(pathlib.Path(__file__));out=root/'outputs'/'T03';out.mkdir(parents=True,exist_ok=True)
    opened=set();install_file_open_guard(opened);paths=ctx(root,shared); notes={'n_subjects':15,'agreement':'NOT_RUN','reason':'NONE'}
    try:
        all_ecg=[]
        for i,p in enumerate(paths,1):
            all_ecg+=stage_ecg(p,out,script_sha,opened)
            print('T03_ECG_PROGRESS',f'{i}/15',flush=True)
        agr,gate,passed,avg=agreement(all_ecg)
        fields=list(agr[0]);csv_write(out/'agreement.csv',fields,agr)
        ecg_frac=float(np.mean([r['ecg_valid_fraction'] for r in agr]))
        notes.update(agreement='PASS' if gate else 'STOP',agreement_subjects_pass=passed,
                     agreement_subject_weighted_mae_bpm=avg,ecg_valid_fraction=ecg_frac)
        print('T03_AGREEMENT_GATE',notes['agreement'],'subjects_pass',passed,'of_15','subject_mae',fmt(avg),flush=True)
        if not gate:
            notes['reason']='B4_AGREEMENT_STOP_NOT_MET'
            csv_write(out/'windows_dalia.csv',sorted(all_ecg[0]),all_ecg)
            write_file_open_audit(out, opened)
            safe_write(out/'config_t03.yaml','project_id: NCHU_5090_A01\ntask_id: NCHU_5090_A01-T03\nstatus: B4_STOP\n')
            report_out(root,script_sha,'STOP_AT_B4_AGREEMENT_GATE',notes)
            output_checksums(out);make_bundle(root)
            print('T03_STOP_GATE: B4_AGREEMENT_FAIL; NO_PPG_HR_OR_TRAINING_EXECUTED',flush=True)
            return 20
        # Agreement passed. Must still not tune ECG detection to labels.
        feature_rows=[]
        for i,p in enumerate(paths,1):
            feature_rows+=stage_ppg(p,out,script_sha,opened)
            print('T03_FEATURE_PROGRESS',f'{i}/15',flush=True)
        fidx={(r['subject'],r['window_i']):r for r in feature_rows}
        for r in all_ecg:
            ff=fidx[(r['subject'],r['window_i'])];r.update({k:ff[k] for k in ['HR_PPG','ppg_missing',*FEATURES]})
            r['err_bpm']=abs(r['HR_PPG']-r['HR_ECG']) if r['ecg_valid'] and r['HR_PPG'] is not None else None
            r['y_error_gt5']=int(r['err_bpm']>5) if r['err_bpm'] is not None else None
            r['score_NONE']=1.0
            r['score_ACC']=-r['A_RMS'] if r['A_RMS'] is not None else None
            r['score_PPG_SQI']=r['SC']
            r['score_COMBINED']=None
        subs=np.asarray([r['subject'] for r in all_ecg]);n=len(subs)
        X=np.array([[np.nan if r[k] is None else r[k] for k in FEATURES] for r in all_ecg],float)
        valid=np.asarray([r['ecg_valid'] for r in all_ecg]);missing=np.asarray([r['ppg_missing'] for r in all_ecg])
        usable=valid & (~missing); y=np.array([r['y_error_gt5'] if r['y_error_gt5'] is not None else -1 for r in all_ecg])
        ids=[f'S{i}' for i in range(1,16)];oof=np.full(n,np.nan)
        folds=[]
        for i,sid in enumerate(ids,1):
            tr=usable&(subs!=sid);te=usable&(subs==sid)
            if not np.any(te):raise RuntimeError('OUTER_HOLDOUT_HAS_NO_USABLE_WINDOWS:'+sid)
            assert not np.any(subs[tr]==sid)
            c,losses=inner_loso_c(X[tr],y[tr],subs[tr],C_GRID)
            model=fit_model(X[tr],y[tr],c)
            oof[te]=score_model(model,X[te])
            folds.append(dict(held_out=sid,train_subjects=[s for s in ids if s!=sid],chosen_C=c,inner_subject_mean_log_loss=losses,
                              n_train=int(np.sum(tr)),n_test=int(np.sum(te))))
            print('T03_NESTED_LOSO',i,'/15',sid,'C',c,flush=True)
        if not np.all(np.isfinite(oof[usable])):raise RuntimeError('OOF_MISSING_USABLE_SCORES')
        for i,r in enumerate(all_ecg):r['score_COMBINED']=float(oof[i]) if np.isfinite(oof[i]) else None
        jwrite(out/'loso_folds.json',folds)
        scores={k:np.array([float(r[f'score_{k}']) if r[f'score_{k}'] is not None else np.nan for r in all_ecg]) for k in ('ACC','PPG_SQI','COMBINED')}
        thresholds={}
        for k,s in scores.items():
            tau,cov=score_threshold(s,subs,valid,missing)
            thresholds[k]=dict(tau=tau,subject_weighted_coverage=cov,target=.8,tolerance=.001)
            print('T03_TAU',k,fmt(tau),'coverage',fmt(cov),flush=True)
        notes.update(tau_combined=thresholds['COMBINED']['tau'],tau_acc=thresholds['ACC']['tau'],tau_sqi=thresholds['PPG_SQI']['tau'])
        jwrite(out/'thresholds.json',thresholds)
        c_final,lo=inner_loso_c(X[usable],y[usable],subs[usable],C_GRID)
        imp,scaler,model=fit_model(X[usable],y[usable],c_final)
        final_score=np.full(n,np.nan);final_score[usable]=score_model((imp,scaler,model),X[usable])
        final_cov=float(np.mean([np.mean(final_score[(subs==a)&valid]>=thresholds['COMBINED']['tau']) for a in ids]))
        model_data=dict(model_type='L2_logistic_liblinear',score='P(y=0)',C=c_final,features=FEATURES,
            coefficients=model.coef_.tolist(),intercept=model.intercept_.tolist(),classes=model.classes_.tolist(),
            impute_medians=imp.statistics_.tolist(),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
            tau=thresholds['COMBINED']['tau'],in_sample_coverage_at_tau=final_cov,inner_loso_subject_log_loss=lo,
            seed=SEED,version={'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},
            protocol_sha256=PLAN_SHA)
        jwrite(out/'model_final.json',model_data)
        # Full-source rank coverage; tie by subject and timestamp. No target-data access.
        times=np.array([r['window_i'] for r in all_ecg]);errs=np.array([r['err_bpm'] if r['err_bpm'] is not None else np.nan for r in all_ecg])
        methods=dict(NONE=np.ones(n),ACC=scores['ACC'],PPG_SQI=scores['PPG_SQI'],COMBINED=scores['COMBINED'])
        group_fields={'ALL':np.ones(n,dtype=bool),'STEADY':np.array([r['steady'] for r in all_ecg])}
        for a in ids:group_fields['SUBJECT_'+a]=subs==a
        for a in sorted(set(r['activity'] for r in all_ecg)):group_fields['ACTIVITY_'+a]=np.array([r['activity']==a for r in all_ecg])
        summary=[];curves=[]
        for group,mask in group_fields.items():
            if not np.any(mask&valid):continue
            use=mask&valid
            for method,ss in methods.items():
                try:
                    chosen,cov=rank_keep(ss,subs,times,use,missing,.8)
                    p90=weighted_quantile(errs[chosen],subs[chosen],.9)
                    mae=weighted_mae(errs[chosen],subs[chosen]);med=weighted_quantile(errs[chosen],subs[chosen],.5)
                    tau=thresholds.get(method,{}).get('tau',None)
                    if tau is None:coverage_tau=None
                    else:coverage_tau=float(np.mean([np.sum((subs==a)&use&np.isfinite(ss)&(ss>=tau)&(~missing))/np.sum((subs==a)&use)
                                                   for a in set(subs[use])]))
                    ci=(None,None)
                    if group in ('ALL','STEADY'):
                        ci=boot_p90(errs,subs,chosen,SEED,2000)
                    summary.append(dict(scope=group,method=method,ECG_valid_windows=int(np.sum(use)),kept_windows=int(np.sum(chosen)),
                        rank_coverage=cov,coverage_at_tau=coverage_tau,p90_bpm=p90,p90_ci_low_bpm=ci[0],p90_ci_high_bpm=ci[1],
                        mae_bpm=mae,median_absolute_error_bpm=med,subjects=int(len(set(subs[use])))))
                    if group in ('ALL','STEADY'):
                        for pct in range(60,101):
                            try:
                                kc,cv=rank_keep(ss,subs,times,use,missing,pct/100.)
                                curves.append(dict(scope=group,method=method,target_coverage=pct/100.,actual_coverage=cv,
                                      p90_bpm=weighted_quantile(errs[kc],subs[kc],.9),kept_windows=int(np.sum(kc)),
                                      subjects=int(len(set(subs[use])))))
                            except RuntimeError as exc:
                                curves.append(dict(scope=group,method=method,target_coverage=pct/100.,actual_coverage=None,
                                      p90_bpm=None,kept_windows=None,subjects=int(len(set(subs[use]))),reason=str(exc)))
                except RuntimeError as exc:
                    summary.append(dict(scope=group,method=method,ECG_valid_windows=int(np.sum(use)),subjects=int(len(set(subs[use]))),
                                        reason='NOT_AVAILABLE:'+str(exc)))
            print('T03_GROUP_DONE',group,flush=True)
        rows_main=[r for r in summary if r['scope']=='ALL' and r['method']=='COMBINED']
        if rows_main:
            notes['source_p90']=rows_main[0].get('p90_bpm','NOT_AVAILABLE')
            notes['source_ci95']=[rows_main[0].get('p90_ci_low_bpm'),rows_main[0].get('p90_ci_high_bpm')]
        fields=sorted({k for r in all_ecg for k in r})
        csv_write(out/'windows_dalia.csv',fields,all_ecg)
        csv_write(out/'source_arm_summary.csv',sorted({k for r in summary for k in r}),summary)
        csv_write(out/'risk_coverage_source.csv',sorted({k for r in curves for k in r}),curves)
        jwrite(out/'split_manifest.json',dict(gate='G1',source_subjects=ids,outer_folds=folds,
                 note='No GalaxyPPG signal paths permitted; no target error accessed',protocol_sha256=PLAN_SHA))
        safe_write(out/'config_t03.yaml',f'project_id: {PID}\ntask_id: {TASK}\nplan_sha256: {PLAN_SHA}\nseed: {SEED}\nwindow_s: 8\nstride_s: 2\nresample_hz: 25\nbootstrap: 2000\ntau_target: 0.80\nmoscato: DEFERRED_T03B\n')
        write_file_open_audit(out, opened)
        rep=report_out(root,script_sha,'PASS_TECHNICAL_PENDING_G2',notes)
        output_checksums(out);make_bundle(root)
        print('T03_TASK_PASS EXIT_CODE=0 REPORT_PATH='+str(rep),flush=True)
        return 0
    except Exception as exc:
        notes['reason']=str(exc)
        # Report technical failure, preserving validated subject checkpoints. No unchecked scientific continuation.
        write_file_open_audit(out, opened)
        report_out(root,script_sha,'FAIL_STOP_DEPENDENT_STEPS',notes)
        output_checksums(out)
        make_bundle(root)
        raise

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:
        print('T03_TASK_FAIL',type(e).__name__,str(e),flush=True);sys.exit(21)
