"""G1 T03B I/O and immutable-context controls. Independent, DaLiA-only code."""
from __future__ import annotations
import os, sys, csv, json, hashlib, pathlib, tempfile, time, zipfile, datetime
import numpy as np

PID='NCHU_5090_A01'; TASK='NCHU_5090_A01-T03B'
PLAN_SHA='a687e628c23cae09c7ada8157de920032c98f25c0ff09424a09bd32c30f9c6d0'
T03_ALGO_SHA='4393d9c3f69d7e6dee1725e8f0293e57c2052e23246ddcf6106205438af787e2'
NA='NOT_AVAILABLE'
SEED=20261120
SUBS=[f'S{i}' for i in range(1,16)]
C_GRID=(0.01,0.1,1.,10.)
# The Director enumerated 13 names while labeling the list "14 in total".
MOS_NAMES=['Peak2peakACC','MeanACC','SigSim','Entropy','Kurtosis','Skewness','SNR','RelPower','ZR','Width','MedianPulse','Npeaks','ZDR']
T03_NAMES=['SC','R21','SE','SK','KU','AC','A_RMS','A_SDMAX','A_SC','A_DIST']

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1<<22),b''):h.update(c)
    return h.hexdigest()

def err(s):raise RuntimeError(s)

def safe_bytes(p,data):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if not p.is_file() or sha(p)!=hashlib.sha256(data).hexdigest():err('OUTPUT_CONFLICT_NO_OVERWRITE:'+str(p))
        return
    tmp=p.with_name(p.name+'.tmp')
    if tmp.exists():err('STALE_TMP_CONFLICT:'+str(tmp))
    with open(tmp,'xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def safe_text(p,s):safe_bytes(p,s.encode('utf-8'))

def safe_json(p,o):safe_text(p,json.dumps(o,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False,default=js_default)+'\n')

def js_default(x):
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.floating):return float(x)
    if isinstance(x,np.bool_):return bool(x)
    raise TypeError(type(x))

def ck_write(p, data:bytes, meta:dict):
    """Atomically freeze a per-unit scientific artifact and a versioned manifest."""
    p=pathlib.Path(p); manifest=p.with_name(p.name+'.manifest.json')
    if p.exists() or manifest.exists():
        if not (p.is_file() and manifest.is_file()):err('CHECKPOINT_PARTIAL:'+str(p))
        m=json.loads(manifest.read_text('utf-8'))
        if m.get('sha256')!=sha(p) or m.get('metadata')!=meta:err('CHECKPOINT_VERSION_MISMATCH:'+str(p))
        return False
    safe_bytes(p,data)
    safe_json(manifest,{'sha256':sha(p),'metadata':meta})
    return True

def ck_verified(p,meta):
    p=pathlib.Path(p);mp=p.with_name(p.name+'.manifest.json')
    if not p.exists() and not mp.exists():return False
    if not(p.is_file() and mp.is_file()):err('CHECKPOINT_PARTIAL:'+str(p))
    m=json.loads(mp.read_text('utf-8'))
    if m.get('sha256')!=sha(p) or m.get('metadata')!=meta:err('CHECKPOINT_VERSION_MISMATCH:'+str(p))
    return True

def safe_csv(p,df):
    import pandas as pd
    if not isinstance(df,pd.DataFrame):df=pd.DataFrame(df)
    safe_text(p,df.to_csv(index=False,lineterminator='\n',na_rep=NA,float_format='%.12g'))

def guard_install():
    observed=set()
    def hook(event,args):
        if event != 'open' or not args:return
        path=args[0]
        if not isinstance(path,(str,bytes,os.PathLike)):return
        s=os.fsdecode(path).replace('\\','/')
        l=s.lower()
        if 'galaxyppg' in l:err('FORBIDDEN_GALAXYPPG_FILE_OPEN:'+s)
        if l.endswith('/hr.csv') or l.endswith('/ibi.csv'):err('FORBIDDEN_HR_IBI_FILE_OPEN:'+s)
        if 'shared_data' in l or '/outputs/t03/' in l:observed.add(s)
    sys.addaudithook(hook)
    return observed

def context(root,shared,package_dir):
    root=pathlib.Path(root).resolve(); shared=pathlib.Path(shared).resolve()
    state=root/'PROJECT_STATE.md';plan=root/'plan'/'02_Ke_hoach_v3_reframe_A.md'
    if not state.is_file() or not plan.is_file():err('PROJECT_CONTEXT_UNVERIFIED: STATE_OR_PLAN_MISSING')
    ss=state.read_text('utf-8');
    if PID not in ss or 'ORDER_NCHU_5090_A01-T03' not in ss or 'G1' not in ss or 'FROZEN' not in ss:err('PROJECT_CONTEXT_MISMATCH: BLOCKED')
    if sha(plan)!=PLAN_SHA:err('PLAN_SHA256_MISMATCH')
    a=root/'src'/'t03'/'algorithms.py'
    if not a.is_file() or sha(a)!=T03_ALGO_SHA:err('T03_ALGORITHMS_FROZEN_HASH_MISMATCH')
    t03=root/'outputs'/'T03'
    for line in (package_dir/'configs'/'T03_FROZEN_SHA256SUMS.txt').read_text().splitlines():
        if not line.strip():continue
        digest,fn=line.split(None,1);p=t03/fn.strip()
        if not p.is_file() or sha(p)!=digest:err('T03_FROZEN_OUTPUT_MISMATCH:'+str(p))
    if not (root/'reports'/'NCHU_5090_A01-T03_REPORT.md').is_file():err('T03_REPORT_MISSING')
    report=(root/'reports'/'NCHU_5090_A01-T03_REPORT.md').read_text('utf-8')
    if '- AGREEMENT_GATE: PASS' not in report:err('T03_B4_NOT_PASS')
    folder=shared/'extracted'/'PPG-DaLiA_UCI495'
    if not folder.is_dir():err('DALIA_EXTRACTED_ROOT_MISSING')
    import re
    paths=sorted((p for p in folder.rglob('*.pkl') if re.fullmatch('S(?:[1-9]|1[0-5])',p.stem)),key=lambda p:int(p.stem[1:]))
    if [p.stem for p in paths]!=SUBS:err('DALIA_15_SUBJECT_FILES_NOT_MATCHED')
    # Verify exact manifest used by frozen T03. Absolute input paths are not exported.
    mf=shared/'checksums'/'PPG-DaLiA_UCI495_extracted_manifest.tsv'
    if not mf.is_file():err('DALIA_MANIFEST_MISSING')
    with mf.open(newline='',encoding='utf-8') as f: entries=list(csv.DictReader(f,delimiter='\t'))
    if not entries:err('DALIA_MANIFEST_EMPTY')
    expected=set()
    for x in entries:
        rel=pathlib.PurePosixPath(x['path']);
        if '..' in rel.parts or rel.is_absolute():err('UNSAFE_DALIA_MANIFEST')
        p=folder.joinpath(*rel.parts)
        if not p.is_file() or p.stat().st_size!=int(x['size_bytes']) or sha(p)!=x['sha256']:err('DALIA_MANIFEST_HASH_FAIL:'+str(rel))
        expected.add(rel.as_posix())
    found={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
    if found!=expected:err('DALIA_EXTRACTED_FILESET_MISMATCH')
    print('T03B_CONTEXT_PASS '+PID+' G1_FROZEN',flush=True)
    print('T03B_FROZEN_T03_OUTPUTS_PASS count=10',flush=True)
    print('T03B_DALIA_MANIFEST_PASS files='+str(len(entries)),flush=True)
    return root,shared,t03,paths

def audit_write(out,opened):
    audit={s for s in opened if 'shared_data' in s.lower() or '/outputs/t03/' in s.lower()}
    lines=sorted({s.replace('\\','/') for s in audit})
    safe_text(out/'FILE_OPEN_AUDIT.txt','\n'.join(lines)+'\nGALAXYPPG_OPEN_COUNT=0\nHR_IBI_OPEN_COUNT=0\n')
    print('T03B_FILE_OPEN_AUDIT_PASS source_inputs='+str(len(lines)),flush=True)

def t03_table(t03):
    import pandas as pd
    w=pd.read_csv(t03/'windows_dalia.csv',na_values=[NA],keep_default_na=True)
    if len(w)!=64697 or set(w.subject)!=set(SUBS):err('T03_FROZEN_WINDOWS_COUNT_MISMATCH')
    w['ecg_valid']=w.ecg_valid.astype(str).str.upper().eq('YES')
    w['steady']=w.steady.astype(str).str.upper().eq('YES')
    w['ppg_missing']=w.ppg_missing.astype(str).str.upper().eq('YES')
    w.sort_values(['subject','window_i'],key=lambda col:col.map(lambda s:int(s[1:])) if col.name=='subject' else col,inplace=True)
    w.reset_index(drop=True,inplace=True)
    if int(w.ecg_valid.sum())!=62445:err('T03_FROZEN_ECG_VALID_COUNT_MISMATCH')
    if w[['subject','window_i']].duplicated().any():err('T03_WINDOWS_DUPLICATE')
    return w

def readonly_pickle(p):
    import pickle
    if 'galaxy' in str(p).casefold():err('GALAXYPPG_FORBIDDEN')
    with open(p,'rb') as f:d=pickle.load(f,encoding='latin1')
    if not {'signal','label','activity'}<=set(d):err('DALIA_PKL_SCHEMA_INVALID')
    return d

def make_review_bundle(root,out,report_path):
    dest=pathlib.Path.home()/'Downloads'/'NCHU_5090_A01_T03B_REVIEW_BUNDLE.zip'
    dest.parent.mkdir(parents=True,exist_ok=True)
    files=[report_path]+[p for p in out.iterdir() if p.is_file() and not p.name.endswith('.tmp')]
    names={('reports/'+p.name if p==report_path else 'outputs/T03B/'+p.name):p for p in files}
    if dest.exists():
        with zipfile.ZipFile(dest) as z:
            actual={x.filename:hashlib.sha256(z.read(x.filename)).hexdigest() for x in z.infolist()}
        if actual!={name:sha(p) for name,p in names.items()}:err('REVIEW_BUNDLE_CONFLICT')
        print('T03B_REVIEW_BUNDLE_REUSED '+str(dest),flush=True);return dest
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for name,p in names.items():z.write(p,name)
    print('T03B_REVIEW_BUNDLE_PASS '+str(dest)+' SHA256='+sha(dest),flush=True)
    return dest

def output_manifest(out):
    excluded={'SHA256SUMS.txt'}
    files=[p for p in out.iterdir() if p.is_file() and p.name not in excluded]
    # model checkpoint weights and large caches remain in outputs/T03B but are not in review ZIP.
    files += [p for p in (out/'cnn_final').rglob('*') if p.is_file()]
    text=''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in sorted(files))
    safe_text(out/'SHA256SUMS.txt',text)
    print('T03B_OUTPUT_SHA256_PASS files='+str(len(files)),flush=True)
