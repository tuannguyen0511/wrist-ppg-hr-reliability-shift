#!/usr/bin/env python3
"""X06-B1: one-time locked WESAD wrist inference; counts only. No outcomes."""
import csv, hashlib, importlib.util, json, os, pickle, re, sys, tempfile, zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT=Path.cwd(); ST=ROOT/'outputs/X06_STAGE'; X04=ROOT/'outputs/X04_STAGE'
SHARED=ROOT.parent/'Shared_Data'; OUT='inference/wesad_belief.csv'
MODEL='final_model/inference_model.keras'; SEED=20261126
G2C='b15db1a82b2ed5523b1ef1aa50fe16bd25b79f4cff92a3c0dd582e75a1cacbed'
ADD_C='db3c310291f83804f17e40ff132fbdf5e820614180e9ac55695135cf42253cfb'
ADD_B='9433daeee1e48168288345d7d6a2f6904128f57224ef6b74f4fcdb12c6377bad'
SOURCE_SHA='4ac90f9a31401bdae05e6329c086cffb8f8ac5aee25cd7eb5b80b13bd1e2bab1'
COMMIT='751cf56f30244d715fdda424cd94f91817beac44'
HF2_SHA='0376597a476c265ce5a88a3b518ff0ba61bc3b2680462faba13d6f8c900d7701'
ADAPTER_SHA='c2d9b5d31bb61b033fa845df3be53dfbec1e55762bdf0aa6444cf82abe3976d2'
X04_HASHES={'overlap_check.csv':'6168e5bb2cc191252ce37094062070d3b1785378bf4021182df3b54bde9ea9c9','windows_wesad_welch.csv':'5e31c098d8e28addec71b6238964cb2921ca0d130e558e1747f1a56b58b5c4e9','dalia_equivalence.csv':'78aa201735b7d09b45bf313a7cdce85ddb4484dcbbd23a7f3f0dda17f4375812','windows_wesad_cnn.csv':'0305e188f74200dfe45dd233844f5eff33fe9c9adcf190250634ce1b8511790f'}
IDS={f'S{i}' for i in range(2,18)}-{'S12'}
COLS=['subject','window_i','HR_BELIEF','ENTROPY','STD']
class IntegrityError(RuntimeError): pass

def need(ok,msg):
    if not ok: raise IntegrityError(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):need(Path(p).is_file() and sha(p)==h.lower(),'HASH_FAIL '+str(p))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def safe(base,name):
    # Only exception to parent traversal: the exact G2-C prospective manifest path handled separately.
    p=PurePosixPath(name.replace('\\','/'))
    need(not p.is_absolute() and '..' not in p.parts and ':' not in str(p),'UNSAFE_PATH')
    need(not any(x.lower() in ('hr.csv','ibi.csv') or 'galaxy' in x.lower() for x in p.parts),'PROHIBITED_PATH')
    q=base.joinpath(*p.parts)
    need(q.resolve().is_relative_to(base.resolve()),'UNSAFE_RESOLVED_PATH')
    return q

def parse_sums(p):
    d={}
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        h,n=line.split(maxsplit=1);n=n.lstrip('*').replace('\\','/')
        need(bool(re.fullmatch(r'[0-9a-fA-F]{64}',h)) and n not in d,'MANIFEST_SCHEMA_FAIL');d[n]=h.lower()
    return d

def verify_sums(base,entries):
    for n,h in entries.items():check(safe(base,n),h)

def verify_g2c(root,lock_path,expected):
    check(lock_path,expected);d=read(lock_path)
    need(isinstance(d,dict) and len(d)==85,'G2C_ENTRY_COUNT_FAIL')
    for n,h in d.items():
        need(isinstance(h,str) and bool(re.fullmatch(r'[0-9a-fA-F]{64}',h)),'G2C_SCHEMA_FAIL')
        if n=='../Shared_Data/checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv':
            q=safe(root.parent/'Shared_Data','checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv')
        else:q=safe(root,n)
        check(q,h)
    return d

def read_grid(p,expected_ids=None,expected_n=None):
    # Projection only: pandas never materializes reference HR, error, or label columns.
    import pandas as pd
    d=pd.read_csv(p,encoding='utf-8-sig',usecols=['subject','window_i'],dtype=str,keep_default_na=False)
    need(set(d.columns)=={'subject','window_i'},'GRID_SCHEMA_FAIL')
    keys=[]
    for s,i in d[['subject','window_i']].itertuples(index=False,name=None):
        need(bool(re.fullmatch(r'S[1-9][0-9]*',s)) and bool(re.fullmatch(r'0|[1-9][0-9]*',i)),'GRID_KEY_INVALID')
        keys.append((s,int(i)))
    need(len(keys)==len(set(keys)),'GRID_DUPLICATE_KEYS')
    if expected_ids is not None:need({s for s,i in keys}==expected_ids,'GRID_SUBJECT_SET_FAIL')
    if expected_n is not None:need(len(keys)==expected_n,'GRID_COUNT_FAIL')
    need(bool(keys),'GRID_EMPTY')
    return keys

def group_keys(keys):
    d={}
    for s,i in keys:d.setdefault(s,[]).append(i)
    return d

def select_rows(s,indices,h,e,d):
    import numpy as np
    n=len(h);need(len(e)==len(d)==n,'INFERENCE_SHAPE_FAIL')
    need(all(0<=i<n for i in indices) and len(indices)==len(set(indices)),'GRID_OUTSIDE_RECORDING')
    return {(s,i):(float(h[i]),float(e[i]),float(d[i])) for i in indices}

def wrist_windows(b,a):
    import numpy as np
    b=np.asarray(b);a=np.asarray(a)
    need((b.ndim==1 or (b.ndim==2 and b.shape[1]==1)) and a.ndim==2 and a.shape[1]==3,'WRIST_SHAPE_FAIL')
    n=min((len(b)-512)//128,(len(a)-256)//64)+1
    need(n>0,'RECORDING_TOO_SHORT')
    return n

def wrist(path):
    # Same X04-B pickle reader and subject identity check, projecting only wrist signals.
    with path.open('rb') as f:r=pickle.load(f,encoding='latin1')
    need(str(r['subject'])==path.stem,'PICKLE_SUBJECT_FAIL')
    w=r['signal']['wrist'];return w['BVP'],w['ACC']

def adapt(b,a,adapter):
    import numpy as np
    n=wrist_windows(b,a)
    # The frozen adapter requires a label vector only for length/finite checks and return.
    # Dummy zeros are NOT WESAD labels and are never supplied to the model.
    x,_=adapter.arrays(b,a,np.zeros(n,dtype=np.float32),n)
    need(x[0].shape==(n,7,64,2) and x[1].shape==(n,1280,1),'ADAPTER_SHAPE_FAIL')
    return x,n

def map_head(keys,counts):
    import numpy as np
    need(len(keys)==200,'HEAD200_COUNT_FAIL')
    selected={}
    for s,ix in group_keys(keys).items():
        n=counts[s];v=np.arange(n,dtype=np.float64)
        selected.update(select_rows(s,ix,v,v+1,v+2))
    need(set(selected)==set(keys) and all(selected[k]==(k[1],k[1]+1,k[1]+2) for k in keys),'HEAD200_MAP_FAIL')
    return len(selected)

def load_module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def preflight():
    need(ROOT.name=='NCHU_5090_A01','PROJECT_GUARD_FAIL')
    check(ROOT/'plan/05_Addendum_C_SOTA_estimator.md',ADD_C);check(ROOT/'plan/04_Addendum_B_WESAD.md',ADD_B)
    locks=verify_g2c(ROOT,ST/'G2C_LOCKS.json',G2C)
    msha=locks['outputs/X06_STAGE/'+MODEL];check(ST/MODEL,msha)
    entries=parse_sums(ST/'SHA256SUMS.txt');need(len(entries)==76,'X06_STAGE_COUNT_FAIL');verify_sums(ST,entries)
    need(entries['G2C_LOCKS.json']==G2C and all(entries[n]==h for k,h in locks.items() if k.startswith('outputs/X06_STAGE/') for n in [k.removeprefix('outputs/X06_STAGE/')]),'STAGE_LOCK_DISAGREEMENT')
    actual={p.relative_to(ST).as_posix() for p in ST.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock')}
    need(actual==set(entries),'X06_STAGE_FILESET_FAIL');need(not (ST/OUT).exists(),'ONE_TIME_OUTPUT_EXISTS')
    x04=parse_sums(X04/'SHA256SUMS.txt');need(x04==X04_HASHES,'X04_MANIFEST_LOCK_FAIL');verify_sums(X04,x04)
    rights=read(SHARED/'WESAD_X03_RIGHTS_CLEARANCE.json')
    need(rights.get('approved_by')=='Tuan' and rights.get('version')=='ICMI2018' and rights.get('derived_table_redistribution_permitted') is False and rights.get('download_without_acceptance') is True,'WESAD_RIGHTS_FAIL')
    keys=read_grid(X04/'windows_wesad_welch.csv',IDS,22178)
    folder=SHARED/'extracted/WESAD_ICMI2018';need(folder.is_dir(),'WESAD_FOLDER_MISSING')
    files=list(folder.rglob('S*.pkl'));need(len(files)==15 and {p.stem for p in files}==IDS and all(p.resolve().is_relative_to(folder.resolve()) for p in files),'WESAD_FILESET_FAIL')
    source=ROOT/'.x06_tools/BeliefPPG';archive=ROOT/'.x06_tools/BeliefPPG_source.zip';check(archive,SOURCE_SHA)
    with zipfile.ZipFile(archive) as z:
        need(z.comment.decode().strip()==COMMIT,'SOURCE_COMMIT_FAIL')
        for n in z.namelist():
            if n.endswith('.py') or n=='requirements.txt':need(safe(source,n).read_bytes()==z.read(n),'SOURCE_CHANGED '+n)
    hf=ROOT/'src/x06/train_hf2.py';check(hf,HF2_SHA)
    runner=load_module('locked_hf2',hf)
    # Exact validated A2 environment gate, not its training or DaLiA preflight.
    runner.env_gate()
    sys.path.insert(0,str(source));ap=ROOT/'src/x06/a1gpu/adapter.py';check(ap,ADAPTER_SHA);adapter=load_module('locked_adapter',ap)
    print(f'G2C_ENTRIES_PASS={len(locks)}/{len(locks)}\nX06_STAGE_SHA_PASS=76/76\nX04_STAGE_SHA_PASS=4/4\nWESAD_SUBJECTS=15\nMODEL_SHA={msha}',flush=True)
    return entries,keys,{p.stem:p for p in files},runner,adapter,msha

def synthetic(runner,adapter,prefix,prior):
    import numpy as np
    import tensorflow as tf
    runner.prior_continuity_gate()
    total=0
    with tf.device('/GPU:0'):
        for s,phase in [('S1',0.),('S2',.7)]:
            t=np.arange(64*40)/64;u=np.arange(32*40)/32
            b=np.sin(2*np.pi*1.2*t+phase);a=np.stack([np.sin(2*np.pi*u+j+phase) for j in range(3)],1)
            x,n=adapt(b,a,adapter);need(n==17,'SYNTHETIC_COUNT_FAIL')
            h,e,d=runner.decode_recording(prefix,x,prior,s,n)
            r=select_rows(s,list(range(n)),h,e,d);need(len(r)==n,'SYNTHETIC_MAP_FAIL');total+=len(r)
    print(f'SYNTHETIC_GPU_PASS MATCHED={total} UNMATCHED=0',flush=True)

def publish(entries,keys,rows):
    import numpy as np
    need(set(rows)==set(keys) and len(rows)==len(keys),'OUTPUT_GRID_FAIL')
    target=ST/OUT;manifest=ST/'SHA256SUMS.txt';old=manifest.read_bytes()
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.b1_tmp_',dir=ST) as tmp:
        p=Path(tmp);csvp=p/'wesad_belief.csv'
        with csvp.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(COLS);w.writerows((s,i,*(format(v,'.12g') for v in rows[(s,i)])) for s,i in keys)
        updated={**entries,OUT:sha(csvp)};sums=p/'SHA256SUMS.txt'
        sums.write_text(''.join(f'{h}  {n}\n' for n,h in sorted(updated.items())),encoding='utf-8')
        need(manifest.read_bytes()==old and not target.exists(),'PUBLISH_COLLISION');verify_sums(ST,entries);verify_sums(X04,X04_HASHES)
        made=False
        try:
            os.replace(csvp,target);made=True;os.replace(sums,manifest)
            need(parse_sums(manifest)==updated,'PUBLISH_MANIFEST_FAIL');verify_sums(ST,updated)
        except BaseException:
            manifest.write_bytes(old)
            if made:target.unlink(missing_ok=True)
            raise
    finite=Counter(s for (s,i),v in rows.items() if np.isfinite(v[0]))
    return {s:finite[s] for s in sorted(IDS,key=lambda s:int(s[1:]))}

def main():
    try:entries,keys,files,runner,adapter,msha=preflight()
    except Exception as e:
        print('PREFLIGHT_FAIL='+type(e).__name__+': '+str(e),flush=True);return 41
    # No fallback to CPU for the neural net/prior. The imported HF2 decoder checks GPU placement.
    import tensorflow as tf
    import numpy as np
    g=tf.config.list_physical_devices('GPU');need(bool(g) and tf.test.is_built_with_cuda() and tf.__version__=='2.21.0','GPU_ENV_FAIL')
    tf.config.set_visible_devices(g[0],'GPU');tf.config.experimental.set_memory_growth(g[0],True)
    tf.config.threading.set_intra_op_parallelism_threads(len(os.sched_getaffinity(0)));tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED);tf.config.experimental.enable_op_determinism()
    from beliefppg.model.belief_ppg import build_belief_ppg # registers custom layers; never called
    from beliefppg.model.binned_regression_loss import BinnedRegressionLoss
    from beliefppg.model.prior_layer import PriorLayer
    with tf.device('/GPU:0'):
        inf=tf.keras.models.load_model(str(ST/MODEL),compile=False)
        prior=inf.get_layer('prior_layer');need(isinstance(prior,PriorLayer),'MODEL_PRIOR_FAIL')
        prefix=tf.keras.Model(inf.input,prior.input)
        need(bool(prefix.trainable_variables) and all(v.device.upper().endswith('/DEVICE:GPU:0') for v in prefix.trainable_variables),'GPU_VARIABLE_PLACEMENT_FAIL')
    synthetic(runner,adapter,prefix,prior)
    groups=group_keys(keys);head=keys[:200];head_groups=group_keys(head);counts={};rows={}
    # First validate actual HEAD200 keys against complete wrist recordings, before real inference.
    # Cache only these subjects' wrist signals; no ECG, label, or outcome columns are used.
    cache={}
    for s in head_groups:
        b,a=wrist(files[s]);counts[s]=wrist_windows(b,a);cache[s]=(b,a)
    print('HEAD200_GRID_MAP_PASS='+str(map_head(head,counts))+'/200',flush=True)
    for s,ix in groups.items():
        b,a=cache.pop(s) if s in cache else wrist(files[s]);n=wrist_windows(b,a)
        need(max(ix)<n,'GRID_OUTSIDE_RECORDING '+s)
        x,n=adapt(b,a,adapter)
        with tf.device('/GPU:0'):h,e,d=runner.decode_recording(prefix,x,prior,s,n)
        rows.update(select_rows(s,ix,h,e,d));del x,h,e,d,b,a
    check(ST/MODEL,msha);verify_g2c(ROOT,ST/'G2C_LOCKS.json',G2C)
    need(parse_sums(X04/'SHA256SUMS.txt')==X04_HASHES,'X04_MANIFEST_CHANGED')
    finite=publish(entries,keys,rows)
    print('TOTAL_WINDOWS='+str(len(keys))+'\nMATCHED='+str(len(rows))+'\nUNMATCHED=0')
    print('FINITE_HR_PER_SUBJECT='+json.dumps(finite,separators=(',',':')))
    print('MODEL_SHA='+msha+'\nX06_STAGE_SHA_PASS=77/77',flush=True)
    return 0

if __name__=='__main__':
    try:rc=main()
    except IntegrityError as exc:print('B1_INTEGRITY_STOP='+str(exc),flush=True);rc=41
    except Exception as exc:
        import traceback
        f=traceback.extract_tb(exc.__traceback__)[-1]
        print(f'B1_RUNTIME_STOP={type(exc).__name__} AT {Path(f.filename).name}:{f.lineno} {f.name}',flush=True);rc=1
    print('PROJECT=NCHU_5090_A01\nTASK=X06-B1',flush=True)
    if rc:print('MATCHED=NOT_COMMITTED\nUNMATCHED=NOT_AVAILABLE\nFINITE_HR_PER_SUBJECT=NOT_AVAILABLE\nMODEL_SHA=SEE_PREFLIGHT_IF_AVAILABLE',flush=True)
    print('RC='+str(rc),flush=True);sys.exit(rc)
