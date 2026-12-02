#!/usr/bin/env python3
"""C0: locked DaLiA OOF native equivalence and 25 Hz sensitivity. Counts only."""
import csv, hashlib, importlib.util, json, os, pickle, re, sys, tempfile, zipfile
from pathlib import Path, PurePosixPath
from collections import Counter
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
ROOT=Path.cwd(); ST=ROOT/'outputs/X06_STAGE'; SHARED=ROOT.parent/'Shared_Data'
OUT='inference/dalia_belief_bridge.csv'; IDS=[f'S{i}' for i in range(1,16)]
KEY=['subject','window_i']; VALUES=['HR_BELIEF','ENTROPY','STD']; COLS=KEY+VALUES
G2C='b15db1a82b2ed5523b1ef1aa50fe16bd25b79f4cff92a3c0dd582e75a1cacbed'
ADD='db3c310291f83804f17e40ff132fbdf5e820614180e9ac55695135cf42253cfb'
AMEND='a6d1e901a345f05601ccaf18725f164558c36126b7b17cd02d3ddf0bcdaa9d1d'
MF='358f5b014c92bff966eeea8dba0fde9c5f5dcd066c4f75008a2072422699d1c1'
B1='db64c6d56a03ff4a77f177f3547919e7c9ac6be7fbc2715449522ce12ce60dc3'
HF2='0376597a476c265ce5a88a3b518ff0ba61bc3b2680462faba13d6f8c900d7701'
ADAPTER='c2d9b5d31bb61b033fa845df3be53dfbec1e55762bdf0aa6444cf82abe3976d2'
INTEGRITY='efac6e82af885decad3349e3cf720b0cd2e21f76402d6431435287bbfe6286d2'
ALG='4393d9c3f69d7e6dee1725e8f0293e57c2052e23246ddcf6106205438af787e2'
SOURCE='4ac90f9a31401bdae05e6329c086cffb8f8ac5aee25cd7eb5b80b13bd1e2bab1'; COMMIT='751cf56f30244d715fdda424cd94f91817beac44'
TOL=1e-3; SEED=20261126
class Stop(RuntimeError): pass
class EquivFail(RuntimeError): pass
def need(ok,msg):
    if not ok: raise Stop(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):need(Path(p).is_file() and sha(p)==h.lower(),'HASH_FAIL '+str(p))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def module(name,p,h):
    check(p,h);spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def safe_stage(st,name):
    p=PurePosixPath(name);need(not p.is_absolute() and '..' not in p.parts and ':' not in name and '\\' not in name,'STAGE_PATH')
    need(p.name.lower() not in ('hr.csv','ibi.csv','ecg.csv'),'PROHIBITED_PATH')
    # Only frozen derived inference files are permitted for target checksum checks.
    if any('galaxy' in x.lower() or 'wesad' in x.lower() for x in p.parts):
        need(name in ('inference/galaxy_belief.csv','inference/wesad_belief.csv'),'TARGET_PATH')
    q=st.joinpath(*p.parts);need(q.resolve().is_relative_to(st.resolve()),'STAGE_RESOLVED_PATH');return q
def verify_stage(st,entries,count):
    need(len(entries)==count,'STAGE_COUNT')
    for n,h in entries.items():check(safe_stage(st,n),h)
    actual={p.relative_to(st).as_posix() for p in st.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock')}
    need(actual==set(entries),'STAGE_FILESET')
def amendment(plan):
    # Exact hash identifies the frozen file; filename not supplied in Director order.
    matches=[p for p in plan.rglob('*.md') if p.is_file() and p.resolve().is_relative_to(plan.resolve()) and sha(p)==AMEND]
    need(len(matches)==1,'AMENDMENT_C1_HASH_OR_FILESET_FAIL');return matches[0]
def groups_from(keys,ids=IDS):
    g={s:[] for s in ids}
    for s,i in keys:need(s in g,'SUBJECT_INVALID');g[s].append(i)
    for s,ix in g.items():need(bool(ix) and sorted(ix)==list(range(len(ix))),'GRID_SEQUENCE '+s)
    return g
def read_grid(p,ids=IDS,total=64697):
    d=pd.read_csv(p,usecols=KEY,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    need(len(d)==total,'GRID_COUNT')
    keys=[]
    for s,i in d[KEY].itertuples(index=False,name=None):
        need(re.fullmatch(r'0|[1-9][0-9]*',i) is not None,'GRID_INDEX');keys.append((s,int(i)))
    groups_from(keys,ids);return keys
def wrist(p):
    # Same pickle decoding as A2; never access label, chest, ECG or activity.
    with p.open('rb') as f:r=pickle.load(f,encoding='latin1')
    w=r['signal']['wrist'];return w['BVP'],w['ACC']
def bridge(b,a,n,alg):
    need(n>=1,'GRID_EMPTY');m=200+50*(n-1)
    b25=alg.resample25(b,64);a25=alg.resample25(a,32)
    need(len(b25)>=m and len(a25)>=m,'BRIDGE_SHORT')
    b64=resample_poly(b25[:m],64,25,axis=0);a32=resample_poly(a25[:m],32,25,axis=0)
    need(len(b64)==512+128*(n-1) and len(a32)==256+64*(n-1),'BRIDGE_LENGTH')
    return b64,a32
def features(b,a,n,alg,adapter,on):
    if on:b,a=bridge(b,a,n,alg)
    # Dummy label vector for adapter validation only; not supplied to network.
    x,_=adapter.arrays(b,a,np.zeros(n,dtype=np.float32),n)
    need(x[0].shape==(n,7,64,2) and x[1].shape==(n,1280,1),'ADAPTER_SHAPE');return x
def reference_s2(p,n):
    d=pd.read_csv(p,usecols=COLS,dtype={'subject':str});d=d.loc[d.subject=='S2'].sort_values('window_i')
    need(len(d)==n and np.array_equal(d.window_i,np.arange(n)),'S2_REFERENCE_GRID')
    r=d[VALUES].to_numpy(dtype=np.float64);need(np.isfinite(r).all(),'S2_REFERENCE_NONFINITE');return r
def predictions(v,n):
    need(len(v)==3,'PREDICTION_FIELDS');d=np.column_stack(v).astype(np.float64)
    need(d.shape==(n,3) and np.isfinite(d).all(),'PREDICTION_INVALID');return d
def equiv(actual,ref):
    need(actual.shape==ref.shape and np.isfinite(actual).all() and np.isfinite(ref).all(),'EQUIV_INVALID')
    diff=np.max(np.abs(actual-ref),axis=0);return dict(zip(VALUES,map(float,diff)))
def compute(keys,groups,paths,alg,adapter,infer,ref):
    b,a=wrist(paths['S2']);n=len(groups['S2']);x=features(b,a,n,alg,adapter,False)
    v=infer('S2',x,n)
    try:d=equiv(predictions(v,n),ref)
    except Stop as e:raise EquivFail('NATIVE_S2_EQUIVALENCE_INVALID') from e
    del v
    print('EQUIV_MAXDIFF='+json.dumps(d,separators=(',',':')),flush=True)
    if any(v>TOL for v in d.values()):raise EquivFail('NATIVE_S2_EQUIVALENCE_FAIL')
    del x,b,a
    print('NATIVE_S2_EQUIVALENCE_PASS',flush=True)
    rows={}
    for s in groups:
        b,a=wrist(paths[s]);n=len(groups[s]);x=features(b,a,n,alg,adapter,True)
        v=predictions(infer(s,x,n),n)
        rows.update({(s,i):tuple(v[i]) for i in range(n)})
        del b,a,x,v
        print('SUBJECT_COMPLETE='+s,flush=True)
    need(set(rows)==set(keys),'OUTPUT_GRID');return rows

def preflight():
    need(ROOT.name=='NCHU_5090_A01','PROJECT_GUARD');need(not (ST/OUT).exists(),'ONE_TIME_OUTPUT_EXISTS')
    check(ROOT/'plan/05_Addendum_C_SOTA_estimator.md',ADD);amendment(ROOT/'plan')
    b1=module('locked_b1',ROOT/'src/x06/b1/run_b1.py',B1)
    locks=b1.verify_g2c(ROOT,ST/'G2C_LOCKS.json',G2C)
    entries=b1.parse_sums(ST/'SHA256SUMS.txt');verify_stage(ST,entries,79)
    need(entries['G2C_LOCKS.json']==G2C and all(entries[k.removeprefix('outputs/X06_STAGE/')]==h for k,h in locks.items() if k.startswith('outputs/X06_STAGE/')),'STAGE_LOCK_DISAGREEMENT')
    run=module('locked_hf2',ROOT/'src/x06/train_hf2.py',HF2);env_sha=run.env_gate()
    source=ROOT/'.x06_tools/BeliefPPG';archive=ROOT/'.x06_tools/BeliefPPG_source.zip';check(archive,SOURCE)
    with zipfile.ZipFile(archive) as z:
        need(z.comment.decode().strip()==COMMIT,'SOURCE_COMMIT')
        for name in z.namelist():
            if name.endswith('.py') or name=='requirements.txt':need(b1.safe(source,name).read_bytes()==z.read(name),'UPSTREAM_CHANGED')
    sys.path.insert(0,str(source))
    integ=module('locked_integrity',ROOT/'src/x06/a1gpu/integrity.py',INTEGRITY)
    paths=integ.verify_dalia(SHARED/'extracted/PPG-DaLiA_UCI495',SHARED/'checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv',MF)
    adapter=module('locked_adapter',ROOT/'src/x06/a1gpu/adapter.py',ADAPTER)
    alg=module('locked_algorithms',ROOT/'src/t03/algorithms.py',ALG)
    keys=read_grid(ROOT/'outputs/T03/windows_dalia.csv');groups=groups_from(keys)
    spec=read(ST/'run_spec.json');need(spec['counts']=={s:len(ix) for s,ix in groups.items()} and spec['gpu_lock_sha256']==env_sha and spec['seed']==SEED,'RUN_SPEC_MISMATCH')
    folds=read(ROOT/'outputs/T03/loso_folds.json');need(len(folds)==15 and {f['held_out'] for f in folds}==set(IDS),'FOLD_SET')
    for f in folds:
        s=f['held_out'];need(set(f['train_subjects'])==set(IDS)-{s},'FOLD_SPLIT')
        p=ST/'fold_models'/s;meta=read(p/'COMPLETE.json');need(meta['fold']==s and meta['determinism']=='ON' and set(meta['train'])|set(meta['validation'])==set(IDS)-{s} and not set(meta['train'])&set(meta['validation']),'FOLD_PROVENANCE')
        for name in ('COMPLETE.json','inference_model.keras'):need('outputs/X06_STAGE/fold_models/'+s+'/'+name in locks,'FOLD_MODEL_NOT_LOCKED')
    ref=reference_s2(ST/'dalia_belief_oof.csv',len(groups['S2']))
    print('AMENDMENT_C1_SHA_PASS\nG2C_ENTRIES_PASS=85/85\nX06_STAGE_SHA_PASS=79/79\nPROSPECTIVE LOCK (X06, 2026-11-25, Director-verified)\nDALIA_SUBJECT_PICKLES_PASS=15/15',flush=True)
    return b1,entries,keys,groups,paths,alg,adapter,run,ref

def gpu_infer_factory(run):
    import tensorflow as tf
    from beliefppg.model.belief_ppg import build_belief_ppg # registration only
    from beliefppg.model.binned_regression_loss import BinnedRegressionLoss
    from beliefppg.model.prior_layer import PriorLayer
    g=tf.config.list_physical_devices('GPU');need(g and tf.test.is_built_with_cuda() and tf.__version__=='2.21.0','GPU_ENV')
    tf.config.set_visible_devices(g[0],'GPU');tf.config.experimental.set_memory_growth(g[0],True)
    tf.config.threading.set_intra_op_parallelism_threads(len(os.sched_getaffinity(0)));tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED);tf.config.experimental.enable_op_determinism()
    run.prior_continuity_gate()
    def infer(s,x,n):
        need(s in IDS,'FOLD_ONLY');tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(SEED)
        with tf.device('/GPU:0'):
            inf=tf.keras.models.load_model(str(ST/'fold_models'/s/'inference_model.keras'),compile=False)
            prior=inf.get_layer('prior_layer');need(isinstance(prior,PriorLayer),'PRIOR_TYPE')
            prefix=tf.keras.Model(inf.input,prior.input)
            need(bool(prefix.trainable_variables) and all(v.device.upper().endswith('/DEVICE:GPU:0') for v in prefix.trainable_variables),'GPU_VARIABLE_PLACEMENT')
            return run.decode_recording(prefix,x,prior,s,n)
    return infer

def publish(st,entries,keys,rows,parse_sums):
    need(set(rows)==set(keys),'PUBLISH_KEYS');target=st/OUT;manifest=st/'SHA256SUMS.txt';old=manifest.read_bytes()
    need(not target.exists(),'ONE_TIME_OUTPUT_EXISTS');verify_stage(st,entries,len(entries))
    target.parent.mkdir(exist_ok=True)
    # Temp directory outside stage, same filesystem, no frozen output edits before commit.
    with tempfile.TemporaryDirectory(prefix='.c0_tmp_',dir=st.parent) as tmp:
        p=Path(tmp);out=p/'table.csv';sums=p/'SHA256SUMS.txt'
        with out.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(COLS);w.writerows((s,i,*(format(v,'.12g') for v in rows[(s,i)])) for s,i in keys)
        new={**entries,OUT:sha(out)};sums.write_text(''.join(f'{h}  {n}\n' for n,h in sorted(new.items())),encoding='utf-8')
        need(manifest.read_bytes()==old and not target.exists(),'PUBLISH_COLLISION')
        made=False;changed=False
        try:
            # Exclusive creation prohibits overwriting a concurrent output.
            with target.open('xb') as f:made=True;f.write(out.read_bytes())
            os.replace(sums,manifest);changed=True
            need(parse_sums(manifest)==new,'MANIFEST_PUBLISH');verify_stage(st,new,len(entries)+1)
        except BaseException:
            if changed:manifest.write_bytes(old)
            if made:target.unlink(missing_ok=True)
            raise

def main():
    try:
        b1,entries,keys,groups,paths,alg,adapter,run,ref=preflight();infer=gpu_infer_factory(run)
    except Exception as e:
        print('PREFLIGHT_FAIL='+type(e).__name__+': '+str(e),flush=True);return 41
    try:rows=compute(keys,groups,paths,alg,adapter,infer,ref)
    except EquivFail:print('NATIVE_S2_EQUIVALENCE_FAIL',flush=True);return 43
    try:b1.verify_g2c(ROOT,ST/'G2C_LOCKS.json',G2C);amendment(ROOT/'plan')
    except Exception as e:raise Stop('FINAL_LOCK_RECHECK_FAIL') from e
    publish(ST,entries,keys,rows,b1.parse_sums)
    finite=Counter(s for (s,i),v in rows.items() if np.isfinite(v[0]))
    print('MATCHED='+str(len(rows))+'\nUNMATCHED=0\nFINITE_HR='+json.dumps({s:finite[s] for s in IDS},separators=(',',':'))+'\nX06_STAGE_SHA_PASS=80/80',flush=True);return 0
if __name__=='__main__':
    try:rc=main()
    except Stop as e:print('C0_INTEGRITY_STOP='+str(e),flush=True);rc=41
    except Exception as e:
        import traceback
        f=traceback.extract_tb(e.__traceback__)[-1];print(f'C0_RUNTIME_STOP={type(e).__name__} AT {Path(f.filename).name}:{f.lineno} {f.name}',flush=True);rc=1
    print('PROJECT=NCHU_5090_A01\nTASK=X06-C0',flush=True)
    if rc:print('MATCHED=NOT_COMMITTED\nUNMATCHED=NOT_AVAILABLE\nFINITE_HR=NOT_AVAILABLE',flush=True)
    print('RC='+str(rc),flush=True);sys.exit(rc)
