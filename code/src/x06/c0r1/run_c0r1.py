#!/usr/bin/env python3
"""C0-R1: locked DaLiA OOF 25 Hz sensitivity, 21 seeded draws. Counts only."""
import gc, time, shutil, traceback, csv, hashlib, importlib.util, json, os, pickle, re, sys, tempfile, zipfile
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
TOL=1e-6; SEED=20261126
SEEDS=(SEED,*range(1,21)); MC='inference/dalia_belief_bridge_mc.csv'
AMEND2='efd7cc446186f39e877e87e5fcfc26ca7769117f1f59cbe6b1b1224b0a3e88ab'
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
def amendment(plan,expected=None):
    expected=AMEND if expected is None else expected
    # Exact hash identifies the frozen file; filename not supplied in Director order.
    matches=[p for p in plan.rglob('*.md') if p.is_file() and p.resolve().is_relative_to(plan.resolve()) and sha(p)==expected]
    need(len(matches)==1,'AMENDMENT_HASH_OR_FILESET_FAIL');return matches[0]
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
def predictions(v,n):
    need(len(v)==3,'PREDICTION_FIELDS');d=np.column_stack(v).astype(np.float64)
    need(d.shape==(n,3) and np.isfinite(d).all(),'PREDICTION_INVALID');return d
def equiv(actual,ref):
    need(actual.shape==ref.shape and np.isfinite(actual).all() and np.isfinite(ref).all(),'EQUIV_INVALID')
    diff=np.max(np.abs(actual-ref),axis=0);return dict(zip(VALUES,map(float,diff)))
def preflight():
    need(ROOT.name=='NCHU_5090_A01','PROJECT_GUARD');guard(ST)
    check(ROOT/'plan/05_Addendum_C_SOTA_estimator.md',ADD);amendment(ROOT/'plan');amendment(ROOT/'plan',AMEND2)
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
    print('AMENDMENT_C1_SHA_PASS\nAMENDMENT_C2_SHA_PASS\nG2C_ENTRIES_PASS=85/85\nX06_STAGE_SHA_PASS=79/79\nPROSPECTIVE LOCK (X06, 2026-11-25, Director-verified)\nDALIA_SUBJECT_PICKLES_PASS=15/15',flush=True)
    return b1,entries,keys,groups,paths,alg,adapter,run


def guard(st):
    need(not any(os.path.lexists(st/k) for k in (OUT,MC)), 'ONE_TIME_OUTPUT_EXISTS')

def emit(k,v):
    print(k+'='+(json.dumps(v,separators=(',',':'),allow_nan=False) if isinstance(v,(dict,list)) else str(v)),flush=True)

def gpu_factory(run):
    import tensorflow as tf
    from beliefppg.model.belief_ppg import build_belief_ppg # registration only
    from beliefppg.model.binned_regression_loss import BinnedRegressionLoss
    from beliefppg.model.prior_layer import PriorLayer
    g=tf.config.list_physical_devices('GPU');need(g and tf.test.is_built_with_cuda() and tf.__version__=='2.21.0','GPU_ENV')
    tf.config.set_visible_devices(g[0],'GPU');tf.config.experimental.set_memory_growth(g[0],True)
    tf.config.threading.set_intra_op_parallelism_threads(len(os.sched_getaffinity(0)));tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED);tf.config.experimental.enable_op_determinism();run.prior_continuity_gate()
    def open_fold(s):
        need(s in IDS,'FOLD_ONLY');tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(SEED)
        with tf.device('/GPU:0'):
            inf=tf.keras.models.load_model(str(ST/'fold_models'/s/'inference_model.keras'),compile=False)
            prior=inf.get_layer('prior_layer');need(isinstance(prior,PriorLayer),'PRIOR_TYPE')
            prefix=tf.keras.Model(inf.input,prior.input)
            need(bool(prefix.trainable_variables) and all(v.device.upper().endswith('/DEVICE:GPU:0') for v in prefix.trainable_variables),'GPU_VARIABLE_PLACEMENT')
            lstms=[l for l in prefix.layers if isinstance(l,tf.keras.layers.LSTM)]
            need(len(lstms)==2 and all(l.dropout==.1 for l in lstms),'LOCKED_DROPOUT')
        def draw(x,n,seed):
            with tf.device('/GPU:0'):
                tf.keras.utils.set_random_seed(seed)
                return run.decode_recording(prefix,x,prior,s,n)
        return draw
    return open_fold

def prepare(s,groups,paths,alg,adapter):
    n=len(groups[s]);b,a=wrist(paths[s]);return features(b,a,n,alg,adapter,True)

def repro_gate(groups,paths,alg,adapter,open_fold,summary):
    n=len(groups['S2']);x=prepare('S2',groups,paths,alg,adapter);draw=open_fold('S2')
    v1=draw(x,n,SEED);v2=draw(x,n,SEED)
    try:
        a=predictions(v1,n);b=predictions(v2,n);d=equiv(a,b)
    except Stop as e:
        raise EquivFail('BRIDGE_S2_REPRO_INVALID') from e
    summary['REPRO_MAXDIFF']=d;emit('REPRO_MAXDIFF',d)
    if any(v>TOL for v in d.values()):raise EquivFail('BRIDGE_S2_REPRO_FAIL')
    emit('BRIDGE_S2_REPRO_PASS','YES')

def compute(keys,groups,paths,alg,adapter,open_fold,summary):
    repro_gate(groups,paths,alg,adapter,open_fold,summary)
    # Cache only one recording's features and model at a time. Store predictions
    # in frozen grid order; the MC table is emitted seed-major.
    idx={k:i for i,k in enumerate(keys)};need(len(idx)==len(keys),'DUPLICATE_GRID')
    values=np.full((len(SEEDS),len(keys),3),np.nan,dtype=np.float64)
    seen=np.zeros((len(SEEDS),len(keys)),dtype=bool)
    for s in groups:
        n=len(groups[s]);x=prepare(s,groups,paths,alg,adapter);draw=open_fold(s)
        pos=np.array([idx[(s,i)] for i in range(n)])
        for j,seed in enumerate(SEEDS):
            need(not seen[j,pos].any(),'DUPLICATE_DRAW_KEYS')
            values[j,pos]=predictions(draw(x,n,seed),n);seen[j,pos]=True
        del draw,x
        gc.collect()
        emit('SUBJECT_DRAWS_COMPLETE',{'subject':s,'draws':len(SEEDS)})
    # No statistics across draws. Verify only structural counts and finiteness.
    counts={}
    for j,seed in enumerate(SEEDS):
        matched=int(seen[j].sum());unmatched=len(keys)-matched;finite=int(np.isfinite(values[j,:,0]).sum())
        counts[str(seed)]={'MATCHED':matched,'UNMATCHED':unmatched,'FINITE_HR':finite}
        emit('DRAW_COUNTS',{'seed':seed,**counts[str(seed)]})
        need(matched==len(keys) and unmatched==0 and finite==len(keys) and np.isfinite(values[j]).all(),'DRAW_GRID_OR_FINITE')
    return values,counts

def parse_table(p,keys,seeds=None):
    # Verify serialized key order, row count and finite values, not outcomes.
    with p.open('r',encoding='utf-8',newline='') as f:
        r=csv.reader(f);need(next(r,None)==(COLS if seeds is None else ['seed']+COLS),'CSV_HEADER')
        for seed in ([None] if seeds is None else seeds):
            for s,i in keys:
                row=next(r,None);prefix=[s,str(i)] if seed is None else [str(seed),s,str(i)]
                need(row is not None and row[:len(prefix)]==prefix and len(row)==len(prefix)+3,'CSV_KEY')
                need(np.isfinite([float(v) for v in row[len(prefix):]]).all(),'CSV_NONFINITE')
        need(next(r,None) is None,'CSV_EXTRA')

def publish(st,entries,keys,values,parse_sums):
    guard(st);verify_stage(st,entries,len(entries));manifest=st/'SHA256SUMS.txt';old=manifest.read_bytes()
    need(parse_sums(manifest)==entries,'MANIFEST_CHANGED');need(values.shape==(len(SEEDS),len(keys),3),'PUBLISH_SHAPE')
    # Prepare outside stage; do not publish any partial draw. Exclusive final
    # creation plus rollback on ordinary exceptions; hard interruption requires audit.
    with tempfile.TemporaryDirectory(prefix='.c0r1_tmp_',dir=st.parent) as tmp:
        p=Path(tmp);files={OUT:p/'primary.csv',MC:p/'mc.csv'}
        for name,js in ((OUT,[0]),(MC,range(1,len(SEEDS)))):
            with files[name].open('w',encoding='utf-8',newline='') as f:
                w=csv.writer(f);w.writerow(COLS if name==OUT else ['seed']+COLS)
                for j in js:
                    for (s,i),v in zip(keys,values[j]):
                        w.writerow((() if name==OUT else (SEEDS[j],))+(s,i)+tuple(format(float(q),'.12g') for q in v))
            parse_table(files[name],keys,None if name==OUT else SEEDS[1:])
        new={**entries,**{k:sha(v) for k,v in files.items()}}
        # Preserve the original manifest bytes and append two records only.
        sums=p/'SHA256SUMS.txt';sums.write_bytes(old+(b'' if old.endswith(b'\n') else b'\n')+''.join(f'{new[k]}  {k}\n' for k in (OUT,MC)).encode())
        guard(st);need(manifest.read_bytes()==old,'MANIFEST_CHANGED');verify_stage(st,entries,len(entries))
        made=[];changed=False
        try:
            for k,v in files.items():
                target=st/k;target.parent.mkdir(exist_ok=True)
                with target.open('xb') as f:
                    made.append(target)
                    with v.open('rb') as src:shutil.copyfileobj(src,f)
                    f.flush();os.fsync(f.fileno())
            os.replace(sums,manifest);changed=True
            need(parse_sums(manifest)==new,'MANIFEST_PUBLISH');verify_stage(st,new,len(entries)+2)
        except BaseException:
            if changed:
                restore=p/'restore.txt';restore.write_bytes(old);os.replace(restore,manifest)
            for target in made:target.unlink(missing_ok=True)
            raise

def main():
    start=time.monotonic();summary={};rc=0
    try:
        b1,entries,keys,groups,paths,alg,adapter,run=preflight();open_fold=gpu_factory(run)
    except Exception as e:
        emit('PREFLIGHT_FAIL',type(e).__name__);emit('ERROR_LOCATION',location(e));rc=41
    if rc==0:
        try:
            values,counts=compute(keys,groups,paths,alg,adapter,open_fold,summary)
            summary['DRAWS_COMPLETE']=len(counts)
            b1.verify_g2c(ROOT,ST/'G2C_LOCKS.json',G2C);amendment(ROOT/'plan');amendment(ROOT/'plan',AMEND2)
            publish(ST,entries,keys,values,b1.parse_sums)
            for k in ('MATCHED','UNMATCHED','FINITE_HR'):summary[k]={s:c[k] for s,c in counts.items()}
            emit('X06_STAGE_SHA_PASS','81/81')
        except EquivFail:emit('BRIDGE_S2_REPRO_FAIL','YES');rc=43
        except Stop as e:emit('INTEGRITY_OR_STRUCTURAL_STOP',str(e));rc=41
        except Exception as e:emit('RUNTIME_STOP',type(e).__name__);emit('ERROR_LOCATION',location(e));rc=1
    emit('PROJECT','NCHU_5090_A01');emit('TASK','X06-C0-R1')
    for k in ('REPRO_MAXDIFF','DRAWS_COMPLETE','MATCHED','UNMATCHED','FINITE_HR'):
        emit(k,summary.get(k,0 if k=='DRAWS_COMPLETE' else 'NOT_COMMITTED'))
    emit('RUNTIME_SECONDS',round(time.monotonic()-start,3));emit('RC',rc);return rc

def location(e):
    f=traceback.extract_tb(e.__traceback__)[-1];return f'{Path(f.filename).name}:{f.lineno}:{f.name}'
if __name__=='__main__':sys.exit(main())
