#!/usr/bin/env python3
"""X06-B2: one-time GalaxyPPG wrist-only inference. No outcome columns parsed."""
import csv, hashlib, importlib.util, json, os, re, sys, tempfile, zipfile
from pathlib import Path, PurePosixPath
from collections import Counter
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

ROOT=Path.cwd(); ST=ROOT/'outputs/X06_STAGE'; T04=ROOT/'outputs/T04'; SHARED=ROOT.parent/'Shared_Data'; RAW=SHARED/'extracted/GalaxyPPG_zenodo14635823'
OUT='inference/galaxy_belief.csv'; AUD='inference/FILE_OPEN_AUDIT.txt'; MODEL='final_model/inference_model.keras'
MODEL_SHA='debbf27ec1e4b53f67736ec6a2ca8ccf4f5b85eaedb61e5a7ec4875491ecd22e'
G2C='b15db1a82b2ed5523b1ef1aa50fe16bd25b79f4cff92a3c0dd582e75a1cacbed'
T04_SHA='de20c458238c9eb0ae271676e9d95f268b3f8484625167fb0c01c65355219094'
ADD='db3c310291f83804f17e40ff132fbdf5e820614180e9ac55695135cf42253cfb'
B1_SHA='db64c6d56a03ff4a77f177f3547919e7c9ac6be7fbc2715449522ce12ce60dc3'
SIGNALS_SHA='b8c2735f26366e074e4353220ec48883914ea2fd31b46f98e3ff4c995ac4b31e'
PIPELINE_SHA='e9d3b0bf5853e3874dfebbe62b15c5a1b2a174cd5a31f89ba6c6f84b60c48ba5'
LOCKED_SHA='4642e55a19e03ca4ff277e7c98a47b4cb769bdeb8097228d46d847cdb9f95fe3'
ALG_SHA='4393d9c3f69d7e6dee1725e8f0293e57c2052e23246ddcf6106205438af787e2'
SUBS={f'P{i:02}' for i in range(2,25)}; DEVS=('e4','galaxy'); NA='NOT_AVAILABLE'
COLS=['subject','device','session','window_i','t_start_utc_ms','t_end_utc_ms','device_present','ppg_present_fraction','acc_present_fraction']
KEY=COLS[:4]; OUTPUT=KEY+['HR_BELIEF','ENTROPY','STD']; META=['device','session','session_index','subject','t_end_utc_ms','t_start_utc_ms','window_i']
SIGS=(('e4','BVP'),('e4','ACC'),('galaxy','PPG'),('galaxy','ACC'))
class Stop(RuntimeError): pass
def need(ok,msg):
    if not ok:raise Stop(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):need(Path(p).is_file() and sha(p)==h.lower(),'HASH_FAIL '+str(p))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def safe(base,name):
    x=PurePosixPath(name.replace('\\','/'));need(not x.is_absolute() and '..' not in x.parts and ':' not in str(x),'UNSAFE_PATH')
    need(x.name.lower() not in ('hr.csv','ibi.csv','ecg.csv'),'PROHIBITED_PATH')
    p=base.joinpath(*x.parts);need(p.resolve().is_relative_to(base.resolve()),'RESOLVED_PATH_FAIL');return p

def verify(base,entries):
    for n,h in entries.items():check(safe(base,n),h)
def load_module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def read_grid(p,subjects=SUBS,n_per_dev=35659):
    d=pd.read_csv(p,usecols=COLS,encoding='utf-8-sig',dtype={'subject':str,'device':str,'session':str,'window_i':np.int64,'device_present':str},keep_default_na=False)
    need(set(d.columns)==set(COLS) and set(d.subject)==subjects and set(d.device)==set(DEVS),'GRID_SCHEMA')
    need(not d[KEY].duplicated().any() and set(d.device_present)<={'True','False'},'GRID_KEYS_OR_PRESENCE')
    d['device_present']=d.device_present.eq('True')
    for c in COLS[4:6]+COLS[7:]:d[c]=pd.to_numeric(d[c],errors='raise')
    need(np.isfinite(d[COLS[4:6]+COLS[7:]].to_numpy()).all(),'GRID_NONFINITE')
    need(((d.t_end_utc_ms-d.t_start_utc_ms)==8000).all(),'GRID_DURATION')
    need(((d[COLS[7:]]>=0)&(d[COLS[7:]]<=1)).all().all(),'GRID_PRESENCE_RANGE')
    need(np.array_equal(d.device_present.to_numpy(),(d[COLS[7:]]>=.95-1e-12).all(axis=1).to_numpy()),'GRID_PRESENCE_RULE')
    left,right=(d[d.device==v].sort_values(['subject','session','window_i']) for v in DEVS)
    k=['subject','session','window_i','t_start_utc_ms','t_end_utc_ms']
    need(len(left)==len(right)==n_per_dev and np.array_equal(left[k].to_numpy(),right[k].to_numpy()),'T04_PAIRED_GRID')
    for _,g in d.groupby(['subject','device','session']):
        g=g.sort_values('window_i');i=g.window_i.to_numpy();need(np.array_equal(i,np.arange(len(i))) and np.all(g.t_start_utc_ms.to_numpy()==g.t_start_utc_ms.iloc[0]+2000*i),'GRID_SESSION_SEQUENCE')
    return d

# Checkpoint primary rows have sorted JSON keys. Project timing/identity ONLY, without JSON-decoding
# outcome fields or nested ecg_shifts. The CSV's %.12g UTC serialization can lose milliseconds.
TOKEN=re.compile(rb'"(device|session|session_index|subject|t_end_utc_ms|t_start_utc_ms|window_i)":("(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)')
def project_timing(data):
    need(data.startswith(b'{"primary":['),'CHECKPOINT_PRIMARY_FORMAT')
    end=data.find(b'],"source_paths":');need(end>0,'CHECKPOINT_PRIMARY_END')
    rows=[];vals=[]
    for m in TOKEN.finditer(data,0,end):
        field=m[1].decode();need(field==META[len(vals)],'CHECKPOINT_TIMING_ORDER');vals.append(json.loads(m[2]))
        if len(vals)==len(META):rows.append(dict(zip(META,vals)));vals=[]
    need(not vals and bool(rows),'CHECKPOINT_TIMING_INCOMPLETE');return rows

def exact_sessions(grid,metadata):
    t=pd.DataFrame(metadata);need(set(t.columns)==set(META) and not t[KEY].duplicated().any(),'TIMING_KEYS')
    a=grid.merge(t,on=KEY,how='outer',suffixes=('_csv','_exact'),indicator=True,validate='one_to_one')
    need(len(a)==len(grid) and a['_merge'].eq('both').all(),'TIMING_JOIN_FAIL')
    for c in COLS[4:6]:need(np.array_equal(a[c+'_csv'].to_numpy(),a[c+'_exact'].map(lambda v:float(format(v,'.12g'))).to_numpy()),'TIMING_ROUNDTRIP')
    need(((a.t_end_utc_ms_exact-a.t_start_utc_ms_exact)==8000).all(),'TIMING_EXACT_DURATION')
    sessions={}
    for (s,lab),g in a.groupby(['subject','session']):
        n=len(g)//2;i=g.window_i.to_numpy();origin=g.t_start_utc_ms_exact.to_numpy()-2000*i
        need(len(g)==2*n and n>0 and len(set(origin))==1 and g.session_index.nunique()==1,'TIMING_SESSION_IDENTITY')
        sessions[s,lab]=(float(origin[0]),n,int(g.session_index.iloc[0]))
    need(len({(s,z[2]) for (s,l),z in sessions.items()})==len(sessions),'TIMING_LABEL_REUSE')
    return sessions

def load_timing(grid):
    meta=[];reg_hashes=set();g2=read(ROOT/'release/NCHU_5090_A01_repro/G2_LOCKS.json')
    gid=hashlib.sha256(json.dumps(g2,sort_keys=True).encode()).hexdigest()
    for sub in sorted(SUBS):
        p=T04/'checkpoints'/f'{sub}.json';m=read(p.with_name(p.name+'.manifest.json'));check(p,m['sha256']);z=m['metadata']
        need(z['project']=='NCHU_5090_A01' and z['task']=='NCHU_5090_A01-T04' and z['subject']==sub and z['g2_lock']==gid and z['script_sha256']==PIPELINE_SHA and z['polarity']==['ppg',1],'T04_CHECKPOINT_PROVENANCE')
        reg_hashes.add(z['t02_registry_sha256']);meta.extend(project_timing(p.read_bytes()))
    need(len(reg_hashes)==1,'REGISTRY_LOCK_DISAGREEMENT')
    return exact_sessions(grid,meta),reg_hashes.pop()

def registry(path,raw,subjects):
    d=pd.read_csv(path,usecols=['subject','device','signal','source_path'],keep_default_na=False,dtype=str)
    maps={};allpaths=set()
    for sub in sorted(subjects):
        m={}
        for dev,sig in SIGS:
            z=d[(d.subject==sub)&(d.device==dev)&(d.signal==sig)];need(len(z)==1,'REGISTRY_CARDINALITY')
            rel=z.source_path.iloc[0];p=safe(raw,rel);parts=PurePosixPath(rel).parts
            need(len(parts)>=4 and parts[:2]==('Dataset',sub) and p.name.lower()==sig.lower()+'.csv' and p.is_file() and not p.is_symlink() and p.resolve()==p.absolute(),'WRIST_REGISTRY_PATH')
            need(p not in allpaths,'DUPLICATE_RAW_PATH');m[dev,sig]=p;allpaths.add(p)
        maps[sub]=m
    return maps,allpaths

class Audit:
    """Fail closed before raw access; durable attempted-open ledger survives technical failures."""
    def __init__(self,raw,allowed,log,named_root=True):
        self.raw=raw.resolve();self.allowed={p.resolve() for p in allowed};self.log=log;self.seen=set();self.enabled=False;self.named_root=named_root
    def note(self,s):
        with self.log.open('a',encoding='utf-8') as f:f.write(s+'\n');f.flush();os.fsync(f.fileno())
    def hook(self,event,args):
        if event!='open' or not args:return
        try:p=Path(os.fsdecode(args[0]))
        except (TypeError,ValueError):return
        if p.name.lower() in ('hr.csv','ibi.csv','ecg.csv'):raise Stop('FORBIDDEN_FILE_OPEN')
        # resolve only possible dataset paths; no file content reads
        q=p.absolute()
        if q.is_relative_to(self.raw) or (self.named_root and 'GalaxyPPG_zenodo14635823' in q.parts):
            q=q.resolve();need(self.enabled and q in self.allowed and q not in self.seen,'RAW_OPEN_DENIED')
            mode=args[1];flags=args[2];need((mode is None or not any(x in mode for x in 'wax+')) and (flags is None or flags&os.O_ACCMODE==os.O_RDONLY),'RAW_WRITE_DENIED')
            self.seen.add(q);self.note('OPEN_ATTEMPT '+q.as_posix())

# 25 Hz T04 unfiltered, polarity-corrected grid is preserved. Do not double bandpass.
# Missing context is never filled; only actual session-start OPS-10 padding is permitted.
def runs(mask):
    edge=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)));return list(zip(edge[::2],edge[1::2]))
def features_for(ppg,acc,ready,n,adapter,prep):
    good=np.isfinite(ppg).all(axis=1)&np.isfinite(acc).all(axis=1)
    need(len(ppg)==len(acc)==50*(n-1)+200,'SESSION_GRID_LEN')
    blocks=[]
    for a,b in runs(good):
        a=int((a+49)//50*50);b=int(b);m=(b-a-200)//50+1
        if m<=0:continue
        # Exact common whole-window duration, no crossing a source gap.
        stop=a+200+50*(m-1);p=resample_poly(ppg[a:stop],64,25,axis=0);q=resample_poly(acc[a:stop],32,25,axis=0)
        need(len(p)==512+128*(m-1) and len(q)==256+64*(m-1),'RESAMPLE_LENGTH')
        if a==0 and m==n:
            x,_=adapter.arrays(p,q,np.zeros(n,dtype=np.float32),n);ix=np.flatnonzero(ready);return ix,(x[0][ix],x[1][ix])
        # Same upstream filters/spectral functions as adapter; pooled finite-session normalization.
        sp=np.stack([np.stack([prep.process_window_spec_ppg(p[i*128:i*128+512],64,535,.5,3.5),prep.process_window_spec_acc(q[i*64:i*64+256],32,535,.5,3.5)],axis=-1) for i in range(m)])
        ti=prep.process_window_time(p,64,64,.1,18);blocks.append((a//50,m,sp,ti))
    if not blocks:return np.empty(0,dtype=int),(np.empty((0,7,64,2),np.float32),np.empty((0,1280,1),np.float32))
    allsp=np.concatenate([z[2] for z in blocks]);allti=np.concatenate([z[3] for z in blocks]);sm,ss=allsp.mean(),allsp.std()+1e-10;tm,ts=allti.mean(),allti.std()+1e-10
    ix=[];xs=[];xt=[]
    for start,m,sp,ti in blocks:
        x=adapter.context(((sp-sm)/ss).astype(np.float32),((ti-tm)/ts).astype(np.float32),m)
        loc=np.arange(0 if start==0 else 6,m,dtype=int);loc=loc[ready[start+loc]]
        ix.extend(start+loc);xs.append(x[0][loc]);xt.append(x[1][loc])
    return np.asarray(ix,dtype=int),(np.concatenate(xs),np.concatenate(xt))

def session_features(streams,dev,origin,n,g,signals,adapter,prep):
    ps='BVP' if dev=='e4' else 'PPG';end=origin+8000+2000*(n-1)
    _,ppg=signals.onto_session_grid(streams[dev,ps],origin,end,False,1)
    _,pf=signals.onto_session_grid(streams[dev,ps],origin,end,True,1)
    _,acc=signals.onto_session_grid(streams[dev,'ACC'],origin,end)
    p=np.isfinite(ppg).all(axis=1);a=np.isfinite(acc).all(axis=1);f=np.isfinite(pf).all(axis=1)
    pfrac=np.array([p[i*50:i*50+200].mean() for i in range(n)]);afrac=np.array([a[i*50:i*50+200].mean() for i in range(n)])
    present=(pfrac>=.95-1e-12)&(afrac>=.95-1e-12)
    need(np.allclose(pfrac,g.ppg_present_fraction.to_numpy(),rtol=0,atol=1e-10) and np.allclose(afrac,g.acc_present_fraction.to_numpy(),rtol=0,atol=1e-10) and np.array_equal(present,g.device_present.to_numpy()),'T04_GAP_EQUIVALENCE_FAIL')
    ready=present & np.array([f[i*50:i*50+200].all() and p[i*50:i*50+200].all() and a[i*50:i*50+200].all() for i in range(n)])
    ix,x=features_for(ppg,acc,ready,n,adapter,prep);need(len(ix)==len(x[0])==len(x[1]) and np.isfinite(x[0]).all() and np.isfinite(x[1]).all(),'FEATURE_FAIL')
    return ix,x

def probabilities(n,dim,ix,p):
    # Uniform emission = no observation. Transition-only update preserves elapsed time and state.
    z=np.full((n,dim),1/dim,dtype=np.float32);need(p.shape==(len(ix),dim) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(axis=1),1,rtol=1e-5,atol=1e-5),'PROBABILITY_FAIL');z[ix]=p;return z

def gpu_decode(prefix,prior,ix,x,n):
    import tensorflow as tf
    from beliefppg.model.prior_layer import PriorLayer
    if len(ix)==0:return np.full((n,3),np.nan)
    parts=[]
    with tf.device('/GPU:0'):
        for lo in range(0,len(ix),128):
            v=prefix([tf.convert_to_tensor(a[lo:lo+128]) for a in x],training=False);need(v.device.upper().endswith('/DEVICE:GPU:0'),'GPU_PREFIX_FAIL');parts.append(v.numpy())
        z=probabilities(n,prior.dim,ix,np.concatenate(parts));trans=prior.transition_prior.numpy();need(np.isfinite(trans).all(),'PRIOR_MATRIX_FAIL')
        results=[]
        for u in ('entropy','std'):
            layer=PriorLayer(prior.dim,prior.min_hz,prior.max_hz,is_online=True,return_probs=False,transition_prior=trans,uncert=u)
            h,v=layer.call(tf.convert_to_tensor(z));need(h.device.upper().endswith('/DEVICE:GPU:0'),'GPU_PRIOR_FAIL');results.append((h.numpy(),v.numpy()))
    (h,e),(h2,s)=results;need(np.allclose(h[ix],h2[ix],rtol=1e-5,atol=1e-4) and np.isfinite(np.stack([h[ix],e[ix],s[ix]])).all() and (e[ix]>=-1e-5).all() and (s[ix]>=0).all(),'DECODE_INVALID')
    out=np.full((n,3),np.nan);out[ix]=np.stack([h[ix],e[ix],s[ix]],axis=1);return out

def process_subject(sub,mapping,grid,sessions,signals,adapter,prep,decode,seen):
    streams={(d,s):signals.read_stream(mapping[d,s],d,s,'ppg',seen) for d,s in SIGS};rows={}
    for (subject,lab),(origin,n,_) in sorted(sessions.items(),key=lambda k:k[1][0]):
        if subject!=sub:continue
        for dev in DEVS:
            g=grid[(grid.subject==sub)&(grid.device==dev)&(grid.session==lab)].sort_values('window_i');need(len(g)==n,'SESSION_MAP_FAIL')
            ix,x=session_features(streams,dev,origin,n,g,signals,adapter,prep);out=decode(ix,x,n)
            need(out.shape==(n,3) and np.isfinite(out[ix]).all() and np.isnan(out[np.setdiff1d(np.arange(n),ix)]).all(),'MISSING_OUTPUT_FAIL')
            for i,v in enumerate(out):rows[sub,dev,lab,i]=v
    return rows

def counts(grid,rows):
    keys=list(grid[KEY].itertuples(index=False,name=None));need(set(keys)==set(rows) and len(keys)==len(rows),'UNMATCHED_GRID')
    finite={k:bool(np.isfinite(v[0])) for k,v in rows.items()};need(all(np.isfinite(v).all() or np.isnan(v).all() for v in rows.values()),'PARTIAL_MISSING')
    matched=Counter(k[1] for k in keys);na=Counter(k[1] for k in keys if not finite[k]);num=Counter();den=Counter()
    for s,d,l,i in keys:
        if d=='e4':den[s]+=1;num[s]+=int(finite[s,'e4',l,i] and finite[s,'galaxy',l,i])
    passed=sum(2*num[s]>=den[s] for s in den);return matched,na,passed

def write_csv(p,grid,rows):
    with p.open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(OUTPUT)
        for k in grid[KEY].itertuples(index=False,name=None):w.writerow([*k,*[format(v,'.12g') if np.isfinite(v) else NA for v in rows[k]]])
        f.flush();os.fsync(f.fileno())

def publish(stage,entries,grid,rows,audit,b1):
    target=stage/OUT;dest_aud=stage/AUD;manifest=stage/'SHA256SUMS.txt';need(not target.exists() and not dest_aud.exists(),'ONE_TIME_OUTPUT_EXISTS')
    need(b1.parse_sums(manifest)==entries,'STAGE_MANIFEST_CHANGED');verify(stage,entries)
    with tempfile.TemporaryDirectory(prefix='.b2_tmp_',dir=stage) as tmp:
        p=Path(tmp);write_csv(p/'out.csv',grid,rows);(p/'audit.txt').write_bytes(audit.read_bytes());new={**entries,OUT:sha(p/'out.csv'),AUD:sha(p/'audit.txt')}
        (p/'sums').write_text(''.join(f'{h}  {n}\n' for n,h in sorted(new.items())),encoding='utf-8')
        target.parent.mkdir(exist_ok=True);need(not target.exists() and not dest_aud.exists(),'PUBLISH_COLLISION')
        # Retain any published artifact on failure; never erase it to enable another raw read.
        os.replace(p/'out.csv',target);os.replace(p/'audit.txt',dest_aud);os.replace(p/'sums',manifest);need(b1.parse_sums(manifest)==new,'MANIFEST_PUBLISH_FAIL');verify(stage,new)
    return len(new)

def preflight():
    need(ROOT.name=='NCHU_5090_A01','PROJECT_GUARD');need(not (ST/OUT).exists() and not (ST/AUD).exists(),'ONE_TIME_OUTPUT_EXISTS')
    check(ROOT/'plan/05_Addendum_C_SOTA_estimator.md',ADD);bpath=ROOT/'src/x06/b1/run_b1.py';check(bpath,B1_SHA);b1=load_module('locked_b1',bpath)
    locks=b1.verify_g2c(ROOT,ST/'G2C_LOCKS.json',G2C);need(locks['outputs/X06_STAGE/'+MODEL]==MODEL_SHA,'MODEL_LOCK_FAIL');check(ST/MODEL,MODEL_SHA)
    entries=b1.parse_sums(ST/'SHA256SUMS.txt');need(len(entries)==77 and entries['G2C_LOCKS.json']==G2C,'X06_MANIFEST_COUNT');verify(ST,entries)
    need(all(entries[k.removeprefix('outputs/X06_STAGE/')]==h for k,h in locks.items() if k.startswith('outputs/X06_STAGE/')),'X06_LOCK_DISAGREEMENT')
    actual={p.relative_to(ST).as_posix() for p in ST.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock')};need(actual==set(entries),'STAGE_FILESET')
    check(T04/'SHA256SUMS.txt',T04_SHA);t4=b1.parse_sums(T04/'SHA256SUMS.txt');need(len(t4)==14,'T04_MANIFEST_COUNT');verify(T04,t4)
    for n,h in [('src/t04/signals.py',SIGNALS_SHA),('src/t04/locked.py',LOCKED_SHA),('src/t04/pipeline.py',PIPELINE_SHA),('src/t03/algorithms.py',ALG_SHA)]:check(ROOT/n,h)
    g=read_grid(T04/'windows_galaxy.csv');sessions,rh=load_timing(g);rp=ROOT/'outputs/T02_HF3/derived_timeline.csv';check(rp,rh);maps,paths=registry(rp,RAW,SUBS)
    need(len(paths)==92,'WRIST_FILESET')
    source=ROOT/'.x06_tools/BeliefPPG';archive=ROOT/'.x06_tools/BeliefPPG_source.zip';check(archive,b1.SOURCE_SHA)
    with zipfile.ZipFile(archive) as z:
        need(z.comment.decode().strip()==b1.COMMIT,'SOURCE_COMMIT_FAIL')
        for n in z.namelist():
            if n.endswith('.py') or n=='requirements.txt':need(safe(source,n).read_bytes()==z.read(n),'UPSTREAM_CHANGED')
    hf=ROOT/'src/x06/train_hf2.py';check(hf,b1.HF2_SHA);runner=load_module('locked_hf2',hf);runner.env_gate()
    sys.path.insert(0,str(source));ap=ROOT/'src/x06/a1gpu/adapter.py';check(ap,b1.ADAPTER_SHA);adapter=load_module('locked_adapter',ap)
    sys.path.insert(0,str(ROOT/'src/t03'));sys.path.insert(0,str(ROOT/'src/t04'))
    import algorithms,signals
    need(Path(algorithms.__file__).resolve()==(ROOT/'src/t03/algorithms.py').resolve() and Path(signals.__file__).resolve()==(ROOT/'src/t04/signals.py').resolve(),'MODULE_ORIGIN_FAIL')
    need(signals.SPEC=={'e4':{'BVP':64,'ACC':32},'galaxy':{'PPG':25,'ACC':25},'polar':{'ECG':130}} and signals.POLAR_SHIFT_MS==32400000.,'T04_CLOCK_OR_RATE_FAIL')
    print('G2C_ENTRIES_PASS=85/85\nX06_STAGE_SHA_PASS=77/77\nT04_SHA_PASS=14/14\nT04_TIMING_PROJECTION_PASS\nNATIVE_RATES_HZ=E4:64/32;GW5:25/25\nMODEL_SHA='+MODEL_SHA,flush=True)
    return b1,runner,adapter,signals,g,sessions,maps,paths,entries,t4

def model_setup(runner):
    import tensorflow as tf
    from beliefppg.model.belief_ppg import build_belief_ppg
    from beliefppg.model.binned_regression_loss import BinnedRegressionLoss
    from beliefppg.model.prior_layer import PriorLayer
    from beliefppg.util import preprocessing as prep
    gpu=tf.config.list_physical_devices('GPU');need(gpu and tf.test.is_built_with_cuda() and tf.__version__=='2.21.0','GPU_ENV_FAIL')
    tf.config.set_visible_devices(gpu[0],'GPU');tf.config.experimental.set_memory_growth(gpu[0],True)
    tf.config.threading.set_intra_op_parallelism_threads(len(os.sched_getaffinity(0)));tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(20261126);tf.config.experimental.enable_op_determinism()
    with tf.device('/GPU:0'):
        inf=tf.keras.models.load_model(str(ST/MODEL),compile=False);prior=inf.get_layer('prior_layer');need(isinstance(prior,PriorLayer) and prior.is_online.numpy() and not prior.return_probs,'LOCKED_PRIOR_FAIL')
        prefix=tf.keras.Model(inf.input,prior.input);need(prefix.trainable_variables and all(v.device.upper().endswith('/DEVICE:GPU:0') for v in prefix.trainable_variables),'GPU_VARIABLE_FAIL')
    runner.prior_continuity_gate();return prep,lambda ix,x,n:gpu_decode(prefix,prior,ix,x,n)

def main():
    # Install a deny-first guard before even the lock verification; arm it only after GPU dry run.
    guard=Audit(RAW,set(),ROOT/'logs'/('X06_B2_FILE_OPEN_AUDIT_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'.txt'));sys.addaudithook(guard.hook)
    previous=sorted((ROOT/'logs').glob('X06_B2_FILE_OPEN_AUDIT_*.txt'))
    for old in previous:
        print('PREVIOUS_B2_AUDIT='+str(old),flush=True)
    guard.note('PROJECT=NCHU_5090_A01 TASK=X06-B2\nATTEMPT_STARTED\nRAW_ACCESS_DISABLED')
    for old in previous:guard.note('PREVIOUS_ATTEMPT_AUDIT '+old.as_posix())
    try:
        b1,runner,adapter,signals,g,sessions,maps,paths,entries,t4=preflight();prep,decode=model_setup(runner)
        from dry_b2 import dry_run
        dry_run(signals,adapter,prep,decode,b1,ROOT/'logs');need(not guard.seen,'RAW_OPEN_BEFORE_DRY_RUN')
        print('SYNTHETIC_FULL_GPU_DRY_RUN_PASS\nUSECOLS_GUARD_PASS',flush=True)
    except Exception as e:
        import traceback
        t=traceback.extract_tb(e.__traceback__)[-1];guard.note(f'PREFLIGHT_FAIL={type(e).__name__} AT {Path(t.filename).name}:{t.lineno}\nRAW_OPEN_COUNT={len(guard.seen)}\nRC=41');print('RAW_OPEN_AUDIT='+str(guard.log),flush=True);print(f'PREFLIGHT_STOP={type(e).__name__} {str(e) if isinstance(e,Stop) else ""} AT {Path(t.filename).name}:{t.lineno}',flush=True);return 41,None
    guard.allowed={p.resolve() for p in paths};guard.note('PROJECT=NCHU_5090_A01 TASK=X06-B2\nNATIVE_RATES_HZ=E4:64/32;GW5:25/25\nMODEL_SHA='+MODEL_SHA+'\nDETERMINISM=ON\nSYNTHETIC_FULL_GPU_DRY_RUN_PASS\nUSECOLS_GUARD_PASS');guard.enabled=True
    print('RAW_OPEN_AUDIT='+str(guard.log),flush=True);rows={};seen=set()
    try:
        for sub in sorted(SUBS):rows.update(process_subject(sub,maps[sub],g,sessions,signals,adapter,prep,decode,seen));print('SUBJECT_COMPLETE='+sub,flush=True)
        guard.enabled=False;need(guard.seen==guard.allowed and len(seen)==92,'RAW_OPEN_ACCOUNTING');m,na,passed=counts(g,rows)
        guard.note('RAW_OPEN_COUNT=92\nRAW_OPEN_ACCOUNTING_PASS\nNO_ECG_HR_IBI_OPEN\nINPUT_DURATION=PPG_ACC_SUPPORT_WITHIN_FROZEN_T04_COMPLETE_WINDOW_SPAN\nT04_UNFILTERED_25HZ_GRID_TO_64_32HZ_POLYPHASE\nGAP_POLICY=NO_OBSERVATION_TRANSITION_ONLY;NA_OUTPUT;NO_CONTEXT_REPAD\nSUBJECTS_PASS_50PCT='+str(passed)+'\nPRESPECIFIED_GATE_RC='+str(0 if passed>=18 else 42))
        check(ST/MODEL,MODEL_SHA);b1.verify_g2c(ROOT,ST/'G2C_LOCKS.json',G2C);check(T04/'SHA256SUMS.txt',T04_SHA);verify(T04,t4)
        size=publish(ST,entries,g,rows,guard.log,b1);need(size==79,'UPDATED_STAGE_COUNT');print('X06_STAGE_SHA_PASS=79/79',flush=True)
        return (0 if passed>=18 else 42),(m,na,passed)
    except Exception as e:
        guard.enabled=False;import traceback
        t=traceback.extract_tb(e.__traceback__)[-1];guard.note(f'FAIL={type(e).__name__} AT {Path(t.filename).name}:{t.lineno}\nRAW_OPEN_COUNT={len(guard.seen)}\nOUTPUT_EXISTS={int((ST/OUT).exists())}')
        print(f'B2_STOP={type(e).__name__} {str(e) if isinstance(e,Stop) else ""} AT {Path(t.filename).name}:{t.lineno}\nRAW_OPEN_COUNT={len(guard.seen)}',flush=True);return 1,None

if __name__=='__main__':
    rc,result=main();print('PROJECT=NCHU_5090_A01\nTASK=X06-B2')
    if result:
        m,na,n=result;print(f'MATCHED_E4={m["e4"]}\nMATCHED_GW5={m["galaxy"]}\nUNMATCHED=0\nUNMATCHED_E4=0\nUNMATCHED_GW5=0\nNOT_AVAILABLE_E4={na["e4"]}\nNOT_AVAILABLE_GW5={na["galaxy"]}\nFINITE_HR_E4={m["e4"]-na["e4"]}\nFINITE_HR_GW5={m["galaxy"]-na["galaxy"]}\nSUBJECTS_PASS_50PCT={n}')
    else:
        for k in ['MATCHED_E4','MATCHED_GW5','UNMATCHED','NOT_AVAILABLE_E4','NOT_AVAILABLE_GW5','SUBJECTS_PASS_50PCT']:print(k+'=NOT_COMMITTED')
    print('MODEL_SHA='+MODEL_SHA+'\nRC='+str(rc),flush=True);sys.exit(rc)
