"""Addendum N, N1-N3. Frozen inference and aggregate external evaluation only."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse, gc, hashlib, importlib.util, json, os, re, time
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import scipy
from scipy import io, signal
import sklearn

PROJ = Path(__file__).resolve().parents[2]
SHARED = PROJ.parent / 'Shared_Data'
DATASET = 'WildPPG_polybox_NWTuyNojU7aya1y'
IDS = 'an0 e61 fex k2s kjd l38 n31 ngh p5d p9p qm9 ssx trh tz8 u7y w4p'.split()
PLAN_SHA = '0d10d67ee9fbb69a2897cb4212a0d08f690ecd0a17bb1a8c6791f3e7e0269890'
CORR = PROJ / 'outputs/H01/corr_root/outputs'
OUT = PROJ / 'outputs/H07_N/N1'
MODELS = {'model_final.json': '2ecc84dfb267a70b23063ce7dbad95aa94c0c7b525d1cc0ce7e4b266ac2de3d5',
          'thresholds.json': '4855f049a82a14dde55a6c16a847bc9203c40a8922bc35abe611968f955dddf3',
          'l2_strata.csv': 'cea7b414530d61c40e9ec6c11822fe43a4e9e944569212364a58544f4ffbfae4'}
CODE = {'src/t03/algorithms.py':'4393d9c3f69d7e6dee1725e8f0293e57c2052e23246ddcf6106205438af787e2',
        'src/t04/locked.py':'4642e55a19e03ca4ff277e7c98a47b4cb769bdeb8097228d46d847cdb9f95fe3',
        'src/h03/run_h03.py':'a380d3ebf4f1f4bb38b34d9d4aa90fecc43a5d22c7836f107c04303bb07e646a',
        'src/h04/run_h04.py':'352ce99e51e66db6786a4acca281d994994366a2c167d25ec418739c90820363',
        'src/h05/run_h05.py':'f7f8913e1633c0bc89b5e9309a91cb5bff93d1732678918a3a22c25b5ba6b414',
        'src/h06_l2/run_l2.py':'94995f9a9e4bf6f95de0ce6433467eb06f63702d474c54a0b5ffd095e205de18',
        'src/t03b/modeling.py':'a5e1cd7b767564f87fc697b9d4a8b79d369b2015ed6b259a10ec3eaf1f234f81'}
KS = (5,3,10)
SCORES = ('COMBINED','ACC','PPG_SQI')
SPECS = tuple(('WELCH',x) for x in SCORES)
KEYS = ('WELCH','ACC','PPG_SQI')
POL = ('PRIMARY','S-POL')
B, SEED = 2000, 20261214
DIVS = np.array([1,9.80665,64,256,512,1024,2048,4096,8192,16384],float)
FS = 128
LOG = None

def need(ok, msg):
    if not ok: raise RuntimeError(msg)

def report(msg):
    print(msg,flush=True)
    if LOG is not None:
        LOG.write(str(msg)+'\n'); LOG.flush()

def now(): return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()

def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def verify(p,h):
    need(Path(p).is_file() and not Path(p).is_symlink(),'MISSING_OR_LINK:'+Path(p).name)
    got=sha(p); need(got==h,'SHA256_MISMATCH:'+Path(p).name); return got

def mod(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def modules():
    for p,h in CODE.items(): verify(PROJ/p,h)
    # H03/H05 import modeling, which imports the existing T03B common.py.
    h03=mod('n_h03',PROJ/'src/h03/run_h03.py')
    h05=mod('n_h05',PROJ/'src/h05/run_h05.py')
    l2=mod('n_l2',PROJ/'src/h06_l2/run_l2.py')
    lock=mod('n_locked',PROJ/'src/t04/locked.py')
    # Project L2 functions use this module-level tuple to construct columns.
    # Restrict it in this isolated imported module to the three authorized Welch arms.
    l2.SPECS=SPECS
    need(list(h03.alg.FEATURES)==list(lock.T03_NAMES),'FEATURE_ORDER')
    return h03,h05,l2,lock

def write_json(p,obj):
    with p.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=True,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())

def write_csv(p,rows):
    with p.open('x',encoding='utf-8',newline='') as f:
        pd.DataFrame(rows).to_csv(f,index=False,na_rep='NOT_AVAILABLE',float_format='%.17g'); f.flush(); os.fsync(f.fileno())

def discover():
    folder=SHARED/'raw'/DATASET/'data'
    manifest=SHARED/'checksums'/(DATASET+'.sha256')
    found={}
    for line in manifest.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip() or line.lstrip().startswith('#'): continue
        m=re.fullmatch(r'([a-fA-F0-9]{64})[ \t]+\*?(.+)',line)
        need(m is not None,'CHECKSUM_FORMAT')
        name=m[2].replace('\\','/').rsplit('/',1)[-1]
        if not re.fullmatch(r'WildPPG_Part_[A-Za-z0-9]+\.mat',name): continue
        need(name not in found,'DUPLICATE_CHECKSUM'); found[name]=m[1].lower()
    files=[folder/f'WildPPG_Part_{p}.mat' for p in IDS]
    need(set(found)=={p.name for p in files}=={p.name for p in folder.glob('WildPPG_Part_*.mat')},'MAT_FILE_SET')
    hashes={}
    for i,p in enumerate(files,1):
        need(p.resolve().parent==folder.resolve(),'MAT_PATH')
        hashes[p.name]=verify(p,found[p.name]); report(f'SHA256_PASS={i}/16 {p.name}')
    return files,hashes

def model_paths():
    return {'model_final.json':CORR/'T03/model_final.json','thresholds.json':CORR/'T03/thresholds.json',
            'l2_strata.csv':PROJ/'outputs/H06_L2/l2_strata.csv'}

def load_models(paths):
    hashes={k:verify(p,MODELS[k]) for k,p in paths.items()}
    model=json.loads(paths['model_final.json'].read_text('utf8'))
    th=json.loads(paths['thresholds.json'].read_text('utf8'))
    taus=np.array([th[s]['tau'] for s in SCORES],float)
    need(np.isfinite(taus).all() and model['tau']==taus[0],'TAU_MISMATCH')
    return model,taus,pd.read_csv(paths['l2_strata.csv']),hashes

def old_arms(h03):
    """Source and Galaxy portions of H03.load + L2.configure, Welch only.
    No unrelated CNN/WESAD/MOSCATO input or refit is needed for N.
    """
    paths=[CORR/'T03/windows_dalia.csv', CORR/'T04/windows_galaxy.csv']
    hashes={str(p.relative_to(PROJ)):sha(p) for p in paths}
    src=h03.read(paths[0]); gal=h03.read(paths[1]); num=h03.num; flag=h03.flag
    need(not src.duplicated(['subject','window_i']).any(),'SOURCE_DUPLICATE_KEY')
    s=dict(sub=src.subject.to_numpy(str),ids=list(h03.SRC_IDS),idx=num(src.window_i),valid=flag(src.ecg_valid),motion=num(src.A_RMS))
    ready=~flag(src.ppg_missing); err=num(src.err_bpm)
    for k,sc in zip(KEYS,SCORES): s[k]=dict(score=num(src['score_'+sc]),ready=ready,err=err)
    t={}; pair=None
    for name,dev in h03.DEVICES:
        d=gal[gal.device==dev].reset_index(drop=True)
        keys=list(zip(d.subject,d.session_index,d.window_i)); need(len(keys)==len(set(keys)),'GALAXY_DUPLICATE_KEY')
        if pair is None: pair=keys
        else: need(pair==keys,'GALAXY_PAIRING')
        present=num(d.device_present.astype(str).str.upper().map({'TRUE':1,'FALSE':0,'1':1,'0':0,'1.0':1,'0.0':0}))==1
        hr=num(d.HR_PPG_welch); ref=num(d.HR_ECG_bpm); sub=d.subject.to_numpy(str)
        a=dict(sub=sub,ids=sorted(set(sub)),idx=num(d.t_start_utc_ms),valid=flag(d.ecg_valid),motion=num(d.A_RMS))
        need(len(a['ids'])==23,'GALAXY_PARTICIPANT_COUNT')
        for k,sc in zip(KEYS,SCORES): a[k]=dict(score=num(d['score_WELCH_'+sc]),ready=present & np.isfinite(hr),err=np.abs(hr-ref))
        t[name]=a
    for a in [s,*t.values()]: need(set(a['ids'])==set(a['sub']) and all(np.any(a['valid'] & (a['sub']==p)) for p in a['ids']),'SOURCE_OR_GALAXY_VALIDITY')
    return s,t,hashes

def text_leaf(x):
    a=np.asarray(x)
    if not a.size: return ''
    need(a.dtype.kind in 'US','METADATA_NOT_STRING')
    return ''.join(str(v) for v in a.ravel())

def vector(node):
    need(float(np.asarray(node.fs).item())==FS,'SAMPLING_RATE_NOT_128')
    a=np.asarray(node.v)
    need(a.ndim==1 and a.dtype.kind in 'iuf' and len(a)>=1024 and np.isfinite(a).all(),'SIGNAL_SHAPE_OR_FINITE')
    return a

def read_wrist(path, pid):
    d=io.loadmat(path,variable_names=['wrist','id','notes'],squeeze_me=True,struct_as_record=False)
    need('sternum' not in d,'STAGE_A_STERNUM_RETURNED')
    # Participant identity is locked by the N0-mapped filename; metadata id is read but not assumed to use the same spelling.
    need('id' in d,'MAT_ID_MISSING')
    w=d['wrist']; pp=vector(w.ppg_g); axes=[vector(getattr(w,'acc_'+j)) for j in 'xyz']
    need(all(len(x)==len(pp) for x in axes),'WRIST_GRID_MISMATCH')
    return pp,np.column_stack(axes),text_leaf(d['notes'])

def choose_divisor(medians):
    x=np.asarray(medians,float); need(np.isfinite(x).all() and (x>0).all(),'ACC_MEDIAN_INVALID')
    v=DIVS[np.argmin(np.abs(np.log(x[:,None])-np.log(DIVS[None,:])),axis=1)]
    tally=Counter(map(float,v)); d,n=tally.most_common(1)[0]
    need(n>len(x)/2,'ACC_NO_STRICT_MAJORITY')
    return float(d), x/d, v

def window_count(n): return (n-1024)//256+1

def extract(pp,ac,div,alg):
    n=window_count(len(pp)); need(n>0,'NO_WINDOWS')
    p=alg.resample25(pp,FS)
    p=signal.sosfiltfilt(signal.butter(4,[.5,4.],fs=25,btype='bandpass',output='sos'),p)
    a=alg.resample25(ac/div,FS)
    X=np.full((n,len(alg.FEATURES)),np.nan); hr=np.full(n,np.nan)
    j=alg.FEATURES.index('A_RMS')
    for i in range(n):
        k=50*i; aw=a[k:k+200]; raw=pp[256*i:256*i+1024]
        need(len(aw)==200 and len(p[k:k+200])==200,'RESAMPLED_GRID_SHORT')
        # Whole raw flat window is not wrist output; do not allow filtering edge ringing to create HR.
        if np.ptp(raw)>0:
            h,f=alg.ppg_hr_features(p[k:k+200],aw)
            hr[i]=h; X[i]=[f[z] for z in alg.FEATURES]
        # L2 weights are from all scheduled windows with finite A_RMS, independent of HR.
        # Exact A_RMS formula in project function, used only if project early return left it missing.
        if not np.isfinite(X[i,j]):
            X[i,j]=np.sqrt(np.mean(signal.detrend(np.linalg.norm(aw,axis=1),type='linear')**2))
    return X,hr

def score_features(X,hr,model,lock):
    ready=np.isfinite(hr)
    d={}
    for pol in POL:
        Y=X if pol=='PRIMARY' else X.copy()
        if pol!='PRIMARY': Y[:,lock.T03_NAMES.index('SK')]*=-1
        combined=lock.infer(model,Y); combined[~ready]=np.nan
        d[pol]={'WELCH':dict(score=combined,ready=ready),
                'ACC':dict(score=-X[:,lock.T03_NAMES.index('A_RMS')],ready=ready),
                'PPG_SQI':dict(score=X[:,lock.T03_NAMES.index('SC')],ready=ready)}
    return d

def target_from(parts,pol,ids):
    rows=[parts[p] for p in ids]
    a=dict(ids=list(ids),sub=np.concatenate([np.full(len(r['hr']),p) for p,r in zip(ids,rows)]),
           idx=np.concatenate([np.arange(len(r['hr'])) for r in rows]),motion=np.concatenate([r['motion'] for r in rows]))
    for k in KEYS:
        a[k]={f:np.concatenate([r[pol][k][f] for r in rows]) for f in ('score','ready')}
    if all('valid' in r for r in rows):
        a['valid']=np.concatenate([r['valid'] for r in rows]); err=np.concatenate([r['err'] for r in rows])
        for k in KEYS: a[k]['err']=err
    return a

def accepted(a,taus):
    return {sp:a[k]['ready'] & np.isfinite(a[k]['score']) & (a[k]['score']>=tau) for sp,k,tau in zip(SPECS,KEYS,taus)}

def all_cuts(h05,l2,s,ids):
    m=s['valid'] & np.isfinite(s['motion']); ps=sorted({i/k for k in KS for i in range(1,k)})
    vals=l2.get_cuts(h05,s['motion'][m],s['sub'][m],ids,ps)
    return {k:vals[[ps.index(i/k) for i in range(1,k)]] for k in KS}

def verify_cuts(cuts,table,l2,sg):
    for k,cut in cuts.items():
        cov=l2.mean_defined(l2.source_coverage(sg,cut))
        for (target,arm,score),d in table[table.K==k].groupby(['target','arm','score']):
            d=d.sort_values('stratum'); need(list(d.stratum)==list(range(1,k+1)),'L2_STRATA_KEYS')
            edges=np.r_[-np.inf,cut,np.inf]
            need(np.allclose(d.a_rms_low_g,edges[:-1],rtol=0,atol=1e-9) and np.allclose(d.a_rms_high_g,edges[1:],rtol=0,atol=1e-9),'L2_CUT_MISMATCH')
            if (arm,score) in SPECS:
                need(np.allclose(d.cov_S,cov[:,SPECS.index((arm,score))],rtol=0,atol=1e-9,equal_nan=True),'L2_SOURCE_COVERAGE_MISMATCH')
        need(len(table[table.K==k])>0,'L2_K_MISSING')
    report('L2_CUTS_AND_SOURCE_COVERAGE_PASS=1e-9')

def forecast(l2,sg,tg,cuts):
    return {k:l2.predict(l2.mean_defined(l2.source_coverage(sg,c)),l2.target_weights(tg,c)) for k,c in cuts.items()}

def shares(a,mask,base=None):
    if base is None: base=np.ones(len(a['sub']),bool)
    v=[]
    for p in a['ids']:
        m=(a['sub']==p)&base; v.append(float(mask[m].mean()) if m.any() else np.nan)
    return np.array(v)

def observed(h03,a,taus):
    # E1 denominator is ECG-valid scheduled windows, exactly as H03/L2.
    # Undefined individuals remain explicit; no silent participant deletion.
    need(all(np.any(a['valid'] & (a['sub']==p)) for p in a['ids']), 'PARTICIPANT_WITH_ZERO_ECG_VALID_WINDOWS')
    return np.column_stack([h03.e1_vector(a,k,a[k]['score'],tau)[0] for k,tau in zip(KEYS,taus)])

def freeze_forecast(path,lockpath,rows):
    write_csv(path,rows); h=sha(path)
    write_json(lockpath,{'file':path.name,'sha256':h,'stage':'A_BEFORE_WILDPPG_ECG','created_utc':now()})
    report('FORECAST_LOCK_SHA256='+h); report('FORECAST_LOCK_JSON_SHA256='+sha(lockpath)); return h

def guard(path,lockpath,expected,read=lambda p:p.read_bytes()):
    need(isinstance(expected,str) and re.fullmatch('[a-f0-9]{64}',expected),'FORECAST_HASH_MISSING')
    try: b=read(path); lock=json.loads(read(lockpath))
    except (OSError,ValueError): raise RuntimeError('FORECAST_FILE_OR_LOCK_MISSING_OR_INVALID') from None
    need(lock.get('sha256')==expected and lock.get('file')==path.name and lock.get('stage')=='A_BEFORE_WILDPPG_ECG' and sha_bytes(b)==expected,'FORECAST_LOCK_MISMATCH')

def read_ecg(path,n,forecast_path,lockpath,expected,alg):
    guard(forecast_path,lockpath,expected) # always immediately before the only target ECG loader
    d=io.loadmat(path,variable_names=['sternum'],squeeze_me=True,struct_as_record=False)
    ecg=vector(d['sternum'].ecg); need(len(ecg)==n,'ECG_WRIST_GRID_MISMATCH')
    peaks=alg.detect_rpeaks(ecg,fs=FS); flat,ext=alg.ecg_defect_intervals(ecg,fs=FS)
    windows=alg.ecg_windows(peaks,flat,ext,window_count(n),fs=FS)
    v=np.array([r[0] for r in windows],bool); ref=np.array([r[2] if r[0] else np.nan for r in windows],float)
    need(np.array_equal(v,np.isfinite(ref)),'ECG_REFERENCE_VALIDITY_MISMATCH')
    return v,ref

def ci(x):
    a=np.asarray(x,float); a=a[np.isfinite(a)]
    return (*np.quantile(a,[.025,.975]),len(a)) if len(a) else (np.nan,np.nan,0)

def outcome(error,naive):
    need(np.isfinite(error) and np.isfinite(naive),'PRIMARY_FORECAST_UNDEFINED')
    return 'PASS' if abs(error)<=2 else ('PARTIAL' if abs(error)<=.5*abs(naive) else 'FAIL')

def rank_groups(h03,a,k,mask=None):
    valid=a['valid'] if mask is None else a['valid']&mask
    x=a[k]; ready=x['ready']&np.isfinite(x['score'])
    if not np.any(valid): return [np.array([]) for _ in a['ids']],np.nan,0
    try: sel,cov=h03.alg.rank_keep(x['score'],a['sub'],a['idx'],valid,~ready,.8)
    except RuntimeError as e:
        if 'RANK_COVERAGE_UNREACHABLE' not in str(e): raise
        return [np.array([]) for _ in a['ids']],np.nan,0
    need(np.isfinite(x['err'][sel]).all(),'RANK_ERROR_NONFINITE')
    return [x['err'][sel & (a['sub']==p)] for p in a['ids']],100*cov,int(sel.sum())

def p90(h03,g):
    v=[x for x in g if len(x)]; return h03.alg_p90(v) if v else np.nan

class P90Bootstrap:
    """H04 J3 fixed-rank person bootstrap, sorted once, algebraically equivalent to p90_counts."""
    def __init__(self,groups):
        self.n=np.array([len(g) for g in groups]); v=np.concatenate(groups)
        idx=np.repeat(np.arange(len(groups)),self.n); order=np.argsort(v,kind='stable'); self.v=v[order]; self.idx=idx[order]
    def one(self,counts):
        per=np.divide(counts,self.n,out=np.zeros(len(self.n),float),where=self.n>0)
        total=np.sum(counts[self.n>0]);
        if not total: return np.nan
        cum=np.cumsum(per[self.idx]/total); i=np.searchsorted(cum,.9,side='left')
        return float(self.v[min(i,len(self.v)-1)])
    def many(self,draws):
        return np.array([self.one(np.bincount(row,minlength=len(self.n))) for row in draws])

def boot_forecast(h05,l2,s,sg,a,tg,obs,ds,dt,output):
    errors={k:np.full((len(ds),len(SCORES)),np.nan) for k in KS}
    for r,(si,ti) in enumerate(zip(ds,dt)):
        cuts=all_cuts(h05,l2,s,[s['ids'][i] for i in si])
        for k,c in cuts.items():
            cov=l2.mean_defined(l2.source_coverage(sg,c)[si]); w=l2.target_weights(tg,c)[ti]
            fc=l2.predict(cov,w).mean(axis=0)
            errors[k][r]=100*(fc-obs[ti].mean(axis=0))
        if (r+1)%250==0: report(f'N1_BOOTSTRAP_{output}={r+1}/{len(ds)}')
    return errors

def evaluate(h03,h05,l2,s,old,parts,sg,cuts,taus,locked_rows):
    rng=np.random.default_rng(SEED); ds=rng.integers(0,len(s['ids']),(B,len(s['ids'])))
    # Full primary/S-POL share exact draws; sensitivity draws from the same seeded generator.
    dt_full=rng.integers(0,len(IDS),(B,len(IDS)))
    s_obs=observed(h03,s,taus); need(np.isfinite(s_obs).all(),'SOURCE_E1_UNDEFINED')
    old_e2={}; old_boot={}; rows1=[]; rows2=[]; rows3=[]; counts=[]; main_outcome=None
    for name,a in dict(S=s,**old).items():
        av=observed(h03,a,taus)
        for j,k in enumerate(KEYS):
            g,cov,n=rank_groups(h03,a,k); val=p90(h03,g)
            rows3.append(dict(population='ALL',polarity='SOURCE_OR_RELEASED',arm='WELCH',score=SCORES[j],dataset=name,E1=100*av[:,j].mean(),E2=val,E2_coverage_percent=cov,E2_retained_windows=n,participants=len(a['ids'])))
            if name=='S': old_e2[j]=val; old_boot[j]=P90Bootstrap(g).many(ds)
    for pop,ids in [('ALL',IDS),('ECG_VALID_GE50',[p for p in IDS if parts[p]['valid'].mean()>=.5])]:
        need(len(ids)>0,'EMPTY_SENSITIVITY_POPULATION')
        dt=dt_full if ids==IDS else rng.integers(0,len(ids),(B,len(ids)))
        # Motion/availability do not change by polarity. Bootstrap forecast once, use both observed arrays.
        a0=target_from(parts,'PRIMARY',ids); tg=l2.make_groups(a0); fc=forecast(l2,sg,tg,cuts)
        o0=observed(h03,a0,taus); o1=observed(h03,target_from(parts,'S-POL',ids),taus)
        need(np.isfinite(o0).all() and np.isfinite(o1).all(),'PARTICIPANT_WITH_ZERO_ECG_VALID_WINDOWS')
        err0=boot_forecast(h05,l2,s,sg,a0,tg,o0,ds,dt,pop) if pop=='ALL' or ids!=IDS else full_err0
        if pop=='ALL': full_err0=err0
        diff_boot=100*(o0[dt].mean(axis=1)-o1[dt].mean(axis=1))
        for pol,obs in zip(POL,(o0,o1)):
            if pop!='ALL' and pol!='PRIMARY': continue
            a=a0 if pol=='PRIMARY' else target_from(parts,pol,ids)
            hits=accepted(a,taus); ready=shares(a,a['WELCH']['ready'])
            for k in KS:
                if pop!='ALL' and k!=5: continue
                for j,sc in enumerate(SCORES):
                    if pop!='ALL' and sc!='COMBINED': continue
                    f=100*fc[k][:,j].mean(); e=100*obs[:,j].mean(); naive=100*s_obs[:,j].mean(); adj=100*np.mean(fc[k][:,j]*ready)
                    if pop=='ALL':
                        prior=locked_rows[k,pol,sc]; need(abs(f-prior['forecast'])<=1e-10 and abs(adj-prior['forecast_adjusted'])<=1e-10,'FORECAST_CHANGED_AFTER_LOCK')
                    b=err0[k][:,j]+(diff_boot[:,j] if pol=='S-POL' else 0)
                    lo,hi,nd=ci(b); result=outcome(f-e,naive-e) if k==5 and sc=='COMBINED' else 'NOT_PRIMARY'
                    if pop=='ALL' and pol=='PRIMARY' and k==5 and sc=='COMBINED': main_outcome=result
                    aw=100*shares(a,hits[SPECS[j]]).mean()
                    rows1.append(dict(population=pop,polarity=pol,arm='WELCH',score=sc,K=k,participants=len(ids),tau=taus[j],forecast=f,observed_E1=e,observed_all_window=aw,forecast_error=f-e,ci_low=lo,ci_high=hi,n_draws_defined=nd,naive_forecast=naive,naive_error=naive-e,device_output_share=ready.mean(),forecast_adjusted=adj,adjusted_error=adj-e,adjusted_all_window_error=adj-aw,outcome=result))
            edges=np.r_[-np.inf,cuts[5],np.inf]
            for j,key in enumerate(KEYS):
                if pop!='ALL' and key!='WELCH': continue
                covs=[]
                for b in range(5):
                    lo,hi=edges[b:b+2]; mask=(a['motion']>lo)&(a['motion']<=hi); sm=(s['motion']>lo)&(s['motion']<=hi)
                    v=shares(a,hits[SPECS[j]],a['valid']&mask); covs.append(v)
                    g,cov,n=rank_groups(h03,a,key,mask)
                    gs=l2.score_groups(s,SPECS[j],lo,hi,source=True); gt=l2.score_groups(a,SPECS[j],lo,hi,source=False)
                    distance=h05.w1(gs,np.ones(len(gs)),gt,np.ones(len(gt))) if any(len(x) for x in gs) and any(len(x) for x in gt) else np.nan
                    rows2.append(dict(population=pop,polarity=pol,arm='WELCH',score=SCORES[j],stratum=b+1,a_rms_low_g=lo,a_rms_high_g=hi,coverage=100*l2.mean_defined(v),E2=p90(h03,g),E2_coverage_percent=cov,E2_retained_windows=n,W1=distance,n_target_participants=int(np.isfinite(v).sum()),n_source_score_participants=sum(bool(len(x)) for x in gs),n_target_score_participants=sum(bool(len(x)) for x in gt)))
                # Difference between marginal person-weighted means in strata; fixed source cuts as H05 K2.
                gap=100*(l2.mean_defined(covs[0])-l2.mean_defined(covs[-1])); boot=100*(l2.mean_defined(covs[0][dt],axis=1)-l2.mean_defined(covs[-1][dt],axis=1)); lo,hi,nd=ci(boot)
                rows2.append(dict(population=pop,polarity=pol,arm='WELCH',score=SCORES[j],stratum='1_MINUS_5',coverage=gap,ci_low=lo,ci_high=hi,n_draws_defined=nd,directional_prediction_met=bool(np.isfinite(lo) and lo>0)))
                g,cov,n=rank_groups(h03,a,key); p=p90(h03,g); bp=P90Bootstrap(g).many(dt)
                e1=100*obs[:,j].mean(); d1=100*(obs[dt,j].mean(axis=1)-s_obs[ds,j].mean(axis=1)); d2=bp-old_boot[j]
                l1,h1,n1=ci(d1); l2_,h2,n2=ci(d2); bl,bh,bn=ci(bp); el,eh,en=ci(100*obs[dt,j].mean(axis=1))
                rows3.append(dict(population=pop,polarity=pol,arm='WELCH',score=SCORES[j],dataset='WildPPG',E1=e1,E2=p,E1_ci_low=el,E1_ci_high=eh,E2_ci_low=bl,E2_ci_high=bh,E2_coverage_percent=cov,E2_retained_windows=n,participants=len(ids),delta_E1_vs_S=e1-100*s_obs[:,j].mean(),delta_E1_ci_low=l1,delta_E1_ci_high=h1,delta_E1_draws=n1,delta_E2_vs_S=p-old_e2[j],delta_E2_ci_low=l2_,delta_E2_ci_high=h2,delta_E2_draws=n2,E2_draws=bn))
                counts.append(stage_row(a,hits[SPECS[j]],key,pop,pol,SCORES[j],'WildPPG'))
    for name,a in dict(S=s,**old).items():
        hits=accepted(a,taus)
        for j,k in enumerate(KEYS): counts.append(stage_row(a,hits[SPECS[j]],k,'ALL','SOURCE_OR_RELEASED',SCORES[j],name))
    need(main_outcome is not None,'MISSING_PRIMARY_OUTCOME')
    return rows1,rows2,rows3,counts,main_outcome

def stage_row(a,hit,key,pop,pol,score,dataset):
    valid=a['valid']; ready=a[key]['ready']; sc=a[key]['score']
    return dict(population=pop,polarity=pol,dataset=dataset,arm='WELCH',score=score,participants=len(a['ids']),scheduled=len(valid),ECG_valid=int(valid.sum()),with_HR=int(ready.sum()),ECG_valid_with_HR=int((valid&ready).sum()),finite_motion=int(np.isfinite(a['motion']).sum()),finite_score=int(np.isfinite(sc).sum()),accepted_all=int(hit.sum()),accepted_ECG_valid=int((hit&valid).sum()))

DECISIONS = '''# N1-N3 execution decisions
- Mapping_N0 supersedes general descriptions. No CNN COMBINED: not run (GPU/checkpoint path not requested). No fitting, re-thresholding, or target HR-based calibration. Full-precision frozen tau from JSON.
- E1 uses ECG-valid scheduled windows as in H03/L2; wrist-off windows with valid ECG stay in the denominator. Also report all-scheduled coverage and output-adjusted residual to both E1 and all-window coverage (forecast minus observed sign).
- Wrist output is finite project Welch HR; a whole constant raw PPG window is treated as no output before filtering, so filter ringing cannot create output. The MAT mapping does not define a separate off-device mask. No partial-window heuristic. ACC finite A_RMS is computed by the identical project formula when the PPG function returns early, for the label-free weights only (and no-output ACC score is never accepted). This rule does not impute PPG or HR.
- Dataset-wide divisor requires strict majority; ties/no majority stop. All raw sample norms must be finite and every corrected median in [0.9,1.1]. Stage A uses only wrist/id/notes top-level MAT variables; unused wrist subfields may be decoded by SciPy but are not accessed. The file checksum necessarily reads raw bytes, not decoded ECG. Stage B is guarded by the on-disk forecast SHA and lock, plus the in-memory expected SHA.
- Source/Galaxy loading uses the Welch subset of H03.load and L2.configure (same columns, readiness, ordering and scores). No CNN, MOSCATO or WESAD files needed. Source bootstrap re-estimates weighted cuts and coverage, tau frozen; 2000 draws via default_rng(20261214), source draws then target draws, same draws for all scores/polarities. Sensitivity cohort defined after ECG; forecast recomputed using its retained people and explicitly labelled post-ECG sensitivity, not part of the prospective lock. Sensitivity reports only primary polarity, COMBINED, K=5 (N1/N2) and COMBINED endpoints (N3). If no person is excluded, reuse the same draw indices and forecast bootstrap.
- N2 fixed full-source K=5 cuts; coverage is person-weighted over defined person-strata, contrast of marginal means with person bootstrap on fixed cuts as H05 K2. W1 uses H05 1000-quantile approximation and L2 score_groups (ECG-valid source, ready target regardless of ECG). E2 uses project rank_keep at 80% of ECG-valid person-weighted windows, then equal-person P90 among retained, per stratum or arm; if unreachable report NOT_AVAILABLE. N3 percentile bootstrap uses fixed point rank selection and person resampling of retained error groups, as H04 J3. It does not rerank windows within each bootstrap draw. Defined draw counts reported. No E/P flags.
- All 16 participants included in primary; zero ECG-valid participant stops rather than silently dropping. Sensitivity excludes only ECG-valid share <50%. Source comparisons and naive forecast use the full-precision frozen OOF E1, not its rounded printed value. Source/Galaxy existing aggregates recomputed for context; no new fits.
- Metadata /notes and raw/corrected ACC medians per participant are explicitly required in run_info; no per-person endpoint or window-level output. All derived windows exist in memory only. One MAT participant loaded at a time, arrays released after use. No github_image.zip access.
'''

def run():
    global LOG
    need(not OUT.exists() and not OUT.is_symlink(),'OUTPUT_EXISTS')
    start=now(); tick=time.monotonic(); verify(PROJ/'plan/17_Addendum_N_WildPPG_external.md',PLAN_SHA)
    h03,h05,l2,lock=modules(); model,taus,table,mhash=load_models(model_paths())
    need(model['features']==list(lock.T03_NAMES),'MODEL_FEATURES')
    (PROJ/'logs').mkdir(exist_ok=True); LOG=(PROJ/'logs'/('h07_n1_'+datetime.now().strftime('%Y%m%d')+'.log')).open('a',encoding='utf-8')
    report('PROJECT=NCHU_5090_A01 TASK=H07-N1'); report('ADDENDUM_N_SHA_PASS='+PLAN_SHA)
    files,hashes=discover(); s,old,oldhash=old_arms(h03); sg=l2.make_groups(s,accepted(s,taus),source=True); cuts=all_cuts(h05,l2,s,s['ids']); verify_cuts(cuts,table,l2,sg)
    OUT.mkdir(parents=True,exist_ok=False); (OUT/'DECISIONS.md').write_text(DECISIONS,encoding='utf-8')
    notes={}; med=[]; lens={}
    for i,(pid,p) in enumerate(zip(IDS,files),1):
        pp,ac,note=read_wrist(p,pid); lens[pid]=len(pp); notes[pid]=note
        med.append(float(np.median(np.linalg.norm(ac,axis=1))))
        del pp,ac; gc.collect(); report(f'ACC_AUDIT={i}/16 {pid}')
    # Record all raw medians even if no strict majority exists.
    try: divisor,g,votes=choose_divisor(med)
    except RuntimeError as e:
        write_json(OUT/'run_info.json',dict(task_status='STOPPED_ACC_DIVISOR',reason=str(e),start_utc=start,end_utc=now(),mat_sha256=hashes,model_sha256=mhash,raw_acc_medians=dict(zip(IDS,med)),notes=notes))
        raise
    report(f'ACC_DIVISOR={divisor:.12g}')
    info=dict(task_status='ACC_AUDIT',start_utc=start,addendum_sha256=PLAN_SHA,script_sha256=sha(Path(__file__)),mat_sha256=hashes,model_sha256=mhash,project_code_sha256=CODE|{'src/t03b/common.py':sha(PROJ/'src/t03b/common.py')},source_table_sha256=oldhash,python=sys.version,packages=dict(numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,scikit_learn=sklearn.__version__),divisor=divisor,acc_medians={p:dict(raw=float(m),g=float(z),vote=float(v)) for p,m,z,v in zip(IDS,med,g,votes)},notes=notes,cnn_combined='NOT_RUN',bootstrap=dict(draws=B,seed=SEED))
    if not np.all((g>=.9)&(g<=1.1)):
        report('ACC_MEDIAN_RANGE_FAIL_IDS='+','.join(p for p,z in zip(IDS,g) if not .9<=z<=1.1))
        info.update(task_status='STOPPED_ACC_MEDIAN_RANGE',end_utc=now()); write_json(OUT/'run_info.json',info); raise RuntimeError('ACC_MEDIAN_RANGE_FAIL')
    report('ACC_MEDIAN_GATE_PASS=16/16')
    parts={}
    for i,(pid,p) in enumerate(zip(IDS,files),1):
        pp,ac,note=read_wrist(p,pid); need(len(pp)==lens[pid] and note==notes[pid],'WRIST_CHANGED_BETWEEN_READS')
        X,hr=extract(pp,ac,divisor,h03.alg); part=score_features(X,hr,model,lock); part.update(hr=hr,motion=X[:,lock.T03_NAMES.index('A_RMS')].copy()); parts[pid]=part
        del pp,ac,X,hr; gc.collect(); report(f'STAGE_A_WRIST={i}/16 {pid} windows={len(part["hr"])}')
    a=target_from(parts,'PRIMARY',IDS); tg=l2.make_groups(a); fc=forecast(l2,sg,tg,cuts); ready=shares(a,a['WELCH']['ready']); del a
    rows=[]; locked={}; naive=100*observed(h03,s,taus).mean(axis=0)
    for pol in POL:
        for k in KS:
            for j,sc in enumerate(SCORES):
                f=100*fc[k][:,j].mean(); adj=100*np.mean(fc[k][:,j]*ready); need(np.isfinite(f) and np.isfinite(adj),'FORECAST_UNDEFINED')
                r=dict(population='ALL',polarity=pol,arm='WELCH',score=sc,K=k,participants=len(IDS),tau=taus[j],forecast=f,naive_forecast=naive[j],device_output_share=ready.mean(),forecast_adjusted=adj)
                rows.append(r); locked[k,pol,sc]=r
    forecast_path=OUT/'n1_forecast_only.csv'; lockpath=OUT/'forecast_lock.json'; digest=freeze_forecast(forecast_path,lockpath,rows)
    for i,(pid,p) in enumerate(zip(IDS,files),1):
        v,ref=read_ecg(p,lens[pid],forecast_path,lockpath,digest,h03.alg); part=parts[pid]; need(len(v)==len(part['hr']),'ECG_WINDOW_GRID')
        part['valid']=v; part['err']=np.abs(part['hr']-ref); del ref; gc.collect(); report(f'STAGE_B_ECG={i}/16 {pid} valid={int(v.sum())}/{len(v)}')
    guard(forecast_path,lockpath,digest)
    r1,r2,r3,counts,result=evaluate(h03,h05,l2,s,old,parts,sg,cuts,taus,locked)
    for name,r in [('n1_forecast.csv',r1),('n2_strata.csv',r2),('n3_endpoints.csv',r3),('stage_counts.csv',counts)]: write_csv(OUT/name,r)
    info.update(task_status='COMPLETE',files_read=16,end_utc=now(),runtime_seconds=time.monotonic()-tick,forecast_sha256=digest,forecast_lock_json_sha256=sha(lockpath),outcome=result,sensitivity_participants=int(sum(parts[p]['valid'].mean()>=.5 for p in IDS)),sensitivity_excluded=[p for p in IDS if parts[p]['valid'].mean()<.5])
    write_json(OUT/'run_info.json',info)
    main=next(r for r in r1 if r['population']=='ALL' and r['polarity']=='PRIMARY' and r['score']=='COMBINED' and r['K']==5)
    alt=next(r for r in r1 if r['population']=='ALL' and r['polarity']=='S-POL' and r['score']=='COMBINED' and r['K']==5)
    grad=next(r for r in r2 if r['population']=='ALL' and r['polarity']=='PRIMARY' and r['score']=='COMBINED' and r['stratum']=='1_MINUS_5')
    report('TASK_STATUS=COMPLETE'); report('FILES_READ=16/16'); report('N1_PRIMARY='+json.dumps({k:float(main[k]) for k in ('forecast','observed_E1','forecast_error','ci_low','ci_high','naive_error')})); report('N1_S_POL='+json.dumps({k:float(alt[k]) for k in ('forecast','observed_E1','forecast_error','ci_low','ci_high','naive_error')})); report('N2_PRIMARY_DIFFERENCE='+json.dumps({k:float(grad[k]) if np.isfinite(grad[k]) else None for k in ('coverage','ci_low','ci_high')},allow_nan=False)); report('N1_OUTCOME='+result); report('H07_N1_COMPLETE')

def check():
    h03,h05,l2,lock=modules(); alg=h03.alg
    model,taus,_,_=load_models({k:PROJ/'models'/k for k in MODELS} if (PROJ/'models/model_final.json').is_file() else model_paths())
    # Known L2 construction from two source and two target participants, no target ECG in forecast.
    x=np.arange(1.,17.); s=dict(ids=['s1','s2'],sub=np.repeat(['s1','s2'],16),motion=np.tile(x,2),valid=np.ones(32,bool))
    hit=np.r_[np.isin(x,np.r_[1:8,11:14]),np.isin(x,np.r_[1:5,8:14])]
    for k in KEYS: s[k]=dict(score=hit.astype(float),ready=np.ones(32,bool))
    t=dict(ids=['t1','t2'],sub=np.array(['t1']*5+['t2']*2),motion=np.array([1.,1.,5.,16.,np.nan,8.,12.]))
    sg=l2.make_groups(s,accepted(s,[.5]*3),source=True); tg=l2.make_groups(t); cuts=all_cuts(h05,l2,s,s['ids']); f=forecast(l2,sg,tg,cuts)
    need(np.array_equal(cuts[5],[4,7,10,13]) and np.allclose(f[5][:,0],[.625,.75]),'TEST_FORECAST'); report('CHECK_PASS=KNOWN_FORECAST_68.75_PERCENT')
    # ECG impulses with smooth QRS at 1 s RR. Fixed project routines, 128 Hz.
    tt=np.arange(40*FS)/FS; ecg=np.zeros(len(tt))
    for p in np.arange(.5,40,1): ecg+=np.exp(-.5*((tt-p)/.016)**2)*1000
    peaks=alg.detect_rpeaks(ecg,fs=FS); flat,ext=alg.ecg_defect_intervals(ecg,fs=FS); refs=alg.ecg_windows(peaks,flat,ext,window_count(len(ecg)),fs=FS)
    need(all(r[0] and abs(r[2]-60)<.5 for r in refs),'TEST_ECG_60_BPM'); report('CHECK_PASS=PROJECT_ECG_FS128_60_BPM')
    for d in (1,9.80665,4096):
        chosen,g,_=choose_divisor(np.array([.99,1,1.01])*d); need(chosen==d and np.allclose(g,[.99,1,1.01]),'TEST_ACC_DIVISOR')
    report('CHECK_PASS=ACC_DIVISORS_1_9.80665_4096')
    # Fake filesystem, no writes even during missing-file/tampering tests.
    p=Path('n1_forecast_only.csv'); lp=Path('forecast_lock.json'); b=b'forecast\n68.75\n'; h=sha_bytes(b); payload=json.dumps({'file':p.name,'stage':'A_BEFORE_WILDPPG_ECG','sha256':h}).encode(); fs={p:b,lp:payload}
    def reader(p):
        if p not in fs: raise FileNotFoundError(p)
        return fs[p]
    guard(p,lp,h,reader)
    for mutate,expected in [({lp:payload},h),({p:b},h),({p:b,lp:payload},None),({p:b'changed',lp:payload},h),({p:b,lp:b'{}'},h)]:
        fs=mutate
        try: guard(p,lp,expected,reader)
        except RuntimeError: pass
        else: raise RuntimeError('TEST_GUARD_REFUSAL')
    original=io.loadmat
    def forbidden_loader(*a,**kw): raise AssertionError('ECG_LOADER_CALLED_BEFORE_LOCK')
    io.loadmat=forbidden_loader
    try:
        try: read_ecg(Path('unused.mat'),1024,p,lp,None,alg)
        except RuntimeError as e: need(str(e)=='FORECAST_HASH_MISSING','TEST_ENTRYPOINT_GUARD')
        else: raise RuntimeError('TEST_ENTRYPOINT_GUARD_NO_REFUSAL')
    finally: io.loadmat=original
    report('CHECK_PASS=FORECAST_GUARD_MISSING_FILE_HASH_AND_TAMPER')
    # Additional production-path synthetic checks.
    ppg=np.sin(2*np.pi*tt); acc=np.column_stack([.03*np.sin(2*np.pi*tt),np.zeros(len(tt)),np.ones(len(tt))]); X,hr=extract(ppg,acc,1,alg)
    need(np.all(np.abs(hr-60)<1),'TEST_PPG_HR'); scored=score_features(X,hr,model,lock)
    for k in ('ACC','PPG_SQI'): need(np.array_equal(scored['PRIMARY'][k]['score'],scored['S-POL'][k]['score'],equal_nan=True),'TEST_POLARITY_INVARIANCE')
    flatX,flatHR=extract(np.zeros(len(tt)),acc,1,alg); need(np.isnan(flatHR).all() and np.isfinite(flatX[:,alg.FEATURES.index('A_RMS')]).all(),'TEST_FLAT_PPG_MOTION')
    report('CHECK_PASS=WINDOW_FEATURES_FROZEN_INFERENCE_POLARITY_AND_NO_OUTPUT')
    g=[np.array([1.,2.,8.]),np.array([4.,10.]),np.array([])]; boot=P90Bootstrap(g)
    for counts in [np.array([1,1,1]),np.array([2,1,0]),np.array([0,2,1]),np.array([0,0,3])]:
        z=h05.h04.p90_counts(g,counts); need(np.isclose(boot.one(counts),z,equal_nan=True),'TEST_P90_BOOTSTRAP')
    need(outcome(2,1)=='PASS' and outcome(3,6)=='PARTIAL' and outcome(3,5)=='FAIL','TEST_OUTCOME')
    report('CHECK_PASS=WEIGHTED_P90_AND_OUTCOME_BOUNDARIES'); report('SYNTHETIC_TESTS=6/6_PASS'); report('H07_N1_CHECK_COMPLETE')

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['check','run']); a=p.parse_args()
    try:
        if a.mode=='check': check()
        else: run()
    except Exception as e:
        report('TASK_STATUS=STOPPED'); report('H07_N1_STOP='+type(e).__name__+': '+str(e)); raise
    finally:
        if LOG is not None: LOG.close()

if __name__=='__main__': main()
