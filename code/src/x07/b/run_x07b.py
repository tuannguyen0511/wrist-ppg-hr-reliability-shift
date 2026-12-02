#!/usr/bin/env python3
"""X07-B: one-time exploratory HGB_ERR evaluation; frozen engine only."""
import argparse, csv, hashlib, importlib.metadata, json, math, os, re, sys, time, traceback, types, uuid
from pathlib import Path

PROJECT='NCHU_5090_A01'; TASK='X07-B'; LABEL='EXPLORATORY_POST_G3'; NA='NOT_AVAILABLE'
PACKAGE='src/x07/b'; OUT='outputs/X07_B'; REPORT='reports/NCHU_5090_A01-X07-B_REPORT.md'
AUTH='reports/NCHU_5090_A01_X07B_AUTHORIZATION.json'; LOCK='reports/NCHU_5090_A01_G2D_LOCKS.json'
AUTH_SHA='6e08939ee9e861781bda94d87e9cacefd66e77091248633d4d12fe121fe5200f'
LOCK_SHA='dcba191194ced251cc1e082a531cc30078002dc7f98c090a44874fa0eb64fdd2'
INPUT_HASHES={'outputs/T03/windows_dalia.csv': '237cd450cdbb4f0363a0a111fd90609ea07681d71c34f0a3f3dcdf5ba64093cf', 'outputs/T04/windows_galaxy.csv': 'a335c9bdb1d23b5480007f8a1dce4d513384fb1a47cd2299ba11acaa7adc8f4d', 'outputs/T03/loso_folds.json': 'c23a77934a889ab0569e0883edbc187b2756a29430b1f5d39cb681e565a640f5', 'outputs/T03/model_final.json': '7f85831497ea2f3606ca68468e79484177f9eebc5cb294536c871f80241cdcff', 'outputs/T03/thresholds.json': '7e147f075c38304ae5c2c0450e19d8a3c6bd6013cbfa6c0f66d94f9ec1acdb95', 'outputs/T04_HF6/endpoints_primary.csv': 'd9d152c3468d938976f42889f136f95a31c662cdfcbe84b44ad8298552cdef87', 'outputs/T04_HF6/grid_81.csv': '2b49a6e7f51cc464fef186cee2386e981b99acde81ef53ebed306975d263aa73', 'src/t03/algorithms.py': '4393d9c3f69d7e6dee1725e8f0293e57c2052e23246ddcf6106205438af787e2', 'configs/t03_requirements.lock': '8da4b18b94c42a919a433a361dab085c33a2f660ae4f66a599155eb45b3e8942'}
ENGINE_HASHES={'src/x06/ca_hf1/run_ca.py': 'e8508dcebba2c0ca419fcfbac4ddeeed3cd7ac80c2b4ee9efa9443fc49e08bfd', 'src/x06/ca_hf1/hf1_bootstrap.py': '410fdaef9dc3e16094d9277059ea790fb51cfe332941bba17a83899074eb0197', 'src/t03/algorithms.py': '4393d9c3f69d7e6dee1725e8f0293e57c2052e23246ddcf6106205438af787e2', 'src/t04/locked.py': '4642e55a19e03ca4ff277e7c98a47b4cb769bdeb8097228d46d847cdb9f95fe3', 'src/t04/statistics.py': '4fc1cc8ed019b5b596fcc50918639343e887b267bcaf4a952767f58b95a55eb7', 'src/t04_hf6/patch.py': 'f4b0fb3a0420f6e228a483f26c08d8f7949dfece3557d2b2c7ecca1f04cd5cab'}
G2D_HASHES={'plan/08_Addendum_D_HGB_learner.md': '0e7ffa3750ccea06b4162bb5dcea5f35723acf3dac3933a723869ca28ae030ed', 'outputs/X07_A/hgb_oof_scores.csv': '3ac42a9bfb24a4686811c71df10ff804b249d045cda9fa6e08d7eaa7b6d1d7c7', 'outputs/X07_A/hgb_final_model.joblib': 'da99de105955675eeaefe4ce9e223fb811a02f491742fb9d3e785d021d4801e0', 'outputs/X07_A/G2D_config.json': '3e42491dcea6d8b938915cc82d39b69e4da6629bdd170a1a0a2b2790274ff17b', 'outputs/X07_A/regression_gate.json': 'faf1473906787fa2500aeddfb2c852a4962fbf91d87b4fde69d87f5fef3b6ef9', 'outputs/X07_A/FILE_OPEN_AUDIT.txt': '3fc1e59aadf6e8359e0b85d146e318063ce88043865f9415e1de301d22c79f5d', 'outputs/X07_A/SHA256SUMS.txt': '2adf50225f5ec0f6d40190dbe0484122308f72dbdfdc60074c5bc5cc3b9ee87c', 'src/x07/a/run_x07a.py': '1fcd28bcad9769cc20df50cde0d2957db0963bd53b34d04e17c50eae3c31b827', 'src/x07/a/launch_x07a.py': 'dcf91d716dacb9916aad17cf832a79355991c4899df7bfb8f891def3fa8494f5', 'reports/NCHU_5090_A01-X07-A_REPORT.md': 'd110a6db32ee3b1849eb015f3be02480cc3e1b16a949c71a334642f29209e0cc'}
THREAD_ENV={'BLIS_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': '-1', 'MKL_DYNAMIC': 'FALSE', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'OMP_DYNAMIC': 'FALSE', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONHASHSEED': '0', 'PYTHONIOENCODING': 'utf-8', 'PYTHONNOUSERSITE': '1', 'PYTHONUTF8': '1', 'VECLIB_MAXIMUM_THREADS': '1'}
EXPECTED_VERSIONS={'joblib': '1.6.0', 'numpy': '2.2.6', 'pandas': '2.2.3', 'python': '3.11.9', 'scikit-learn': '1.6.1', 'scipy': '1.15.3', 'threadpoolctl': '3.8.0'}
WINDOWS={'outputs/T03/windows_dalia.csv','outputs/T04/windows_galaxy.csv','outputs/X07_A/hgb_oof_scores.csv'}
CONFIG='outputs/X07_A/G2D_config.json'; MODEL='outputs/X07_A/hgb_final_model.joblib'; OOF='outputs/X07_A/hgb_oof_scores.csv'
A_SUM='outputs/X07_A/SHA256SUMS.txt'
TAU_C=0.2284122303600185; B=2000; TOL=1e-9
DRAW_HASHES={'source':'3b9b7766aa4723c0afc61df4cb72ebfcf7dc8f9fdab7177eeec8d83ab3412c86','target':'305b982be8c2e094402561531e2b9f7f5cfa661f64ab1cf63f8dd88df2980c76'}
Q=('S','T_E4','T_GW5','delta_cohort','delta_device','delta_total'); PAIRS={'delta_cohort':('T_E4','S'),'delta_device':('T_GW5','T_E4'),'delta_total':('T_GW5','S')}
GRID=[(a,b) for a in range(-4,5) for b in range(-4,5)]
PAYLOAD=('run_x07b.py','launch_x07b.py','test_x07b.py','README.txt','TEST_OUTPUT.txt')
class Stop(RuntimeError): pass
class RegressionFail(RuntimeError): pass

def need(ok,msg):
    if not ok: raise Stop(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def check(p,h):need(Path(p).is_file() and sha(p)==h,'HASH_FAIL '+str(p))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def present(p):return p.exists() or p.is_symlink()
def inside(p,d):return p==d or d in p.parents

def sums(p):
    d={}
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        h,n=line.split(maxsplit=1);n=n.lstrip('*').replace('\\','/')
        need(re.fullmatch('[0-9a-f]{64}',h) and n not in d and '/' not in n and n not in ('.','..'),'MANIFEST_SCHEMA')
        d[n]=h
    return d

def project_guard(root):
    need(root.name==PROJECT and root.parent.name=='NCHU_5090_Research','PROJECT_CONTEXT_MISMATCH: BLOCKED')
    need(PROJECT in (root/'PROJECT_STATE.md').read_text(encoding='utf-8-sig'),'PROJECT_CONTEXT_MISMATCH: BLOCKED')
def output_guard(root):
    for rel in (OUT,REPORT):
        p=root/rel;need(not present(p),'OUTPUT_EXISTS '+rel);need(p.parent.resolve()==p.parent,'OUTPUT_PARENT_REDIRECTED')

def package_check(root):
    p=root/PACKAGE;d=sums(p/'PACKAGE_SHA256SUMS.txt');need(set(d)==set(PAYLOAD),'PACKAGE_MANIFEST_SCHEMA')
    for n,h in d.items():check(p/n,h)
    return d

class Audit:
    """Python open-event audit; exact project input allowlist; no OS-level sandbox claim."""
    def __init__(self,root,phase,check_only=False):
        self.root=Path(root).resolve();self.phase=phase;self.active=False;self.blocked=0;self.events=[];self.check_only=check_only
        self.inputs={self.root/x for x in {*INPUT_HASHES,*ENGINE_HASHES,*G2D_HASHES,AUTH,LOCK,'PROJECT_STATE.md'}}
        if check_only:self.inputs-={self.root/x for x in WINDOWS}
        self.own=[self.root/PACKAGE,self.root/OUT];self.report=self.root/REPORT
        self.runtime=[Path(x).resolve() for x in (sys.prefix,sys.base_prefix,sys.executable)];self.runtime.append(self.root/'.venv_x07')
        for x in (os.getenv('SYSTEMROOT'),os.getenv('WINDIR')):
            if x:self.runtime.append(Path(x).resolve())
        if os.name!='nt':self.runtime.extend(Path(x) for x in ('/proc','/sys','/dev','/usr/lib','/lib','/etc','/usr/local/lib','/opt/pyvenv-overrides','/opt/pyvenv-libs'))
    @staticmethod
    def forbidden(p):
        s=str(p).replace('\\','/').casefold();parts=s.split('/')
        return any(x in s for x in ('galaxyppg','wesad','hr.csv','ibi.csv')) or any(x in parts for x in ('raw','extracted','shared_data'))
    def classify(self,path,mode,flags):
        if isinstance(path,int):return 'FD',str(path)
        raw=os.fsdecode(path)
        if self.forbidden(raw):return 'BLOCK',raw
        if raw.casefold() in ('nul','\\.\\nul','/dev/null'):return 'RUNTIME',raw
        p=Path(os.path.abspath(raw));q=p.resolve(strict=False)
        if self.forbidden(p) or self.forbidden(q):return 'BLOCK',str(q)
        wr=bool(isinstance(mode,str) and any(x in mode for x in 'wax+')) or bool((flags or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        def kind(x):
            if self.check_only and x in {self.root/y for y in WINDOWS}:return 'BLOCK'
            if x in self.inputs:return 'BLOCK' if wr else 'INPUT'
            if x==self.report or any(inside(x,y) for y in self.own):return 'OWN'
            if inside(x,self.root) and not inside(x,self.root/'.venv_x07'):return 'BLOCK'
            if not wr and any(inside(x,y) for y in self.runtime):return 'RUNTIME'
            return 'BLOCK'
        a,b=kind(p),kind(q)
        return (a if a==b else 'BLOCK'),str(q)
    def hook(self,event,args):
        if not self.active or event!='open':return
        path,mode,flags=args;cat,p=self.classify(path,mode,flags)
        self.events.append(dict(analysis_class=LABEL,phase=self.phase,category=cat,path=p,mode=str(mode),flags=int(flags or 0)))
        if cat=='BLOCK':self.blocked+=1;raise PermissionError('FILE_OPEN_BLOCKED')
    def install(self):self.active=True;sys.addaudithook(self.hook)
    def text(self):return ''.join(json.dumps(x,ensure_ascii=True)+'\n' for x in self.events)

def authorization(root):
    check(root/AUTH,AUTH_SHA);check(root/LOCK,LOCK_SHA);a=read(root/AUTH);g=read(root/LOCK)
    need(a['project']==g['project']==PROJECT and a['task']==TASK and a['approved_by']=='Tuan' and a['target_evaluation_authorized'] is True and a['runs_allowed']==1 and a['g2d_locks_sha256']==LOCK_SHA and a['addendum_d_sha256']==G2D_HASHES['plan/08_Addendum_D_HGB_learner.md'] and a['addendum_d_section_7'].startswith('APPROVED:'),'AUTHORIZATION_INVALID')
    need(g['gate']=='G2-D' and g['accepted_by']=='Director' and g['sha256']==G2D_HASHES,'G2D_INVALID')
    return g

def versions():return {'python':'.'.join(map(str,sys.version_info[:3])),**{k:importlib.metadata.version(k) for k in EXPECTED_VERSIONS if k!='python'}}
def preflight(root,check_only=False):
    project_guard(root);output_guard(root);g=authorization(root);pk=package_check(root)
    h={**INPUT_HASHES,**ENGINE_HASHES,**G2D_HASHES,AUTH:AUTH_SHA,LOCK:LOCK_SHA}
    for rel,v in h.items():
        if check_only and rel in WINDOWS:continue
        p=root/rel;need(p.resolve()==p,'INPUT_PATH_REDIRECTED '+rel);check(p,v)
    a=sums(root/A_SUM);need(len(a)==5 and {'outputs/X07_A/'+n:v for n,v in a.items()}=={n:v for n,v in G2D_HASHES.items() if n.startswith('outputs/X07_A/') and n!=A_SUM},'X07_A_MANIFEST_MISMATCH')
    cfg=read(root/CONFIG);need(cfg['versions']==EXPECTED_VERSIONS and versions()==cfg['versions'],'ENVIRONMENT_VERSION_MISMATCH')
    need(Path(sys.prefix).resolve()==(root/'.venv_x07').resolve(),'ENVIRONMENT_PREFIX_MISMATCH')
    need(cfg['thread_settings']==THREAD_ENV and all(os.environ.get(k)==v for k,v in THREAD_ENV.items()),'THREAD_ENV_MISMATCH')
    need(cfg['tau']==g['tau_HGB_ERR'] and cfg['subject_weighted_coverage']==g['source_coverage'] and cfg['project']==PROJECT and cfg['task']=='X07-A','G2D_CONFIG_MISMATCH')
    return cfg,h,pk

def import_ca(root,synthetic_redacted=False):
    # Verified source execution avoids stale CA bytecode. Production engine is unmodified.
    for name in ('hf1_bootstrap','run_ca'):
        p=root/'src/x06/ca_hf1'/f'{name}.py';check(p,ENGINE_HASHES[p.relative_to(root).as_posix()]);m=types.ModuleType(name);m.__file__=str(p);sys.modules[name]=m;exec(compile(p.read_bytes(),str(p),'exec'),m.__dict__)
    ca=sys.modules['run_ca']
    need(ca.SOURCE_HASHES=={k:v for k,v in ENGINE_HASHES.items() if not k.startswith('src/x06/')},'ENGINE_HASH_REGISTRY_MISMATCH')
    if synthetic_redacted:
        # Only the sandbox fixture (no research data). PC tests never use this branch.
        p=root/'src/t04/locked.py';check(p,'75ece8346fbc6cd6a988b104ff84de56c977ec55730309004092df28faa66a3f');ca.SOURCE_HASHES=dict(ca.SOURCE_HASHES);ca.SOURCE_HASHES['src/t04/locked.py']=sha(p)
    return ca,ca.load_engine(root)

def draws():
    import numpy as np
    ds=np.random.default_rng(np.random.SeedSequence(20261120).spawn(2)[1]).integers(0,15,size=(B,15),dtype=np.int16)
    dt=np.random.default_rng(20261120).integers(0,23,size=(B,23),dtype=np.int16)
    need({'source':digest(ds.tobytes()),'target':digest(dt.tobytes())}==DRAW_HASHES,'DRAW_HASH_MISMATCH');return ds,dt

class GridData:
    def __init__(self,ca,s,a,b,ds,dt):
        import numpy as np
        self.ca=ca;self.s=s;self.a=a;self.b=b;self.ds=ds;self.dt=dt
        self.sidx=ca.num(s,'t_start_s');self.svalid=ca.flag(s,'ecg_valid');self.serr=ca.num(s,'err_bpm');self.smiss=ca.flag(s,'ppg_missing');self.tidx=ca.num(a,'t_start_utc_ms')
        self.hr={q:ca.num(d,'HR_PPG_welch') for q,d in [('T_E4',a),('T_GW5',b)]}
        self.miss={q:~np.isfinite(self.hr[q])|~ca.flag(d,'device_present') for q,d in [('T_E4',a),('T_GW5',b)]}
        self.shift={}
        for q,d in [('T_E4',a),('T_GW5',b)]:
            z=[json.loads(x) for x in d.ecg_shift_results_json];need(all(set(x)=={str(i) for i in range(-4,5)} for x in z),'SHIFT_KEYS')
            for i in range(-4,5):
                r=[x[str(i)] for x in z];need(all(len(x)==3 and isinstance(x[0],bool) for x in r),'SHIFT_SCHEMA');v=np.array([x[0] for x in r]);h=np.array([float(x[1]) if x[1] is not None else np.nan for x in r]);need(np.isfinite(h[v]).all(),'SHIFT_REFERENCE');self.shift[q,i]=(v,np.abs(self.hr[q]-h))
    def args(self,sc,tau,de,dg):
        ca=self.ca;va,ea=self.shift['T_E4',de];vb,eb=self.shift['T_GW5',dg];v=va&vb
        return {'S':ca.data(self.s,self.sidx,self.svalid,self.serr,self.smiss,sc['S'],ca.SIDS,self.ds,tau),'T_E4':ca.data(self.a,self.tidx,v,ea,self.miss['T_E4'],sc['T_E4'],ca.TIDS,self.dt,tau),'T_GW5':ca.data(self.b,self.tidx,v,eb,self.miss['T_GW5'],sc['T_GW5'],ca.TIDS,self.dt,tau)}
    def combined(self):return {'S':self.ca.num(self.s,'score_COMBINED'),'T_E4':self.ca.num(self.a,'score_WELCH_COMBINED'),'T_GW5':self.ca.num(self.b,'score_WELCH_COMBINED')}

def quantities(res):
    # Point estimates and bootstrap arrays remain on the frozen endpoint scale.
    out={}
    for ep in ('E1','E2'):
        for q,r in res.items():out[ep,q]=(r[ep],r[ep+'_boot'])
        for q,(l,r) in PAIRS.items():out[ep,q]=(res[l][ep]-res[r][ep],res[l][ep+'_boot']-res[r][ep+'_boot'])
    return out

def records(ca,grid,learner):
    for (de,dg),vals in grid.items():
        for (ep,q),(v,boot) in vals.items():
            f=100 if ep=='E1' else 1;lo,hi=ca.percentile(boot*f)
            yield dict(analysis_class=LABEL,learner=learner,delta_e4_s=de,delta_gw5_s=dg,endpoint=ep,quantity=q,value=v*f,ci_low=lo,ci_high=hi,unit='pp' if ep=='E1' else 'bpm')

def retained(ca,engine,args,r,q,learner,de,dg):
    import numpy as np
    err,sub,sc,idx,valid,miss,tau,ids,draw=args
    selected=valid&~miss&np.isfinite(sc)&(sc>=tau)
    p90=engine[0].weighted_quantile(err[selected],sub[selected],.9)
    boot,zero=ca.partitioned_idmap(engine[2],err,sub,selected,ids,draw)
    lo,hi=ca.percentile(boot);cl,ch=ca.percentile(r['E1_boot']*100)
    return dict(analysis_class=LABEL,learner=learner,delta_e4_s=de,delta_gw5_s=dg,quantity=q,tau=tau,coverage_percent=r['E1']*100,coverage_ci_low=cl,coverage_ci_high=ch,metric='P90_AT_TAU',p90_at_tau_bpm=p90,ci_low=lo,ci_high=hi,n_valid=int(valid.sum()),n_retained=int(selected.sum()),n_subjects_retained=len(set(sub[selected])),zero_mass_draws=int(zero.sum()))

def evaluate(ca,engine,gd,sc,tau,learner,with_retained=True):
    grid={};ret=[];source=None;source_ret=None
    for de,dg in GRID:
        args=gd.args(sc,tau,de,dg)
        if source is None:
            source=ca.point(engine,args['S'])
            if with_retained:source_ret=retained(ca,engine,args['S'],source,'S',learner,de,dg)
        res={'S':source,**{q:ca.point(engine,args[q]) for q in ('T_E4','T_GW5')}}
        grid[de,dg]=quantities(res)
        if with_retained:
            ret.append(dict(source_ret,delta_e4_s=de,delta_gw5_s=dg))
            ret.extend(retained(ca,engine,args[q],res[q],q,learner,de,dg) for q in ('T_E4','T_GW5'))
    return grid,ret

def retained_grid(ca,engine,gd,sc,tau,learner,grid):
    rows=[];source=None
    for de,dg in GRID:
        args=gd.args(sc,tau,de,dg)
        for q in ('S','T_E4','T_GW5'):
            v,boot=grid[de,dg]['E1',q];r={'E1':v,'E1_boot':boot}
            if q=='S':
                if source is None:source=retained(ca,engine,args[q],r,q,learner,de,dg)
                rows.append(dict(source,delta_e4_s=de,delta_gw5_s=dg))
            else:rows.append(retained(ca,engine,args[q],r,q,learner,de,dg))
    return rows

def regression(ca,grid,ref,zero):
    import numpy as np
    import pandas as pd
    key=['delta_e4_s','delta_gw5_s','endpoint','quantity'];cols=['value','ci_low','ci_high'];actual=pd.DataFrame(records(ca,grid,'COMBINED'))
    results={}
    for name,got,expected,n in [('grid',actual,ref,972),('zero',actual[(actual.delta_e4_s==0)&(actual.delta_gw5_s==0)],zero,12)]:
        e=expected[(expected.scope=='ALL')&(expected.arm=='WELCH')&(expected.method=='COMBINED')]
        need(len(e)==len(got)==n and not e.duplicated(key).any() and not got.duplicated(key).any(),'REGRESSION_REFERENCE_SCHEMA '+name)
        m=got.merge(e[key+cols],on=key,how='outer',validate='one_to_one',indicator=True,suffixes=('_actual','_expected'));need(m['_merge'].eq('both').all(),'REGRESSION_KEY_MISMATCH '+name)
        diffs={c:np.abs(m[c+'_actual'].to_numpy(float)-m[c+'_expected'].to_numpy(float)) for c in cols};mx={c:float(x.max()) if np.isfinite(x).all() else None for c,x in diffs.items()}
        results[name]=dict(rows=n,numbers=n*3,max_abs_diff=mx,within_tolerance=sum(int((np.isfinite(x)&(x<=TOL)).sum()) for x in diffs.values()),pass_gate=all(x is not None and x<=TOL for x in mx.values()))
    return dict(analysis_class=LABEL,tolerance=TOL,**results,gate_pass=all(r['pass_gate'] for r in results.values()))

def gated(gate,load):
    if not gate['gate_pass']:raise RegressionFail('REGRESSION_GATE_FAIL')
    return load()

def feature_matrix(ca,d):
    import numpy as np
    x=np.column_stack([ca.num(d,k) for k in ca.FEATURES]);need(not np.isinf(x).any(),'FEATURE_INFINITY');return x

def source_exact(root,ca,s):
    # X07-A used Python float() in csv.DictReader, not pandas float conversion.
    import numpy as np
    x=[];keys=[]
    with (root/'outputs/T03/windows_dalia.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            keys.append((r['subject'],int(r['window_i'])));row=[]
            for k in ca.FEATURES:
                try:v=float(r[k])
                except ValueError:v=np.nan
                need(not np.isinf(v),'FEATURE_INFINITY');row.append(v)
            x.append(row)
    need(keys==list(zip(s.subject,s.window_i)),'SOURCE_FEATURE_KEY_ORDER');return np.asarray(x,float)

def load_hgb(root,ca,gd,cfg,model_hash):
    import numpy as np
    import pandas as pd
    import joblib
    check(root/MODEL,model_hash);check(root/OOF,G2D_HASHES[OOF])
    oo=pd.read_csv(root/OOF,float_precision='round_trip');need(list(oo)==['subject','window_i','score_HGB_ERR'],'OOF_SCHEMA')
    d=ca.join(gd.s,oo,ca.SK);need(list(zip(d.subject,d.window_i))==list(zip(gd.s.subject,gd.s.window_i)),'OOF_ORDER')
    sc=ca.num(d,'score_HGB_ERR');usable=gd.svalid&~gd.smiss;need(np.array_equal(np.isfinite(sc),usable) and not np.isinf(sc).any(),'OOF_USABLE_PATTERN')
    m=joblib.load(root/MODEL);need(set(m)=={'imputer','model'} and cfg['feature_order']==ca.FEATURES,'MODEL_SCHEMA')
    imp,model=m['imputer'],m['model'];need(model.get_params()==cfg['estimator_params'],'MODEL_PARAMS_MISMATCH');ip=imp.get_params();ip['missing_values']='NaN' if np.isnan(ip['missing_values']) else ip['missing_values'];need(ip==cfg['imputer_params'],'IMPUTER_PARAMS_MISMATCH')
    x=source_exact(root,ca,gd.s);pred=np.full(len(x),np.nan,dtype='<f8');pred[usable]=model.predict(imp.transform(x[usable]));pred[np.isnan(pred)]=np.nan
    need(cfg['final_prediction_hash_format']=='all source rows in original CSV order; raw regressor predictions on usable rows, canonical NaN otherwise; little-endian float64 C-order bytes','PREDICTION_FORMAT')
    need(digest(pred.tobytes(order='C'))==cfg['final_model_predictions_sha256'],'FINAL_MODEL_PREDICTIONS_HASH_FAIL')
    return {'S':sc,**{q:-model.predict(imp.transform(feature_matrix(ca,tab))) for q,tab in [('T_E4',gd.a),('T_GW5',gd.b)]}}

def difference(h,c):return {k:{q:(v-c[k][q][0],a-c[k][q][1]) for q,(v,a) in r.items()} for k,r in h.items()}

def flags(values,lows,highs,threshold):
    import numpy as np
    v,l,h=map(lambda x:np.asarray(x,float),(values,lows,highs));need(v.shape==l.shape==h.shape==(81,),'FLAG_GRID_SIZE')
    finite=np.isfinite(v).all() and np.isfinite(l).all() and np.isfinite(h).all()
    sign=1 if finite and (v>0).all() and (l>0).all() and (h>0).all() else -1 if finite and (v<0).all() and (l<0).all() and (h<0).all() else 0
    return ('YES' if sign else 'NO','YES' if sign and (np.abs(v)>=threshold).all() else 'NO',sign)

def decision_rows(df):
    out=[]
    for learner in ('HGB_ERR','L'):
        for ep in ('E1','E2'):
            for q in PAIRS:
                g=df[(df.learner==learner)&(df.endpoint==ep)&(df.quantity==q)];e,p,s=flags(g.value,g.ci_low,g.ci_high,10 if ep=='E1' else 2)
                out.append(dict(analysis_class=LABEL,learner=learner,endpoint=ep,quantity=q,EVIDENCE=e,PRACTICAL=p,sign=s))
    return out

def primary(rows):
    r=next(x for x in rows if x['learner']=='HGB_ERR' and x['endpoint']=='E1' and x['quantity']=='delta_cohort')
    return 'NEGATIVE_WITH_EVIDENCE' if r['sign']==-1 else 'POSITIVE_WITH_EVIDENCE' if r['sign']==1 else 'NO_EVIDENCE'

def put(p,text):
    with p.open('x',encoding='utf-8',newline='\n') as f:f.write(text)
def put_json(p,obj):put(p,json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
def put_csv(p,df):
    with p.open('x',encoding='utf-8',newline='') as f:df.to_csv(f,index=False,na_rep=NA,float_format='%.17g',lineterminator='\n')
def text_table(df):return df.to_csv(index=False,na_rep=NA,float_format='%.17g',lineterminator='\n')

def report_text(allrows,flagsdf,zero,ret,cfg,gate,outcome):
    import numpy as np
    import pandas as pd
    ranges=[]
    for (l,e,q),g in allrows.groupby(['learner','endpoint','quantity'],sort=False):
        a=g.value.to_numpy(float);ok=np.isfinite(a);ranges.append(dict(analysis_class=LABEL,learner=l,endpoint=e,quantity=q,minimum=float(a[ok].min()) if ok.any() else np.nan,maximum=float(a[ok].max()) if ok.any() else np.nan,finite_points=int(ok.sum()),unit=g.unit.iloc[0]))
    def block(title,df):return '## '+title+'\n\n```csv\n'+text_table(df)+'```\n\n'
    return (f'# {PROJECT}-{TASK}\n\nAnalysis class: {LABEL}\n\nHGB_ERR is not a reproduction of or comparison with Liang et al. The HGB configuration and log(1+error) target were borrowed; squared-error loss is the Addendum D adaptation. Features, HR estimator, preprocessing and thresholds are those of this study. COMBINED uses stored inner-LOSO C; HGB is fixed. The learner and training target both change.\n\nLocked tau: {cfg["tau"]!r}; source subject-weighted coverage: {cfg["subject_weighted_coverage"]!r}; fallback: {cfg["fallback_used"]}.\n\nRegression gate: PASS. Primary outcome: {outcome}.\n\n'+block('Grid-zero endpoints',zero)+block('All decision flags',flagsdf)+block('Grid ranges',pd.DataFrame(ranges))+block('Retained at locked tau, grid zero',ret[(ret.delta_e4_s==0)&(ret.delta_gw5_s==0)])+'Full 81-point P90_AT_TAU and coverage tables: outputs/X07_B/retained_at_tau_81.csv. P90_AT_TAU is not E2. All results exploratory; mandatory supplement and main-text reporting per approved §7. No result-dependent exclusions.\n')

def finish_audit(root,out,audit,names):
    checks={n:sha(out/n) for n in names}
    with (out/'FILE_OPEN_AUDIT.txt').open('x',encoding='utf-8',newline='\n') as f:
        text=audit.text();f.write(text)
    checks['FILE_OPEN_AUDIT.txt']=digest(text.encode('utf-8'));put(out/'SHA256SUMS.txt',''.join(f'{h}  {n}\n' for n,h in checks.items()))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check-only',action='store_true');a=ap.parse_args();root=Path.cwd().resolve();out=root/OUT
    audit=Audit(root,'CHECK_ONLY' if a.check_only else 'RUN',a.check_only);audit.install();reserved=False;stage='PREFLIGHT';rc=41;start=time.monotonic()
    try:
        need(Path(__file__).resolve().parent==root/PACKAGE,'PROJECT_CONTEXT_MISMATCH: BLOCKED');cfg,hashes,pk=preflight(root,a.check_only)
        # No bytecode from frozen sources; imports use verified .py bytes.
        sys.dont_write_bytecode=True;sys.pycache_prefix=str(root/PACKAGE/('pycache_'+uuid.uuid4().hex))
        ca,engine=import_ca(root);ds,dt=draws();need(not audit.blocked,'FILE_OPEN_BLOCKED')
        if a.check_only:
            print('CHECK_ONLY_HASH_PASS WINDOW_TABLE_HASHES_DEFERRED=3 DRAW_HASHES_PASS=2/2');return 0
        print('PREFLIGHT_PASS INPUT_AND_G2D_HASHES=PASS DRAW_HASHES=2/2',flush=True)
        out.mkdir(exist_ok=False);reserved=True;stage='REGRESSION';rc=44
        import numpy as np
        import pandas as pd
        from threadpoolctl import threadpool_limits,threadpool_info
        with threadpool_limits(limits=1):
            s,aa,bb,*_=ca.inputs(root);gd=GridData(ca,s,aa,bb,ds,dt)
            combined,_=evaluate(ca,engine,gd,gd.combined(),TAU_C,'COMBINED',with_retained=False)
            ref=pd.read_csv(root/'outputs/T04_HF6/grid_81.csv',float_precision='round_trip');zr=pd.read_csv(root/'outputs/T04_HF6/endpoints_primary.csv',float_precision='round_trip')
            gate=regression(ca,combined,ref,zr);put_json(out/'regression_gate.json',gate)
            print('REGRESSION_GATE='+json.dumps(gate),flush=True)
            if not gate['gate_pass']:raise RegressionFail('REGRESSION_GATE_FAIL')
            stage='HGB';rc=1
            scores=gated(gate,lambda:load_hgb(root,ca,gd,cfg,G2D_HASHES[MODEL]));print('FINAL_MODEL_PREDICTIONS_HASH_PASS=YES',flush=True)
            hgb,hr=evaluate(ca,engine,gd,scores,cfg['tau'],'HGB_ERR');diff=difference(hgb,combined)
            cr=retained_grid(ca,engine,gd,gd.combined(),TAU_C,'COMBINED',combined)
            pools=threadpool_info();need(all(x['num_threads']==1 for x in pools),'THREAD_LIMIT_FAIL')
        stage='PUBLISH'
        h=pd.DataFrame(records(ca,hgb,'HGB_ERR'));c=pd.DataFrame(records(ca,combined,'COMBINED'));l=pd.DataFrame(records(ca,diff,'L'));allrows=pd.concat([h,c,l],ignore_index=True);zero=allrows[(allrows.delta_e4_s==0)&(allrows.delta_gw5_s==0)];ret=pd.DataFrame(cr+hr);fr=decision_rows(allrows);fd=pd.DataFrame(fr);outcome=primary(fr)
        need(len(h)==len(l)==len(c)==972 and len(zero)==36 and len(ret)==486 and len(fd)==12,'OUTPUT_ROW_COUNTS')
        for rel,v in hashes.items():check(root/rel,v)
        need(package_check(root)==pk and not audit.blocked,'FINAL_INTEGRITY_FAIL')
        for name,df in [('endpoints_zero.csv',zero),('grid_81.csv',h),('learner_diff_81.csv',l),('retained_at_tau_81.csv',ret),('decision_flags.csv',fd)]:put_csv(out/name,df)
        config=dict(analysis_class=LABEL,project=PROJECT,task=TASK,versions=cfg['versions'],thread_settings=THREAD_ENV,threadpools=pools,draw_sha256=DRAW_HASHES,draw_dtype='int16',B=B,seed=20261120,source_spawn_index=1,source_ids=ca.SIDS,target_ids=ca.TIDS,tau={'HGB_ERR':cfg['tau'],'COMBINED':TAU_C},source_coverage=cfg['subject_weighted_coverage'],fallback_used=cfg['fallback_used'],input_and_code_hashes=hashes,package_hashes=pk,final_model_predictions_sha256=cfg['final_model_predictions_sha256'],regression_gate=gate,primary_outcome=outcome,ci='95% percentile; same draws, fixed selected set; nonfinite draw -> NOT_AVAILABLE CI',runtime_seconds=time.monotonic()-start)
        put_json(out/'config.json',config);put(root/REPORT,report_text(allrows,fd,zero,ret,cfg,gate,outcome));finish_audit(root,out,audit,['regression_gate.json','endpoints_zero.csv','grid_81.csv','learner_diff_81.csv','retained_at_tau_81.csv','decision_flags.csv','config.json'])
        print('DECISION_FLAGS_BEGIN\n'+text_table(fd)+'DECISION_FLAGS_END');print('ENDPOINTS_ZERO_BEGIN\n'+text_table(zero)+'ENDPOINTS_ZERO_END');print('PRIMARY_OUTCOME='+outcome)
        print(f'PROJECT={PROJECT}, TASK={TASK}, STATUS=COMPLETE\nANALYSIS_CLASS={LABEL}\nREGRESSION_GATE=PASS\nOUTPUT={out}\nREPORT={root/REPORT}\nRC=0',flush=True);return 0
    except Exception as e:
        if reserved:
            try:
                if stage=='REGRESSION' and not present(out/'regression_gate.json'):
                    put_json(out/'regression_gate.json',dict(analysis_class=LABEL,gate_pass=False,error=type(e).__name__,stage=stage))
                if not present(root/REPORT):
                    put(root/REPORT,f'# {PROJECT}-{TASK}\n\nAnalysis class: {LABEL}\n\nSTATUS=STOP:{rc}\n\nTechnical deviation: stage={stage}; error={type(e).__name__}. Preserve partial files. No automatic rerun. Report STOP in supplement per Addendum D §7. HGB_ERR is not a reproduction of or comparison with Liang et al.\n')
                if not present(out/'FILE_OPEN_AUDIT.txt'):put(out/'FILE_OPEN_AUDIT.txt',audit.text())
            except Exception as evidence_error:
                print('STOP_EVIDENCE_WRITE_FAILURE='+type(evidence_error).__name__,flush=True)
        if stage=='REGRESSION':print('REGRESSION_GATE=FAIL HGB_DESERIALIZED=NO HGB_OOF_PARSED=NO',flush=True)
        print(f'STOP_STAGE={stage} ERROR={type(e).__name__}: {e}',flush=True)
        print(f'PROJECT={PROJECT}, TASK={TASK}, STATUS=STOP:{rc}\nRC={rc}',flush=True);return rc
    finally:
        if not reserved:
            try:put(root/PACKAGE/(('check_only_' if a.check_only else 'preflight_stop_')+uuid.uuid4().hex+'.audit.txt'),audit.text())
            except Exception:pass
        audit.active=False
if __name__=='__main__':sys.exit(main())
