#!/usr/bin/env python3
"""X07-A source-only runner. Top-level imports are stdlib only."""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from fractions import Fraction
from pathlib import Path
import importlib.metadata
import types

sys.dont_write_bytecode = True
PROJECT = 'NCHU_5090_A01'
TASK = 'X07-A'
CLASS = 'EXPLORATORY_POST_G3'
ADDENDUM_SHA = '0e7ffa3750ccea06b4162bb5dcea5f35723acf3dac3933a723869ca28ae030ed'
LOCKS = {
    'outputs/T03/windows_dalia.csv': '237cd450cdbb4f0363a0a111fd90609ea07681d71c34f0a3f3dcdf5ba64093cf',
    'outputs/T03/loso_folds.json': 'c23a77934a889ab0569e0883edbc187b2756a29430b1f5d39cb681e565a640f5',
    'outputs/T03/model_final.json': '7f85831497ea2f3606ca68468e79484177f9eebc5cb294536c871f80241cdcff',
    'outputs/T03/thresholds.json': '7e147f075c38304ae5c2c0450e19d8a3c6bd6013cbfa6c0f66d94f9ec1acdb95',
    'src/t03/algorithms.py': '4393d9c3f69d7e6dee1725e8f0293e57c2052e23246ddcf6106205438af787e2',
    'configs/t03_requirements.lock': '8da4b18b94c42a919a433a361dab085c33a2f660ae4f66a599155eb45b3e8942',
}
EXPECTED_VERSIONS = {'numpy':'2.2.6','scipy':'1.15.3','pandas':'2.2.3','scikit-learn':'1.6.1'}
IDS = tuple(f'S{i}' for i in range(1,16))
FEATURE_ORDER = ['SC','R21','SE','SK','KU','AC','A_RMS','A_SDMAX','A_SC','A_DIST']
TAU_COMBINED = 0.2284122303600185
HGB_KW = dict(loss='squared_error', learning_rate=.05, max_iter=300, max_leaf_nodes=31,
              min_samples_leaf=20,l2_regularization=1.0,early_stopping=False,random_state=42)
THREAD_ENV = {k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                              'BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}
THREAD_ENV.update(OMP_DYNAMIC='FALSE',MKL_DYNAMIC='FALSE',CUDA_VISIBLE_DEVICES='-1',
                  PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONHASHSEED='0',
                  PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
OUT_REL = 'outputs/X07_A'
REPORT_REL = 'reports/NCHU_5090_A01-X07-A_REPORT.md'
PACKAGE_REL = 'src/x07/a'
PACKAGE_FILES = ('run_x07a.py','launch_x07a.py','test_x07a.py','README.txt','TEST_OUTPUT.txt')

class Stop(RuntimeError):
    def __init__(self, code, detail=''):
        self.code=code; self.detail=detail
        super().__init__(code + (': '+detail if detail else ''))


def fail(code, detail=''):
    raise Stop(code,detail)


def digest_bytes(b): return hashlib.sha256(b).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def present(p): return os.path.lexists(os.fspath(p))

def is_under(p, parent):
    return p == parent or parent in p.parents

class OpenAudit:
    """Reject project paths outside exact input/own-file allowlist, and forbidden tokens globally.
    Runtime library files are not research inputs. Python open events, not an OS sandbox.
    """
    def __init__(self, root, phase, extra_own=(), extra_runtime=()):
        self.root=Path(root).resolve(); self.phase=phase; self.events=[]; self.blocked=0
        self.inputs={self.root/r for r in LOCKS} | {self.root/'PROJECT_STATE.md'}
        self.own=[self.root/PACKAGE_REL,self.root/'.venv_x07',self.root/OUT_REL]
        self.own += [Path(p).resolve() for p in extra_own]
        self.report=self.root/REPORT_REL
        self.runtime=[Path(p).resolve() for p in (sys.base_prefix,sys.prefix,Path(sys.executable).parent)]
        for p in (os.environ.get('SYSTEMROOT'),os.environ.get('WINDIR')):
            if p:self.runtime.append(Path(p).resolve())
        if os.name!='nt':self.runtime += [Path(p) for p in ('/proc','/sys','/dev','/usr/lib','/lib','/etc')]
        self.runtime += [Path(p).resolve() for p in extra_runtime]
        self.active=False
    @staticmethod
    def forbidden(p):
        s=str(p).casefold()
        return any(w in s for w in ('t04','galaxyppg','wesad','hr.csv','ibi.csv')) or any(
            x.casefold() in ('raw','shared_data','extracted') for x in Path(p).parts)
    def check(self,path,mode=None,flags=0):
        if isinstance(path,int):return 'FD',str(path)
        raw=os.fsdecode(path)
        if self.forbidden(raw):return 'BLOCK',raw
        if (os.name=='nt' and raw.casefold() in ('nul','\\.\\nul')) or (os.name!='nt' and raw=='/dev/null'):
            return 'RUNTIME',raw
        p=Path(raw); lexical=Path(os.path.abspath(p))
        if self.forbidden(lexical):return 'BLOCK',str(lexical)
        resolved=lexical.resolve(strict=False)
        if self.forbidden(resolved):return 'BLOCK',str(resolved)
        writing=bool(isinstance(mode,str) and any(x in mode for x in 'wax+')) or bool(
            (flags or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        # Both lexical and resolved paths must remain in the authorized region.
        def kind(q):
            if q in self.inputs:return 'INPUT' if not writing else 'BLOCK'
            if q==self.report or any(is_under(q,d) for d in self.own):return 'OWN'
            if is_under(q,self.root):return 'BLOCK'
            if not writing and any(is_under(q,d) for d in self.runtime):return 'RUNTIME'
            return 'BLOCK'
        a,b=kind(lexical),kind(resolved)
        if a=='BLOCK' or b=='BLOCK' or a!=b:return 'BLOCK',str(resolved)
        return a,str(resolved)
    def hook(self,event,args):
        if not self.active or event!='open':return
        path,mode,flags=args
        category,p=self.check(path,mode,flags)
        self.events.append((self.phase,category,p,str(mode),int(flags or 0)))
        if category=='BLOCK':
            self.blocked+=1
            raise PermissionError('FILE_OPEN_BLOCKED')
    def install(self):
        self.active=True;sys.addaudithook(self.hook)
    def text(self):
        return ''.join(json.dumps(dict(phase=a,category=b,path=c,mode=d,flags=e),ensure_ascii=True)+'\n'
                       for a,b,c,d,e in self.events)


def project_check(root):
    if root.name!=PROJECT or root.parent.name!='NCHU_5090_Research':
        fail('PROJECT_CONTEXT_MISMATCH','BLOCKED')
    p=root/'PROJECT_STATE.md'
    if not p.is_file() or PROJECT not in p.read_text(encoding='utf-8-sig'):
        fail('PROJECT_CONTEXT_MISMATCH','BLOCKED')


def output_guard(root):
    for rel in (OUT_REL,REPORT_REL):
        p=root/rel
        if present(p):fail('OUTPUT_EXISTS',rel)
        if p.parent.resolve()!=p.parent:fail('OUTPUT_PARENT_REDIRECTED',rel)


def preflight(root):
    project_check(root);output_guard(root)
    got={}
    for rel,expected in LOCKS.items():
        p=root/rel
        if not p.is_file():fail('INPUT_MISSING',rel)
        actual=digest(p)
        if actual!=expected:fail('INPUT_SHA_MISMATCH',rel)
        got[rel]=actual
    return got


def package_check(folder):
    lines=(folder/'PACKAGE_SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines()
    got={}
    for line in lines:
        h,name=line.split(maxsplit=1); name=name.strip()
        if name not in PACKAGE_FILES or name in got or len(h)!=64:fail('PACKAGE_MANIFEST_INVALID')
        if digest(folder/name)!=h:fail('PACKAGE_SHA_MISMATCH',name)
        got[name]=h
    if set(got)!=set(PACKAGE_FILES):fail('PACKAGE_MANIFEST_INVALID')
    return got


def python_check():
    if sys.version_info[:2]!=(3,11):fail('PYTHON_3.11_UNAVAILABLE')
    if sys.version_info[:3]!=(3,11,9):fail('PYTHON_VERSION_MISMATCH','required 3.11.9')


def versions(require_joblib=True):
    python_check();v={'python':'.'.join(map(str,sys.version_info[:3]))}
    for name,want in EXPECTED_VERSIONS.items():
        try:actual=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:fail('ENVIRONMENT_PACKAGE_MISSING',name)
        if actual!=want:fail('ENVIRONMENT_VERSION_MISMATCH',name)
        v[name]=actual
    for name in (('joblib','threadpoolctl') if require_joblib else ('threadpoolctl',)):
        try:v[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:fail('ENVIRONMENT_PACKAGE_MISSING',name)
    return v


def load_algorithms(p):
    b=Path(p).read_bytes()
    if digest_bytes(b)!=LOCKS['src/t03/algorithms.py']:fail('INPUT_SHA_MISMATCH','src/t03/algorithms.py')
    # Execute the verified source unchanged; no pycache writes or pipeline import.
    module=types.ModuleType('x07_frozen_algorithms');module.__file__=str(p)
    exec(compile(b,str(p),'exec'),module.__dict__)
    if list(module.FEATURES)!=FEATURE_ORDER:fail('FEATURE_ORDER_MISMATCH')
    return module


def numeric(s):
    try:v=float(s)
    except (ValueError,TypeError):return float('nan')
    return v if math.isfinite(v) else float('nan')


def read_source(p,features,ids=IDS,expected_rows=64697):
    import numpy as np
    required={'subject','window_i','ecg_valid','ppg_missing','err_bpm','score_COMBINED','y_error_gt5',*features}
    subjects=[];indices=[];valid=[];missing=[];err=[];score=[];labels=[];x=[];keys=set()
    with Path(p).open('r',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames is None or len(set(reader.fieldnames))!=len(reader.fieldnames) or not required.issubset(reader.fieldnames):fail('SOURCE_SCHEMA_FAIL')
        for r in reader:
            if None in r or any(r[k] is None for k in required):fail('SOURCE_SCHEMA_FAIL')
            sid=r['subject'];idx=int(r['window_i']);key=(sid,idx)
            if sid not in ids or idx<0 or key in keys:fail('SOURCE_KEY_FAIL')
            keys.add(key);subjects.append(sid);indices.append(idx)
            if r['ecg_valid'] not in ('YES','NO') or r['ppg_missing'] not in ('YES','NO'):fail('SOURCE_SCHEMA_FAIL','boolean encoding')
            valid.append(r['ecg_valid']=='YES');missing.append(r['ppg_missing']=='YES')
            err.append(numeric(r['err_bpm']));score.append(numeric(r['score_COMBINED']));labels.append(numeric(r['y_error_gt5']))
            x.append([numeric(r[k]) for k in features])
    if len(subjects)!=expected_rows or set(subjects)!=set(ids):fail('SOURCE_COUNT_FAIL')
    d=dict(subject=np.asarray(subjects),window_i=np.asarray(indices,dtype=np.int64),valid=np.asarray(valid,bool),
           missing=np.asarray(missing,bool),err=np.asarray(err,float),combined=np.asarray(score,float),
           y=np.asarray(labels,float),x=np.asarray(x,float))
    d['usable']=d['valid']&~d['missing'];u=d['usable']
    if not np.all(np.isfinite(d['err'][u])&(d['err'][u]>=0)):fail('SOURCE_SCHEMA_FAIL','usable error invalid')
    if not np.all(np.isin(d['y'][u],[0,1])):fail('SOURCE_SCHEMA_FAIL','usable stored class label invalid')
    return d


def fold_masks(d,folds,ids=IDS):
    if [f.get('held_out') for f in folds]!=list(ids):fail('SOURCE_REPRODUCTION_FAIL','fold IDs/order')
    masks=[];counts=[]
    for f in folds:
        sid=f['held_out'];tr=d['usable']&(d['subject']!=sid);te=d['usable']&(d['subject']==sid)
        a,b=int(tr.sum()),int(te.sum())
        if not a or not b or a!=f['n_train'] or b!=f['n_test'] or f['train_subjects']!=[i for i in ids if i!=sid]:
            fail('SOURCE_REPRODUCTION_FAIL','fold counts or membership '+sid)
        c=float(f['chosen_C'])
        if not math.isfinite(c) or c<=0:fail('SOURCE_REPRODUCTION_FAIL','invalid chosen_C')
        masks.append((tr,te,c));counts.append(dict(held_out=sid,n_train=a,n_test=b,chosen_C=c))
    return masks,counts


def reproduction(d,masks,alg,expected_tau=TAU_COMBINED):
    import numpy as np
    try:
        oof=np.full(len(d['subject']),np.nan)
        for tr,te,c in masks:
            params=alg.fit_model(d['x'][tr],d['y'][tr].astype(int),c)
            oof[te]=alg.score_model(params,d['x'][te])
        u=d['usable'];ref=d['combined']
        if not np.array_equal(np.isnan(oof),np.isnan(ref)) or not np.array_equal(np.isfinite(oof),u) or not np.array_equal(np.isfinite(ref),u):
            fail('SOURCE_REPRODUCTION_FAIL','OOF NaN pattern')
        diff=float(np.max(np.abs(oof[u]-ref[u])))
        if not math.isfinite(diff) or diff>1e-9:fail('SOURCE_REPRODUCTION_FAIL','OOF maximum difference='+repr(diff))
        tau,cov=alg.score_threshold(oof,d['subject'],d['valid'],d['missing'])
        td=abs(float(tau)-expected_tau)
        if not math.isfinite(td) or td>1e-12:fail('SOURCE_REPRODUCTION_FAIL','tau difference='+repr(td))
        return dict(status='PASS',max_abs_oof_diff=diff,nan_pattern_match=True,combined_tau=float(tau),
                    combined_tau_abs_diff=td,combined_coverage=float(cov),oof_tolerance=1e-9,tau_tolerance=1e-12)
    except Stop:raise
    except Exception as e:fail('SOURCE_REPRODUCTION_FAIL',type(e).__name__)


def fit_hgb(x,y):
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import HistGradientBoostingRegressor
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    model=HistGradientBoostingRegressor(**HGB_KW)
    model.fit(imp.fit_transform(x),y)
    return imp,model


def hgb_pass(d,masks):
    import numpy as np
    u=d['usable'];y=np.full(len(u),np.nan);y[u]=np.log1p(d['err'][u]);oof=np.full(len(u),np.nan)
    for tr,te,_ in masks:
        imp,model=fit_hgb(d['x'][tr],y[tr]);oof[te]=-model.predict(imp.transform(d['x'][te]))
    imp,model=fit_hgb(d['x'][u],y[u]);final=np.full(len(u),np.nan)
    final[u]=model.predict(imp.transform(d['x'][u]))
    if not np.array_equal(np.isfinite(oof),u) or not np.array_equal(np.isfinite(final),u):fail('HGB_NONFINITE_PREDICTIONS')
    return oof,final,(imp,model)


def determinism(a,b):
    import numpy as np
    # NaN denotes the same unusable window in both runs; exact equality on usable rows.
    if not all(np.array_equal(x,y,equal_nan=True) for x,y in zip(a[:2],b[:2])):fail('HGB_NONDETERMINISTIC')


def nearest_threshold(scores,subjects,valid,missing):
    """Only invoked for frozen TAU_TOLERANCE_UNREACHABLE. Exact integer masses.
    Equal-distance optima: descending threshold order (first, more restrictive).
    """
    import numpy as np
    s=np.asarray(scores,float);sub=np.asarray(subjects);ok=np.asarray(valid,bool);ms=np.asarray(missing,bool)
    eligible=np.isfinite(s)&ok&~ms;ids=sorted(set(sub[ok]));counts={a:int(np.sum(ok&(sub==a))) for a in ids}
    if not ids or not eligible.any():fail('TAU_FALLBACK_UNREACHABLE')
    lcm=math.lcm(*counts.values());den=lcm*len(ids);weights={a:lcm//n for a,n in counts.items()}
    order=np.flatnonzero(eligible);order=order[np.argsort(-s[order],kind='stable')]
    best_dist=4*den;best_mass=0;best_tau=float(np.nextafter(s[order[0]],np.inf));ties=1;mass=0;i=0
    while i<len(order):
        t=float(s[order[i]]);j=i
        while j<len(order) and s[order[j]]==t:
            mass+=weights[sub[order[j]]];j+=1
        dist=abs(5*mass-4*den)
        if dist<best_dist:best_dist,best_mass,best_tau,ties=dist,mass,t,1
        elif dist==best_dist:ties+=1
        i=j
    coverage=Fraction(best_mass,den)
    if abs(coverage-Fraction(4,5))>Fraction(1,100) or not math.isfinite(best_tau):fail('TAU_FALLBACK_UNREACHABLE')
    # Direct verification of the chosen threshold on the original row mask.
    actual=sum(Fraction(int(np.sum(eligible&(sub==a)&(s>=best_tau))),counts[a]) for a in ids)/len(ids)
    if actual!=coverage:fail('TAU_FALLBACK_INTERNAL_MISMATCH')
    return best_tau,float(coverage),ties


def lock_tau(scores,d,alg):
    try:
        tau,cov=alg.score_threshold(scores,d['subject'],d['valid'],d['missing'])
        if not math.isfinite(tau) or not math.isfinite(cov) or abs(cov-.8)>.001+1e-15:fail('TAU_INVALID_RETURN')
        return float(tau),float(cov),False,0
    except RuntimeError as e:
        if type(e) is not RuntimeError or str(e).split(';',1)[0]!='TAU_TOLERANCE_UNREACHABLE':raise
        tau,cov,ties=nearest_threshold(scores,d['subject'],d['valid'],d['missing'])
        return tau,cov,True,ties


def put_text(p,s):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:f.write(s)
def put_json(p,d):put_text(p,json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
def print_handoff(status,**fields):
    print(f'PROJECT={PROJECT}, TASK={TASK}, STATUS={status}',flush=True)
    for k,v in fields.items():print(f'{k}={v}',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--launch-audit',type=Path,required=True);args=parser.parse_args()
    root=Path.cwd().resolve();folder=Path(__file__).resolve().parent;out=root/OUT_REL;report=root/REPORT_REL
    os.environ.update(THREAD_ENV);audit=OpenAudit(root,'RUN');audit.install();reserved=False;prior=''
    try:
        if folder!=root/PACKAGE_REL:fail('PROJECT_CONTEXT_MISMATCH','BLOCKED')
        hashes=preflight(root);package_hashes=package_check(folder);vv=versions()
        if Path(sys.prefix).resolve()!=(root/'.venv_x07').resolve():fail('ENVIRONMENT_PREFIX_MISMATCH')
        ap=args.launch_audit.resolve()
        if ap.parent!=folder or not ap.name.startswith('launch_audit_') or ap.suffix!='.txt':fail('LAUNCH_AUDIT_INVALID')
        prior=ap.read_text(encoding='utf-8');assert prior.strip()
        if any(e.get('category')=='BLOCK' and e.get('phase')!='TEST' for e in map(json.loads,prior.splitlines())):fail('FILE_OPEN_BLOCKED')
        print('PREFLIGHT_PASS INPUT_SHA=6/6 PACKAGE_SHA=5/5 ENVIRONMENT_PASS=YES',flush=True)
        out.mkdir(exist_ok=False);reserved=True
        import numpy as np
        import joblib
        from threadpoolctl import threadpool_limits,threadpool_info
        alg=load_algorithms(root/'src/t03/algorithms.py')
        d=read_source(root/'outputs/T03/windows_dalia.csv',alg.FEATURES)
        folds=json.loads((root/'outputs/T03/loso_folds.json').read_text(encoding='utf-8-sig'))
        thresholds=json.loads((root/'outputs/T03/thresholds.json').read_text(encoding='utf-8-sig'))
        original=json.loads((root/'outputs/T03/model_final.json').read_text(encoding='utf-8-sig'))
        if thresholds['COMBINED']['tau']!=TAU_COMBINED or original['tau']!=TAU_COMBINED or original['features']!=list(alg.FEATURES):fail('SOURCE_REPRODUCTION_FAIL','frozen metadata')
        masks,counts=fold_masks(d,folds)
        with threadpool_limits(limits=1):
            regression=reproduction(d,masks,alg)
            put_json(out/'regression_gate.json',dict(analysis_class=CLASS,**regression))
            print('SOURCE_REPRODUCTION_PASS MAX_OOF_DIFF='+repr(regression['max_abs_oof_diff'])+' TAU_DIFF='+repr(regression['combined_tau_abs_diff']),flush=True)
            a=hgb_pass(d,masks);tau,cov,fallback,ties=lock_tau(a[0],d,alg)
            b=hgb_pass(d,masks);determinism(a,b)
            pools=threadpool_info()
            if any(p.get('num_threads')!=1 for p in pools):fail('THREAD_LIMIT_FAIL')
            print('HGB_DETERMINISM_PASS OOF=EXACT FINAL_PREDICTIONS=EXACT',flush=True)
        imp,model=a[2];pred=np.asarray(a[1],dtype='<f8').copy();pred[np.isnan(pred)]=np.nan
        prediction_hash=digest_bytes(pred.tobytes(order='C'))
        with (out/'hgb_oof_scores.csv').open('x',encoding='utf-8',newline='') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['subject','window_i','score_HGB_ERR'])
            for sid,i,s in zip(d['subject'],d['window_i'],a[0]):w.writerow([sid,int(i),repr(float(s))])
        with (out/'hgb_final_model.joblib').open('xb') as f:joblib.dump({'imputer':imp,'model':model},f,compress=3)
        cfg=dict(project=PROJECT,task=TASK,analysis_class=CLASS,addendum_d_sha256=ADDENDUM_SHA,
                 input_hashes=hashes,package_hashes=package_hashes,feature_order=list(alg.FEATURES),versions=vv,
                 thread_settings=THREAD_ENV,threadpools=pools,estimator_params=model.get_params(),imputer_params=imp.get_params(),
                 score_definition='negative predicted log1p(stored err_bpm)',loss_adaptation='squared_error',
                 tau=tau,subject_weighted_coverage=cov,target_coverage=.8,normal_tolerance=.001,fallback_tolerance=.01,
                 fallback_used=fallback,fallback_equal_optima=ties,fallback_tie_rule='first highest threshold among exactly equidistant achievable coverages',
                 folds=counts,n_rows=len(d['subject']),n_subjects=len(IDS),n_usable=int(d['usable'].sum()),
                 final_model_predictions_sha256=prediction_hash,final_prediction_hash_format='all source rows in original CSV order; raw regressor predictions on usable rows, canonical NaN otherwise; little-endian float64 C-order bytes',
                 determinism='array_equal with equal_nan=True; exact finite values',no_tuning=True,
                 combined_C_rule='stored inner LOSO chosen_C; HGB fixed configuration',target_evaluation=False)
        # JSON uses null for the documented NaN missing-value parameter only.
        cfg['imputer_params']['missing_values']='NaN' if math.isnan(cfg['imputer_params']['missing_values']) else cfg['imputer_params']['missing_values']
        put_json(out/'G2D_config.json',cfg)
        for rel,h in hashes.items():
            if digest(root/rel)!=h:fail('INPUT_SHA_CHANGED',rel)
        if audit.blocked:fail('FILE_OPEN_BLOCKED')
        report_text=(f'# {PROJECT}-{TASK}\n\nAnalysis class: {CLASS}\n\nStatus: source gates passed; technical lock requires SHA256SUMS.txt and terminal COMPLETE (Director G2-D pending).\n\n'
                     f'Input hashes: 6/6 verified before and after. Source reproduction: PASS; OOF max difference {regression["max_abs_oof_diff"]!r}; tau difference {regression["combined_tau_abs_diff"]!r}.\n\n'
                     f'Rows: {len(d["subject"])}; usable: {int(d["usable"].sum())}; subjects: 15; folds: 15. Exact repeat predictions: PASS.\n\n'
                     f'HGB_ERR tau: {tau!r}; source subject-weighted coverage: {cov!r}; fallback: {fallback}.\n\n'
                     'HGB error-regression score on the study\'s features. Fixed HGB settings and log(1+error) target borrowed from Liang et al.; squared-error loss is the Addendum D adaptation. No tuning or scaling; COMBINED used stored inner-LOSO C. No HGB error/performance endpoint was computed. No target evaluation or raw signal access.\n\n'
                     'Audit scope: Python open events in launcher and runner; pip/venv child processes are not an OS-level audited sandbox. Output audit is finalized before its own manifest is written.\n')
        report.parent.mkdir(parents=True,exist_ok=True);put_text(report,report_text)
        names=['hgb_oof_scores.csv','hgb_final_model.joblib','G2D_config.json','regression_gate.json']
        checks={name:digest(out/name) for name in names}
        # Log the audit file open itself, then freeze the log. No recursive auditing.
        with (out/'FILE_OPEN_AUDIT.txt').open('x',encoding='utf-8',newline='\n') as f:
            at=prior+audit.text();f.write(at)
        checks['FILE_OPEN_AUDIT.txt']=digest_bytes(at.encode('utf-8'))
        put_text(out/'SHA256SUMS.txt',''.join(f'{h}  {n}\n' for n,h in checks.items()))
        print_handoff('COMPLETE',ANALYSIS_CLASS=CLASS,SOURCE_REPRODUCTION='PASS',DETERMINISM='PASS',
                      TAU=repr(tau),SOURCE_COVERAGE=repr(cov),FALLBACK_USED=str(fallback).upper(),
                      ROWS=len(d['subject']),USABLE=int(d['usable'].sum()),FOLDS=15,OUTPUT=out,REPORT=report,RC=0)
        return 0
    except Exception as e:
        code=e.code if isinstance(e,Stop) else ('FILE_OPEN_BLOCKED' if isinstance(e,PermissionError) and str(e)=='FILE_OPEN_BLOCKED' else type(e).__name__)
        detail=e.detail if isinstance(e,Stop) else ''
        if reserved and not present(out/'FILE_OPEN_AUDIT.txt'):
            try:put_text(out/'FILE_OPEN_AUDIT.txt',prior+audit.text())
            except Exception:pass
        if not reserved:
            try:
                if folder==root/PACKAGE_REL:
                    import uuid
                    put_text(folder/('run_stop_audit_'+uuid.uuid4().hex+'.txt'),audit.text())
            except Exception:pass
        if reserved and not present(out/'regression_gate.json'):
            try:put_json(out/'regression_gate.json',dict(analysis_class=CLASS,status='STOP',code=code,detail=detail))
            except Exception:pass
        if code=='PROJECT_CONTEXT_MISMATCH':print('PROJECT_CONTEXT_MISMATCH: BLOCKED',flush=True)
        print_handoff('STOP:'+code,DETAIL=detail,OUTPUT=out if reserved else 'NOT_CREATED',RC=1)
        return 1

if __name__=='__main__':sys.exit(main())
