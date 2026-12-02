#!/usr/bin/env python3
"""EXPLORATORY_POST_G3: one-time grid-zero analysis; CPU only, derived tables only."""
import ast, hashlib, importlib.util, json, os, re, sys, time, traceback
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd
from hf1_bootstrap import partitioned_idmap

LABEL='EXPLORATORY_POST_G3'; PROJECT='NCHU_5090_A01'; TASK='X06-C-A-HF1'
B=2000; SEED=20261126; TOL=1e-6
SIDS=[f'S{i}' for i in range(1,16)]; TIDS=[f'P{i:02d}' for i in range(2,25)]
FEATURES=['SC','R21','SE','SK','KU','AC','A_RMS','A_SDMAX','A_SC','A_DIST']
SK=['subject','window_i']; TK=['subject','device','session','window_i']
G2C='b15db1a82b2ed5523b1ef1aa50fe16bd25b79f4cff92a3c0dd582e75a1cacbed'
ADD='db3c310291f83804f17e40ff132fbdf5e820614180e9ac55695135cf42253cfb'
C1='a6d1e901a345f05601ccaf18725f164558c36126b7b17cd02d3ddf0bcdaa9d1d'
C2='efd7cc446186f39e877e87e5fcfc26ca7769117f1f59cbe6b1b1224b0a3e88ab'
SOURCE_HASHES={'src/t03/algorithms.py':'4393d9c3f69d7e6dee1725e8f0293e57c2052e23246ddcf6106205438af787e2','src/t04/statistics.py':'4fc1cc8ed019b5b596fcc50918639343e887b267bcaf4a952767f58b95a55eb7','src/t04/locked.py':'4642e55a19e03ca4ff277e7c98a47b4cb769bdeb8097228d46d847cdb9f95fe3','src/t04_hf6/patch.py':'f4b0fb3a0420f6e228a483f26c08d8f7949dfece3557d2b2c7ecca1f04cd5cab'}
SUM_LOCKS={'T03':(10,'27affc9d76332bf17db642ef47f237cda4c1143e32c78ce54e8513c38295a6b1'),'T04':(14,'de20c458238c9eb0ae271676e9d95f268b3f8484625167fb0c01c65355219094'),'T04_HF6':(6,'7c68237fcd923801e61b6eedf0de455d1419c72d91a53901573016776e9795b9')}
TAUS={'BELIEF_COMBINED':0.67635974839674384,'BELIEF_ENTROPY':-1.5572773426541038}
NA='NOT_AVAILABLE'
class Stop(RuntimeError): pass
class RegressionFail(RuntimeError): pass

def need(ok,msg):
    if not ok: raise Stop(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):need(Path(p).is_file() and sha(p)==h.lower(),'HASH_FAIL '+str(p))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write_json(p,d):p.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def safe(base,name):
    q=PurePosixPath(name.replace('\\','/'));need(not q.is_absolute() and '..' not in q.parts and ':' not in str(q),'PATH_INVALID')
    need(not any(s.lower() in ('hr.csv','ibi.csv') or s.lower() in ('raw','extracted') for s in q.parts),'RAW_PATH_FORBIDDEN')
    p=base.joinpath(*q.parts);need(p.resolve().is_relative_to(base.resolve()),'PATH_ESCAPE');return p

def sums(p):
    d={}
    for l in p.read_text(encoding='utf-8-sig').splitlines():
        if not l.strip():continue
        h,n=l.split(maxsplit=1);n=n.lstrip('*').replace('\\','/');need(re.fullmatch('[a-fA-F0-9]{64}',h) and n not in d,'SUM_SCHEMA');d[n]=h.lower()
    return d

def verify(base,d):
    for n,h in d.items():check(safe(base,n),h)
def preflight(root):
    need(root.name==PROJECT,'PROJECT_GUARD');need(not (root/'outputs/X06_C').exists() and not (root/'outputs/X06_C').is_symlink(),'ONE_TIME_OUTPUT_EXISTS')
    check(root/'plan/05_Addendum_C_SOTA_estimator.md',ADD)
    for h in (C1,C2):need(sum(sha(p)==h for p in (root/'plan').rglob('*.md') if p.is_file() and p.resolve().is_relative_to(root.resolve()))==1,'AMENDMENT_HASH_FAIL')
    st=root/'outputs/X06_STAGE';check(st/'G2C_LOCKS.json',G2C);g=read(st/'G2C_LOCKS.json');need(isinstance(g,dict) and len(g)==85,'G2C_COUNT')
    for n,h in g.items():
        p=(root.parent/'Shared_Data/checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv') if n=='../Shared_Data/checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv' else safe(root,n)
        check(p,h)
    d=sums(st/'SHA256SUMS.txt');need(len(d)==81,'STAGE_COUNT');verify(st,d)
    need({p.relative_to(st).as_posix() for p in st.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock')}==set(d),'STAGE_FILESET')
    need(d['G2C_LOCKS.json']==G2C and all(d[n.removeprefix('outputs/X06_STAGE/')]==h for n,h in g.items() if n.startswith('outputs/X06_STAGE/')),'STAGE_G2C_MISMATCH')
    manifests={'X06_STAGE':sha(st/'SHA256SUMS.txt')}
    for tag,(n,h) in SUM_LOCKS.items():
        p=root/'outputs'/tag/'SHA256SUMS.txt';check(p,h);m=sums(p);need(len(m)==n,'SUM_COUNT '+tag);verify(p.parent,m);manifests[tag]=h
    for n,h in SOURCE_HASHES.items():check(root/n,h)
    print(LABEL+' PREFLIGHT_PASS G2C=85/85 STAGE=81/81 T03=10/10 T04=14/14 T04_HF6=6/6',flush=True)
    return manifests

def load_module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def load_engine(root,with_patch=True):
    # Explicit module names required by frozen T04 imports. Never import its pipeline.
    for n in ('src/t03/algorithms.py','src/t04/locked.py','src/t04/statistics.py'):check(root/n,SOURCE_HASHES[n])
    alg=load_module('algorithms',root/'src/t03/algorithms.py');lock=load_module('locked',root/'src/t04/locked.py');stats=load_module('ca_frozen_statistics',root/'src/t04/statistics.py')
    need(alg.FEATURES==FEATURES,'FEATURES_LOCK')
    # Execute only the exact function definition from the hash-locked patch, not its
    # top-level repair/CLI code. No replacement implementation or fallback.
    boot=None
    if with_patch:
        p=root/'src/t04_hf6/patch.py';check(p,SOURCE_HASHES['src/t04_hf6/patch.py']);tree=ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p));nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='bootstrap_p90_idmap'];need(len(nodes)==1,'HF6_FUNCTION_MISSING')
        ns={'np':np,'require':lock.require,'NA':lock.NA,'weighted_quantile':lock.weighted_quantile}
        future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future,*nodes],type_ignores=[])),str(p),'exec'),ns);boot=ns['bootstrap_p90_idmap']
        import inspect
        need(len(inspect.signature(boot).parameters)==5,'HF6_SIGNATURE')
    return alg,stats,boot

def read_csv(p,cols):return pd.read_csv(p,usecols=cols,na_values=[NA],encoding='utf-8-sig',low_memory=False)
def num(d,k):
    x=d[k];m=x.astype(str).str.startswith('NOT_AVAILABLE;');return pd.to_numeric(x.mask(m),errors='raise').to_numpy(dtype=float)
def flag(d,k):
    s=d[k].astype(str).str.upper();need(set(s.unique())<={'YES','NO','TRUE','FALSE','1','0'},'BOOLEAN_SCHEMA '+k);return s.isin(['YES','TRUE','1']).to_numpy()
def unique(d,k):need(not d[k].isna().any().any() and not d.duplicated(k).any(),'KEY_INVALID '+str(k))
def join(a,b,k):
    unique(a,k);unique(b,k);d=a.merge(b,on=k,how='left',validate='one_to_one',sort=False,indicator=True);need(len(a)==len(b)==len(d) and d['_merge'].eq('both').all(),'JOIN_MISMATCH');return d.drop(columns='_merge')
def shifts(d):
    z=[json.loads(x)['0'] for x in d.ecg_shift_results_json];need(all(isinstance(x[0],bool) for x in z),'SHIFT_VALID_SCHEMA');return np.array([x[0] for x in z]),np.array([float(x[1]) if x[1] is not None else np.nan for x in z])
def target_pair(t):
    unique(t,TK);need(set(t.device)=={'e4','galaxy'},'TARGET_DEVICES');k=['subject','session_index','window_i'];a=t[t.device=='e4'].sort_values(k).reset_index(drop=True);b=t[t.device=='galaxy'].sort_values(k).reset_index(drop=True)
    need(len(a)==len(b) and np.array_equal(a[k].to_numpy(),b[k].to_numpy()) and np.array_equal(a.session,b.session),'PAIR_GRID');need(np.array_equal(num(a,'t_start_utc_ms'),num(b,'t_start_utc_ms')),'PAIR_TIME');va,ha=shifts(a);vb,hb=shifts(b);return a,b,va&vb,ha,hb

def inputs(root):
    s=read_csv(root/'outputs/T03/windows_dalia.csv',SK+['t_start_s','ecg_valid','HR_ECG','HR_PPG','err_bpm','ppg_missing','score_COMBINED']);t=read_csv(root/'outputs/T04/windows_galaxy.csv',TK+['session_index','t_start_utc_ms','device_present','HR_PPG_welch','score_WELCH_COMBINED','ecg_shift_results_json']+FEATURES)
    unique(s,SK);need(len(s)==64697 and set(s.subject)==set(SIDS),'SOURCE_GRID');need(np.array_equal(num(s,'t_start_s'),2*num(s,'window_i')),'SOURCE_TIME');need(len(t)==71318 and set(t.subject)==set(TIDS),'TARGET_GRID');a,b,p,ha,hb=target_pair(t);return s,a,b,p,ha,hb

def draws_for():
    x,y=np.random.SeedSequence(SEED).spawn(2);return np.random.default_rng(x).integers(0,15,(B,15)),np.random.default_rng(y).integers(0,23,(B,23))
def data(d,idx,valid,err,missing,score,ids,draws,tau):
    sub=d.subject.to_numpy(dtype=str);valid=np.asarray(valid,bool);missing=np.asarray(missing,bool);err=np.asarray(err,float);score=np.asarray(score,float)
    need(set(sub)==set(ids) and all(np.any(valid&(sub==s)) for s in ids),'SUBJECT_DENOMINATOR');need(np.isfinite(err[valid&~missing]).all(),'ERROR_NONFINITE');need(not np.isinf(score).any(),'SCORE_INFINITY')
    return (err,sub,score,np.asarray(idx),valid,missing,float(tau),ids,draws)
def point(engine,args,with_boot=True):
    alg,stats,boot=engine;v,s,sc,idx,valid,miss,tau,ids,draws=args
    r=stats.summary_point(*args,compute_ci=False)
    # Independently confirm identical selected set and point using frozen T03.
    try:sel,cov=alg.rank_keep(sc,s,idx,valid,miss,.8)
    except RuntimeError as e:
        need(str(e)=='RANK_COVERAGE_UNREACHABLE' and r['reason']==str(e),'UNEXPECTED_RANK_ERROR');sel=np.zeros(len(s),bool);cov=np.nan
    need(np.array_equal(sel,r['selected']) and (np.isnan(cov) and np.isnan(r['rank_coverage']) or abs(cov-r['rank_coverage'])<=1e-12),'RANK_ENGINE_MISMATCH')
    r['zero_mass_mask']=None
    if sel.any():
        need(abs(alg.weighted_quantile(v[sel],s[sel],.9)-r['E2'])<=1e-9,'POINT_ENGINE_MISMATCH')
        if with_boot:
            need(boot is not None,'HF6_REQUIRED');r['E2_boot'],r['zero_mass_mask']=partitioned_idmap(boot,v,s,sel,ids,draws);need(r['E2_boot'].shape==(len(draws),),'BOOT_SHAPE')
    r.update(n_valid=int(valid.sum()),n_valid_subjects=int(len(set(s[valid]))),n_selected=int(sel.sum()),n_selected_subjects=int(len(set(s[sel]))))
    return r

def reg_diffs(root,engine,s,a,b,p,ha,hb,ds,dt,source_expected=None):
    tau=read(root/'outputs/T03/thresholds.json')['COMBINED']['tau'];need(tau==0.2284122303600185,'WELCH_TAU')
    ref=pd.read_csv(root/'outputs/T04_HF6/grid_81.csv',low_memory=False);q=ref[(ref.scope=='ALL')&(ref.arm=='WELCH')&(ref.method=='COMBINED')&(ref.delta_e4_s==0)&(ref.delta_gw5_s==0)]
    if source_expected is None:
        u=pd.read_csv(root/'outputs/T03/source_arm_summary.csv');u=u[(u.scope=='ALL')&(u.method=='COMBINED')];need(len(u)==1,'SOURCE_REF_ROW');source_expected={'E1':100*float(u.iloc[0].coverage_at_tau),'E2':float(u.iloc[0].p90_bpm)}
    out={};sv=flag(s,'ecg_valid');sp=point(engine,data(s,num(s,'t_start_s'),sv,num(s,'err_bpm'),flag(s,'ppg_missing'),num(s,'score_COMBINED'),SIDS,ds,tau),False)
    for e,f in [('E1',100),('E2',1)]:out['S_'+e]=abs(sp[e]*f-source_expected[e])
    for name,d,h in [('T_E4',a,ha),('T_GW5',b,hb)]:
        hr=num(d,'HR_PPG_welch');r=point(engine,data(d,num(a,'t_start_utc_ms'),p,np.abs(hr-h),~np.isfinite(hr)|~flag(d,'device_present'),num(d,'score_WELCH_COMBINED'),TIDS,dt,tau),False)
        for e,f in [('E1',100),('E2',1)]:
            old=q[(q.endpoint==e)&(q.quantity==name)];need(len(old)==1,'TARGET_REF_ROW');out[name+'_'+e]=abs(r[e]*f-float(old.iloc[0].value))
    return out

def restore_model(m):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    need(m['features']==FEATURES and m['classes']==[0,1] and m['score']=='P(y=0)','MODEL_SCHEMA')
    imp=SimpleImputer(strategy='median',keep_empty_features=True);imp.statistics_=np.asarray(m['impute_medians'],float);imp.n_features_in_=10;imp._fit_dtype=np.dtype('float64');imp._fill_dtype=np.dtype('float64');imp.indicator_=None
    scale=StandardScaler();scale.mean_=np.asarray(m['scaler_mean'],float);scale.scale_=np.asarray(m['scaler_scale'],float);scale.n_features_in_=10
    clf=LogisticRegression(C=float(m['C']),solver='liblinear');clf.coef_=np.asarray(m['coefficients'],float);clf.intercept_=np.asarray(m['intercept'],float);clf.classes_=np.asarray(m['classes']);clf.n_features_in_=10
    need(all(v.shape==(10,) and np.isfinite(v).all() for v in (imp.statistics_,scale.mean_,scale.scale_)) and (scale.scale_>0).all() and clf.coef_.shape==(1,10) and clf.intercept_.shape==(1,) and np.isfinite(clf.coef_).all() and np.isfinite(clf.intercept_).all(),'MODEL_ARRAYS');return imp,scale,clf

def percentile(x):
    return tuple(np.quantile(x,[.025,.975])) if np.isfinite(x).all() else (np.nan,np.nan)
def output_rows(results,score):
    rows=[];pairs=[('delta_cohort_bridge','T_E4','S_BRIDGE'),('delta_cohort_native','T_E4','S_NATIVE'),('delta_device','T_GW5','T_E4'),('delta_total_bridge','T_GW5','S_BRIDGE'),('delta_total_native','T_GW5','S_NATIVE')]
    for e,f,unit in [('E1',100,'pp'),('E2',1,'bpm')]:
        for q,r in results.items():
            val=r[e]*f;lo,hi=percentile(r[e+'_boot']*f);reason=r['reason'] if e=='E2' else 'NONE';status='OK' if np.isfinite(val) and np.isfinite([lo,hi]).all() else NA
            if status==NA and reason=='NONE':reason='NONFINITE_BOOTSTRAP_OR_POINT'
            rows.append(dict(analysis_class=LABEL,score=score,endpoint=e,quantity=q,value=val,ci_low=lo,ci_high=hi,unit=unit,rank_coverage=r['rank_coverage'],n_windows=r['n_valid'] if e=='E1' else (r['n_selected'] if np.isfinite(val) else np.nan),n_subjects=r['n_valid_subjects'] if e=='E1' else (r['n_selected_subjects'] if np.isfinite(val) else np.nan),status=status,reason=reason,zero_mass_draws=int(r['zero_mass_mask'].sum()) if e=='E2' and r['zero_mass_mask'] is not None else np.nan))
        for q,l,r in pairs:
            x,y=results[l],results[r];val=(x[e]-y[e])*f;lo,hi=percentile((x[e+'_boot']-y[e+'_boot'])*f);status='OK' if np.isfinite(val) and np.isfinite([lo,hi]).all() else NA
            reason='NONE' if status=='OK' else ';'.join(f'{a}:{results[a]["reason"]}' for a in (l,r) if not np.isfinite(results[a][e])) or 'NONFINITE_BOOTSTRAP'
            zm=(int((x['zero_mass_mask']|y['zero_mass_mask']).sum()) if e=='E2' and x['zero_mass_mask'] is not None and y['zero_mass_mask'] is not None else np.nan)
            rows.append(dict(analysis_class=LABEL,score=score,endpoint=e,quantity=q,value=val,ci_low=lo,ci_high=hi,unit=unit,rank_coverage=np.nan,n_windows=np.nan,n_subjects=np.nan,status=status,reason=reason,zero_mass_draws=zm))
    return rows

def belief(root,engine,s,a,b,p,ha,hb,ds,dt):
    st=root/'outputs/X06_STAGE';alg=engine[0];m=read(st/'models_belief.json');tau=read(st/'thresholds_belief.json');need({k:tau[k]['tau'] for k in TAUS}==TAUS and all(m[k]['tau']==TAUS[k] for k in TAUS),'BELIEF_TAU_LOCK')
    params=restore_model(m['BELIEF_COMBINED']);sv=flag(s,'ecg_valid');scores=read_csv(st/'belief_oof_scores.csv',SK+['score_BELIEF_COMBINED','score_BELIEF_ENTROPY']);base=join(s,scores,SK)
    source={};mae={}
    for name,file in [('S_NATIVE','dalia_belief_oof.csv'),('S_BRIDGE','inference/dalia_belief_bridge.csv')]:
        d=join(base,read_csv(st/file,SK+['HR_BELIEF','ENTROPY']),SK);hr=num(d,'HR_BELIEF');missing=~np.isfinite(hr);err=np.abs(hr-num(d,'HR_ECG'));good=sv&~missing
        need(all(np.any(good&(d.subject==sid)) for sid in SIDS),'MAE_SUBJECT_EMPTY');mae[name]=float(np.mean([np.mean(err[good&(d.subject==sid)]) for sid in SIDS]))
        ent=num(d,'score_BELIEF_ENTROPY') if name=='S_NATIVE' else -num(d,'ENTROPY');need(np.allclose(ent[~missing],-num(d,'ENTROPY')[~missing],rtol=0,atol=1e-10),'ENTROPY_SCORE_MISMATCH')
        source[name]=(d,err,missing,{'BELIEF_COMBINED':num(d,'score_BELIEF_COMBINED'),'BELIEF_ENTROPY':ent})
    gt=read_csv(st/'inference/galaxy_belief.csv',TK+['HR_BELIEF','ENTROPY']);unique(gt,TK);need(len(gt)==len(a)+len(b) and set(gt.device)=={'e4','galaxy'},'TARGET_PREDICTION_GRID');target={}
    for name,d,h in [('T_E4',a,ha),('T_GW5',b,hb)]:
        d=join(d,gt[gt.device==d.device.iloc[0]],TK);hr=num(d,'HR_BELIEF');missing=~np.isfinite(hr)|~flag(d,'device_present');err=np.abs(hr-h);x=np.column_stack([num(d,k) for k in FEATURES]);need(not np.isinf(x).any(),'FEATURE_INFINITY');target[name]=(d,err,missing,{'BELIEF_COMBINED':alg.score_model(params,x),'BELIEF_ENTROPY':-num(d,'ENTROPY')})
    rows=[]
    for k,t in TAUS.items():
        res={name:point(engine,data(d,num(d,'t_start_s'),sv,err,miss,sc[k],SIDS,ds,t)) for name,(d,err,miss,sc) in source.items()}
        res.update({name:point(engine,data(d,num(a,'t_start_utc_ms'),p,err,miss,sc[k],TIDS,dt,t)) for name,(d,err,miss,sc) in target.items()});rows.extend(output_rows(res,k))
    return pd.DataFrame(rows),mae

def finish_manifest(out):
    names=['config.json','regression_gate.json','endpoints_zero.csv'];(out/'SHA256SUMS.txt').write_text(''.join(f'{sha(out/n)}  {n}\n' for n in names),encoding='utf-8');verify(out,sums(out/'SHA256SUMS.txt'))

def main():
    root=Path.cwd();out=root/'outputs/X06_C';start=time.monotonic();print('PROJECT='+PROJECT+'\nTASK='+TASK+'\nANALYSIS_CLASS='+LABEL,flush=True)
    try:
        manifests=preflight(root);engine=load_engine(root);from test_ca import test_idmap_runtime
        test_idmap_runtime(engine[2]);s,a,b,p,ha,hb=inputs(root);ds,dt=draws_for()
    except Exception as e:
        print('PREFLIGHT_STOP='+type(e).__name__+' '+str(e)+'\nRC=41',flush=True);return 41
    try:out.mkdir(exist_ok=False)
    except FileExistsError:print('ONE_TIME_OUTPUT_EXISTS\nRC=41');return 41
    try:
        diffs=reg_diffs(root,engine,s,a,b,p,ha,hb,ds,dt);ok=all(np.isfinite(x) and x<=TOL for x in diffs.values());clean={k:float(v) if np.isfinite(v) else NA for k,v in diffs.items()};write_json(out/'regression_gate.json',{'analysis_class':LABEL,'absolute_differences':clean,'tolerance':TOL,'gate_pass':ok});print('REGRESSION_GATE_DIFFS='+json.dumps(clean),flush=True)
        if not ok:print('RC=44',flush=True);return 44
        table,mae=belief(root,engine,s,a,b,p,ha,hb,ds,dt);need(len(table)==36 and not table.duplicated(['score','endpoint','quantity']).any(),'OUTPUT_SCHEMA');need(all(sha(root/'outputs'/tag/'SHA256SUMS.txt')==h for tag,h in manifests.items()),'MANIFEST_CHANGED');
        for tag in manifests:verify(root/'outputs'/tag,sums(root/'outputs'/tag/'SHA256SUMS.txt'))
        check(root/'src/t04_hf6/patch.py',SOURCE_HASHES['src/t04_hf6/patch.py'])
        import scipy,sklearn
        config={'analysis_class':LABEL,'project':PROJECT,'task':TASK,'grid_delta_s':[0,0],'B':B,'seed':SEED,'source_stream':0,'target_stream':1,'draw_dtype':str(ds.dtype),'source_ids':SIDS,'target_ids':TIDS,'draw_sha256':{'source':hashlib.sha256(ds.tobytes()).hexdigest(),'target':hashlib.sha256(dt.tobytes()).hexdigest()},'tau':TAUS,'rank_target':.8,'rank_coverage_units':'fraction; NA for contrasts or unreachable','count_definition':'E1 ECG-valid denominator, E2 selected finite windows; contrasts NA (no single population)','ci':'95% percentile, selected set fixed; shared within cohort draws; independent source/target streams','source_primary':'S_BRIDGE','source_sensitivity':'S_NATIVE','descriptive_subject_weighted_mae_bpm':mae,'manifest_sha256':manifests,'source_hashes':SOURCE_HASHES,'addenda':[ADD,C1,C2],'g2c_sha256':G2C,'versions':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},'runner_sha256':sha(Path(__file__)),'hf1_wrapper_sha256':sha(Path(__file__).with_name('hf1_bootstrap.py')),'hf1_zero_mass_draws':'Base E2: zero-mass rows in original draw matrix; E2 contrasts: union of affected row indices; E1 or uncomputed E2: NOT_AVAILABLE. No draws removed; CI handling unchanged.','runtime_seconds':time.monotonic()-start}
        write_json(out/'config.json',config);table.to_csv(out/'endpoints_zero.csv',index=False,na_rep=NA,float_format='%.17g',lineterminator='\n');finish_manifest(out)
        print('DESCRIPTIVE_SUBJECT_WEIGHTED_MAE_BPM='+json.dumps(mae),flush=True);print('ENDPOINTS_ZERO_CSV_BEGIN\n'+(out/'endpoints_zero.csv').read_text(encoding='utf-8')+'ENDPOINTS_ZERO_CSV_END',flush=True);print('PROJECT='+PROJECT+'\nTASK='+TASK+'\nRC=0',flush=True);return 0
    except Exception as e:
        # Preserve one-time directory and evidence, never rerun automatically.
        print('TECHNICAL_FAILURE='+type(e).__name__,flush=True);traceback.print_exc();print('RC=1',flush=True);return 1
if __name__=='__main__':sys.exit(main())
