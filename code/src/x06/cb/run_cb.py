#!/usr/bin/env python3
"""EXPLORATORY_POST_G3. One-time C-B. Derived tables only, CPU only."""
import sys, os, json, hashlib, time, traceback, zipfile, itertools, re
from pathlib import Path
import numpy as np
import pandas as pd
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path.cwd()/'src/x06/ca_hf1'))
import run_ca as c
import test_ca as ct
LABEL=c.LABEL; PROJECT=c.PROJECT; TASK='X06-C-B'; NA=c.NA
ADD_B='9433daeee1e48168288345d7d6a2f6904128f57224ef6b74f4fcdb12c6377bad'
CA_HASHES={'run_ca.py':'e8508dcebba2c0ca419fcfbac4ddeeed3cd7ac80c2b4ee9efa9443fc49e08bfd','test_ca.py':'24375b038be17ad79459fb319d0514eb2de56b95771d7da3983248c36b6b9a2a','hf1_bootstrap.py':'410fdaef9dc3e16094d9277059ea790fb51cfe332941bba17a83899074eb0197'}
X04_HASHES={'overlap_check.csv':'6168e5bb2cc191252ce37094062070d3b1785378bf4021182df3b54bde9ea9c9','windows_wesad_welch.csv':'5e31c098d8e28addec71b6238964cb2921ca0d130e558e1747f1a56b58b5c4e9','dalia_equivalence.csv':'78aa201735b7d09b45bf313a7cdce85ddb4484dcbbd23a7f3f0dda17f4375812','windows_wesad_cnn.csv':'0305e188f74200dfe45dd233844f5eff33fe9c9adcf190250634ce1b8511790f'}
SEEDS=[20261126,*range(1,21)]; DELTAS=list(range(-4,5)); WIDS=[f'S{i}' for i in range(2,18) if i!=12]
GKEY=['score','endpoint','quantity']; CONTRASTS=['delta_cohort_bridge','delta_cohort_native','delta_device','delta_total_bridge','delta_total_native']
FILES=['grid_81.csv','mc_draws.csv','mc_summary.csv','b1_wesad.csv','decision_flags.csv','config.json']
REPORT='reports/NCHU_5090_A01-X06-C_REPORT.md'; BUNDLE='NCHU_5090_A01_X06_REVIEW_BUNDLE.zip'
need=c.need
class GateFail(RuntimeError):pass

def audit(event,args):
    if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0]));parts={x.lower() for x in p.parts}
        if p.name.lower() in ('hr.csv','ibi.csv') or 'raw' in parts or 'extracted' in parts or p.suffix.lower() in ('.pkl','.pickle'):
            raise PermissionError('RAW_ACCESS_FORBIDDEN')

def guard(root):
    for p in ('outputs/X06_CB',REPORT,BUNDLE):
        q=root/p;need(not q.exists() and not q.is_symlink(),'ONE_TIME_OUTPUT_EXISTS '+p)

def preflight(root):
    need(root.name==PROJECT,'PROJECT_GUARD');guard(root)
    for n,h in CA_HASHES.items():c.check(root/'src/x06/ca_hf1'/n,h)
    need(Path(c.__file__).resolve()==(root/'src/x06/ca_hf1/run_ca.py').resolve() and Path(ct.__file__).resolve()==(root/'src/x06/ca_hf1/test_ca.py').resolve(),'CA_IMPORT_PATH')
    c.check(root/'plan/05_Addendum_C_SOTA_estimator.md',c.ADD);c.check(root/'plan/04_Addendum_B_WESAD.md',ADD_B)
    for h in (c.C1,c.C2):need(sum(c.sha(p)==h for p in (root/'plan').rglob('*.md') if p.is_file() and p.resolve().is_relative_to(root.resolve()))==1,'AMENDMENT_HASH_FAIL')
    st=root/'outputs/X06_STAGE';c.check(st/'G2C_LOCKS.json',c.G2C);g=c.read(st/'G2C_LOCKS.json');need(isinstance(g,dict) and len(g)==85,'G2C_COUNT')
    for n,h in g.items():
        p=root.parent/'Shared_Data/checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv' if n=='../Shared_Data/checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv' else c.safe(root,n);c.check(p,h)
    manifests={};entries={}
    for tag,n in [('X06_STAGE',81),('X06_C',3),('X04_STAGE',4),('T03',10),('T04',14),('T04_HF6',6)]:
        p=root/'outputs'/tag/'SHA256SUMS.txt'
        if tag in c.SUM_LOCKS:c.check(p,c.SUM_LOCKS[tag][1])
        m=c.sums(p);need(len(m)==n,'MANIFEST_COUNT '+tag);c.verify(p.parent,m);manifests[tag]=c.sha(p);entries[tag]=m
    d=entries['X06_STAGE'];need(d['G2C_LOCKS.json']==c.G2C and all(d[n.removeprefix('outputs/X06_STAGE/')]==h for n,h in g.items() if n.startswith('outputs/X06_STAGE/')),'STAGE_G2C_MISMATCH')
    need({p.relative_to(st).as_posix() for p in st.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock')}==set(d),'STAGE_FILESET')
    need(set(entries['X06_C'])=={'config.json','regression_gate.json','endpoints_zero.csv'},'CA_FILESET');need(entries['X04_STAGE']==X04_HASHES,'X04_STAGE_LOCK')
    for n,h in c.SOURCE_HASHES.items():c.check(root/n,h)
    ca=c.read(root/'outputs/X06_C/config.json');ds,dt=c.draws_for()
    need(ca['analysis_class']==LABEL and ca['task']=='X06-C-A-HF1' and ca['B']==c.B and ca['seed']==c.SEED and ca['tau']==c.TAUS and ca['source_ids']==c.SIDS and ca['target_ids']==c.TIDS and ca['rank_target']==.8,'CA_CONFIG_MISMATCH')
    need(ca['draw_sha256']=={'source':hashlib.sha256(ds.tobytes()).hexdigest(),'target':hashlib.sha256(dt.tobytes()).hexdigest()},'CA_DRAW_MISMATCH')
    need(ca['runner_sha256']==CA_HASHES['run_ca.py'] and ca['hf1_wrapper_sha256']==CA_HASHES['hf1_bootstrap.py'],'CA_SOURCE_PROVENANCE')
    need(c.read(root/'outputs/X06_C/regression_gate.json')['gate_pass'] is True,'CA_REGRESSION_LOCK')
    rights=c.read(root.parent/'Shared_Data/WESAD_X03_RIGHTS_CLEARANCE.json');need(rights['approved_by']=='Tuan' and rights['version']=='ICMI2018' and rights['derived_table_redistribution_permitted'] is False and rights['download_without_acceptance'] is True,'WESAD_RIGHTS_LOCK')
    print(LABEL+' PREFLIGHT_PASS G2C=85/85 STAGE=81/81 CA=3/3 X04_STAGE=4/4 T03=10/10 T04=14/14 T04_HF6=6/6',flush=True)
    return manifests,ds,dt

def scores_model(root,engine):
    st=root/'outputs/X06_STAGE';m=c.read(st/'models_belief.json');t=c.read(st/'thresholds_belief.json');need({k:t[k]['tau'] for k in c.TAUS}==c.TAUS and all(m[k]['tau']==c.TAUS[k] for k in c.TAUS),'TAU_LOCK');return c.restore_model(m['BELIEF_COMBINED'])
def source_join(root,s):
    st=root/'outputs/X06_STAGE';scores=c.read_csv(st/'belief_oof_scores.csv',c.SK+['score_BELIEF_COMBINED','score_BELIEF_ENTROPY']);base=c.join(s,scores,c.SK)
    return base,{name:c.join(base,c.read_csv(st/f,c.SK+['HR_BELIEF','ENTROPY']),c.SK) for name,f in [('S_NATIVE','dalia_belief_oof.csv'),('S_BRIDGE','inference/dalia_belief_bridge.csv')]}
def source_arg(d,score,ds,native=False,idx='t_start_s',ids=None):
    hr=c.num(d,'HR_BELIEF');miss=~np.isfinite(hr);valid=c.flag(d,'ecg_valid');sc=c.num(d,'score_BELIEF_COMBINED') if score=='BELIEF_COMBINED' else c.num(d,'score_BELIEF_ENTROPY') if native else -c.num(d,'ENTROPY')
    return c.data(d,c.num(d,idx),valid,np.abs(hr-c.num(d,'HR_ECG')),miss,sc,c.SIDS if ids is None else ids,ds,c.TAUS[score])
def target_join(root,engine,a,b,params):
    gt=c.read_csv(root/'outputs/X06_STAGE/inference/galaxy_belief.csv',c.TK+['HR_BELIEF','ENTROPY']);c.unique(gt,c.TK);need(len(gt)==len(a)+len(b) and set(gt.device)=={'e4','galaxy'},'TARGET_GRID')
    out={}
    for name,d in [('T_E4',a),('T_GW5',b)]:
        d=c.join(d,gt[gt.device==d.device.iloc[0]],c.TK);hr=c.num(d,'HR_BELIEF');x=np.column_stack([c.num(d,f) for f in c.FEATURES]);need(not np.isinf(x).any(),'FEATURE_INFINITY');out[name]=(d,hr,~np.isfinite(hr)|~c.flag(d,'device_present'),{'BELIEF_COMBINED':engine[0].score_model(params,x),'BELIEF_ENTROPY':-c.num(d,'ENTROPY')})
    return out

def shift_map(d):
    rows=[json.loads(x) for x in d.ecg_shift_results_json];need(all(set(r)==set(map(str,DELTAS)) for r in rows),'SHIFT_GRID')
    out={}
    for delta in DELTAS:
        q=[r[str(delta)] for r in rows];need(all(isinstance(x[0],bool) for x in q),'SHIFT_VALID_SCHEMA');v=np.array([x[0] for x in q]);h=np.array([float(x[1]) if x[1] is not None else np.nan for x in q]);need(np.isfinite(h[v]).all(),'SHIFT_REF_INVALID');out[delta]=(v,h)
    return out

def prepare(root,engine,ds,dt):
    s,a,b,_,_,_=c.inputs(root);base,src=source_join(root,s);params=scores_model(root,engine);tgt=target_join(root,engine,a,b,params);idx=c.num(a,'t_start_utc_ms')
    source={k:{name:c.point(engine,source_arg(d,k,ds,name=='S_NATIVE')) for name,d in src.items()} for k in c.TAUS}
    return base,src,params,tgt,idx,source,shift_map(a),shift_map(b)

def grid_point(engine,source,tgt,idx,sh_a,sh_b,dt,de,dg):
    va,ha=sh_a[de];vb,hb=sh_b[dg];paired=va&vb;rows=[]
    for k,tau in c.TAUS.items():
        res=dict(source[k])
        for name,h in [('T_E4',ha),('T_GW5',hb)]:
            d,hr,miss,sc=tgt[name];res[name]=c.point(engine,c.data(d,idx,paired,np.abs(hr-h),miss,sc[k],c.TIDS,dt,tau))
        rows.extend(dict(r,delta_e4_s=de,delta_gw5_s=dg) for r in c.output_rows(res,k))
    return pd.DataFrame(rows)

def gate_zero(z,ref):
    c.unique(z,GKEY);c.unique(ref,GKEY);need(len(z)==len(ref)==36,'ZERO_GATE_ROWS');need(set(z[GKEY].itertuples(index=False,name=None))==set(ref[GKEY].itertuples(index=False,name=None)),'ZERO_GATE_KEYS')
    a=z.sort_values(GKEY).reset_index(drop=True);b=ref.sort_values(GKEY).reset_index(drop=True);diff={}
    for col in ('value','ci_low','ci_high'):
        x=c.num(a,col);y=c.num(b,col);ok=not np.isinf(x).any() and not np.isinf(y).any() and np.array_equal(np.isnan(x),np.isnan(y));diff[col]=float(np.max(np.abs(x[np.isfinite(x)]-y[np.isfinite(y)]),initial=0)) if ok else None
    ok=all(v is not None and v<=1e-9 for v in diff.values()) and a.status.tolist()==b.status.tolist() and a.unit.tolist()==b.unit.tolist() and a.analysis_class.eq(LABEL).all() and b.analysis_class.eq(LABEL).all()
    return ok,diff

def mc_point_rows(source_result,targets,score,seed):
    rows=[]
    for e,f,u in [('E1',100,'pp'),('E2',1,'bpm')]:
        x=source_result[e]*f;left=targets[(score,e,'T_E4')];right=targets[(score,e,'T_GW5')]
        for q,v in [('S_BRIDGE',x),('delta_cohort_bridge',left-x),('delta_total_bridge',right-x)]:
            rows.append(dict(analysis_class=LABEL,seed=seed,score=score,endpoint=e,quantity=q,value=v,unit=u,status='OK' if np.isfinite(v) else NA))
    return rows

def sign_of(x):
    x=np.asarray(x,float);return 1 if len(x) and np.isfinite(x).all() and (x>0).all() else -1 if len(x) and np.isfinite(x).all() and (x<0).all() else 0

def mc_summary(d):
    rows=[]
    for (k,e,q),g in d.groupby(GKEY,sort=False):
        need(len(g)==21 and set(g.seed)==set(SEEDS),'MC_SEED_GROUP');v=c.num(g,'value');sg=sign_of(v);ok=np.isfinite(v).all();rows.append(dict(analysis_class=LABEL,score=k,endpoint=e,quantity=q,draws=21,finite_draws=int(np.isfinite(v).sum()),minimum=float(v.min()) if ok else np.nan,maximum=float(v.max()) if ok else np.nan,sign_consistency='YES' if sg else 'NO',sign=sg,unit=g.unit.iloc[0]))
    return pd.DataFrame(rows)

def mc_run(root,engine,base,source,zero,ds):
    st=root/'outputs/X06_STAGE';m=c.read_csv(st/'inference/dalia_belief_bridge_mc.csv',['seed']+c.SK+['HR_BELIEF','ENTROPY']);c.unique(m,['seed']+c.SK);need(len(m)==20*len(base) and set(m.seed)==set(range(1,21)),'MC_TABLE_GRID')
    targets={(r.score,r.endpoint,r.quantity):float(r.value) for r in zero.itertuples() if r.quantity in ('T_E4','T_GW5')};rows=[]
    for seed in SEEDS:
        if seed==SEEDS[0]:
            for k in c.TAUS:rows.extend(mc_point_rows(source[k]['S_BRIDGE'],targets,k,seed))
        else:
            d=c.join(base,m[m.seed==seed].drop(columns='seed'),c.SK)
            for k in c.TAUS:
                p=c.point(engine,source_arg(d,k,ds[:0]),with_boot=False);rows.extend(mc_point_rows(p,targets,k,seed))
        print('MC_DRAW_COMPLETE='+str(seed),flush=True)
    d=pd.DataFrame(rows);need(len(d)==252,'MC_ROWS');p=d[d.seed==SEEDS[0]].merge(zero[GKEY+['value']],on=GKEY,validate='one_to_one',suffixes=('_mc','_zero'));need(len(p)==12 and np.allclose(p.value_mc,p.value_zero,rtol=0,atol=1e-9,equal_nan=True),'PRIMARY_MC_ZERO_MISMATCH');return d,mc_summary(d)

def b1_contrast(a,b,k,e,sens):
    f=100 if e=='E1' else 1;u='pp' if e=='E1' else 'bpm';val=(b[e]-a[e])*f;lo,hi=c.percentile((b[e+'_boot']-a[e+'_boot'])*f);status='OK' if np.isfinite([val,lo,hi]).all() else NA
    zm=int((a['zero_mass_mask']|b['zero_mass_mask']).sum()) if e=='E2' and a['zero_mass_mask'] is not None and b['zero_mass_mask'] is not None else np.nan
    return dict(analysis_class=LABEL,score=k,endpoint=e,sensitivity=sens,quantity='B1',value=val,ci_low=lo,ci_high=hi,unit=u,rank_coverage=np.nan,n_windows=np.nan,n_subjects=np.nan,status=status,reason='NONE' if status=='OK' else ';'.join([a['reason'],b['reason']]) if not np.isfinite(val) else 'NONFINITE_BOOTSTRAP',zero_mass_draws=zm)
def base_row(r,k,e,sens,q):
    f=100 if e=='E1' else 1;v=r[e]*f;lo,hi=c.percentile(r[e+'_boot']*f);status='OK' if np.isfinite([v,lo,hi]).all() else NA
    return dict(analysis_class=LABEL,score=k,endpoint=e,sensitivity=sens,quantity=q,value=v,ci_low=lo,ci_high=hi,unit='pp' if e=='E1' else 'bpm',rank_coverage=r['rank_coverage'],n_windows=r['n_valid'] if e=='E1' else r['n_selected'] if np.isfinite(v) else np.nan,n_subjects=r['n_valid_subjects'] if e=='E1' else r['n_selected_subjects'] if np.isfinite(v) else np.nan,status=status,reason='NONE' if status=='OK' else r['reason'] if r['reason']!='NONE' else 'NONFINITE_BOOTSTRAP_OR_POINT',zero_mass_draws=int(r['zero_mass_mask'].sum()) if e=='E2' and r['zero_mass_mask'] is not None else np.nan)
def numeric_ids(d):return sorted(set(d.subject[c.flag(d,'ecg_valid')]),key=lambda x:(x.rstrip('0123456789'),int(re.search(r'\d+$',x).group())))
def b1_run(root,engine,src,params):
    # X04 uses valid-subject IDs sorted numerically, and window_i tie-breaks for both arms.
    s_extra=c.read_csv(root/'outputs/T03/windows_dalia.csv',c.SK+['activity','steady']);s=c.join(src['S_NATIVE'],s_extra,c.SK);s=s[s.activity.isin([1,5,8])].copy();need(set(s.activity)=={1,5,8},'STATIONARY_CODES')
    w=c.read_csv(root/'outputs/X04_STAGE/windows_wesad_welch.csv',c.SK+['label','steady','ecg_valid','HR_ECG']+c.FEATURES);need(len(w)==22178 and set(w.subject)==set(WIDS) and set(w.label)<={1,2,3,4},'WESAD_GRID');w=c.join(w,c.read_csv(root/'outputs/X06_STAGE/inference/wesad_belief.csv',c.SK+['HR_BELIEF','ENTROPY']),c.SK)
    x=np.column_stack([c.num(w,f) for f in c.FEATURES]);need(not np.isinf(x).any(),'WESAD_FEATURE_INFINITY');w['score_BELIEF_COMBINED']=engine[0].score_model(params,x);w['score_BELIEF_ENTROPY']=-c.num(w,'ENTROPY')
    need(int(pd.Series(c.flag(w,'ecg_valid'),index=w.index).groupby(w.subject).mean().ge(.5).sum())>=12,'WESAD_VALIDITY_GATE')
    return b1_tables(engine,s,w)

def b1_tables(engine,s,w):
    rows=[];meta={}
    for sens in ('MAIN','STEADY'):
        a=s if sens=='MAIN' else s[c.flag(s,'steady')];b=w if sens=='MAIN' else w[c.flag(w,'steady')];ia=numeric_ids(a);ib=numeric_ids(b);need(ia and ib,'B1_EMPTY_SUBJECTS')
        # Subjects with zero valid denominator contribute no rows/weights, exactly as X04.
        a=a[a.subject.isin(ia)];b=b[b.subject.isin(ib)];sa,sb,_=np.random.SeedSequence(20261125).spawn(3);da=np.random.default_rng(sa).integers(0,len(ia),(c.B,len(ia)));db=np.random.default_rng(sb).integers(0,len(ib),(c.B,len(ib)))
        meta[sens]={'n_source_ids':len(ia),'n_target_ids':len(ib),'source_draw_sha256':hashlib.sha256(da.tobytes()).hexdigest(),'target_draw_sha256':hashlib.sha256(db.tobytes()).hexdigest()}
        for k in c.TAUS:
            ra=c.point(engine,source_arg(a,k,da,True,'window_i',ia));rb=c.point(engine,source_arg(b,k,db,True,'window_i',ib))
            for e in ('E1','E2'):rows.extend([base_row(ra,k,e,sens,'S_STAT'),base_row(rb,k,e,sens,'T_WESAD'),b1_contrast(ra,rb,k,e,sens)])
    return pd.DataFrame(rows),meta

def grid_flags(g,e):
    need(len(g)==81 and len(set(zip(g.delta_e4_s,g.delta_gw5_s)))==81,'FLAG_GRID');x=c.num(g,'value');lo=c.num(g,'ci_low');hi=c.num(g,'ci_high');sg=sign_of(x);ev=bool(sg and np.isfinite(lo).all() and np.isfinite(hi).all() and ((lo>0).all() if sg==1 else (hi<0).all()));pr=ev and bool((np.abs(x)>=(10 if e=='E1' else 2)).all());return ev,pr,sg

def final_flags(br,na,mc_sign):
    be,bp,bs=br;ne,npr,ns=na
    if not be and not ne:return False,False,0,'NO_EVIDENCE'
    if not(be and ne and bs==ns):return False,False,0,'PREPROCESSING_DEPENDENT'
    if mc_sign!=bs:return False,False,0,'MC_UNSTABLE'
    return True,bool(bp and npr),bs,'NONE'

def flag_row(k,e,q,stage,ev,pr,sg,reason):
    a,b=('YES' if ev else 'NO'),('YES' if pr else 'NO')
    return dict(analysis_class=LABEL,score=k,endpoint=e,contrast=q,stage=stage,EVIDENCE=a,PRACTICAL=b,FINAL_EVIDENCE=a if stage=='FINAL' else NA,FINAL_PRACTICAL=b if stage=='FINAL' else NA,sign=sg,reason=reason)
def all_flags(grid,mc,b1):
    rows=[]
    for k in c.TAUS:
        for e in ('E1','E2'):
            results={}
            for q in CONTRASTS:
                g=grid[(grid.score==k)&(grid.endpoint==e)&(grid.quantity==q)];r=grid_flags(g,e);results[q]=r;rows.append(flag_row(k,e,q,'GRID',*r,'NONE' if r[0] else 'NO_EVIDENCE'))
            for q in ('delta_cohort','delta_total'):
                m=mc[(mc.score==k)&(mc.endpoint==e)&(mc.quantity==q+'_bridge')];need(len(m)==1,'MC_FLAG_ROW');r=final_flags(results[q+'_bridge'],results[q+'_native'],int(m.iloc[0]['sign']));rows.append(flag_row(k,e,q,'FINAL',*r))
            g=b1[(b1.score==k)&(b1.endpoint==e)&(b1.quantity=='B1')];need(len(g)==2 and set(g.sensitivity)=={'MAIN','STEADY'},'B1_FLAG_ROWS');x=c.num(g,'value');lo=c.num(g,'ci_low');hi=c.num(g,'ci_high')
            # Exact Addendum B §5 / X04-C flags: each MAIN/STEADY CI excludes zero;
            # unlike the C-grid rule, no extra common-sign veto is specified there.
            ev=bool(np.isfinite([x,lo,hi]).all() and ((lo>0)|(hi<0)).all());pr=ev and bool((np.abs(x)>=(10 if e=='E1' else 2)).all());rows.append(flag_row(k,e,'B1','MAIN_STEADY',ev,pr,sign_of(x),'NONE' if ev else 'NO_EVIDENCE'))
    return pd.DataFrame(rows)

def verify_again(root,manifests):
    for tag,h in manifests.items():
        p=root/'outputs'/tag/'SHA256SUMS.txt';c.check(p,h);c.verify(p.parent,c.sums(p))
    for n,h in c.SOURCE_HASHES.items():c.check(root/n,h)
    for n,h in CA_HASHES.items():c.check(root/'src/x06/ca_hf1'/n,h)

def csv_write(p,d):d.to_csv(p,index=False,na_rep=NA,float_format='%.17g',lineterminator='\n')
def md_table(d):
    cols=list(d.columns);fmt=lambda v: NA if pd.isna(v) else format(v,'.17g') if isinstance(v,(float,np.floating)) else str(v).replace('|','\\|').replace('\n',' ')
    return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in r)+' |' for r in d.itertuples(index=False,name=None))+'\n'
def deviations(root):
    out=[]
    for code in ('OPS-10','OPS-11','OPS-12','OPS-13'):
        # Quote only lines from the SHA-verified addenda. No invented deviation text.
        hits=[]
        for p in sorted((root/'plan').rglob('*.md')):
            if p.is_file() and c.sha(p) in (c.ADD,c.C1,c.C2):
                hits.extend(line.strip() for line in p.read_text(encoding='utf-8-sig').splitlines() if re.search(r'\b'+code+r'\b',line))
        out.append((code,'; '.join(dict.fromkeys(hits)) or 'Listed per Director order; exact wording not found on a tagged line of the frozen addenda.'))
    return out

def bundle(root,out,report):
    # Explicit allowlist: only aggregate tables, manifests, report and source code.
    items={f'aggregates/X06_CB/{n}':out/n for n in FILES+['SHA256SUMS.txt']};items['reports/'+report.name]=report
    for n in ('endpoints_zero.csv','config.json','regression_gate.json','SHA256SUMS.txt'):items['aggregates/X06_C/'+n]=root/'outputs/X06_C'/n
    for n in CA_HASHES:items['code/ca_hf1/'+n]=root/'src/x06/ca_hf1'/n
    for n in ('run_cb.py','test_cb.py'):items['code/cb/'+n]=Path(__file__).with_name(n)
    for n in c.SOURCE_HASHES:items['code/frozen/'+n]=root/n
    for n,p in items.items():need(p.is_file() and p.suffix in ('.csv','.json','.txt','.md','.py'),'BUNDLE_ALLOWLIST')
    # No original window table or per-subject WESAD output is included.
    dest=root/BUNDLE
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n,p in sorted(items.items()):z.write(p,n)
        z.writestr('BUNDLE_SHA256SUMS.txt',''.join(f'{c.sha(p)}  {n}\n' for n,p in sorted(items.items())))
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None and set(z.namelist())==set(items)|{'BUNDLE_SHA256SUMS.txt'},'BUNDLE_VERIFY');need(all(hashlib.sha256(z.read(n)).hexdigest()==c.sha(p) for n,p in items.items()),'BUNDLE_HASH')
    return c.sha(dest)

def main():
    root=Path.cwd();out=root/'outputs/X06_CB';start=time.monotonic();sys.addaudithook(audit);print('PROJECT='+PROJECT+'\nTASK='+TASK+'\nANALYSIS_CLASS='+LABEL,flush=True)
    try:
        manifests,ds,dt=preflight(root);engine=c.load_engine(root);ct.test_idmap_runtime(engine[2])
    except Exception as ex:print('PREFLIGHT_STOP='+type(ex).__name__+' '+str(ex)+'\nRC=41',flush=True);return 41
    try:out.mkdir(exist_ok=False)
    except FileExistsError:print('ONE_TIME_OUTPUT_EXISTS\nRC=41');return 41
    try:
        base,src,params,tgt,idx,source,sa,sb=prepare(root,engine,ds,dt);zero=grid_point(engine,source,tgt,idx,sa,sb,dt,0,0);ref=pd.read_csv(root/'outputs/X06_C/endpoints_zero.csv',na_values=[NA],float_precision='round_trip');ok,diff=gate_zero(zero,ref);print('GRID_ZERO_MAXDIFF='+json.dumps(diff)+'\nGRID_ZERO_GATE='+('PASS' if ok else 'FAIL'),flush=True)
        if not ok:print('RC=44');return 44
        grids=[]
        for de,dg in itertools.product(DELTAS,repeat=2):
            grids.append(zero if (de,dg)==(0,0) else grid_point(engine,source,tgt,idx,sa,sb,dt,de,dg));print(f'GRID_POINT_COMPLETE={de},{dg}',flush=True)
        grid=pd.concat(grids,ignore_index=True);need(len(grid)==2916 and not grid.duplicated(['delta_e4_s','delta_gw5_s']+GKEY).any(),'GRID_ROWS')
        mc,ms=mc_run(root,engine,base,source,zero,ds);b1,bmeta=b1_run(root,engine,src,params);need(len(ms)==12 and len(b1)==24,'SUMMARY_ROWS');flags=all_flags(grid,ms,b1);need(len(flags)==32,'FLAG_ROWS')
        verify_again(root,manifests)
        import scipy,sklearn
        config=dict(analysis_class=LABEL,project=PROJECT,task=TASK,grid_zero_gate='PASS',grid_zero_maxdiff=diff,grid_zero_tolerance=1e-9,grid_points=81,B=c.B,seed=c.SEED,source_ids=c.SIDS,target_ids=c.TIDS,tau=c.TAUS,rank_target=.8,mc_seeds=SEEDS,b1_seed=20261125,b1_streams=[0,1],b1_meta=bmeta,manifest_sha256=manifests,addenda=[c.ADD,c.C1,c.C2,ADD_B],ca_source_hashes=CA_HASHES,source_hashes=c.SOURCE_HASHES,g2c_sha256=c.G2C,versions={'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},flag_reason_priority='both grid evidence absent: NO_EVIDENCE; discordant grid evidence or signs: PREPROCESSING_DEPENDENT; otherwise discordant MC sign: MC_UNSTABLE',b1_flag_rule='Exact X04-C MAIN + STEADY rule; CI excludes zero in each; practical if both point magnitudes meet threshold',runtime_seconds=time.monotonic()-start,runner_sha256=c.sha(Path(__file__)))
        for n,d in [('grid_81.csv',grid),('mc_draws.csv',mc),('mc_summary.csv',ms),('b1_wesad.csv',b1),('decision_flags.csv',flags)]:csv_write(out/n,d)
        c.write_json(out/'config.json',config);(out/'SHA256SUMS.txt').write_text(''.join(f'{c.sha(out/n)}  {n}\n' for n in FILES),encoding='utf-8');c.verify(out,c.sums(out/'SHA256SUMS.txt'))
        report=root/REPORT;dev=pd.DataFrame(deviations(root)+[('HF1 wrapper','Frozen HF6 idmap called separately on positive-mass and zero-mass draws; original order restored; no draws removed.')],columns=['deviation','record']);text='# X06-C | EXPLORATORY_POST_G3\n\n## Grid-zero gate\n\n'+md_table(pd.DataFrame([dict(gate='PASS',**diff)]))+'\n## Grid zero (C-A)\n\n'+md_table(zero)+'\n## 81-point grid\n\nSee grid_81.csv (all points).\n\n## MC summary (21 draws)\n\n'+md_table(ms)+'\n## WESAD B1 (MAIN + STEADY)\n\n'+md_table(b1)+'\n## Decision flags\n\n'+md_table(flags)+'\n## Deviations\n\n'+md_table(dev)+'\nWESAD reference: Schmidt et al., ICMI 2018, DOI: 10.1145/3242969.3242985.\n\nDIRECTOR HANDOFF (PROJECT=NCHU_5090_A01, TASK=X06-C-B)\n'
        with report.open('x',encoding='utf-8',newline='\n') as f:f.write(text)
        bh=bundle(root,out,report);verify_again(root,manifests)
        for tag,n in [('DECISION_FLAGS','decision_flags.csv'),('MC_SUMMARY','mc_summary.csv'),('B1_WESAD','b1_wesad.csv')]:print(tag+'_CSV_BEGIN\n'+(out/n).read_text(encoding='utf-8')+tag+'_CSV_END',flush=True)
        print('BUNDLE_SHA='+bh+'\nPROJECT='+PROJECT+'\nTASK='+TASK+'\nRC=0',flush=True);return 0
    except Exception:
        print('TECHNICAL_FAILURE; ONE_TIME_DIRECTORY_PRESERVED',flush=True);traceback.print_exc();print('RC=1',flush=True);return 1
if __name__=='__main__':sys.exit(main())
