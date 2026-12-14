"""Locked Addendum O exploratory checks. No target fitting except O5/O6 diagnostics.
check is synthetic/read-only; run writes only aggregate H08_O tables and its log.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import contextlib, gc, hashlib, importlib.util, json, re, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy import io
from scipy.special import expit
import sklearn
import threadpoolctl
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

PROJ = Path(__file__).resolve().parents[2]
OUT = PROJ/'outputs/H08_O'
PLAN = PROJ/'plan/18_Addendum_O_round4.md'
PLAN_SHA = '96e64b20c5b048e7ace24cb99e4b40f295518f585ce1e3b0f7af0b6d2424c828'
AMENDMENT = PROJ/'plan/18a_Addendum_O_amend1.md'
AMENDMENT_SHA = '37c5355bfa5127a346e85f96b98dca7e973fed9c088f920866c7ad833c5a63fc'
G4_REFERENCE = PROJ/'outputs/H02/A/corr/X01_HF1/X2_calibration.csv'
G4_REFERENCE_SHA = 'ff5efa6a8cba1ad5fc8b5ea9baf2ad1aa7e86b65e23bee09e5413acc3ddde598'
B, SEED, SPLIT_SEED = 2000, 20261221, 20261222
SPECS = tuple(('WELCH', s) for s in ('COMBINED','PPG_SQI','NO_SC','NO_SE'))
SHIFTS = np.arange(-10, 11, 2)
FLOOR_CUT = .01272683
NA = 'NOT_AVAILABLE'
REF = {
 'outputs/H05/k3_retrained_without_feature.csv':'e15336127a32e24e337c61be017adbde230e1048a639c11ea2ffa74155584236',
 'outputs/H06_L2/l2_forecast.csv':'f706377962637115e47a91a70047baa9cfdb31e8e258d1b762e7e5c52036f5e6',
 'outputs/H07_N/N1/n1_forecast.csv':'dd626bf6411edc5eb9c4f4a4bf6ca95c9a76a298df053a8e991f3a957ae0b288',
 'outputs/H07_N/N1/n2_strata.csv':'207725b88eea619f029a0858d3c58fd91bd3428b03dc95fabbd80e00fdf03ae8',
 'src/h07_n/run_n.py':'bb3ed887c9cfccb0e25224466c975efea430fbd145885d8fac4fcde28bb12e9a',
}
DECISIONS = '''# H08-O1 implementation decisions
- All O analyses are exploratory. No previous output or model is modified. O2 is not run.
- G3 requires the green wrist forecast and ECG-observed E1 before G4. Reproduce the N1 green pipeline first, verify the forecast before ECG, then reuse in-memory green window features and ECG HR for the post-gate analyses. Raw signals are released after each file. The old N1 forecast lock is checked by its original reader; H08 is not a new blinded experiment.
- Use frozen full-precision K3 tau and source OOF scores; target refits prohibited. E1 is participant-mean coverage on ECG-valid scheduled windows, E2 is the project rank-at-80% participant-weighted P90 error. Unreachable rank or undefined bootstrap estimates are NOT_AVAILABLE; report defined counts. Percent, pp, bpm and g are explicit in column names or metadata.
- Bootstrap seed 20261221: H03 source and paired Galaxy draws; independent WESAD and WildPPG streams derived from SeedSequence(20261221). L2/N1 bootstrap recalculates source cuts, not tau; all score/placement comparisons share draws. E2 uses fixed point-estimate rank groups as H04/N1. No model refit inside bootstrap.
- O3 replaces only the GW5 motion vector with the paired E4 vector, including missing/finite eligibility. GW5 score/readiness/ECG and participant denominators stay unchanged.
- O4a positive shift means ECG window starts later than green PPG; since stride is 2 s and shifts are multiples of 2 s, indexing the original ECG window HR/validity series at i+s/2 exactly recomputes the shifted whole-window result (exclude out-of-record windows). Compare within original stratum 1, baseline ECG-valid and shifted ECG-valid, finite green Welch HR; first/last thirds by green window midpoint relative to recording duration. Best shift minimizes median absolute difference; ties prefer smallest absolute shift then smaller signed shift. No lag correction applied to any E1/E2. Report full/third distributions and counts, no participant rows. Drift = last minus first best shift; report abs(drift)>=4 and union with full best nonzero.
- O4b verifies green stratum-1 E1/E2 against the locked N2 table (1e-6); green comparator and IR/red use the same N1 extraction, ACC units, model, tau, primary polarity, zero offset ECG, and original green motion stratum 1. O4c no annotation comparison possible per N0; report pooled and participant-weighted extreme HR shares (strict <40 or >180) and distribution of participant median ECG HR in stratum 1.
- O4d participant-weighted inverse empirical CDF via H05.wquant over finite A_RMS; strict below literal 0.01272683 g as stated in O4d. E4 file resolution 1/64 g; other resolutions not reported. O4a/b/c use full-precision K=5 cut, upper-inclusive as L2. Distribution/quantiles specified by O4a/c/d are descriptive; additional bootstrap CIs for O4b endpoints and O4c/d shares.
- O5 logit of bad probability (clip score to [1e-6,1-1e-6] as H03); unpenalized logistic MLE, equal total weight per participant, finite HR error and score, ECG-valid and ready. Non-identifiable fits are undefined and counted. Point estimate and percentile person-bootstrap CI for intercept and slope; paired Galaxy draws.
- O6 H05 candidate quantiles computed on each calibration split only; H05 risk_matrix NaN (no retained windows) is zero under the locked loss definition, with finite errors required. Reverse cumulative maximum enforces the rule for ALL higher candidates, no artificial reject-all candidate added. Use H05 k4_splits restricted to k=12, seed 20261222; same splits across devices. Evaluation risk is mean of 11 participant losses including zeros; E1 is mean coverage on ECG-valid windows. Report no-threshold count and both exceedance shares over all 500, empirical percentiles over threshold-defined splits (not confidence intervals).
- Exploratory O1 candidate criterion compares absolute forecast error against the locked COMBINED result on both GW5 and WildPPG; O4 rewrite trigger is the union count >4 participants or alternative-channel stratum-1 E2 <15 bpm. Both are flags for Director, not manuscript edits.
- H08 output created only after all gates and calculations succeed; progress and aggregate headline rows logged. Gate failure stops immediately. No Galaxy HR.csv or IBI.csv read. No participant-level output; input filenames and hashes are provenance only.
- R1 amendment: run_o.py R1 changed lines 24-27, 53, 375, 399-418, 456-458. G4 alone now checks the hash-locked X2_calibration.csv full-precision WELCH slopes for S, T_E4 and T_GW5 against converged O5, tolerance 0.005 inclusive. The unique dataset column containing these exact identifiers is required because its header is not specified; duplicate rows or ambiguous columns stop execution. Both amendment files and the reference CSV are added to input provenance. No other gate, analysis, solver, seed, use rule or output schema changes.
'''

def need(ok, msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()

def verify(p, expected):
    need(p.is_file() and not p.is_symlink() and sha(p)==expected, 'HASH_OR_MISSING:'+str(p))

def mod(name, path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def modules():
    n=mod('o_n',PROJ/'src/h07_n/run_n.py')
    h03,h05,l2,lock=n.modules()  # verifies original code hashes
    h03.BOOT_SEED=SEED; h03.B=B
    h05.SPLIT_SEED=SPLIT_SEED; h05.KS4=(12,); h05.N_SPLIT=500
    l2.KS=(5,); l2.SPECS=SPECS; l2.B=B
    child=np.random.SeedSequence(SEED).spawn(2)
    l2.WSEED=int(child[0].generate_state(1)[0])
    n.KS=(5,)
    return h03,h05,l2,n,lock,child[1]

def ci(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    return (*np.quantile(x,[.025,.975]),len(x)) if len(x) else (np.nan,np.nan,0)

def pct(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    return (*np.quantile(x,[0,.25,.5,.75,1]),len(x)) if len(x) else (np.nan,)*5+(0,)

def distribution(scope,metric,x):
    return dict(scope=scope,metric=metric,**dict(zip(('min','q25','median','q75','max','n_defined'),pct(x))))

def row_one(d, **keys):
    for k,v in keys.items(): d=d[d[k]==v]
    need(len(d)==1,'REFERENCE_ROW:'+str(keys)); return d.iloc[0]

def close(a,b,tol):
    need(np.isfinite(a) and np.isfinite(b) and abs(a-b)<=tol, f'GAP got={a} expected={b} tol={tol}')

def gate(results, key, f):
    try: detail=f()
    except (Exception,SystemExit) as e:
        print(f'GATE_{key}=FAIL {e}',flush=True); raise
    results[key]=dict(status='PASS',detail=detail)
    print(f'GATE_{key}=PASS {detail}',flush=True)

def scorekey(spec): return 'WELCH' if spec[1]=='COMBINED' else spec[1]

def share(a, hit, base):
    out=[]
    for p in a['ids']:
        m=(a['sub']==p)&base; out.append(float(hit[m].mean()) if m.any() else np.nan)
    return np.asarray(out)

def accepts(a,taus):
    return {sp:a[scorekey(sp)]['ready']&np.isfinite(a[scorekey(sp)]['score'])&(a[scorekey(sp)]['score']>=taus[sp]) for sp in taus}

def cuts5(h05,l2,s):
    m=s['valid']&np.isfinite(s['motion']); return l2.get_cuts(h05,s['motion'][m],s['sub'][m],s['ids'],[.2,.4,.6,.8])

def add_variants(h03,a,fits,source=False):
    for name,fit in fits.items():
        oof,tau,model,cols,*_=fit
        sc=oof if source else h03.alg.score_model(model,a['X'][:,cols])
        ready=a['WELCH']['ready']; err=a['WELCH']['err']
        a[name]=dict(score=np.where(ready,sc,np.nan),ready=ready,err=err)

def attach_wesad(h03,l2,t):
    w=h03.read(l2.WESAD/'windows_wesad_welch.csv'); a=t['WESAD']
    need(np.array_equal(a['sub'],w.subject.to_numpy(str)),'WESAD_ROW_ORDER')
    a['idx']=h03.num(w.window_i); a['X']=np.column_stack([h03.num(w[f]) for f in h03.FEATS]); a['WELCH']['err']=h03.num(w.err_bpm)
    need(np.array_equal(a['motion'],a['X'][:,h03.FEATS.index('A_RMS')],equal_nan=True),'WESAD_MOTION_ORDER')

def point_groups(l2,a,taus): return l2.make_groups(a,accepts(a,{sp:taus[sp] for sp in l2.SPECS}),source=True)

def point_forecast(l2,sg,a,cuts):
    c=l2.mean_defined(l2.source_coverage(sg,cuts)); return 100*l2.predict(c,l2.target_weights(l2.make_groups(a),cuts)).mean(axis=0)

def obs_matrix(h03,a,taus):
    cols=[h03.e1_vector(a,scorekey(sp),a[scorekey(sp)]['score'],taus[sp])[0] for sp in SPECS]
    v=np.column_stack(cols); need(np.isfinite(v).all(),'E1_UNDEFINED_PARTICIPANT'); return v

def endpoints(h03,n,a,key,tau,draws,mask=None):
    base=a['valid'].copy(); base=base if mask is None else base&mask
    z=a[key]; hit=z['ready']&np.isfinite(z['score'])&(z['score']>=tau)
    v=100*share(a,hit,base); e1=float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
    with np.errstate(invalid='ignore'):
        sampled=v[draws]; counts=np.isfinite(sampled).sum(1); boot=np.divide(np.nansum(sampled,1),counts,out=np.full(len(draws),np.nan),where=counts>0)
    lo,hi,nb=ci(boot)
    groups,rankcov,ret=n.rank_groups(h03,a,key,mask); e2=n.p90(h03,groups)
    eboot=n.P90Bootstrap(groups).many(draws) if any(len(g) for g in groups) else np.full(len(draws),np.nan)
    el,eh,en=ci(eboot)
    return dict(E1=e1,E1_ci_low=lo,E1_ci_high=hi,E1_n_draws=nb,E2=e2,E2_ci_low=el,E2_ci_high=eh,E2_n_draws=en,
                E2_rank_coverage_percent=rankcov,E2_retained_windows=ret,n_E1_participants=int(np.isfinite(v).sum()))

def conformal_rule(loss,cand):
    cand=np.asarray(cand,float); r=np.asarray(loss,float); k=len(r)
    need(r.ndim==2 and k>0 and r.shape[1]==len(cand) and np.all(np.diff(cand)>=0),'O6_SHAPE_ORDER')
    need(np.all((r[np.isfinite(r)]>=0)&(r[np.isfinite(r)]<=1)) and not np.isinf(r).any(),'O6_LOSS_RANGE')
    upper=(k*np.nan_to_num(r,nan=0.).mean(0)+1)/(k+1)
    ok=np.flatnonzero(np.maximum.accumulate(upper[::-1])[::-1]<=.10+1e-14)
    return int(ok[0]) if len(ok) else None

def conformal(h03,h05,t):
    plan=h05.k4_splits(t['T_E4']['ids'])[12]; rows=[]
    need(len(plan)==500,'O6_SPLIT_COUNT')
    for dev in ('T_E4','T_GW5'):
        a=t[dev]; x=a['WELCH']; sc=x['score']; a['rows']={p:np.flatnonzero(a['sub']==p) for p in a['ids']}
        need(np.isfinite(x['err'][a['valid']&x['ready']&np.isfinite(sc)]).all(),'O6_NONFINITE_ERROR')
        e1=[]; risk=[]; missing=0
        for cal,ev in plan:
            cand=h05.candidates(a,'WELCH',sc,cal)
            idx=None if cand is None else conformal_rule(h05.risk_matrix(a,'WELCH',sc,cal,cand),cand)
            if idx is None: missing+=1; continue
            tau=cand[idx]; r=h05.risk_matrix(a,'WELCH',sc,ev,np.array([tau]))[:,0]
            risk.append(100*np.nan_to_num(r,nan=0.).mean())
            hit=x['ready']&np.isfinite(sc)&(sc>=tau)
            e1.append(100*np.mean([hit[a['rows'][p][a['valid'][a['rows'][p]]]].mean() for p in ev]))
        exceed=int(np.sum(np.asarray(risk)>10)); row=dict(target=dev,arm='WELCH',score='COMBINED',k=12,n_splits=500,n_no_threshold=missing,n_threshold=len(risk),n_exceed=exceed,
            exceed_share_no_threshold_no_exceed=exceed/500,exceed_share_no_threshold_exceed=(exceed+missing)/500)
        for name,v in [('E1',e1),('risk_percent',risk)]:
            q=np.quantile(v,[.5,.025,.975]) if v else [np.nan]*3
            row.update({name+'_median':q[0],name+'_p2_5':q[1],name+'_p97_5':q[2]})
        rows.append(row); print('O6_DONE',dev,flush=True)
    return rows

def logistic(z,y,w):
    """Unpenalized two-parameter logistic MLE, damped Newton with stable log likelihood."""
    z=np.asarray(z,float); y=np.asarray(y,float); w=np.asarray(w,float)
    m=w>0; z,y,w=z[m],y[m],w[m]
    if len(y)==0 or len(np.unique(y))!=2 or np.ptp(z)<=1e-12: return np.array([np.nan,np.nan])
    z0,z1=z[y==0],z[y==1]
    if z0.max()<=z1.min() or z1.max()<=z0.min(): return np.full(2,np.nan)
    w=w/w.sum(); b=np.zeros(2); wz=w*z
    def loss(b):
        eta=b[0]+b[1]*z; return np.sum(w*(np.logaddexp(0,eta)-y*eta))
    for _ in range(80):
        eta=b[0]+b[1]*z; p=expit(eta); d=p-y; v=w*p*(1-p)
        g=np.array([np.sum(w*d),np.sum(wz*d)])
        if np.max(np.abs(g))<1e-11: return b if np.max(np.abs(b))<100 else np.full(2,np.nan)
        H=np.array([[v.sum(),np.sum(v*z)],[np.sum(v*z),np.sum(v*z*z)]])
        try: step=np.linalg.solve(H,g)
        except np.linalg.LinAlgError: break
        old=loss(b); scale=1.
        while scale>=2**-20 and loss(b-scale*step)>old+1e-15: scale*=.5
        if scale<2**-20: break
        b-=scale*step
        if np.max(np.abs(b))>=100: break
    return np.full(2,np.nan)

def calibration_data(a,arm):
    x=a[arm]; m=a['valid']&x['ready']&np.isfinite(x['score'])&np.isfinite(x['err'])
    sc=np.clip(x['score'][m],1e-6,1-1e-6); z=np.log((1-sc)/sc); y=(x['err'][m]>5).astype(float)
    idx=np.array([a['ids'].index(p) for p in a['sub'][m]],int)
    n=np.bincount(idx,minlength=len(a['ids'])); w=1/n[idx]
    return z,y,w,idx

def cal_point(data): return logistic(*data[:3])

def calibration(h03,s,t,ds,dt,points):
    rows=[]
    for name,a in [('S',s),('T_E4',t['T_E4']),('T_GW5',t['T_GW5'])]:
        d=ds if name=='S' else dt
        for arm in ('WELCH','CNN'):
            data=calibration_data(a,arm); z,y,w,idx=data; p=points[(name,arm)]; boot=[]
            for r in d:
                counts=np.bincount(r,minlength=len(a['ids'])); boot.append(logistic(z,y,w*counts[idx]))
            boot=np.asarray(boot); row=dict(target=name,arm=arm,score='COMBINED',intercept=p[0],slope=p[1],n_participants=len(set(idx)),n_windows=len(idx))
            for j,key in enumerate(('intercept','slope')):
                lo,hi,nb=ci(boot[:,j]); row.update({key+'_ci_low':lo,key+'_ci_high':hi,key+'_n_draws':nb})
            rows.append(row); print('O5_DONE',name,arm,flush=True)
    return rows

def shift_search(hr,ref,valid,motion_mask,period):
    hr,ref=np.asarray(hr),np.asarray(ref); valid=np.asarray(valid,bool); i=np.flatnonzero(motion_mask&period&valid&np.isfinite(hr))
    vals=[]; counts=[]
    for s in SHIFTS:
        j=i+s//2; keep=(j>=0)&(j<len(ref)); ii=i[keep]; jj=j[keep]; ok=valid[jj]&np.isfinite(ref[jj]); diff=np.abs(hr[ii[ok]]-ref[jj[ok]])
        vals.append(float(np.median(diff)) if len(diff) else np.nan); counts.append(len(diff))
    ok=[k for k,v in enumerate(vals) if np.isfinite(v)]
    k=min(ok,key=lambda k:(vals[k],abs(SHIFTS[k]),SHIFTS[k])) if ok else None
    return dict(best_shift_s=float(SHIFTS[k]) if k is not None else np.nan,median_abs_diff_zero_bpm=vals[5],median_abs_diff_best_bpm=vals[k] if k is not None else np.nan,
                n_windows_zero=counts[5],n_windows_best=counts[k] if k is not None else 0),vals,counts

def floor_stats(h05,a,draws,name):
    v=a['motion']; sub=a['sub']; ids=a['ids']; m=np.isfinite(v); need(m.any(),'O4D_NO_MOTION')
    q=h05.wquant(v,sub,ids,[.05,.10,.50]); share_v=100*share(a,v<FLOOR_CUT,m)
    sampled=share_v[draws]; n=np.isfinite(sampled).sum(1); boot=np.divide(np.nansum(sampled,1),n,out=np.full(len(draws),np.nan),where=n>0); lo,hi,nb=ci(boot)
    return dict(target=name,p05_g=q[0],p10_g=q[1],p50_g=q[2],share_below_cut_percent=np.nanmean(share_v),share_ci_low=lo,share_ci_high=hi,share_n_draws=nb,
                cut_g=FLOOR_CUT,E4_file_resolution_g=1/64 if name in ('S','T_E4','WESAD') else np.nan,n_participants=int(np.isfinite(share_v).sum()),n_finite_windows=int(m.sum()))

def wild_green(h03,h05,l2,n,lock,s,files,model,taus,cuts,ref):
    med=[]
    for i,(pid,p) in enumerate(zip(n.IDS,files),1):
        pp,ac,_=n.read_wrist(p,pid); med.append(float(np.median(np.linalg.norm(ac,axis=1)))); del pp,ac; gc.collect()
        print(f'G3_ACC={i}/16',flush=True)
    divisor,g,_=n.choose_divisor(med); need(np.all((g>=.9)&(g<=1.1)),'G3_ACC_MEDIAN_GATE'); print(f'ACC_DIVISOR={divisor}',flush=True)
    parts={}; xs=[]; lengths=[]
    for i,(pid,p) in enumerate(zip(n.IDS,files),1):
        pp,ac,_=n.read_wrist(p,pid); lengths.append(len(pp)); X,hr=n.extract(pp,ac,divisor,h03.alg)
        part=n.score_features(X,hr,model,lock); part.update(hr=hr,motion=X[:,h03.FEATS.index('A_RMS')].copy()); parts[pid]=part; xs.append(X)
        del pp,ac,hr,part,X; gc.collect(); print(f'G3_GREEN={i}/16',flush=True)
    # Use original N1 forecast routine; no new target ECG enters the forecast.
    a=n.target_from(parts,'PRIMARY',n.IDS); saved=l2.SPECS; l2.SPECS=n.SPECS
    sg=l2.make_groups(s,n.accepted(s,[taus[SPECS[0]],taus[('WELCH','ACC')],taus[SPECS[1]]]),source=True)
    fc=100*n.forecast(l2,sg,l2.make_groups(a),{5:cuts})[5][:,0].mean(); l2.SPECS=saved
    close(fc,float(ref.forecast),1e-6)
    # Original read_ecg verifies the already-existing N1 lock before loading ECG.
    old=PROJ/'outputs/H07_N/N1'; fp=old/'n1_forecast_only.csv'; lp=old/'forecast_lock.json'; digest=sha(fp); n.guard(fp,lp,digest)
    close_hash='f2cdf2b40b1a41db9d1ba526d83196f205aa78030b7194b168481f7110204c97'; need(digest==close_hash,'N1_FORECAST_LOCK_HASH')
    verify(lp,'aff996f45db0934010a0f28f36fc076d0179c36bec3b537ce47a03ecc1433c05')
    refs=[]
    for i,(pid,p,ln) in enumerate(zip(n.IDS,files,lengths),1):
        v,r=n.read_ecg(p,ln,fp,lp,digest,h03.alg); part=parts[pid]; part['valid']=v; part['err']=np.abs(part['hr']-r); refs.append(r)
        gc.collect(); print(f'G3_ECG={i}/16',flush=True)
    a=n.target_from(parts,'PRIMARY',n.IDS); a['X']=np.concatenate(xs); e1=100*h03.e1_vector(a,'WELCH',a['WELCH']['score'],taus[SPECS[0]])[0].mean()
    close(e1,float(ref.observed_E1),1e-6)
    return a,parts,refs,lengths,divisor,dict(forecast=float(fc),observed_E1=float(e1),forecast_gap=float(abs(fc-ref.forecast)),E1_gap=float(abs(e1-ref.observed_E1)))

def forecast_tables(h03,h05,l2,n,s,t,wild,taus,cuts,ds,dt,dw,dwild):
    sg=point_groups(l2,s,taus); obs={name:obs_matrix(h03,a,taus) for name,a in dict(S=s,**t,WildPPG=wild).items()}
    tg={name:l2.make_groups(a) for name,a in t.items()}
    boot=l2.bootstrap(h03,h05,s,t,sg,tg,obs)
    # E4 placement; same bootstrap as original placement, not independent draws.
    alt=dict(t['T_GW5'],motion=t['T_E4']['motion']); need(t['T_E4']['key']==t['T_GW5']['key'],'O3_PAIRING')
    tt=dict(t,T_GW5=alt); gg=dict(tg,T_GW5=l2.make_groups(alt)); bootalt=l2.bootstrap(h03,h05,s,tt,sg,gg,obs)
    old_scores=n.SCORES; n.SCORES=tuple(score for _,score in SPECS)
    try:
        wildboot=n.boot_forecast(h05,l2,s,sg,wild,l2.make_groups(wild),obs['WildPPG'],ds,dwild,'O1')[5]
    finally: n.SCORES=old_scores
    draws=dict(S=ds,T_E4=dt,T_GW5=dt,WESAD=dw,WildPPG=dwild)
    rows=[]; sr={}; o3=[]
    for key in ('NO_SC','NO_SE'):
        sp=('WELCH',key); j=SPECS.index(sp); sr[key]=endpoints(h03,n,s,key,taus[sp],ds)
        for name,a in dict(**t,WildPPG=wild).items():
            fc=point_forecast(l2,sg,a,cuts)[j]; observed=100*obs[name][:,j].mean(); lo,hi,nb=ci(wildboot[:,j] if name=='WildPPG' else boot[name,5][:,j]); ep=endpoints(h03,n,a,key,taus[sp],draws[name])
            row=dict(target=name,arm='WELCH',score=key,dropped=key[3:],K=5,tau=taus[sp],forecast=fc,observed_E1=observed,forecast_error=fc-observed,ci_low=lo,ci_high=hi,n_draws_defined=nb,naive_error=sr[key]['E1']-observed)
            row.update({'source_'+k:v for k,v in sr[key].items()}); row.update({'target_'+k:v for k,v in ep.items()}); rows.append(row)
    for sp in SPECS[:2]:
        j=SPECS.index(sp); observed=100*obs['T_GW5'][:,j].mean()
        for label,a,b in [('GW5',t['T_GW5'],boot),('PAIRED_E4',alt,bootalt)]:
            fc=point_forecast(l2,sg,a,cuts)[j]; lo,hi,nb=ci(b['T_GW5',5][:,j]); o3.append(dict(target='T_GW5',arm='WELCH',score=sp[1],placement=label,K=5,forecast=fc,observed_E1=observed,forecast_error=fc-observed,ci_low=lo,ci_high=hi,n_draws_defined=nb,naive_error=100*obs['S'][:,j].mean()-observed))
    return rows,o3

def wild_checks(h03,n,lock,wild,parts,refs,lengths,files,divisor,model,tau,cuts,dwild):
    align={p:[] for p in ('ALL','FIRST_THIRD','LAST_THIRD')}; shift_metrics={p:[] for p in align}; refmed=[]; ext=[]; nvalid=[]; num_ext=[]; channels={'GREEN':wild}; altparts={'IR':[],'RED':[]}
    for i,(pid,p,ref,ln) in enumerate(zip(n.IDS,files,refs,lengths),1):
        part=parts[pid]; valid=part['valid']; hr=part['hr']; motion=part['motion']; still=np.isfinite(motion)&(motion<=cuts[0]); mid=256*np.arange(len(hr))+512
        for scope,period in [('ALL',np.ones(len(hr),bool)),('FIRST_THIRD',mid<ln/3),('LAST_THIRD',mid>=2*ln/3)]:
            r,vs,ns=shift_search(hr,ref,valid,still,period); align[scope].append(r); shift_metrics[scope].append((vs,ns))
        vv=valid&np.isfinite(ref); r=ref[vv&still]; refmed.append(float(np.median(r)) if len(r) else np.nan)
        extreme=(ref<40)|(ref>180); nvalid.append(int(vv.sum())); num_ext.append(int((vv&extreme).sum())); ext.append(float(extreme[vv].mean()) if vv.any() else np.nan)
        # Read all wrist channel vectors for one participant only. N1 exact extract and score.
        d=io.loadmat(p,variable_names=['wrist'],squeeze_me=True,struct_as_record=False); wrist=d['wrist']; ac=np.column_stack([n.vector(getattr(wrist,'acc_'+j)) for j in 'xyz'])
        for label,field in [('IR','ppg_ir'),('RED','ppg_r')]:
            pp=n.vector(getattr(wrist,field)); need(len(pp)==ln and len(ac)==ln,'O4B_CHANNEL_GRID'); X,h=n.extract(pp,ac,divisor,h03.alg)
            z=n.score_features(X,h,model,lock)['PRIMARY']['WELCH']; z['err']=np.abs(h-ref); altparts[label].append(z); del pp,X,h,z; gc.collect()
        del d,wrist,ac; gc.collect(); print(f'O4_WILD={i}/16',flush=True)
    arows=[]
    for scope,rs in align.items():
        for metric in rs[0]: arows.append(distribution(scope,metric,[r[metric] for r in rs]))
        for j,shift in enumerate(SHIFTS):
            arows.append(dict(distribution(scope,'median_abs_diff_at_shift_bpm',[v[0][j] for v in shift_metrics[scope]]),shift_s=int(shift)))
            arows.append(dict(distribution(scope,'n_windows_at_shift',[v[1][j] for v in shift_metrics[scope]]),shift_s=int(shift)))
    first=np.array([x['best_shift_s'] for x in align['FIRST_THIRD']]); last=np.array([x['best_shift_s'] for x in align['LAST_THIRD']]); full=np.array([x['best_shift_s'] for x in align['ALL']]); drift=last-first
    arows.append(distribution('LAST_MINUS_FIRST','best_shift_change_s',drift))
    for scope,arr in [('ALL',full),('FIRST_THIRD',first),('LAST_THIRD',last)]:
        arows.append(dict(scope=scope,metric='nonzero_best_shift_count',count=int(np.sum(np.isfinite(arr)&(arr!=0))),n_defined=int(np.isfinite(arr).sum())))
        for shift in SHIFTS: arows.append(dict(scope=scope,metric='best_shift_frequency',shift_s=int(shift),count=int((arr==shift).sum()),n_defined=int(np.isfinite(arr).sum())))
    nz=np.isfinite(full)&(full!=0); dr=np.isfinite(drift)&(np.abs(drift)>=4)
    arows.extend([dict(scope='LAST_MINUS_FIRST',metric='abs_drift_ge_4s_count',count=int(dr.sum()),n_defined=int(np.isfinite(drift).sum())),dict(scope='ALL',metric='nonzero_best_or_abs_drift_ge_4s_count',count=int((nz|dr).sum()),n_defined=int((np.isfinite(full)&np.isfinite(drift)).sum()))])
    for label,ls in altparts.items(): channels[label]=dict(wild,WELCH={k:np.concatenate([r[k] for r in ls]) for k in ('score','ready','err')})
    brows=[]; still=np.isfinite(wild['motion'])&(wild['motion']<=cuts[0])
    for label,a in channels.items():
        for scope,mask in [('ALL',None),('STRATUM_1',still)]: brows.append(dict(channel=label,scope=scope,tau=tau,**endpoints(h03,n,a,'WELCH',tau,dwild,mask)))
    ext=np.array(ext); nvalid=np.array(nvalid); num_ext=np.array(num_ext); lo,hi,nb=ci(100*np.mean(ext[dwild],axis=1)); pooled=100*num_ext.sum()/nvalid.sum(); bp=100*num_ext[dwild].sum(1)/nvalid[dwild].sum(1); pl,ph,pn=ci(bp)
    crows=[distribution('STRATUM_1','participant_median_ECG_HR_bpm',refmed),dict(scope='ALL_ECG_VALID',metric='extreme_HR_share_participant_weighted_percent',value=100*np.mean(ext),ci_low=lo,ci_high=hi,n_draws=nb,n_ECG_valid_windows=int(nvalid.sum()),n_extreme_windows=int(num_ext.sum())),dict(scope='ALL_ECG_VALID',metric='extreme_HR_share_pooled_percent',value=pooled,ci_low=pl,ci_high=ph,n_draws=pn,n_ECG_valid_windows=int(nvalid.sum()),n_extreme_windows=int(num_ext.sum()))]
    return arows,brows,crows

def check():
    h03,h05,l2,n,lock,_=modules()
    # Known loss envelope: candidate 0 passes pointwise but later candidate 1 fails.
    cand=np.array([.1,.2,.3,.4]); r=np.tile([.01,.04,.02,0.],(12,1)); need(conformal_rule(r,cand)==2,'CHECK_O6_SUFFIX')
    need(conformal_rule(np.tile([.01,.04,.02,.03],(12,1)),cand) is None,'CHECK_O6_NONE')
    need(conformal_rule(np.full((12,4),np.nan),cand)==0,'CHECK_O6_ZERO_RETAINED')
    print('CHECK_PASS=O6_SUFFIX_THRESHOLD_0.3_NO_THRESHOLD_ZERO_RETAINED')
    rng=np.random.default_rng(12); ref=60+rng.normal(0,8,100); hr=np.r_[ref[3:],np.full(3,np.nan)]; valid=np.ones(100,bool)
    res,_,_=shift_search(hr,ref,valid,valid,valid); need(res['best_shift_s']==6 and res['median_abs_diff_best_bpm']==0,'CHECK_O4A_SHIFT'); print('CHECK_PASS=O4A_KNOWN_SHIFT_6S')
    z=np.repeat([-np.log(3),np.log(3)],4); y=np.array([0,0,0,1,0,1,1,1]); fit=logistic(z,y,np.ones(8)); need(np.allclose(fit,[0,1],atol=1e-8),'CHECK_O5_CALIBRATED'); print('CHECK_PASS=O5_SLOPE_1_INTERCEPT_0')
    a=dict(motion=np.array([.001,.020,.030,.040,.050]),sub=np.array(['a','b','b','b','b']),ids=['a','b']); r=floor_stats(h05,a,np.array([[0,1],[1,0]]),'S')
    need(np.allclose([r['p05_g'],r['p10_g'],r['p50_g'],r['share_below_cut_percent']],[.001,.001,.001,50]),'CHECK_O4D_WEIGHTED'); print('CHECK_PASS=O4D_WEIGHTED_P05_P10_P50_0.001G_SHARE_50_PERCENT')
    # Verify imported group/forecast behavior on small synthetic table, with the O-specific score count.
    a=dict(ids=['a','b'],sub=np.array(['a','a','b','b']),motion=np.array([0.,2.,0.,2.]),valid=np.ones(4,bool)); masks={sp:np.array([1,0,1,0],bool) for sp in SPECS}; sg=l2.make_groups(a,masks,source=True); fc=point_forecast(l2,sg,a,np.array([1.])); need(np.allclose(fc,50),'CHECK_FORECAST'); print('CHECK_PASS=L2_IMPORTED_GROUP_FORECAST_50_PERCENT')
    print('H08_O1_CHECK_COMPLETE')

class Tee:
    def __init__(self,*streams): self.streams=streams
    def write(self,s):
        for f in self.streams: f.write(s)
        return len(s)
    def flush(self):
        for f in self.streams: f.flush()

def clean(o):
    if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [clean(x) for x in o]
    if isinstance(o,np.generic): return clean(o.item())
    if isinstance(o,float) and not np.isfinite(o): return None
    return o

def run_body():
    start=time.monotonic(); utc=datetime.now(timezone.utc).isoformat(); gates={}
    h03,h05,l2,n,lock,child=modules(); files,mat_hash=n.discover(); model,ntau,table,_=n.load_models(n.model_paths())
    paths=[p for p in l2.input_paths(h03) if p.name not in ('grid_81.csv','loso_folds.json','models_cnn_arm.json')]+[PLAN,PLAN.with_suffix('.sha256'),*n.model_paths().values(),*[PROJ/p for p in REF],PROJ/'src/t04/locked.py',Path(__file__).resolve(),n.SHARED/'checksums'/f'{n.DATASET}.sha256',PROJ/'outputs/H07_N/N1/n1_forecast_only.csv',PROJ/'outputs/H07_N/N1/forecast_lock.json']
    paths.extend([AMENDMENT, AMENDMENT.with_suffix('.sha256'), G4_REFERENCE])
    paths=list(dict.fromkeys(paths)); hashes={str(p.relative_to(PROJ)) if p.is_relative_to(PROJ) else str(p.relative_to(PROJ.parent)):sha(p) for p in paths}
    s,t,tau=h03.load(); taus=l2.configure(h03,s,t,tau); attach_wesad(h03,l2,t); cuts=cuts5(h05,l2,s)
    def g1():
        verify(PROJ/'outputs/H06_L2/l2_forecast.csv',REF['outputs/H06_L2/l2_forecast.csv']); d=pd.read_csv(PROJ/'outputs/H06_L2/l2_forecast.csv')
        saved=l2.SPECS; l2.SPECS=(SPECS[0],); sg=point_groups(l2,s,{SPECS[0]:taus[SPECS[0]]}); gaps={}
        for name,a in t.items():
            val=point_forecast(l2,sg,a,cuts)[0]; expected=float(row_one(d,target=name,arm='WELCH',score='COMBINED',K=5).forecast); close(val,expected,1e-6); gaps[name]=float(abs(val-expected))
        l2.SPECS=saved; return gaps
    gate(gates,'G1',g1)
    fits={}
    def g2():
        p=PROJ/'outputs/H05/k3_retrained_without_feature.csv'; verify(p,REF['outputs/H05/k3_retrained_without_feature.csv']); d=pd.read_csv(p); m=s['valid']&s['WELCH']['ready']; good=(s['WELCH']['err'][m]<=5).astype(int); gaps={}
        for drop in ('SC','SE'):
            name,oof,thr,model,cols,cs,cf=h05.k3_variant(drop); fits['NO_'+drop]=(oof,thr,model,cols,cs,cf); ref=row_one(d,dropped=drop,quantity='E1_S'); auc=roc_auc_score(good,oof[m]); close(thr,float(ref.tau),1e-9); close(auc,float(ref.source_oof_auroc),1e-9); gaps[drop]=dict(tau=float(thr),source_auroc=float(auc),tau_gap=float(abs(thr-ref.tau)),auroc_gap=float(abs(auc-ref.source_oof_auroc)))
        return gaps
    gate(gates,'G2',g2)
    wild_holder=[]
    def g3():
        p=PROJ/'outputs/H07_N/N1/n1_forecast.csv'; verify(p,REF['outputs/H07_N/N1/n1_forecast.csv']); ref=row_one(pd.read_csv(p),population='ALL',polarity='PRIMARY',arm='WELCH',score='COMBINED',K=5)
        vals=wild_green(h03,h05,l2,n,lock,s,files,model,taus,cuts,ref); wild_holder.extend(vals[:-1]); return vals[-1]
    gate(gates,'G3',g3)
    wild,parts,refs,lengths,divisor=wild_holder
    points={}
    def g4():
        verify(G4_REFERENCE,G4_REFERENCE_SHA)
        d=pd.read_csv(G4_REFERENCE,float_precision='round_trip')
        need({'arm','slope'}<=set(d.columns),'G4_REFERENCE_COLUMNS')
        d=d[d.arm=='WELCH']
        names=('S','T_E4','T_GW5')
        # The reference CSV is hash-locked; its dataset column header is not specified in ORDER_O1_R1.
        cols=[c for c in d.columns if c not in ('arm','slope') and set(names)<=set(d[c].astype(str))]
        need(len(cols)==1,'G4_REFERENCE_DATASET_COLUMN:'+str(cols))
        dataset_col=cols[0]; detail={}
        for name,a in [('S',s),('T_E4',t['T_E4']),('T_GW5',t['T_GW5'])]:
            want=float(row_one(d,**{dataset_col:name}).slope)
            for arm in ('WELCH','CNN'):
                b=cal_point(calibration_data(a,arm)); points[name,arm]=b
                if arm=='WELCH':
                    got=float(b[1]); gap=abs(got-want)
                    print(f'G4_SLOPE {name} converged={got:.17g} reference={want:.17g} gap={gap:.17g} tol=0.005',flush=True)
                    close(got,want,0.005)
                    detail[name]=dict(converged=got,reference=want,gap=gap)
        return detail
    gate(gates,'G4',g4)
    for p,expected in REF.items(): verify(PROJ/p,expected)
    # Check L2 first-cut provenance, and source/target readiness invariants.
    tr=row_one(table,target='T_E4',arm='WELCH',score='COMBINED',K=5,stratum=1); close(cuts[0],float(tr.a_rms_high_g),1e-9)
    close(cuts[0],FLOOR_CUT,1e-8)
    for a in [s,*t.values(),wild]:
        add_variants(h03,a,fits,source=a is s)
    for key,fit in fits.items(): taus['WELCH',key]=float(fit[1])
    ds,dt=h03.boot_draws(); dw=np.random.default_rng(l2.WSEED).integers(0,len(t['WESAD']['ids']),(B,len(t['WESAD']['ids']))); dwild=np.random.default_rng(child).integers(0,len(wild['ids']),(B,len(wild['ids'])))
    o1,o3=forecast_tables(h03,h05,l2,n,s,t,wild,taus,cuts,ds,dt,dw,dwild); print('O1_O3_DONE',flush=True)
    o5=calibration(h03,s,t,ds,dt,points); o6=conformal(h03,h05,t)
    o4a,o4b,o4c=wild_checks(h03,n,lock,wild,parts,refs,lengths,files,divisor,model,taus[SPECS[0]],cuts,dwild)
    green=next(r for r in o4b if r['channel']=='GREEN' and r['scope']=='STRATUM_1')
    refn2=row_one(pd.read_csv(PROJ/'outputs/H07_N/N1/n2_strata.csv',dtype={'stratum':str}),population='ALL',polarity='PRIMARY',arm='WELCH',score='COMBINED',stratum='1')
    close(green['E1'],float(refn2.coverage),1e-6); close(green['E2'],float(refn2.E2),1e-6); print('O4_GREEN_N2_REPRODUCTION_PASS',flush=True)
    o4d=[floor_stats(h05,a,d,name) for name,a,d in [('S',s,ds),('T_E4',t['T_E4'],dt),('T_GW5',t['T_GW5'],dt),('WESAD',t['WESAD'],dw),('WildPPG',wild,dwild)]]
    base_gw=float(row_one(pd.read_csv(PROJ/'outputs/H06_L2/l2_forecast.csv'),target='T_GW5',arm='WELCH',score='COMBINED',K=5).forecast_error)
    base_wild=float(row_one(pd.read_csv(PROJ/'outputs/H07_N/N1/n1_forecast.csv'),population='ALL',polarity='PRIMARY',arm='WELCH',score='COMBINED',K=5).forecast_error)
    no_sc={r['target']:r['forecast_error'] for r in o1 if r['score']=='NO_SC'}
    candidate=bool(abs(no_sc['T_GW5'])<abs(base_gw) and abs(no_sc['WildPPG'])<abs(base_wild))
    union=next(r['count'] for r in o4a if r['metric']=='nonzero_best_or_abs_drift_ge_4s_count')
    rewrite=bool(union>4 or any(r['E2']<15 for r in o4b if r['scope']=='STRATUM_1' and r['channel']!='GREEN'))
    flags=dict(O1_no_SC_exploratory_candidate=candidate,O4_rewrite_E2_trigger=rewrite)
    frames={'o1_no_sc_se.csv':o1,'o3_gw5_e4_placement.csv':o3,'o4a_alignment.csv':o4a,'o4b_channels.csv':o4b,'o4c_reference.csv':o4c,'o4d_acc_floor.csv':o4d,'o5_calibration.csv':o5,'o6_conformal.csv':o6}
    need([len(x) for x in (o1,o3,o4b,o4c,o4d,o5,o6)]==[8,4,6,3,5,6,2],'OUTPUT_ROW_COUNTS')
    need({str(p.relative_to(PROJ)) if p.is_relative_to(PROJ) else str(p.relative_to(PROJ.parent)):sha(p) for p in paths}==hashes,'INPUT_CHANGED')
    OUT.mkdir(exist_ok=False); (OUT/'DECISIONS.md').write_text(DECISIONS,encoding='utf8')
    for name,rows in frames.items():
        with (OUT/name).open('x',encoding='utf8',newline='') as f: pd.DataFrame(rows).to_csv(f,index=False,na_rep=NA,float_format='%.17g',lineterminator='\n')
        for row in rows: print(name.removesuffix('.csv').upper()+'='+json.dumps(clean(row),allow_nan=False),flush=True)
    info=dict(task_status='COMPLETE',exploratory=True,project='NCHU_5090_A01',task='H08-O1',gates=gates,interpretation_flags=flags,inputs=hashes,mat_sha256=mat_hash,files_read=16,bootstrap_draws=B,bootstrap_seed=SEED,split_seed=SPLIT_SEED,wesad_seed=l2.WSEED,acc_divisor=divisor,cut_g=cuts.tolist(),tau={str(k):v for k,v in taus.items()},runtime_seconds=time.monotonic()-start,start_utc=utc,end_utc=datetime.now(timezone.utc).isoformat(),packages=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,scikit_learn=sklearn.__version__,threadpoolctl=threadpoolctl.__version__),outputs={p.name:sha(p) for p in sorted(OUT.iterdir())})
    with (OUT/'run_info.json').open('x',encoding='utf8') as f: json.dump(clean(info),f,indent=2,allow_nan=False); f.write('\n')
    print('DIRECTOR_FLAGS='+json.dumps(flags)); print('TASK_STATUS=COMPLETE'); print('H08_O1_COMPLETE',flush=True)

def run():
    need(not OUT.exists() and not OUT.is_symlink(),'OUTPUT_EXISTS'); verify(PLAN,PLAN_SHA)
    record=PLAN.with_suffix('.sha256'); need(record.is_file() and PLAN_SHA in re.findall(r'(?i)\b[0-9a-f]{64}\b',record.read_text(encoding='utf-8-sig')),'ADDENDUM_SHA_RECORD_MISSING_OR_WRONG')
    verify(AMENDMENT,AMENDMENT_SHA)
    record=AMENDMENT.with_suffix('.sha256'); need(record.is_file() and not record.is_symlink() and AMENDMENT_SHA in re.findall(r'(?i)\b[0-9a-f]{64}\b',record.read_text(encoding='utf-8-sig')),'AMENDMENT_SHA_RECORD_MISSING_OR_WRONG')
    print('AMENDMENT_SHA_PASS='+AMENDMENT_SHA,flush=True)
    verify(PROJ/'src/h07_n/run_n.py',REF['src/h07_n/run_n.py'])
    (PROJ/'logs').mkdir(exist_ok=True); log=PROJ/'logs'/('h08_o_'+datetime.now().strftime('%Y%m%d')+'.log')
    with log.open('a',encoding='utf8') as f,contextlib.redirect_stdout(Tee(sys.stdout,f)),threadpool_limits(limits=1):
        print('PROJECT=NCHU_5090_A01 TASK=H08-O1'); print('ADDENDUM_SHA_PASS='+PLAN_SHA,flush=True)
        try: run_body()
        except (Exception,SystemExit) as e: print('TASK_STATUS=STOPPED '+str(e),flush=True); raise

if __name__=='__main__':
    need(len(sys.argv)==2 and sys.argv[1] in ('check','run'),'USAGE: run_o.py check|run')
    if sys.argv[1]=='check': check()
    else: run()
