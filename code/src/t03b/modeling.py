"""T03B fixed-budget nested LOSO, train-only Box-Cox+standardisation, source-arm statistics."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from common import SEED, C_GRID, MOS_NAMES, T03_NAMES, SUBS

class TrainOnlyTransform:
    def __init__(self,boxcox):self.boxcox=bool(boxcox)
    def fit(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2:raise RuntimeError('FIT_INPUT_SHAPE')
        self.imp=SimpleImputer(strategy='median',keep_empty_features=True)
        z=self.imp.fit_transform(x)
        if self.boxcox:
            self.shift=np.abs(np.min(z,axis=0))+1e-6
            z=np.maximum(z+self.shift,1e-6)
            self.lambdas=[]; self.flat=[]
            for j in range(z.shape[1]):
                if np.ptp(z[:,j])<1e-12:
                    self.lambdas.append(1.);self.flat.append(j)
                else:
                    lam=float(stats.boxcox_normmax(z[:,j],method='mle'))
                    if not np.isfinite(lam):raise RuntimeError('BOXCOX_NONFINITE_LAMBDA')
                    self.lambdas.append(lam)
            z=self._bc(z)
        self.scaler=StandardScaler();self.scaler.fit(z)
        return self
    def _bc(self,z):
        z=np.asarray(z,dtype=float);out=np.empty_like(z)
        for j,lam in enumerate(self.lambdas):
            if abs(lam)<1e-10:out[:,j]=np.log(z[:,j])
            else:out[:,j]=np.expm1(lam*np.log(z[:,j]))/lam
        return out
    def transform(self,x):
        z=self.imp.transform(np.asarray(x,float))
        if self.boxcox:
            z=np.maximum(z+self.shift,1e-6)
            z=self._bc(z)
        if not np.all(np.isfinite(z)):raise RuntimeError('TRANSFORM_NONFINITE')
        return self.scaler.transform(z)
    def metadata(self):
        return dict(imputation_medians=self.imp.statistics_.tolist(),scaler_mean=self.scaler.mean_.tolist(),
                    scaler_scale=self.scaler.scale_.tolist(),boxcox=self.boxcox,
                    boxcox_shift=self.shift.tolist() if self.boxcox else None,
                    boxcox_lambda=self.lambdas if self.boxcox else None,
                    boxcox_constant_columns=self.flat if self.boxcox else [])

def logistic_fit(x,y,c):
    if set(np.unique(y))!={0,1}:raise RuntimeError('TRAIN_CLASS_DIVERSITY_MISSING')
    m=LogisticRegression(C=float(c),penalty='l2',solver='liblinear',max_iter=1000,random_state=SEED)
    m.fit(x,y)
    if m.n_iter_[0]>=1000:raise RuntimeError('LOGISTIC_NO_CONVERGENCE')
    return m

def p_good(m,x):
    return m.predict_proba(x)[:,int(np.where(m.classes_==0)[0][0])]

def inner_loso(x,y,subjects,boxcox):
    """Same 4 C and subject-weighted log-loss as frozen T03; no outer test access."""
    sid=np.asarray(subjects)
    folded=[]
    for user in sorted(set(sid),key=lambda x:int(x[1:])):
        tr=sid!=user;val=~tr
        prep=TrainOnlyTransform(boxcox).fit(x[tr]);a=prep.transform(x[tr]);b=prep.transform(x[val])
        folded.append((a,y[tr],b,y[val]))
    losses={}
    for c in C_GRID:
        ll=[]
        for xtr,ytr,xval,yval in folded:
            m=logistic_fit(xtr,ytr,c);s=np.clip(p_good(m,xval),1e-8,1-1e-8)
            ll.append(float(np.mean(-(1-yval)*np.log(s)-yval*np.log(1-s))))
        losses[str(c)]=float(np.mean(ll))
    return float(min(C_GRID,key=lambda c:losses[str(c)])),losses

def nested_oof(x,labels,subs,eligible,boxcox,checkpoint_cb=None,load_callback=None,repeat_prefix=''):
    n=len(subs);out=np.full(n,np.nan,dtype=float);folds=[]
    for i,user in enumerate(SUBS,1):
        tr=eligible&(subs!=user);te=eligible&(subs==user)
        if not np.any(te):raise RuntimeError('NO_OUTER_TEST_WINDOWS:'+user)
        if np.any(subs[tr]==user):raise RuntimeError('SUBJECT_LEAKAGE_DETECTED')
        reused=load_callback(user) if load_callback is not None else None
        if reused is not None:
            score,fold=reused
            if len(score)!=int(te.sum()):raise RuntimeError('REUSED_FOLD_SIZE_MISMATCH:'+user)
            out[te]=score;folds.append(fold)
            print('T03B_NESTED_REUSE_VERIFIED',repeat_prefix,user,flush=True)
            continue
        c,losses=inner_loso(x[tr],labels[tr],subs[tr],boxcox)
        prep=TrainOnlyTransform(boxcox).fit(x[tr]);m=logistic_fit(prep.transform(x[tr]),labels[tr],c)
        out[te]=p_good(m,prep.transform(x[te]))
        folds.append(dict(held_out=user,train_subjects=[s for s in SUBS if s!=user],chosen_C=c,
               inner_subject_mean_log_loss=losses,n_train=int(tr.sum()),n_test=int(te.sum())))
        print(f'T03B_NESTED_LOSO {repeat_prefix} {i}/15 {user} C={c}',flush=True)
        if checkpoint_cb:checkpoint_cb(user,out[te],folds[-1])
    if not np.all(np.isfinite(out[eligible])):raise RuntimeError('OOF_SCORE_INCOMPLETE')
    c,losses=inner_loso(x[eligible],labels[eligible],subs[eligible],boxcox)
    prep=TrainOnlyTransform(boxcox).fit(x[eligible]);m=logistic_fit(prep.transform(x[eligible]),labels[eligible],c)
    model={'C':c,'features':MOS_NAMES if boxcox else T03_NAMES,'transform':prep.metadata(),
           'coef':m.coef_.tolist(),'intercept':m.intercept_.tolist(),'classes':m.classes_.tolist(),
           'inner_loso_logloss':losses,'label_error_gt5':True}
    return out,folds,model

def boot_p90(values,subs,keep,seed=SEED,iterations=2000):
    v=np.asarray(values,float);s=np.asarray(subs,dtype=str);keep=np.asarray(keep,dtype=bool)
    good=keep&np.isfinite(v);vv=v[good];ss=s[good]
    ids=np.unique(ss)
    if not len(ids):return float('nan'),float('nan')
    order=np.argsort(vv,kind='stable');vv=vv[order];ss=ss[order]
    counts=np.array([np.sum(ss==a) for a in ids],float)
    lookup=np.searchsorted(ids,ss)
    rng=np.random.default_rng(seed);result=[]
    for _ in range(iterations):
        bs=rng.integers(0,len(ids),size=len(ids));ct=np.bincount(bs,minlength=len(ids))
        weights=ct[lookup]/counts[lookup]/len(ids)
        cum=np.cumsum(weights)
        result.append(float(vv[min(int(np.searchsorted(cum,.9,side='left')),len(vv)-1)]))
    return tuple(np.quantile(result,[.025,.975]).tolist())

def summarise_source(rows,arm,method_scores,errs,missing,thresholds,alg):
    subs=rows.subject.to_numpy(str); times=rows.window_i.to_numpy(int)
    valid=rows.ecg_valid.to_numpy(bool);steady=rows.steady.to_numpy(bool)
    scopes={'ALL':np.ones(len(rows),bool),'STEADY':steady}
    for a in SUBS:scopes['SUBJECT_'+a]=(subs==a)
    for activity in sorted(rows.activity.astype(str).unique()):scopes['ACTIVITY_'+activity]=(rows.activity.astype(str).to_numpy()==activity)
    summary=[];curves=[]
    for scope,mask in scopes.items():
        use=valid&mask
        if not np.any(use):continue
        for name,sc in method_scores.items():
            try:
                sel,cov=alg.rank_keep(sc,subs,times,use,missing,.8)
                p90=alg.weighted_quantile(errs[sel],subs[sel],.9)
                mae=alg.weighted_mae(errs[sel],subs[sel]);med=alg.weighted_quantile(errs[sel],subs[sel],.5)
                tau=thresholds.get(name,{}).get('tau')
                c_tau=(float(np.mean([np.sum((subs==a)&use&np.isfinite(sc)&(sc>=tau)&(~missing))/np.sum((subs==a)&use)
                                  for a in sorted(set(subs[use]))])) if tau is not None else np.nan)
                lo=hi=np.nan
                if scope in ('ALL','STEADY'):lo,hi=boot_p90(errs,subs,sel)
                summary.append(dict(arm=arm,scope=scope,method=name,ECG_valid_windows=int(use.sum()),kept_windows=int(sel.sum()),
                 subjects=len(set(subs[use])),rank_coverage=cov,coverage_at_tau=c_tau,p90_bpm=p90,
                 p90_ci_low_bpm=lo,p90_ci_high_bpm=hi,mae_bpm=mae,median_absolute_error_bpm=med))
                if scope in ('ALL','STEADY'):
                    for pct in range(60,101):
                        try:
                            ss,cv=alg.rank_keep(sc,subs,times,use,missing,pct/100)
                            curves.append(dict(arm=arm,scope=scope,method=name,target_coverage=pct/100,
                              actual_coverage=cv,p90_bpm=alg.weighted_quantile(errs[ss],subs[ss],.9),
                              kept_windows=int(ss.sum()),subjects=len(set(subs[use]))))
                        except RuntimeError as e:
                            curves.append(dict(arm=arm,scope=scope,method=name,target_coverage=pct/100,
                              actual_coverage=np.nan,p90_bpm=np.nan,kept_windows=np.nan,subjects=len(set(subs[use])),reason=str(e)))
            except RuntimeError as e:
                summary.append(dict(arm=arm,scope=scope,method=name,ECG_valid_windows=int(use.sum()),
                                subjects=len(set(subs[use])),reason='NOT_AVAILABLE:'+str(e)))
        print('T03B_SOURCE_SCOPE_DONE',arm,scope,flush=True)
    return summary,curves
