"""X2 frozen-score discrimination and calibration; no fit of score model."""
from __future__ import annotations
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from core import CLASS,require,numeric,yes,draws,draw_counts,point_ci,canonical

def metric_draws(y,good,subject,counts,ids,batch=48):
 """Exact subject-weighted AUROC and AP; grouped score ties, fixed 2000 draws.

 Equivalent to sklearn.metrics roc_auc_score and average_precision_score
 with resampling weights. Sorting is performed once, not once per draw.
 """
 y=np.asarray(y,dtype=np.int8);good=np.asarray(good,float);s=np.asarray(subject,dtype=str)
 require(len(y)==len(good)==len(s) and np.isfinite(good).all(),'X01_HF1_X2_NONFINITE_SCORE')
 require(np.all((good>=0)&(good<=1)),'X01_HF1_X2_SCORE_OUTSIDE_0_1')
 mapper={str(v):i for i,v in enumerate(ids)}
 require(all(v in mapper for v in s),'X01_HF1_X2_UNKNOWN_SUBJECT')
 indices=np.asarray([mapper[v] for v in s],dtype=np.int32)
 freq=np.bincount(indices,minlength=len(ids)).astype(float)
 require(np.all(freq>0),'X01_HF1_X2_MISSING_SUBJECT')
 order=np.argsort(good,kind='stable')
 ys=y[order].astype(float);gs=good[order];ix=indices[order]
 starts=np.r_[0,np.flatnonzero(gs[1:]!=gs[:-1])+1]
 full_unique=len(starts)==len(gs)
 out_auc=[];out_ap=[]
 counts=np.asarray(counts,dtype=float).reshape(-1,len(ids))
 for k in range(0,len(counts),batch):
  w=counts[k:k+batch,ix]/freq[ix][None,:]
  pp=w*ys[None,:];nn=w*(1.-ys[None,:])
  if full_unique:gp=pp;gn=nn
  else:gp=np.add.reduceat(pp,starts,axis=1);gn=np.add.reduceat(nn,starts,axis=1)
  cpos=np.cumsum(gp,axis=1);cneg=np.cumsum(gn,axis=1)
  pos=cpos[:,-1];neg=cneg[:,-1]
  require(np.all(pos>0)&np.all(neg>0),'X01_HF1_X2_ONE_CLASS_BOOTSTRAP')
  # Ascending good score = descending bad-error risk.
  auc=np.sum(gp*(neg[:,None]-(cneg-gn)-.5*gn),axis=1)/(pos*neg)
  precision=cpos/np.maximum(cpos+cneg,1e-300)
  ap=np.sum(precision*gp,axis=1)/pos
  out_auc.extend(auc.tolist());out_ap.extend(ap.tolist())
 return np.asarray(out_auc),np.asarray(out_ap)

def metrics(y,good,subject,counts=None,ids=None):
 y=np.asarray(y,int);s=np.asarray(subject,dtype=str)
 require(set(np.unique(y))=={0,1},'X01_HF1_X2_ONE_CLASS')
 if ids is None:ids=sorted(set(s),key=canonical)
 c=np.ones((1,len(ids)),float) if counts is None else np.asarray(counts,float).reshape(1,-1)
 auc,ap=metric_draws(y,good,s,c,ids)
 return float(auc[0]),float(ap[0])

def collection(df,score,err,valid,missing):
 sc=np.asarray(score,float);e=np.asarray(err,float);valid=np.asarray(valid,bool);miss=np.asarray(missing,bool)
 use=valid&(~miss)&np.isfinite(e)&np.isfinite(sc)
 n_valid=int(valid.sum());n_not=int((valid&(~use)).sum())
 require(use.sum()>0,'X01_HF1_X2_EMPTY_REPORTED')
 return dict(y=(e[use]>5).astype(int),score=sc[use],subject=df.subject.to_numpy(str)[use],n_valid=n_valid,n_not_reported=n_not,n_reported=int(use.sum()),n_subjects=int(df.subject[use].nunique()))

def summary(label,arm,src,sid,draw,flag='ALL'):
 auc,pr=metrics(src['y'],src['score'],src['subject'],ids=sid)
 cc=draw_counts(draw,sid)
 aucs,aps=metric_draws(src['y'],src['score'],src['subject'],cc,sid)
 lo,hi=point_ci(aucs);plo,phi=point_ci(aps)
 return dict(dataset=label,arm=arm,method='COMBINED',auroc=auc,auroc_ci_low=lo,auroc_ci_high=hi,auprc=pr,auprc_ci_low=plo,auprc_ci_high=phi,n_subjects=src['n_subjects'],n_ecg_valid_windows=src['n_valid'],n_reported_windows=src['n_reported'],n_excluded_not_reported=src['n_not_reported'],analysis_class=CLASS)

def reliability(src,arm,label):
 ids=sorted(set(src['subject']),key=canonical);s=src['subject'];y=src['y'];p_bad=1-np.asarray(src['score'],float)
 by={v:i for i,v in enumerate(ids)};idx=np.asarray([by[x] for x in s]);cnt=np.bincount(idx);w=1./cnt[idx]
 b=np.minimum(np.asarray(np.floor(p_bad*10),int),9)
 rows=[]
 for i in range(10):
  m=b==i;total=w[m].sum()
  rows.append(dict(dataset=label,arm=arm,bin=i,bin_lower=i/10,bin_upper=(i+1)/10,mean_predicted_error_probability=float(np.average(p_bad[m],weights=w[m])) if total else np.nan,observed_error_frequency=float(np.average(y[m],weights=w[m])) if total else np.nan,n_windows=int(m.sum()),n_subjects=len(set(s[m])),analysis_class=CLASS))
 x=logit(np.clip(p_bad,1e-6,1-1e-6)).reshape(-1,1)
 model=LogisticRegression(penalty=None,solver='lbfgs',max_iter=200)
 require(np.unique(y).size==2,'X01_HF1_X2_CALIBRATION_ONE_CLASS')
 model.fit(x,y,sample_weight=w)
 calib=dict(dataset=label,arm=arm,slope=float(model.coef_[0,0]),intercept=float(model.intercept_[0]),n_subjects=len(ids),n_windows=len(s),analysis_class=CLASS)
 return rows,calib

def calculate(root,a,b,s,sa,sb,source):
 results=[];bins=[];cal=[];ranges=[];paired=[]
 pair0=sa.valid[0]&sb.valid[0]
 for arm in ('WELCH','CNN'):
  sc=source[arm];valid=np.asarray(sc['valid'],bool);missing=np.asarray(sc['missing'],bool)
  src=collection(s,sc['scores']['COMBINED'],sc['error'],valid,missing)
  if arm=='WELCH':
   frozen=(numeric(s,'y_error_gt5')>0.5)
   use=valid&(~missing)&np.isfinite(sc['error'])&np.isfinite(sc['scores']['COMBINED'])
   require(np.array_equal(src['y'],frozen[use].astype(int)),'X01_HF1_X2_DALIA_T03_LABEL_COUNTS_MISMATCH')
  sids=sorted(set(src['subject']),key=canonical);sd=draws(sids,stream=0)
  results.append(summary('S',arm,src,sids,sd));r,c=reliability(src,arm,'S');bins.extend(r);cal.append(c)
  tar={}
  for dev,df,sh in [('T_E4',a,sa),('T_GW5',b,sb)]:
   target=collection(df,numeric(df,'score_'+arm+'_COMBINED'),sh.error(0,arm),pair0,sh.missing(arm))
   tar[dev]=target
   ids=sorted(set(target['subject']),key=canonical);td=draws(ids,stream=1)
   results.append(summary(dev,arm,target,ids,td));r,c=reliability(target,arm,dev);bins.extend(r);cal.append(c)
  common=pair0&~sa.missing(arm)&~sb.missing(arm)&np.isfinite(sa.error(0,arm))&np.isfinite(sb.error(0,arm))
  xs=[]
  for dev,df,sh in [('T_E4',a,sa),('T_GW5',b,sb)]:
   xs.append(collection(df,numeric(df,'score_'+arm+'_COMBINED'),sh.error(0,arm),common,np.zeros(len(common),bool)))
  ids=sorted(set(xs[0]['subject']),key=canonical);require(set(xs[0]['subject'])==set(xs[1]['subject']),'X01_HF1_X2_PAIRED_SUBJECTS_DIFFER')
  d0=draws(ids,stream=1);cc=draw_counts(d0,ids)
  aval=metrics(xs[0]['y'],xs[0]['score'],xs[0]['subject'])[0];bval=metrics(xs[1]['y'],xs[1]['score'],xs[1]['subject'])[0]
  a_boot,_=metric_draws(xs[0]['y'],xs[0]['score'],xs[0]['subject'],cc,ids)
  b_boot,_=metric_draws(xs[1]['y'],xs[1]['score'],xs[1]['subject'],cc,ids)
  dd=b_boot-a_boot
  lo,hi=point_ci(dd)
  paired.append(dict(arm=arm,delta_device_auroc=bval-aval,ci_low=lo,ci_high=hi,n_subjects=len(ids),n_paired_reported_windows=int(common.sum()),analysis_class=CLASS))
  for dev,df,sh in [('T_E4',a,sa),('T_GW5',b,sb)]:
   z=[]
   for de in range(-4,5):
    for dg in range(-4,5):
     delta=de if dev=='T_E4' else dg
     mask=sa.valid[de]&sb.valid[dg]
     target=collection(df,numeric(df,'score_'+arm+'_COMBINED'),sh.error(delta,arm),mask,sh.missing(arm))
     try:v=metrics(target['y'],target['score'],target['subject'])[0]
     except RuntimeError as exc:
      if 'ONE_CLASS' not in str(exc):raise
      v=float('nan')
     z.append(v)
   finite=np.asarray(z,dtype=float);finite=finite[np.isfinite(finite)]
   ranges.append(dict(device=dev,arm=arm,method='COMBINED',auroc_min_81=float(np.min(finite)) if len(finite) else np.nan,auroc_max_81=float(np.max(finite)) if len(finite) else np.nan,n_grid=81,n_undefined_one_class=81-len(finite),reason='ONE_CLASS_AT_SHIFT' if len(finite)<81 else 'NONE',analysis_class=CLASS))
 print('X01_HF1_X2_COMPLETE scores=2 bootstrap=2000 grid=81',flush=True)
 return {'X2_discrimination.csv':pd.DataFrame(results),'X2_delta_device_paired.csv':pd.DataFrame(paired),'X2_reliability_10bins.csv':pd.DataFrame(bins),'X2_calibration.csv':pd.DataFrame(cal),'X2_auroc_ranges_81.csv':pd.DataFrame(ranges)}
