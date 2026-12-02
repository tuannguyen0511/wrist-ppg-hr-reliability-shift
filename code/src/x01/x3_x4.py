"""X3 and X4 on locked derived pairs. No source signals or model inference."""
import pathlib
import numpy as np
import pandas as pd
from stats import subject_draw_ids,subject_boot_median,percentile_ci
from verify import require
CLASS='EXPLORATORY_POST_G3'
FEATURES=['SC','R21','SE','SK','KU','AC','A_RMS','A_SDMAX','A_SC','A_DIST']
PAIRED_KEY=['subject','session_index','window_i']

def paired(root):
 d=pd.read_csv(pathlib.Path(root)/'outputs/T04/windows_galaxy.csv',low_memory=False,keep_default_na=False)
 req=set(PAIRED_KEY+FEATURES+['score_WELCH_COMBINED','score_CNN_COMBINED','ecg_valid','device_present','kept_WELCH_COMBINED','kept_CNN_COMBINED','activity','device','subject'])
 require(req<=set(d.columns),'X01_REQUIRED_GALAXY_COLUMNS_MISSING:'+','.join(sorted(req-set(d.columns))))
 a=d[d.device=='e4'].sort_values(PAIRED_KEY).reset_index(drop=True)
 b=d[d.device=='galaxy'].sort_values(PAIRED_KEY).reset_index(drop=True)
 require(len(a)==len(b) and (a[PAIRED_KEY].to_numpy()==b[PAIRED_KEY].to_numpy()).all(),'X01_GALAXY_PAIRED_KEYS_MISMATCH')
 require(a.subject.nunique()==b.subject.nunique()==23,'X01_SUBJECT_COUNT_MISMATCH')
 require((a.activity==b.activity).all(),'X01_PAIRED_ACTIVITY_LABEL_MISMATCH')
 return a,b

def yes(a):
 return a.astype(str).str.upper().isin(['YES','TRUE','1']).to_numpy()

def valid_pair(a,b):
 return yes(a.ecg_valid)&yes(b.ecg_valid)&yes(a.device_present)&yes(b.device_present)

def smd(x,y):
 x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
 ok=np.isfinite(x)&np.isfinite(y)
 x=x[ok];y=y[ok]
 require(len(x)>1,'X01_X3_FEATURE_INSUFFICIENT_PAIRS')
 vx=np.var(x,ddof=1);vy=np.var(y,ddof=1)
 pool=np.sqrt((vx+vy)/2.)
 return (float((np.mean(y)-np.mean(x))/pool) if pool>0 else np.nan),int(len(x))

def ks_distance(x,y):
 a=np.sort(np.asarray(x,float));b=np.sort(np.asarray(y,float))
 a=a[np.isfinite(a)];b=b[np.isfinite(b)]
 require(len(a)>0 and len(b)>0,'X01_X3_EMPTY_SCORES')
 grid=np.unique(np.concatenate((a,b)))
 return float(np.max(np.abs(np.searchsorted(a,grid,side='right')/len(a)-np.searchsorted(b,grid,side='right')/len(b))))

def _subject_counts(subject_ids,draw_ids,ids):
 """Numerical subject ID map. Never binary-search unsorted ID strings."""
 by={str(s):i for i,s in enumerate(ids)}
 if len(by)!=len(ids):raise RuntimeError('X01_BOOTSTRAP_DUPLICATE_ID')
 return np.asarray([[np.count_nonzero(np.asarray(row)==s) for s in ids] for row in draw_ids],dtype=float)

def _smd_bootstrap(x,y,subject,ids,draws):
 x=np.asarray(x,float);y=np.asarray(y,float);sub=np.asarray(subject,dtype=str)
 ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok];sub=sub[ok]
 stats=[]
 for s in ids:
  m=sub==s
  stats.append([m.sum(),np.sum(x[m]),np.sum(y[m]),np.dot(x[m],x[m]),np.dot(y[m],y[m])])
 q=np.asarray(stats,float)
 n=draws@q[:,0];sx=draws@q[:,1];sy=draws@q[:,2]
 vx=((draws@q[:,3])-sx**2/n)/(n-1)
 vy=((draws@q[:,4])-sy**2/n)/(n-1)
 den=np.sqrt(np.maximum((vx+vy)/2,0))
 out=(sy-sx)/n/den
 if not np.isfinite(out).all():raise RuntimeError('X01_X3_SMD_BOOTSTRAP_NONFINITE')
 return percentile_ci(out)

def _ks_bootstrap(x,y,subject,ids,draws):
 x=np.asarray(x,float);y=np.asarray(y,float);subject=np.asarray(subject,dtype=str)
 ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok];subject=subject[ok]
 grid=np.unique(np.concatenate((x,y)))
 ca=[];cb=[];n=[]
 for s in ids:
  ax=np.sort(x[subject==s]);by=np.sort(y[subject==s])
  ca.append(np.searchsorted(ax,grid,side='right'))
  cb.append(np.searchsorted(by,grid,side='right'))
  n.append(len(ax))
 A=np.asarray(ca,dtype=np.float32);B=np.asarray(cb,dtype=np.float32)
 den=np.asarray(n,dtype=float);res=[]
 for start in range(0,len(draws),32):
  z=draws[start:start+32]
  count=z@den
  if np.any(count<=0):raise RuntimeError('X01_X3_KS_BOOTSTRAP_ZERO_DENOMINATOR')
  diff=(z@A-z@B)/count[:,None]
  res.extend(np.max(np.abs(diff),axis=1))
 return percentile_ci(res)

def x3(a,b,n_boot=2000):
 mask=valid_pair(a,b)
 sub=a.loc[mask,'subject'].astype(str).to_numpy()
 ids=sorted(set(sub),key=lambda s:int(s[1:]))
 draws=subject_draw_ids(ids,n_boot=n_boot)
 counts=_subject_counts(sub,draws,ids)
 subjects=len(ids)
 rows=[]
 for f in FEATURES:
  x=pd.to_numeric(a.loc[mask,f],errors='coerce').values
  y=pd.to_numeric(b.loc[mask,f],errors='coerce').values
  val,n=smd(x,y)
  lo,hi=_smd_bootstrap(x,y,sub,ids,counts)
  rows.append(dict(feature=f,smd_gw5_minus_e4=val,ci_low=lo,ci_high=hi,n_subjects=subjects,n_paired_windows=n,unit='unitless',bootstrap_draws=n_boot,bootstrap_seed=20261123,analysis_class=CLASS))
 sk=[]
 for arm in ('WELCH','CNN'):
  col='score_'+arm+'_COMBINED'
  s1=pd.to_numeric(a.loc[mask,col],errors='coerce').values
  s2=pd.to_numeric(b.loc[mask,col],errors='coerce').values
  finite=np.isfinite(s1)&np.isfinite(s2)
  require(finite.sum()>0,'X01_X3_SCORE_MISSING:'+arm)
  val=ks_distance(s1[finite],s2[finite])
  lo,hi=_ks_bootstrap(s1[finite],s2[finite],sub[finite],ids,counts)
  sk.append(dict(arm=arm,method='COMBINED',ks_distance=val,ci_low=lo,ci_high=hi,n_subjects=subjects,n_paired_windows=int(finite.sum()),unit='unitless',bootstrap_draws=n_boot,bootstrap_seed=20261123,analysis_class=CLASS))
 return pd.DataFrame(rows),pd.DataFrame(sk)

def x4(root,a,b):
 # Frozen E1 uses the full paired ECG-valid denominator, including device-absent windows.
 pairs=yes(a.ecg_valid)&yes(b.ecg_valid)
 old=pd.read_csv(pathlib.Path(root)/'outputs/T04/secondary_per_subject_activity.csv',keep_default_na=False)
 must={'device','arm','method','scope','p90_bpm','ecg_valid_windows','reported_windows'}
 require(must<=set(old.columns),'X01_X4_FROZEN_PER_SUBJECT_SOURCE_MISSING')
 rows=[]
 for sid in sorted(a.subject.unique(),key=lambda s:int(s[1:])):
  pair=pairs&(a.subject.to_numpy()==sid)
  n=int(pair.sum());require(n>0,'X01_X4_NO_PAIRED_VALID_WINDOWS:'+sid)
  dat={}
  for dev,df in [('T_E4',a),('T_GW5',b)]:
   keep=yes(df.loc[pair,'kept_WELCH_COMBINED'])
   dat[dev+'_e1_pp']=float(100*np.mean(keep))
   q=old[(old.device==dev)&(old.arm=='WELCH')&(old.method=='COMBINED')&(old.scope=='SUBJECT_'+sid)]
   require(len(q)==1,'X01_X4_FROZEN_SUBJECT_E2_NOT_UNIQUE:'+sid+':'+dev)
   p90=pd.to_numeric(q.iloc[0]['p90_bpm'],errors='coerce')
   require(np.isfinite(p90),'X01_X4_FROZEN_SUBJECT_E2_NOT_AVAILABLE:'+sid+':'+dev)
   dat[dev+'_e2_bpm']=float(p90)
  rows.append(dict(subject=sid,paired_ecg_valid_windows=n,e1_e4_pp=dat['T_E4_e1_pp'],e1_gw5_pp=dat['T_GW5_e1_pp'],delta_device_e1_pp=dat['T_GW5_e1_pp']-dat['T_E4_e1_pp'],e2_e4_bpm=dat['T_E4_e2_bpm'],e2_gw5_bpm=dat['T_GW5_e2_bpm'],delta_device_e2_bpm=dat['T_GW5_e2_bpm']-dat['T_E4_e2_bpm'],analysis_class=CLASS))
 d=pd.DataFrame(rows)
 # Identity check: per-subject coverage must reproduce the frozen T04-HF6 E1 point.
 frozen=pd.read_csv(pathlib.Path(root)/'outputs/T04_HF6/endpoints_primary.csv',keep_default_na=False)
 for dev,col in [('T_E4','e1_e4_pp'),('T_GW5','e1_gw5_pp')]:
  q=frozen[(frozen.scope=='ALL')&(frozen.arm=='WELCH')&(frozen.method=='COMBINED')&(frozen.endpoint=='E1')&(frozen.quantity==dev)]
  require(len(q)==1,'X01_X4_FROZEN_E1_ENDPOINT_MISSING:'+dev)
  require(abs(float(q.iloc[0].value)-float(d[col].mean()))<1e-9,'X01_X4_FROZEN_E1_IDENTITY_FAIL:'+dev)
 print('X01_X4_FROZEN_E1_IDENTITY_PASS 2/2 tol=1e-9',flush=True)
 draws=subject_draw_ids(d.subject)
 summ=[]
 for label,field,unit in [('E1','delta_device_e1_pp','pp'),('E2','delta_device_e2_bpm','bpm')]:
  vals=d.set_index('subject')[field].to_dict()
  boot=subject_boot_median(vals,draws)
  lo,hi=percentile_ci(boot)
  v=d[field].to_numpy(float)
  summ.append(dict(endpoint=label,quantity='delta_device',n_subjects=len(v),n_paired_windows=int(d.paired_ecg_valid_windows.sum()),n_negative=int(np.sum(v<0)),median=float(np.median(v)),q1=float(np.quantile(v,.25)),q3=float(np.quantile(v,.75)),ci_low=lo,ci_high=hi,unit=unit,bootstrap_draws=len(draws),bootstrap_seed=20261123,analysis_class=CLASS))
 return d,pd.DataFrame(summ)

def plot(root,features,subjects):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 out=pathlib.Path(root);out.mkdir(parents=True,exist_ok=True)
 colors={'blue':'#0072B2','orange':'#D55E00'}
 f,ax=plt.subplots(figsize=(8,5))
 ax.barh(features.feature,features.smd_gw5_minus_e4,color=colors['blue'])
 ax.errorbar(features.smd_gw5_minus_e4,features.feature,
   xerr=np.vstack([features.smd_gw5_minus_e4-features.ci_low,features.ci_high-features.smd_gw5_minus_e4]),
   fmt='none',ecolor='#222222',capsize=2,elinewidth=1)
 ax.axvline(0,color='#444444',lw=.8)
 ax.set(xlabel='GW5 − E4 standardised mean difference (unitless)',ylabel='COMBINED feature',title=f'X3: paired feature shift (95% CI, n={int(features.n_subjects.iloc[0])} subjects)')
 f.tight_layout();f.savefig(out/'X3_feature_shift.pdf');f.savefig(out/'X3_feature_shift.png',dpi=600);plt.close(f)
 f,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
 ys=np.arange(len(subjects))
 for ax,field,unit,col in [(axes[0],'delta_device_e1_pp','pp',colors['blue']),(axes[1],'delta_device_e2_bpm','bpm',colors['orange'])]:
  ax.scatter(subjects[field],ys,s=19,color=col)
  ax.axvline(0,color='#444444',lw=.8,linestyle='--')
  ax.set_xlabel('GW5 − E4 ('+unit+')');ax.grid(axis='x',alpha=.2)
 axes[0].set_yticks(ys,subjects.subject);axes[0].invert_yaxis()
 f.suptitle(f'X4: subject-level Δdevice (n={len(subjects)} subjects)')
 f.tight_layout();f.savefig(out/'X4_subject_heterogeneity.pdf');f.savefig(out/'X4_subject_heterogeneity.png',dpi=600);plt.close(f)
