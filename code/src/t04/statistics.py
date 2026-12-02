"""G2-locked plan v3 estimands. No model training, threshold adaptation, or subject exclusion."""
from __future__ import annotations
import json, pathlib
import numpy as np
import pandas as pd
from locked import require,NA,METHODS,weighted_quantile,rank_keep,sha

N_BOOT=2000;SEED=20261120

def boot_ids(n, seed=SEED):
 rng=np.random.default_rng(seed)
 return rng.integers(0,n,size=(N_BOOT,n),dtype=np.int16)

def bootstrap_p90(errors,subjects,selected,ids,draws):
 """Exact subject-weighted empirical P90 under B=2000 bootstrap draws.
 Vectorised binary search on the CDF of the original sorted selected errors.
 """
 v=np.asarray(errors,float);s=np.asarray(subjects,dtype=str);keep=np.asarray(selected,bool)&np.isfinite(v)
 ids=np.asarray(ids,dtype=str)
 s=s[keep];v=v[keep]
 if not len(v):return np.full(len(draws),np.nan)
 idx=np.searchsorted(ids,s)
 require(np.all(ids[np.minimum(idx,len(ids)-1)]==s),'BOOTSTRAP_UNKNOWN_SUBJECT')
 order=np.argsort(v,kind='stable');v=v[order];idx=idx[order]
 n=len(v);k=len(ids)
 denom=np.bincount(idx,minlength=k).astype(float)
 # Matrix of subject-specific empirical CDF counts at each sorted error.
 prefix=np.empty((k,n),dtype=np.int32)
 for j in range(k):prefix[j]=np.cumsum(idx==j,dtype=np.int32)
 counts=np.zeros((len(draws),k),dtype=np.int32)
 for j in range(k):counts[:,j]=(draws==j).sum(axis=1)
 weights=np.divide(counts,denom[None,:],out=np.zeros((len(draws),k),float),where=denom[None,:]>0)
 mass=(counts*(denom[None,:]>0)).sum(axis=1).astype(float)
 l=np.zeros(len(draws),dtype=np.int32);r=np.full(len(draws),n-1,dtype=np.int32)
 while np.any(l<r):
  mid=(l+r)//2
  cum=np.sum(weights*prefix[:,mid].T,axis=1)
  cond=(cum>=.9*mass)&(mass>0)
  r=np.where(cond,mid,r);l=np.where(cond,l,mid+1)
 return np.where(mass>0,v[l],np.nan)

def ci(draws):
 x=np.asarray(draws,float)
 if not np.isfinite(x).all():return (np.nan,np.nan)
 return tuple(float(y) for y in np.quantile(x,[.025,.975]))

def source_data(root):
 """Read frozen OOF source scores and subjects, including verified per-fold T03B checkpoints."""
 root=pathlib.Path(root);t03=root/'outputs/T03';t03b=root/'outputs/T03B'
 a=pd.read_csv(t03/'windows_dalia.csv',na_values=[NA]);subs=a.subject.to_numpy(dtype=str);win=a.window_i.to_numpy(int)
 ok=a.ecg_valid.astype(str).str.upper().eq('YES').to_numpy()
 missing=a.ppg_missing.astype(str).str.upper().eq('YES').to_numpy()
 mos=pd.read_csv(t03b/'moscato_oof_scores.csv',na_values=[NA]);cnn=pd.read_csv(t03b/'cnn_oof.csv',na_values=[NA])
 require(len(a)==len(mos)==len(cnn)==64697,'SOURCE_T03_T03B_OOF_SIZE_MISMATCH')
 require(np.array_equal(subs,mos.subject.to_numpy(dtype=str)) and np.array_equal(win,mos.window_i.to_numpy(int)),'SOURCE_OOF_ORDER_MISMATCH_MOSCATO')
 require(np.array_equal(subs,cnn.subject.to_numpy(dtype=str)) and np.array_equal(win,cnn.window_i.to_numpy(int)),'SOURCE_OOF_ORDER_MISMATCH_CNN')
 sdict={};ids=[f'S{i}' for i in range(1,16)]
 keys=['score_NONE','score_ACC','score_PPG_SQI','score_COMBINED']
 w={k.split('score_')[1]:a[k].to_numpy(float) for k in keys}
 w['MOSCATO_ADAPT']=mos.score_MOSCATO_ADAPT.to_numpy(float)
 sdict['WELCH']=dict(error=a.err_bpm.to_numpy(float),scores=w,missing=missing,source= a)
 c={k:w[k].copy() for k in ['NONE','ACC','PPG_SQI']}
 for name,dir in [('COMBINED','cnn_combined'),('MOSCATO_ADAPT','cnn_moscato')]:
  z=np.full(len(a),np.nan)
  for user in ids:
   cp=t03b/'checkpoints'/dir/(user+'.json');mp=cp.with_name(cp.name+'.manifest.json')
   require(cp.is_file() and mp.is_file(),'SOURCE_CNN_OOF_CHECKPOINT_MISSING:'+str(cp))
   m=json.loads(mp.read_text('utf8'))
   require(m.get('sha256')==sha(cp),'SOURCE_CNN_OOF_CHECKPOINT_HASH_FAIL:'+str(cp))
   payload=json.loads(cp.read_text('utf8'))
   mask=(subs==user)&ok
   require(payload['fold']['held_out']==user and len(payload['score'])==int(mask.sum()),'SOURCE_CNN_OOF_FOLD_MISMATCH:'+user)
   z[mask]=payload['score']
  c[name]=z
 sdict['CNN']=dict(error=cnn.err_CNN_bpm.to_numpy(float),scores=c,missing=~np.isfinite(cnn.HR_CNN_bpm.to_numpy(float)),source=a)
 for arm in sdict:
  sdict[arm].update(subject=subs,indices=win,valid=ok,steady=a.steady.astype(str).str.upper().eq('YES').to_numpy(),ids=ids)
 # Authoritative source points, never replaced by recomputation from downloaded data.
 su=pd.read_csv(t03/'source_arm_summary.csv',na_values=[NA]);sb=pd.read_csv(t03b/'source_arm_summary_t03b.csv',na_values=[NA])
 sdict['summary']=harmonize_locked_source_summaries(su,sb)
 return sdict

def harmonize_locked_source_summaries(t03_summary,t03b_summary):
 """Schema-only adapter: T03's source arm is implicitly WELCH.

 T03 source_arm_summary.csv predates the arm field; T03B has it.
 This adapter changes no source values, thresholds, scope or metric.
 """
 require('arm' not in t03_summary.columns,'T03_FROZEN_SOURCE_UNEXPECTED_ARM_COLUMN')
 require('arm' in t03b_summary.columns,'T03B_FROZEN_SOURCE_MISSING_ARM_COLUMN')
 for name,frame in (('T03',t03_summary),('T03B',t03b_summary)):
  require({'method','scope','coverage_at_tau','p90_bpm'} <= set(frame.columns),name+'_FROZEN_SOURCE_SCHEMA_MISMATCH')
 require(set(t03_summary.method.astype(str))=={'NONE','ACC','PPG_SQI','COMBINED'},'T03_FROZEN_SOURCE_METHOD_SET_MISMATCH')
 require(set(t03b_summary.arm.astype(str))=={'WELCH','CNN'},'T03B_FROZEN_SOURCE_ARM_SET_MISMATCH')
 require(set(t03b_summary[t03b_summary.arm=='WELCH'].method.astype(str))=={'MOSCATO_ADAPT'},'T03B_WELCH_SOURCE_METHOD_SET_MISMATCH')
 a=t03_summary.copy(deep=True)
 a.insert(0,'arm','WELCH')
 merged=pd.concat([a,t03b_summary],ignore_index=True)
 require(not merged.duplicated(subset=['arm','scope','method']).any(),'FROZEN_SOURCE_DUPLICATE_ARM_SCOPE_METHOD')
 return merged

def get_locked_source_point(source,arm,method,measure,scope='ALL'):
 tab=source['summary']
 q=tab[(tab.arm==arm)&(tab.method==method)&(tab.scope==scope)]
 require(len(q)==1,'LOCKED_SOURCE_SUMMARY_MISSING:'+arm+':'+method)
 key='coverage_at_tau' if measure=='E1' else 'p90_bpm'
 return float(q.iloc[0][key]) if np.isfinite(pd.to_numeric(q.iloc[0][key],errors='coerce')) else np.nan

def source_bootstrap(source,arm,method,draws):
 d=source[arm];s=d['subject'];ids=d['ids'];valid=d['valid'];score=d['scores'][method]
 errors=d['error'];missing=d['missing']
 sel,actual=rank_keep(score,s,d['indices'],valid,missing,.8)
 out_e2=bootstrap_p90(errors,s,sel,ids,draws)
 from collections import Counter
 # E1 source tau coverage uses locked threshold from final JSON, passed separately by caller.
 return out_e2

def summary_point(error,subject,score,indices,paired_valid,missing,tau,ids,draws,compute_ci=True):
 sub=np.asarray(subject,dtype=str);valid=np.asarray(paired_valid,bool);sc=np.asarray(score,float)
 miss=np.asarray(missing,bool)
 if any(np.sum(valid&(sub==sid))==0 for sid in ids):
  raise RuntimeError('ECG_VALID_DENOMINATOR_ZERO_FOR_SUBJECT')
 if tau is not None:
  numer=np.isfinite(sc)&(sc>=tau)&(~miss)&valid
  cv=np.asarray([np.sum(numer&(sub==sid))/np.sum(valid&(sub==sid)) for sid in ids],float)
  coverage=float(np.mean(cv));boot_cov=np.mean(cv[draws],axis=1)
 else:coverage=np.nan;boot_cov=np.full(len(draws),np.nan)
 try:
  sel,rank_cov=rank_keep(sc,sub,indices,valid,miss,.8)
  p90=weighted_quantile(np.asarray(error)[sel],sub[sel],.9)
  ci_e2=bootstrap_p90(error,sub,sel,ids,draws) if compute_ci else np.full(len(draws),np.nan)
  reason='NONE'
 except RuntimeError as exc:
  # E1 remains estimable even when 80% E2 rank coverage is unreachable.
  sel=np.zeros(len(sc),bool);rank_cov=np.nan;p90=np.nan
  ci_e2=np.full(len(draws),np.nan);reason=str(exc)
 return dict(E1=coverage,E1_boot=boot_cov,E2=p90,E2_boot=ci_e2,
             rank_coverage=rank_cov,selected=sel,reason=reason)

def check_flags(delta_estimates,delta_lows,delta_highs,threshold):
 a=np.asarray(delta_estimates,float);lo=np.asarray(delta_lows,float);hi=np.asarray(delta_highs,float)
 if not (len(a)==len(lo)==len(hi)==81 and np.isfinite(a).all() and np.isfinite(lo).all() and np.isfinite(hi).all()):return 'NOT_AVAILABLE','NOT_AVAILABLE'
 return ('YES' if np.all((lo>0)|(hi<0)) else 'NO', 'YES' if np.all(np.abs(a)>=threshold) else 'NO')

def secondary_group_tables(left,right,source,models,zero_shift=None):
 """Descriptive secondary metrics using the frozen 80% rank rule, without new fitting."""
 from locked import weighted_quantile,rank_keep
 import numpy as np
 import pandas as pd
 base=left.reset_index(drop=True);ref=right.reset_index(drop=True)
 if zero_shift is None:
  paired=np.array([bool(x['0'][0]) and bool(y['0'][0]) for x,y in zip(base.ecg_shifts,ref.ecg_shifts)])
 else:paired=np.asarray(zero_shift,bool)
 records=[];curves=[];availability=[]
 for device,table in [('T_E4',base),('T_GW5',ref)]:
  sub=table.subject.to_numpy(dtype=str);idx=table.t_start_utc_ms.to_numpy(float)
  activity=table.activity.astype(str).to_numpy();steady=table.steady.to_numpy(bool)
  pres=table.device_present.to_numpy(bool)
  for (sid,sess),g in table.groupby(['subject','session_index'],sort=False):
   ids=g.index.to_numpy()
   valid=paired[ids]
   availability.append(dict(subject=sid,session_index=int(sess),session_label=str(g.iloc[0]['session']),
    device=device,total_windows=int(len(ids)),ecg_valid_windows=int(valid.sum()),
    ecg_valid_fraction=float(valid.mean()),device_absent_windows=int((~pres[ids]).sum()),
    device_absent_fraction=float((~pres[ids]).mean())))
  scopes={'ALL':np.ones(len(table),bool),'STEADY':steady}
  for s in np.unique(sub):scopes['SUBJECT_'+s]=(sub==s)
  for act in np.unique(activity):scopes['ACTIVITY_'+act]=(activity==act)
  for arm in ['WELCH','CNN']:
   hr=table.HR_PPG_welch.to_numpy(float) if arm=='WELCH' else table.HR_CNN.to_numpy(float)
   href=np.array([float(z['0'][1]) if z['0'][1] is not None else np.nan for z in table.ecg_shifts])
   err=np.abs(hr-href)
   miss=(~pres)|(~np.isfinite(hr))
   for method in ['NONE','ACC','PPG_SQI','COMBINED','MOSCATO_ADAPT']:
    scores=table['score_'+arm+'_'+method].to_numpy(float)
    for name,scopemask in scopes.items():
     mask=paired&scopemask
     if mask.sum()==0:
      records.append(dict(device=device,arm=arm,method=method,scope=name,reason='NOT_AVAILABLE; zero ECG-valid paired windows'))
      continue
     try:
      chosen,cov=rank_keep(scores,sub,idx,mask,miss,.8)
      e=err[chosen];ss=sub[chosen]
      row=dict(device=device,arm=arm,method=method,scope=name,ecg_valid_windows=int(mask.sum()),
               reported_windows=int(np.sum(mask&(~miss))),kept_windows=int(chosen.sum()),
               rank_coverage=float(cov),p90_bpm=weighted_quantile(e,ss,.9),
               mae_bpm=float(np.mean([np.mean(e[ss==a]) for a in np.unique(ss)])),
               median_absolute_error_bpm=weighted_quantile(e,ss,.5))
      records.append(row)
     except RuntimeError as exc:
      records.append(dict(device=device,arm=arm,method=method,scope=name,ecg_valid_windows=int(mask.sum()),reason='NOT_AVAILABLE; '+str(exc)))
    for target in np.arange(.6,1.001,.01):
     mask=paired
     try:
      kept,cov=rank_keep(scores,sub,idx,mask,miss,float(round(target,2)))
      curves.append(dict(device=device,arm=arm,method=method,target_coverage=float(round(target,2)),
        actual_coverage=cov,kept_windows=int(kept.sum()),p90_bpm=weighted_quantile(err[kept],sub[kept],.9)))
     except RuntimeError as exc:
      curves.append(dict(device=device,arm=arm,method=method,target_coverage=float(round(target,2)),
        p90_bpm=np.nan,reason='NOT_AVAILABLE; '+str(exc)))
  print('T04_SECONDARY_DEVICE_DONE '+device,flush=True)
 return pd.DataFrame(records),pd.DataFrame(curves),pd.DataFrame(availability)
