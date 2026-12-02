"""X5 exploratory nested LOSO L2 logistic oracle and E4->GW5 transfer.

No frozen G2 estimator, threshold, or output is modified.
"""
from __future__ import annotations
import json,hashlib,pathlib
import numpy as np,pandas as pd
from core import CLASS,FEATURES,B,SEED,canonical,require,numeric,draws,draw_counts,point_ci,no_write_replace,sha
from x1 import _q90_draws
C_GRID=(.01,.1,1.,10.)

def features(df):return np.asarray(df[FEATURES].apply(pd.to_numeric,errors='coerce'),float)

def nested_fit(x,y,s,fit_model,score_model,holdout):
 """Inner LOSO on outer training only. Metric: subject-mean log-loss (T03 convention)."""
 s=np.asarray(s,dtype=str);ids=sorted(set(s),key=canonical)
 require(holdout not in ids and len(ids)==22,'X01_HF1_X5_OUTER_SPLIT_INVALID')
 cv=[]
 for c in C_GRID:
  losses=[]
  for inner in ids:
   tr=s!=inner;te=~tr
   require(holdout not in set(s[tr]) and holdout not in set(s[te]),'X01_HF1_X5_LEAKAGE_HELDOUT_IN_INNER')
   require(inner not in set(s[tr]),'X01_HF1_X5_INNER_ID_LEAKAGE')
   model=fit_model(x[tr],y[tr],c)
   p=np.clip(score_model(model,x[te]),1e-8,1-1e-8)
   loss=-(1-y[te])*np.log(p)-y[te]*np.log(1-p)
   losses.append(float(np.mean(loss)))
  cv.append(float(np.mean(losses)))
 best=float(C_GRID[int(np.argmin(cv))]);model=fit_model(x,y,best)
 return model,best,dict(zip(map(str,C_GRID),cv))

def serialized_model(model,heldout,c,loss,kind,train_ids):
 imp,scaler,reg=model
 return dict(analysis_class=CLASS,scenario=kind,outer_heldout=heldout,inner_subjects=list(train_ids),best_C=c,inner_mean_log_loss=loss,imputer_statistics=np.asarray(imp.statistics_).tolist(),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),coef=reg.coef_.tolist(),intercept=reg.intercept_.tolist(),classes=reg.classes_.tolist(),fit_method='L2 logistic, liblinear, median imputation and standard scaling within each fold')

def eval_new(df,shift,score,valid,arm,tau,rank_keep,quantile,cnt,ids):
 sub=df.subject.to_numpy(str);indices=numeric(df,'t_start_utc_ms')
 score=np.asarray(score,float);miss=shift.missing(arm)|(~np.isfinite(score));valid=np.asarray(valid,bool)
 require(all(np.any(valid&(sub==sid)) for sid in ids),'X01_HF1_X5_NO_VALID_SUBJECT')
 cv=np.asarray([np.sum(valid&(sub==sid)&~miss&(score>=tau))/np.sum(valid&(sub==sid)) for sid in ids])
 e1=100*float(np.mean(cv));b1=100*(cnt@cv/cnt.sum(axis=1))
 keep,cov=rank_keep(score,sub,indices,valid,miss,.8)
 er=shift.error(0,arm)
 e2=float(quantile(er[keep],sub[keep],.9))
 ss=np.zeros(len(score),float)
 for sid in ids:
  k=keep&(sub==sid)
  if k.any():ss[k]=1./np.sum(k)
 b2=_q90_draws(er,sub,keep,ss,ids,cnt)
 return dict(E1=e1,E2=e2,E1_boot=b1,E2_boot=b2,n_valid=int(valid.sum()),n_reported=int(np.sum(valid&~miss)),n_kept=int(keep.sum()))

def calc_range(df,shift,all_valid,score,tau,arm,rank_keep,quantile):
 ids=sorted(df.subject.unique(),key=canonical)
 sub=df.subject.to_numpy(str);idx=numeric(df,'t_start_utc_ms');miss=shift.missing(arm)|(~np.isfinite(score))
 e1=[];e2=[]
 for de in range(-4,5):
  for dg in range(-4,5):
   valid=all_valid(de,dg)
   cov=np.asarray([np.sum(valid&(sub==sid)&~miss&(score>=tau))/np.sum(valid&(sub==sid)) for sid in ids])
   e1.append(float(100*np.mean(cov)))
   sel,_=rank_keep(score,sub,idx,valid,miss,.8)
   delta=de if str(df.device.iloc[0])=='e4' else dg
   e2.append(float(quantile(shift.error(delta,arm)[sel],sub[sel],.9)))
 return dict(e1_min_81=min(e1),e1_max_81=max(e1),e2_min_81=min(e2),e2_max_81=max(e2))

def calculate(root,out,a,b,sa,sb,rank_keep,quantile,score_threshold,fit_model,score_model):
 # X5's error label uses WELCH HR; oracle and transfer do not train CNN.
 arm='WELCH'
 x={'T_E4':features(a),'T_GW5':features(b)}
 pair=sa.valid[0]&sb.valid[0]
 target={'T_E4':(a,sa),'T_GW5':(b,sb)}
 ids=sorted(a.subject.unique(),key=canonical);require(len(ids)==23,'X01_HF1_X5_NOT_23_SUBJECTS')
 predictions={}
 e4_models={};e4_meta={}
 training=[];splits=[]
 for dev,(df,sh) in target.items():
  valid=pair&~sh.missing(arm)
  # No feature-based subject exclusion; T03 median imputation handles missing feature values.
  if np.any(~np.isfinite(x[dev][valid]) & np.isinf(x[dev][valid])):raise RuntimeError('X01_HF1_X5_FEATURE_INF')
  y=(sh.error(0,arm)[valid]>5).astype(int)
  sub=df.subject.to_numpy(str)[valid];xx=x[dev][valid]
  require(len(set(sub))==23,'X01_HF1_X5_TRAINING_SUBJECT_MISSING')
  preds=np.full(len(df),np.nan)
  for sid in ids:
   tr=sub!=sid;te=sub==sid
   require(np.sum(te)>0 and set(sub[tr])==set(ids)-{sid},'X01_HF1_X5_OUTER_SPLIT_LEAKAGE')
   model,c,loss=nested_fit(xx[tr],y[tr],sub[tr],fit_model,score_model,sid)
   if dev=='T_E4':e4_models[sid]=model;e4_meta[sid]=(c,loss)
   pp=score_model(model,xx[te])
   # Align to the same eligible-row order, without touching other subjects.
   pos=np.flatnonzero(valid)[te];preds[pos]=pp
   payload=serialized_model(model,sid,c,loss,dev,sorted(set(sub[tr]),key=canonical))
   path=out/'models'/f'{dev}_{sid}.json';no_write_replace(path,json.dumps(payload,sort_keys=True,allow_nan=False,indent=2)+'\n')
   training.append(dict(device=dev,outer_heldout=sid,chosen_C=c,inner_n_folds=22,inner_min_log_loss=loss[str(c)],train_subjects=len(ids)-1,test_windows=int(len(pp)),model_sha256=sha(path),analysis_class=CLASS))
   splits.append(dict(device=dev,heldout=sid,n_inner_folds=22,heldout_in_inner_train=False,analysis_class=CLASS))
  predictions[dev]=preds
 # Within-cohort transfer: models fitted exclusively on E4 training subjects.
 transfer=np.full(len(a),np.nan)
 maskE=pair&~sa.missing(arm);xE=x['T_E4'][maskE];subE=a.subject.to_numpy(str)[maskE];yE=(sa.error(0,arm)[maskE]>5).astype(int)
 for sid in ids:
  tr=subE!=sid
  model=e4_models[sid];c,loss=e4_meta[sid]
  pos=np.flatnonzero((b.subject.to_numpy(str)==sid)&pair&~sb.missing(arm))
  transfer[pos]=score_model(model,x['T_GW5'][pos])
  path=out/'models'/f'T_E4_{sid}.json' # same E4-trained model, not fitted twice
  training.append(dict(device='TRANSFER_E4_TO_GW5',outer_heldout=sid,chosen_C=c,inner_n_folds=22,inner_min_log_loss=loss[str(c)],train_subjects=22,test_windows=int(len(pos)),model_sha256=sha(path),analysis_class=CLASS))
  splits.append(dict(device='TRANSFER_E4_TO_GW5',heldout=sid,n_inner_folds=22,heldout_in_inner_train=False,analysis_class=CLASS))
 print('X01_HF1_X5_NESTED_LOSO_PASS models='+str(len(training))+' inner_holdout_leakage=0',flush=True)
 taus={}
 for dev,(df,sh) in target.items():
  sc=predictions[dev]
  tau,cov=score_threshold(sc,df.subject.to_numpy(str),pair,sh.missing(arm)|~np.isfinite(sc),.8)
  taus[dev]=float(tau)
 # E4 derived tau applied to transfer GW5 (never fit tau on GW5).
 taus['TRANSFER_T_GW5']=taus['T_E4']
 cnt=draw_counts(draws(ids,stream=1),ids)
 records=[];ranges=[];ret={}
 for label,dev,df,sh,score,tau in [('ORACLE','T_E4',a,sa,predictions['T_E4'],taus['T_E4']),('ORACLE','T_GW5',b,sb,predictions['T_GW5'],taus['T_GW5']),('TRANSFER','T_GW5',b,sb,transfer,taus['TRANSFER_T_GW5']),('TRANSFER_E4_BASELINE','T_E4',a,sa,predictions['T_E4'],taus['T_E4'])]:
  r=eval_new(df,sh,score,pair,arm,tau,rank_keep,quantile,cnt,ids)
  ret[label,dev]=r
  # All AUCs subject-weighted and subject-bootstrap with the same 2,000 draws.
  from x2 import metrics,metric_draws
  eligible=pair&~sh.missing(arm)&np.isfinite(score)
  y=(sh.error(0,arm)[eligible]>5).astype(int)
  subid=df.subject.to_numpy(str)[eligible]
  auc=metrics(y,score[eligible],subid,ids=ids)[0]
  aucc,_=metric_draws(y,score[eligible],subid,cnt,ids)
  auc_ci_low,auc_ci_high=point_ci(aucc)
  frozen_score=numeric(df,'score_WELCH_COMBINED')
  base_ok=pair&~sh.missing(arm)&np.isfinite(frozen_score)
  frozen_sub=df.subject.to_numpy(str)[base_ok]
  frozen_y=(sh.error(0,arm)[base_ok]>5).astype(int)
  frozen_auc=metrics(frozen_y,frozen_score[base_ok],frozen_sub,ids=ids)[0]
  frozen_boot,_=metric_draws(frozen_y,frozen_score[base_ok],frozen_sub,cnt,ids)
  frozen_ci_low,frozen_ci_high=point_ci(frozen_boot)
  for ep in ('E1','E2'):
   low,high=point_ci(r[ep+'_boot'])
   old=pd.read_csv(root/'outputs/T04_HF6/grid_81.csv')
   q=old[(old.scope=='ALL')&(old.delta_e4_s==0)&(old.delta_gw5_s==0)&(old.arm==arm)&(old.method=='COMBINED')&(old.endpoint==ep)&(old.quantity==dev)]
   require(len(q)==1,'X01_HF1_X5_FROZEN_BASELINE_MISSING')
   records.append(dict(scenario=label,device=dev,endpoint=ep,value=r[ep],ci_low=low,ci_high=high,frozen_value=float(q.iloc[0].value),tau=tau,auroc=auc,auroc_ci_low=auc_ci_low,auroc_ci_high=auc_ci_high,frozen_auroc=frozen_auc,frozen_auroc_ci_low=frozen_ci_low,frozen_auroc_ci_high=frozen_ci_high,n_subjects=23,n_ecg_valid_windows=r['n_valid'],n_reported_windows=r['n_reported'],n_kept_windows=r['n_kept'],analysis_class=CLASS))
  # 81 shift grid uses fixed model and tau; GW5 own δ, E4 own δ
  def valid_grid(de,dg):return sa.valid[de]&sb.valid[dg]
  zz=calc_range(df,sh,valid_grid,score,tau,arm,rank_keep,quantile)
  ranges.append(dict(scenario=label,device=dev,**zz,n_grid=81,n_subjects=23,analysis_class=CLASS))
 # Paired transfer device effect: E4 and GW5 share bootstrap subject IDs.
 a0=ret['TRANSFER_E4_BASELINE','T_E4'];b0=ret['TRANSFER','T_GW5']
 differences=[]
 for ep in ('E1','E2'):
  dd=b0[ep+'_boot']-a0[ep+'_boot'];lo,hi=point_ci(dd)
  differences.append(dict(scenario='E4_TO_GW5_TRANSFER',endpoint=ep,delta_device=b0[ep]-a0[ep],ci_low=lo,ci_high=hi,n_subjects=23,n_paired_ecg_valid_windows=int(pair.sum()),analysis_class=CLASS))
 fixed_predictions=pd.DataFrame(dict(subject=a.subject,session_index=a.session_index,window_i=a.window_i,e4_oracle_good_score=predictions['T_E4'],gw5_oracle_good_score=predictions['T_GW5'],gw5_transfer_good_score=transfer,analysis_class=CLASS))
 print('X01_HF1_X5_COMPLETE 23_LOSO_FOR_3_SCENARIOS model_count='+str(len(training)),flush=True)
 return {'X5_results.csv':pd.DataFrame(records),'X5_ranges_81.csv':pd.DataFrame(ranges),'X5_transfer_delta.csv':pd.DataFrame(differences),'X5_model_registry.csv':pd.DataFrame(training),'X5_leakage_audit.csv':pd.DataFrame(splits),'X5_tau.csv':pd.DataFrame([dict(device=k,tau=v,analysis_class=CLASS) for k,v in taus.items()]),'X5_fixed_predictions.csv':fixed_predictions}
