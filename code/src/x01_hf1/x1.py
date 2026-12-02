"""Erratum E1: direct activity standardisation on frozen derived windows."""
from __future__ import annotations
import json,pathlib
import numpy as np,pandas as pd
from core import FEATURES,B,SEED,CLASS,canonical,require,numeric,yes,draws,draw_counts,point_ci

# Verified against UCI PPG-DaLiA readme.pdf, Section II, printed page 2.
DALIA={0:'transient',1:'sitting',2:'stairs',3:'table soccer',4:'cycling',5:'driving',6:'lunch break',7:'walking',8:'working'}
DA_ST={'sitting','driving','working'}
GA_ST={'baseline','adaptation','meditation-1','meditation-2','keyboard-typing','mobile-typing','screen-reading','standing','tsst-prep','tsst-speech','ssst-prep','ssst-sing',*(f'rest-{i}' for i in range(1,6))}
GA_EX={'jogging','running'}
GROUPS=['STATIONARY','WALKING']

def activity_group(df,dataset,lunch=False):
 if dataset=='S':
  aa=numeric(df,'activity')
  require(np.isfinite(aa).all() and np.all(aa==np.round(aa)),'X01_HF1_DALIA_ACTIVITY_CODE_NONINTEGER')
  codes=set(map(int,np.unique(aa)))
  require(codes<=set(DALIA),'X01_HF1_DALIA_ACTIVITY_CODE_UNKNOWN')
  labels=np.array([DALIA[int(i)] for i in aa],dtype=object)
  stat=DA_ST|({'lunch break'} if lunch else set())
 else:
  labels=df.activity.astype(str).to_numpy();known=GA_ST|GA_EX|{'walking'}
  require(set(labels)<=known,'X01_HF1_GALAXY_UNKNOWN_ACTIVITY:'+','.join(sorted(set(labels)-known)))
  stat=GA_ST
 out=np.full(len(labels),'EXCLUDED',dtype=object)
 out[np.isin(labels,list(stat))]='STATIONARY';out[labels=='walking']='WALKING'
 return labels,out

def galaxy_composition(a,b):
 _,ga=activity_group(a,'T');_,gb=activity_group(b,'T')
 n={g:int(np.sum(ga==g)+np.sum(gb==g)) for g in GROUPS}
 require(all(v>0 for v in n.values()),'X01_HF1_GALAXY_GROUP_ZERO')
 return {k:float(v/sum(n.values())) for k,v in n.items()},n

def get_tau(root,arm):
 if arm=='WELCH':return float(json.loads((root/'outputs/T03/thresholds.json').read_text())['COMBINED']['tau'])
 return float(json.loads((root/'outputs/T03B/thresholds_t03b.json').read_text())['CNN']['COMBINED']['tau'])

def _q90_draws(error,sub,selected,weights,ids,counts):
 """Subject-conditional selected weighted-CDF, resampled by explicit IDs."""
 e=np.asarray(error,float);sub=np.asarray(sub,dtype=str);sel=np.asarray(selected,bool)&np.isfinite(e);w=np.asarray(weights,float)
 e=e[sel];sub=sub[sel];w=w[sel]
 require(len(e)>0,'X01_HF1_E2_NO_SELECTED_ERRORS')
 ids=list(ids);by={v:i for i,v in enumerate(ids)}
 ind=np.asarray([by[str(s)] for s in sub],int)
 ix=np.argsort(e,kind='stable');e=e[ix];ind=ind[ix];w=w[ix]
 n=len(e);k=len(ids)
 prefix=np.empty((k,n),np.float64)
 for j in range(k):
  q=np.where(ind==j,w,0.);tot=q.sum()
  prefix[j]=np.cumsum(q/tot) if tot>0 else 0.0
 active=np.any(prefix>0,axis=1)
 mass=(counts*active[None,:]).sum(axis=1).astype(float)
 require(np.all(mass>0),'X01_HF1_BOOTSTRAP_ALL_SELECTED_SUBJECTS_ABSENT')
 l=np.zeros(len(counts),dtype=int);r=np.full(len(counts),n-1,dtype=int)
 while np.any(l<r):
  mid=(l+r)//2
  cumul=np.einsum('ij,ij->i',counts,prefix[:,mid].T)
  cond=cumul>=.9*mass
  r=np.where(cond,mid,r);l=np.where(cond,l,mid+1)
 return e[l]

def evaluate(sub,idx,groups,valid,missing,score,err,tau,counts,ids,level,composition=None,boot=True):
 sub=np.asarray(sub,dtype=str);valid=np.asarray(valid,bool);miss=np.asarray(missing,bool)
 sc=np.asarray(score,float);e=np.asarray(err,float);g=np.asarray(groups)
 if level!='L0':valid=valid&np.isin(g,GROUPS)
 eligible=valid&np.isfinite(sc)&(~miss)
 n=len(ids);w=np.zeros(len(sc),float)
 # Equal-subject weights; each subject is retained, including missing groups.
 group_missing=0
 for sid in ids:
  mask=valid&(sub==sid)
  require(mask.any(),'X01_HF1_ACTIVITY_ZERO_VALID_SUBJECT:'+sid)
  if level=='L2':
   present=[gg for gg in GROUPS if np.any(mask&(g==gg))]
   if len(present)<len(GROUPS):group_missing+=1
   denom=sum(composition[gg] for gg in present)
   for gg in present:w[mask&(g==gg)]=composition[gg]/denom/np.sum(mask&(g==gg))/n
  else:w[mask]=1./np.sum(mask)/n
 total=w[eligible].sum()
 # Fixed rank rule: descending score, ties by subject and original index.
 require(total>=.8-1e-12,'X01_HF1_ACTIVITY_RANK_COVERAGE_UNREACHABLE')
 order=np.lexsort((sub,np.asarray(idx),-np.nan_to_num(sc,nan=-np.inf)))
 order=order[eligible[order]];c=np.cumsum(w[order]);k=int(np.argmin(np.abs(c-.8)))
 sel=np.zeros(len(sc),bool);sel[order[:k+1]]=True
 # To reproduce L0: use original equal-subject conditional selected-error CDF.
 cover=(valid&(~miss)&np.isfinite(sc)&(sc>=tau))
 cv=np.array([100*np.sum(w[cover&(sub==sid)])/np.sum(w[valid&(sub==sid)]) for sid in ids])
 e1=float(np.mean(cv))
 # For original rank selection, selected windows are weighted equally within subject.
 w_sel=np.zeros(len(sc),float)
 for sid in ids:
  ii=sel&(sub==sid)
  if not ii.any():continue
  if level=='L2':
   # Condition the direct-standardisation measure on retained rank windows.
   w_sel[ii]=w[ii]/np.sum(w[ii])
  else:w_sel[ii]=1./np.sum(ii)
 ix=np.argsort(e[sel],kind='stable');vals=e[sel][ix];weights=w_sel[sel][ix];cw=np.cumsum(weights/weights.sum());e2=float(vals[min(np.searchsorted(cw,.9,'left'),len(vals)-1)])
 result=dict(E1=e1,E2=e2,n_valid=int(valid.sum()),n_kept=int(sel.sum()),n_subjects=len(ids),n_lacking_group=group_missing)
 if boot:
  eb=np.mean(cv[None,:]*counts/counts.sum(axis=1,keepdims=True),axis=1)*len(ids) # proper weighted mean
  # equivalently: sum(count*cv)/sum(count)
  eb=np.einsum('ij,j->i',counts,cv)/counts.sum(axis=1)
  pb=_q90_draws(e,sub,sel,w_sel,ids,counts)
  result['E1_draws']=eb;result['E2_draws']=pb
 return result

def calculate(root,a,b,s,sa,sb,source,rank_keep,weighted_quantile):
 """L0 identity; L1/L2; lunch-break sensitivity; CIs at zero and ranges over 81 shifts."""
 targets={'T_E4':(a,sa),'T_GW5':(b,sb)}
 ref=pd.read_csv(root/'outputs/T04_HF6/grid_81.csv')
 comp,rawmix=galaxy_composition(a,b)
 print('X01_HF1_X1_GALAXY_GROUP_MIX '+json.dumps(comp,sort_keys=True),flush=True)
 sids=sorted(s.subject.unique(),key=canonical);tids=sorted(a.subject.unique(),key=canonical)
 c_s=draw_counts(draws(sids,stream=0),sids);c_t=draw_counts(draws(tids,stream=1),tids)
 rows=[];ranges=[];contrast=[];exclusion=[];pergroup=[]
 for sensitivity in ('MAIN','LUNCH_STATIONARY'):
  lunch=sensitivity=='LUNCH_STATIONARY'
  _,g_s=activity_group(s,'S',lunch)
  gs={}
  for dev,(df,_) in targets.items():_,gs[dev]=activity_group(df,'T')
  # L1 inclusion counts must equal sums of the frozen STEP-0 inventory.
  inventory=pd.read_csv(root/'outputs/X01/X1_activity_inventory.csv',keep_default_na=False)
  for dev,df,groups in [('S',s,g_s),('T_E4',a,gs['T_E4']),('T_GW5',b,gs['T_GW5'])]:
   for grp in ['STATIONARY','WALKING','EXCLUDED']:
    n=int((groups==grp).sum())
    inventor=inventory[(inventory.device==('E4' if dev=='S' else dev))]
    actual_inv=0
    for _,ir in inventor.iterrows():
     lab=str(ir.activity_label)
     if dev=='S':
      code=int(float(lab));name=DALIA[code]
      expected='WALKING' if name=='walking' else ('STATIONARY' if name in (DA_ST|({'lunch break'} if lunch else set())) else 'EXCLUDED')
     else:expected='WALKING' if lab=='walking' else ('STATIONARY' if lab in GA_ST else 'EXCLUDED')
     if expected==grp:actual_inv+=int(ir.all_windows)
    require(actual_inv==n,f'X01_HF1_X1_INVENTORY_GROUP_COUNT_MISMATCH:{dev}:{grp}:{n}:{actual_inv}')
    exclusion.append(dict(sensitivity=sensitivity,device=dev,group=grp,all_windows=n,total_windows=len(df),percent_of_arm=100*n/len(df),analysis_class='EXPLORATORY_POST_G3'))
  print('X01_HF1_X1_INVENTORY_COUNT_IDENTITY_PASS sensitivity='+sensitivity,flush=True)
  for arm in ('WELCH','CNN'):
   ss=source[arm];score_s=np.asarray(ss['scores']['COMBINED'],float)
   require(len(score_s)==len(s),'X01_HF1_SOURCE_OOF_SIZE_MISMATCH')
   tau=get_tau(root,arm)
   is_valid=np.asarray(ss['valid'],bool);is_missing=np.asarray(ss['missing'],bool)
   levels={};base={}
   for lev in ('L0','L1','L2'):
    base['S',lev]=evaluate(s.subject.to_numpy(str),numeric(s,'window_i'),g_s,is_valid,is_missing,score_s,ss['error'],tau,c_s,sids,lev,comp)
    for dev,(df,sh) in targets.items():
     valid=sa.valid[0]&sb.valid[0]
     base[dev,lev]=base[dev,'L1'] if lev=='L2' else evaluate(df.subject.to_numpy(str),numeric(df,'t_start_utc_ms'),gs[dev],valid,sh.missing(arm),numeric(df,'score_'+arm+'_COMBINED'),sh.error(0,arm),tau,c_t,tids,lev,comp)
   # L0 from original locked results (no replacement). Identity for computed L0.
   for endpoint,unit in (('E1','pp'),('E2','bpm')):
    for dev in ('S','T_E4','T_GW5'):
     orig=ref[(ref.scope=='ALL')&(ref.arm==arm)&(ref.method=='COMBINED')&(ref.endpoint==endpoint)&(ref.quantity==dev)&(ref.delta_e4_s==0)&(ref.delta_gw5_s==0)]
     require(len(orig)==1,'X01_HF1_X1_L0_FROZEN_ROW_MISSING')
     old=float(orig.iloc[0].value)
     require(abs(base[dev,'L0'][endpoint]-old)<=1e-9,'X01_HF1_X1_UNIFORM_IDENTITY_FAIL:'+arm+endpoint+dev)
    for lev in ('L0','L1','L2'):
     for dev in ('S','T_E4','T_GW5'):
      q=base[dev,lev];ci=point_ci(q[endpoint+'_draws'])
      # L0 must repeat the original G3 point AND CI verbatim. New bootstrap
      # draws are retained only for exploratory paired L0-L1 contrasts.
      value=q[endpoint]
      if lev=='L0':
       old=ref[(ref.scope=='ALL')&(ref.arm==arm)&(ref.method=='COMBINED')&(ref.endpoint==endpoint)&(ref.quantity==dev)&(ref.delta_e4_s==0)&(ref.delta_gw5_s==0)]
       require(len(old)==1,'X01_HF1_L0_FROZEN_CI_MISSING')
       value=float(old.iloc[0].value);ci=[float(old.iloc[0].ci_low),float(old.iloc[0].ci_high)]
      rows.append(dict(sensitivity=sensitivity,arm=arm,method='COMBINED',level=lev,endpoint=endpoint,quantity=dev,value=value,ci_low=ci[0],ci_high=ci[1],n_subjects=q['n_subjects'],n_valid_windows=q['n_valid'],n_kept_windows=q['n_kept'],n_subjects_lacking_group=q['n_lacking_group'],unit=unit,analysis_class='EXPLORATORY_POST_G3'))
     for contrast_name,arr in [('delta_cohort',base['T_E4',lev][endpoint+'_draws']-base['S',lev][endpoint+'_draws']),('delta_device',base['T_GW5',lev][endpoint+'_draws']-base['T_E4',lev][endpoint+'_draws'])]:
      point=base['T_E4',lev][endpoint]-base['S',lev][endpoint] if contrast_name=='delta_cohort' else base['T_GW5',lev][endpoint]-base['T_E4',lev][endpoint]
      lo,hi=point_ci(arr)
      if lev=='L0':
       old=ref[(ref.scope=='ALL')&(ref.arm==arm)&(ref.method=='COMBINED')&(ref.endpoint==endpoint)&(ref.quantity==contrast_name)&(ref.delta_e4_s==0)&(ref.delta_gw5_s==0)]
       require(len(old)==1,'X01_HF1_L0_FROZEN_CONTRAST_CI_MISSING')
       point=float(old.iloc[0].value);lo=float(old.iloc[0].ci_low);hi=float(old.iloc[0].ci_high)
      rows.append(dict(sensitivity=sensitivity,arm=arm,method='COMBINED',level=lev,endpoint=endpoint,quantity=contrast_name,value=point,ci_low=lo,ci_high=hi,n_subjects=23,n_valid_windows=base['T_E4',lev]['n_valid'],n_kept_windows=base['T_E4',lev]['n_kept'],n_subjects_lacking_group=base['S',lev]['n_lacking_group'],unit=unit,analysis_class='EXPLORATORY_POST_G3'))
    for first,second in [('L0','L1'),('L1','L2'),('L0','L2')]:
     p1=base['T_E4',first][endpoint]-base['S',first][endpoint]
     p2=base['T_E4',second][endpoint]-base['S',second][endpoint]
     z=(base['T_E4',first][endpoint+'_draws']-base['S',first][endpoint+'_draws'])-(base['T_E4',second][endpoint+'_draws']-base['S',second][endpoint+'_draws'])
     lo,hi=point_ci(z)
     contrast.append(dict(sensitivity=sensitivity,arm=arm,endpoint=endpoint,contrast=f'{first}_minus_{second}_delta_cohort',value=p1-p2,ci_low=lo,ci_high=hi,n_source_subjects=15,n_target_subjects=23,n_source_valid_windows=base['S',first]['n_valid'],n_target_valid_windows=base['T_E4',first]['n_valid'],unit=unit,analysis_class='EXPLORATORY_POST_G3'))
   # 81 grid ranges for each level, E4/GW5, cohort, device; no new CI except origin.
   extremes={}
   for de in range(-4,5):
    for dg in range(-4,5):
     pair=sa.valid[de]&sb.valid[dg]
     for lev in ('L0','L1','L2'):
      tmp={}
      for dev,(df,sh) in targets.items():
       dd=de if dev=='T_E4' else dg
       tmp[dev]=evaluate(df.subject.to_numpy(str),numeric(df,'t_start_utc_ms'),gs[dev],pair,sh.missing(arm),numeric(df,'score_'+arm+'_COMBINED'),sh.error(dd,arm),tau,c_t,tids,'L1' if lev=='L2' else lev,comp,boot=False)
      for endpoint in ('E1','E2'):
       for quantity,v in [('T_E4',tmp['T_E4'][endpoint]),('T_GW5',tmp['T_GW5'][endpoint]),('delta_cohort',tmp['T_E4'][endpoint]-base['S',lev][endpoint]),('delta_device',tmp['T_GW5'][endpoint]-tmp['T_E4'][endpoint])]:
        key=(lev,endpoint,quantity);extremes.setdefault(key,[]).append(v)
   for (lev,endpoint,quantity),values in extremes.items():
    ranges.append(dict(sensitivity=sensitivity,arm=arm,level=lev,endpoint=endpoint,quantity=quantity,min_over_81=float(np.min(values)),max_over_81=float(np.max(values)),n_grid_points=81,n_subjects=23,n_valid_windows_at_zero=base['T_E4',lev]['n_valid'],analysis_class='EXPLORATORY_POST_G3'))
   # per-group target descriptive at zero
   for grp in GROUPS:
    perdev={}
    for dev,(df,sh) in targets.items():
     v=(sa.valid[0]&sb.valid[0])&(gs[dev]==grp)
     group_ids=[sid for sid in tids if np.any(v & (df.subject.to_numpy(str)==sid))]
     require(group_ids,'X01_HF1_X1_GROUP_HAS_NO_SUBJECT:'+grp)
     z=evaluate(df.subject.to_numpy(str),numeric(df,'t_start_utc_ms'),gs[dev],v,sh.missing(arm),numeric(df,'score_'+arm+'_COMBINED'),sh.error(0,arm),tau,c_t,group_ids,'L1',comp,boot=False)
     perdev[dev]=z
     for endpoint in ('E1','E2'):
      pergroup.append(dict(sensitivity=sensitivity,arm=arm,group=grp,device=dev,endpoint=endpoint,value=z[endpoint],n_subjects=z['n_subjects'],n_valid_windows=z['n_valid'],analysis_class='EXPLORATORY_POST_G3'))
    for endpoint in ('E1','E2'):
     pergroup.append(dict(sensitivity=sensitivity,arm=arm,group=grp,device='delta_device',endpoint=endpoint,value=perdev['T_GW5'][endpoint]-perdev['T_E4'][endpoint],n_subjects=perdev['T_E4']['n_subjects'],n_valid_windows=perdev['T_E4']['n_valid'],analysis_class='EXPLORATORY_POST_G3'))
 print('X01_HF1_X1_COMPLETE levels=3 grid=81 sensitivity=2',flush=True)
 return {'X1_levels.csv':pd.DataFrame(rows),'X1_cohort_contrasts.csv':pd.DataFrame(contrast),'X1_81point_ranges.csv':pd.DataFrame(ranges),'X1_exclusion_counts.csv':pd.DataFrame(exclusion),'X1_per_group_device.csv':pd.DataFrame(pergroup),'X1_activity_code_mapping.csv':pd.DataFrame([dict(activity_code=k,activity_name=v,readme_source='UCI 495 readme.pdf, Section II, p. 2',analysis_class='EXPLORATORY_POST_G3') for k,v in DALIA.items()])}
