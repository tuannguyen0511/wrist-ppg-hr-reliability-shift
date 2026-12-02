#!/usr/bin/env python3
"""NCHU_5090_A01-T04, G2->G3, confirmatory inference only.
GalaxyPPG is opened once, after the 20/20 G2 lock and all synthetic tests.
No model is trained, tuned, calibrated, thresholded anew, or adapted on GalaxyPPG.
"""
from __future__ import annotations
import argparse, csv, datetime, hashlib, importlib.util, io, json, math, os, pathlib, platform, re, sys, traceback, zipfile
import numpy as np
import pandas as pd
from locked import (PID,TASK,PLAN_SHA,NA,METHODS,T03_NAMES,MOS_NAMES,sha,require,safe_bytes,safe_text,safe_json,
                    ck_check,ck_save,g2_verify,verify_modules,infer,weighted_quantile,rank_keep)
from signals import schema_audit,read_stream,extract_ecg,windows_session
from statistics import (N_BOOT,SEED,bootstrap_p90,ci,source_data,get_locked_source_point,
                        source_bootstrap,summary_point,check_flags,boot_ids,secondary_group_tables)

HERE=pathlib.Path(__file__).resolve().parent
SOURCE_HASH=sha(pathlib.Path(__file__))
PROJECT_ROOT_NAME='NCHU_5090_A01'
PAIR_SUBS=[f'P{i:02}' for i in range(2,25)]
OPENED=set()


def external_guard():
 def audit(event,args):
  if event!='open' or not args:return
  try:p=os.fsdecode(args[0]).replace('\\','/')
  except (TypeError,ValueError):return
  if p.lower().endswith('/hr.csv') or p.lower().endswith('/ibi.csv'):
   raise RuntimeError('PROHIBITED_HR_IBI_OPEN:'+p)
  if 'Shared_Data' in p or '/outputs/T03' in p or '/outputs/T03B' in p:
   OPENED.add(p)
 sys.addaudithook(audit)


def inject_frozen(root):
 import sys
 paths=[str(root/'src/t03b'),str(root/'src/t03'),str(root/'src/t02_hf4')]
 for p in paths:
  if p not in sys.path:sys.path.insert(0,p)
 # Import order matters: T03B modules import common/algorithms by module name.
 import common,features,cnn,algorithms
 p=root/'src/t02_hf4/hf4.py';sp=importlib.util.spec_from_file_location('hf4_source',p)
 mod=importlib.util.module_from_spec(sp);sys.modules['hf4_source']=mod;sp.loader.exec_module(mod)
 return algorithms,features,cnn,mod


def manifest_verify(shared,code):
 """Verify extracted data without opening forbidden HR/IBI CSV files.

 The Director's T04 order forbids opening HR.csv and IBI.csv for *any*
 purpose, including hashing. For these files we only verify path membership,
 presence, and byte size against the frozen extracted manifest. For every
 other file, perform the original SHA-256 verification. Content integrity of
 restricted entries is explicitly NOT verified in this T04 run.
 """
 for name in ('GalaxyPPG_zenodo14635823','PPG-DaLiA_UCI495'):
  folder=shared/'extracted'/name;f=shared/'checksums'/(name+'_extracted_manifest.tsv')
  require(folder.is_dir() and f.is_file(),'EXTRACTED_MANIFEST_NOT_FOUND:'+name)
  with f.open('r',encoding='utf8',newline='') as handle: rows=list(csv.DictReader(handle,delimiter='\t'))
  require(len(rows)>=1,'EXTRACTED_MANIFEST_EMPTY:'+name)
  expected=set();hash_verified=0;restricted_metadata=0
  for r in rows:
   rel=pathlib.PurePosixPath(r['path'])
   require('..' not in rel.parts and not rel.is_absolute(),'UNSAFE_EXTRACTED_MANIFEST_PATH')
   p=folder.joinpath(*rel.parts);relative=rel.as_posix();expected.add(relative)
   require(not p.is_symlink(),'EXTRACTED_SYMLINK_BLOCKED:'+str(p))
   require(p.is_file() and p.stat().st_size==int(r['size_bytes']), 'EXTRACTED_METADATA_FAIL:'+str(p))
   if rel.name.casefold() in ('hr.csv','ibi.csv'):
    # This is the ONLY branch for HR/IBI: never call sha(), open(), read_text()
    # or any function that accesses the file's contents.
    restricted_metadata+=1
   else:
    require(sha(p)==r['sha256'],'EXTRACTED_SHA256_FAIL:'+str(p))
    hash_verified+=1
  found={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
  require(expected==found,'EXTRACTED_FILESET_MISMATCH:'+name)
  require(hash_verified+restricted_metadata==len(rows),'EXTRACTED_MANIFEST_ACCOUNTING_FAIL:'+name)
  print(f'T04_EXTRACTED_MANIFEST_PASS {name} files={len(rows)} '
        f'content_sha256_verified={hash_verified} '
        f'HR_IBI_METADATA_ONLY={restricted_metadata} '
        'HR_IBI_CONTENT_SHA256=NOT_VERIFIED_BY_DESIGN',flush=True)


def source_registry(root):
 path=root/'outputs/T02_HF3/derived_timeline.csv'
 require(path.is_file(),'FROZEN_T02_REGISTRY_MISSING')
 data=pd.read_csv(path,keep_default_na=False)
 maps={}
 for sub in PAIR_SUBS:
  rows=data[data.subject.eq(sub)]
  m={}
  for dev,sig in [('e4','BVP'),('e4','ACC'),('galaxy','PPG'),('galaxy','ACC'),('polar','ECG')]:
   q=rows[rows.device.eq(dev)&rows.signal.eq(sig)]
   require(len(q)==1,'REGISTRY_ROW_MISSING_OR_DUPLICATE:'+sub+':'+dev+':'+sig)
   rel=str(q.iloc[0]['source_path'])
   require(rel.startswith('Dataset/') and '..' not in pathlib.PurePosixPath(rel).parts,'REGISTRY_BAD_SOURCE_PATH:'+rel)
   m[dev,sig]=rel
  maps[sub]=m
 require(len(maps)==23,'REGISTRY_PAIRED_SUBJECT_COUNT_MISMATCH')
 return maps


def event_sessions(galaxy,sub):
 """Preserve labels verbatim and only sessions with complete ENTER/EXIT in source Event.csv."""
 p=galaxy/'Dataset'/sub/'Event.csv'
 require(p.is_file(),'EVENT_MISSING_PREDECLARED_SUBJECT:'+sub)
 OPENED.add(str(p.resolve()))
 with p.open('r',newline='',encoding='utf-8-sig',errors='replace') as f:
  r=csv.DictReader(f)
  require({'timestamp','status','session'}<=set(r.fieldnames or []),'EVENT_HEADER_INVALID:'+sub)
  active={};out=[]
  for row in r:
   try:t=float(row['timestamp'])
   except (ValueError,TypeError):continue
   lab=row['session'].strip();kind=row['status'].strip().upper()
   if kind=='ENTER':active[lab]=t
   if kind=='EXIT' and lab in active and t>active[lab]:
    out.append(dict(label=lab,start=active.pop(lab),end=t))
 out.sort(key=lambda x:x['start'])
 require(bool(out),'NO_EVENT_SESSIONS:'+sub)
 for i,s in enumerate(out,1):s['index']=i
 return out


def models_from_frozen(root):
 t03=root/'outputs/T03';t03b=root/'outputs/T03B'
 for o in (t03,t03b):
  mf=o/'SHA256SUMS.txt'
  require(mf.is_file(),'FROZEN_OUTPUT_MANIFEST_MISSING:'+str(mf))
  for line in mf.read_text('utf8').splitlines():
   if not line.strip():continue
   h,rel=line.split(None,1);rel=rel.strip();p=o.joinpath(*pathlib.PurePosixPath(rel).parts)
   require(p.is_file() and sha(p)==h,'FROZEN_SOURCE_RESULT_HASH_FAIL:'+str(p))
  print('T04_FROZEN_OUTPUT_SHA256_PASS '+o.name,flush=True)
 m03=json.loads((t03/'model_final.json').read_text('utf8'))
 a03=json.loads((t03/'thresholds.json').read_text('utf8'))
 mb=json.loads((t03b/'models_cnn_arm.json').read_text('utf8'))
 tb=json.loads((t03b/'thresholds_t03b.json').read_text('utf8'))
 require(m03['features']==T03_NAMES and mb['cnn_combined']['features']==T03_NAMES,'FROZEN_T03_FEATURE_ORDER_MISMATCH')
 require(mb['welch_moscato']['features']==MOS_NAMES and mb['cnn_moscato']['features']==MOS_NAMES,'FROZEN_MOSCATO_13_FEATURE_MISMATCH')
 weights=[]
 for rel in mb['final_cnn_weights']:
  path=t03b.joinpath(*pathlib.PurePosixPath(rel).parts)
  require(path.is_file(),'CNN_FINAL_WEIGHT_MISSING:'+rel)
  weights.append(path)
 require(len(weights)==7 and len(set(weights))==7,'FROZEN_7_CNN_WEIGHT_LIST_INVALID')
 return dict(m03=m03,t03tau=a03,mb=mb,tb=tb,weights=weights)


def model_repro_t03(root,m):
 """Reapply stored final-model parameters to frozen T03 DaLiA features.
 Check against an independent direct logistic formula and stored final-model coverage.
 """
 d=pd.read_csv(root/'outputs/T03/windows_dalia.csv',na_values=[NA])
 cols=m['m03']['features'];x=d[cols].to_numpy(dtype=float)
 a=infer(m['m03'],x)
 from scipy.special import expit
 obj=m['m03'];q=np.where(np.isfinite(x),x,np.asarray(obj['impute_medians'],float))
 z=np.sum(((q-np.asarray(obj['scaler_mean'],float))/np.asarray(obj['scaler_scale'],float))*np.asarray(obj['coefficients'][0],float),axis=1)+float(obj['intercept'][0])
 b=expit(-z)
 require(np.max(np.abs(a-b))<=1e-9,'T03_LOCKED_MODEL_REAPPLICATION_NUMERICAL_FAIL')
 mask=d.ecg_valid.astype(str).str.upper().eq('YES').to_numpy();miss=d.ppg_missing.astype(str).str.upper().eq('YES').to_numpy()
 sub=d.subject.to_numpy(dtype=str);tau=m['t03tau']['COMBINED']['tau']
 cv=np.mean([np.sum(mask&(sub==sid)&(~miss)&(a>=tau))/np.sum(mask&(sub==sid)) for sid in [f'S{i}' for i in range(1,16)]])
 ref=float(obj['in_sample_coverage_at_tau'])
 require(abs(cv-ref)<1e-9,'T03_FINAL_MODEL_FROZEN_COVERAGE_NOT_REPRODUCED')
 print('T04_T03_LOCKED_COMBINED_REPRO_PASS max_probability_difference='+str(np.max(np.abs(a-b)))+' coverage='+str(cv),flush=True)
 # NOTE: frozen T03 CSV stores OOF scores, not final-model scores per window.
 return cv


def gpu_infer(buffer,weights,device):
 """Frozen T03B CNN forward prediction only; history resets at each Event session."""
 import torch
 from cnn import predict,DeepPPG
 if not buffer:return np.empty(0,float)
 n=len(buffer);spectra=np.zeros((n,4,1025),dtype=np.float32);history=np.zeros((n,7),dtype=np.int64);ready=np.zeros(n,bool)
 prev_session=None;start=0
 for i,item in enumerate(buffer):
  session_id=item['session_key']
  if session_id!=prev_session:start=i;prev_session=session_id
  if item['spectrum'] is not None:spectra[i]=item['spectrum']
  history[i]=np.maximum(np.arange(i-6,i+1),start)
  ready[i]=item['spectrum'] is not None and all(buffer[int(k)]['spectrum'] is not None for k in history[i])
 idx=np.flatnonzero(ready)
 out=np.full(n,np.nan,dtype=float)
 if not len(idx):return out
 x=torch.as_tensor(spectra,device=device);h=torch.as_tensor(history,dtype=torch.long,device=device)
 preds=[]
 for k,p in enumerate(weights):
  preds.append(predict(p,x,h,idx,device))
  print('T04_CNN_INFERENCE_WEIGHT',k+1,'/7 windows='+str(len(idx)),flush=True)
 out[idx]=np.mean(np.asarray(preds,dtype=float),axis=0)
 return out


def apply_scores(rows,models,variant):
 """Immutable score evaluation, per arm, no new fitting or re-thresholding."""
 if not rows:return
 x=np.asarray([[np.nan if r.get(k) is None else r[k] for k in T03_NAMES] for r in rows],float)
 mos=np.asarray([[np.nan if r.get(k) is None else r[k] for k in MOS_NAMES] for r in rows],float)
 base=dict(NONE=np.ones(len(rows)),ACC=-x[:,6],PPG_SQI=x[:,0],
           COMBINED=infer(models['m03'],x),MOSCATO_ADAPT=infer(models['mb']['welch_moscato'],mos))
 cnn=dict(NONE=np.ones(len(rows)),ACC=-x[:,6],PPG_SQI=x[:,0],
          COMBINED=infer(models['mb']['cnn_combined'],x),MOSCATO_ADAPT=infer(models['mb']['cnn_moscato'],mos))
 for i,r in enumerate(rows):
  for name in METHODS:
   r['score_WELCH_'+name]=float(base[name][i]) if np.isfinite(base[name][i]) else None
   r['score_CNN_'+name]=float(cnn[name][i]) if np.isfinite(cnn[name][i]) else None
  for arm in ('WELCH','CNN'):
   for name in METHODS:
    tau=get_tau(models,arm,name)
    est=r['HR_PPG_welch'] if arm=='WELCH' else r['HR_CNN']
    ready=r['device_present'] and est is not None and np.isfinite(est)
    score=r[f'score_{arm}_{name}']
    r['kept_'+arm+'_'+name]=(ready and score is not None and tau is not None and score>=tau)


def get_tau(models,arm,name):
 if name=='NONE':return None
 if arm=='WELCH':
  return models['t03tau'][name]['tau'] if name!='MOSCATO_ADAPT' else models['tb']['WELCH']['MOSCATO_ADAPT']['tau']
 return models['tb']['CNN'][name]['tau']


def subject_run(sub,mapping,galaxy,models,polarity,device):
 from locked import safe_bytes
 events=event_sessions(galaxy,sub)
 streams={}
 for (dev,sig),rel in mapping.items():
  p=galaxy.joinpath(*pathlib.PurePosixPath(rel).parts)
  streams[dev,sig]=read_stream(p,dev,sig,polarity[0],OPENED)
 ecg=extract_ecg(streams['polar','ECG'])
 all_rows=[];variants=[];bufs={'e4':[],'galaxy':[],'spol':[]}
 for s in events:
  rows,buffer,_=windows_session(sub,s,streams,ecg,polarity[0],polarity[1],None)
  nr=len(rows)//2
  for dev,start in [('e4',0),('galaxy',nr)]:
   key=dev
   for i in range(nr):bufs[key].append({'session_key':s['index'],'spectrum':buffer[dev]['spectra'][i]})
  all_rows.extend(rows)
  # Secondary opposite polarity, no second read of the CSV.
  opposite_rows,obuffer,_=windows_session(sub,s,streams,ecg,polarity[0],-polarity[1],None)
  for i in range(nr):bufs['spol'].append({'session_key':s['index'],'spectrum':obuffer['galaxy']['spectra'][i]})
  variants.extend(opposite_rows[nr:])
  print(f'T04_SUBJECT_SESSION {sub} session={s["index"]} label={s["label"]} windows={nr}',flush=True)
 for dev in ('e4','galaxy'):
  selected=[r for r in all_rows if r['device']==dev]
  preds=gpu_infer(bufs[dev],models['weights'],device)
  require(len(selected)==len(preds),'CNN_SUBJECT_WINDOW_ID_MISMATCH')
  for r,pred in zip(selected,preds):r['HR_CNN']=float(pred) if np.isfinite(pred) else None
  apply_scores(selected,models,'primary')
 pp=gpu_infer(bufs['spol'],models['weights'],device)
 for r,v in zip(variants,pp):r['HR_CNN']=float(v) if np.isfinite(v) else None
 apply_scores(variants,models,'spol')
 return all_rows,variants


def preflight(root,shared,package):
 # Strict ordering: 20/20 Director G2 lock verified before any real signal values.
 locks=g2_verify(root)
 hashes=json.loads((package/'configs/frozen_module_hashes.json').read_text('utf8'))
 verify_modules(root,hashes)
 import numpy,scipy,sklearn,pandas,torch
 require(numpy.__version__=='2.2.6' and scipy.__version__=='1.15.3' and sklearn.__version__=='1.6.1' and pandas.__version__=='2.2.3',
         'T03_SCIENTIFIC_ENV_LOCK_MISMATCH')
 require(torch.__version__.startswith('2.8.0+') and torch.version.cuda=='12.8' and torch.cuda.is_available(), 'T03B_PYTORCH_ENV_OR_CUDA_MISMATCH')
 devices=[i for i in range(torch.cuda.device_count()) if '5090' in torch.cuda.get_device_name(i)]
 require(devices,'RTX5090_REQUIRED_CUDA_INFERENCE')
 device=torch.device('cuda:'+str(devices[0]))
 print('T04_GPU_INFERENCE_PASS '+torch.cuda.get_device_name(device)+' torch='+torch.__version__,flush=True)
 models=models_from_frozen(root)
 model_repro_t03(root,models)
 return locks,device,models


def recode(rows):
 """All missing CSV cells carry an explicit reason; each metric has a unit in its header."""
 out=[]
 for r in rows:
  d=r.copy();shift=d.pop('ecg_shifts')
  zero=shift['0'];d['ecg_valid']=zero[0];d['ecg_reason']=zero[2];d['HR_ECG_bpm']=zero[1]
  d['ecg_shift_results_json']=json.dumps(shift,sort_keys=True,separators=(',',':'))
  for k,v in list(d.items()):
   if v is None or (isinstance(v,float) and not math.isfinite(v)):
    d[k]=NA+'; not measurable under frozen pipeline'
  out.append(d)
 return out


def rows_table(root,subs,code_hash,locks,registry,models,polarity,device):
 root=pathlib.Path(root);galaxy=root.parent/'Shared_Data/extracted/GalaxyPPG_zenodo14635823'
 out=root/'outputs/T04';cp=out/'checkpoints'
 g2id=hashlib.sha256(json.dumps(locks,sort_keys=True).encode()).hexdigest()
 primary=[];spol=[]
 for j,sub in enumerate(subs,1):
  metadata={'project':PID,'task':TASK,'subject':sub,'g2_lock':g2id,'script_sha256':code_hash,
            'polarity':polarity,'t02_registry_sha256':sha(root/'outputs/T02_HF3/derived_timeline.csv')}
  p=cp/(sub+'.json')
  if ck_check(p,metadata):
   payload=json.loads(p.read_text('utf8'))
   primary+=payload['primary'];spol+=payload['spol']
   print('T04_SUBJECT_CHECKPOINT_REUSED_VERIFIED',j,'/23',sub,flush=True)
   continue
  a,b=subject_run(sub,registry[sub],galaxy,models,polarity,device)
  require(a and b,'SUBJECT_WINDOW_RESULTS_MISSING:'+sub)
  payload=dict(primary=a,spol=b,source_paths=list(registry[sub].values())+['Dataset/'+sub+'/Event.csv'])
  ck_save(p,(json.dumps(payload,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode(),metadata)
  primary+=a;spol+=b
  print('T04_SUBJECT_COMPLETE',j,'/23',sub,'primary_rows='+str(len(a)),'spol_rows='+str(len(b)),flush=True)
 require(set(x['subject'] for x in primary)==set(subs),'SUBJECT_COVERAGE_23_FAIL')
 return primary,spol


def table_paired(rows):
 a=pd.DataFrame(rows)
 require(not a.empty,'NO_GALAXY_WINDOWS')
 key=['subject','session_index','window_i']
 left=a[a.device=='e4'].sort_values(key).reset_index(drop=True)
 right=a[a.device=='galaxy'].sort_values(key).reset_index(drop=True)
 require(len(left)==len(right) and (left[key].to_numpy()==right[key].to_numpy()).all(),'PAIRED_WINDOWS_GRID_MISMATCH')
 return left,right


def shifts_for(df,delta):
 shift=df.ecg_shifts.to_list();valid=np.array([bool(x[str(delta)][0]) for x in shift])
 hr=np.array([float(x[str(delta)][1]) if x[str(delta)][1] is not None else np.nan for x in shift])
 return valid,hr


def grid_statistics(left,right,spol,source,models,out,scope='ALL'):
 """Exact 81-point analysis. Both Galaxy arms have the same paired ECG-valid denominator at each point."""
 root=out.parent.parent
 ids=np.array(PAIR_SUBS,dtype=str); subs=left.subject.to_numpy(dtype=str);idx=left.t_start_utc_ms.to_numpy(float)
 source_ids=[f'S{i}' for i in range(1,16)];galaxy_draws=boot_ids(23,SEED)
 # independent source stream via SeedSequence splitting, base seed remains 20261120.
 seed_source=np.random.SeedSequence(SEED).spawn(2)[1]
 source_draws=np.random.default_rng(seed_source).integers(0,15,size=(N_BOOT,15),dtype=np.int16)
 safe_json(out/'bootstrap_seeds.json',{'seed':SEED,'n_bootstrap':N_BOOT,'source_and_target':'independent generator streams; paired Galaxy draw IDs reused for E4 and GW5','source_seed_spawn_key':list(seed_source.spawn_key)})
 useids={'WELCH':['NONE','ACC','PPG_SQI','COMBINED','MOSCATO_ADAPT'],
         'CNN':['NONE','ACC','PPG_SQI','COMBINED','MOSCATO_ADAPT']}
 sources={}
 for arm in useids:
  for method in useids[arm]:
   sd=source[arm];sc=sd['scores'][method];sv=sd['valid']&(sd['steady'] if scope=='STEADY' else np.ones(len(sd['valid']),bool));sm=sd['missing']
   try:
    sel,_=rank_keep(sc,sd['subject'],sd['indices'],sv,sm,.8)
    pboot=bootstrap_p90(sd['error'],sd['subject'],sel,sd['ids'],source_draws)
   except RuntimeError as e:pboot=np.full(N_BOOT,np.nan)
   stau=get_tau(models,arm,method)
   if stau is None:cboot=np.full(N_BOOT,np.nan)
   else:
    cv=np.array([np.sum(sv&(sd['subject']==s)&(~sm)&np.isfinite(sc)&(sc>=stau))/np.sum(sv&(sd['subject']==s)) for s in source_ids])
    cboot=np.mean(cv[source_draws],axis=1)
   sources[arm,method]=dict(E1=get_locked_source_point(source,arm,method,'E1',scope),E2=get_locked_source_point(source,arm,method,'E2',scope),E1_boot=cboot,E2_boot=pboot)
 print('T04_SOURCE_OOF_INDEPENDENT_BOOTSTRAP_PASS scope='+scope,flush=True)
 # For S-POL, E4 baseline remains same, GW5 opposite branch only.
 smap={ (r['subject'],r['session_index'],r['window_i']):r for r in spol }
 orderkeys=list(zip(right.subject,right.session_index,right.window_i))
 sr=pd.DataFrame([smap[k] for k in orderkeys])
 # ECG-valid counts per subject at unshifted origin. No subject excluded.
 v0,_=shifts_for(left,0)
 eligible=np.array([np.sum(v0[subs==s])/np.sum(subs==s)>=.5 for s in ids])
 print('T04_ECG_ELIGIBLE_SUBJECTS_50PCT scope='+scope,int(eligible.sum()),'/23',flush=True)
 if scope=='ALL':require(int(eligible.sum())>=18,'STOP_G0_G1_PREDECLARED_ECG_ELIGIBILITY_LT18')
 rows=[];extra=[];status={}
 for de in range(-4,5):
  va,ha=shifts_for(left,de)
  for dg in range(-4,5):
   vb,hb=shifts_for(right,dg)
   paired=va&vb
   for arm,methods in useids.items():
    for name in methods:
     outarr=[]
     for dev,table,href in (('T_E4',left,ha),('T_GW5',right,hb)):
      hr=table.HR_PPG_welch.to_numpy(float) if arm=='WELCH' else table.HR_CNN.to_numpy(float)
      e=np.abs(hr-href)
      missing=~np.isfinite(hr)|(~table.device_present.to_numpy(bool))
      sc=table['score_'+arm+'_'+name].to_numpy(float)
      tau=get_tau(models,arm,name)
      try:
       x=summary_point(e,subs,sc,idx,paired,missing,tau,ids,galaxy_draws)
      except RuntimeError as exc:
       x=dict(E1=np.nan,E2=np.nan,E1_boot=np.full(N_BOOT,np.nan),E2_boot=np.full(N_BOOT,np.nan),rank_coverage=np.nan,selected=np.zeros(len(e),bool),reason=str(exc))
      outarr.append(x)
     src=sources[arm,name]
     for measure,unit in (('E1','pp'),('E2','bpm')):
      s=src[measure];u=outarr[0][measure];w=outarr[1][measure]
      bp_s=src[measure+'_boot'];bp_a=outarr[0][measure+'_boot'];bp_b=outarr[1][measure+'_boot']
      factor=100. if measure=='E1' else 1.
      for q,value,draw in [('S',s,bp_s),('T_E4',u,bp_a),('T_GW5',w,bp_b),
                           ('delta_cohort',u-s,bp_a-bp_s),('delta_device',w-u,bp_b-bp_a),('delta_total',w-s,bp_b-bp_s)]:
       lo,hi=ci(draw*factor);val=value*factor if np.isfinite(value) else np.nan
       rows.append(dict(scope=scope,delta_e4_s=de,delta_gw5_s=dg,arm=arm,method=name,endpoint=measure,
                        quantity=q,value=val,ci_low=lo,ci_high=hi,unit=unit,
                        paired_ecg_valid_windows=int(paired.sum()),paired_subjects=int(np.sum([np.any(paired[subs==sid]) for sid in ids])),
                        source_subjects=15,galaxy_subjects=23))
   print('T04_GRID_POINT_COMPLETE',de,dg,'paired_windows='+str(int(paired.sum())),flush=True)
 # Additional opposite-polarity primary output only at delta=(0,0).
 paired=v0 & shifts_for(right,0)[0]
 for arm,method in [('WELCH','COMBINED'),('CNN','COMBINED')]:
  for dev,tbl in [('GW5_OPPOSITE_POLARITY',sr)]:
   hr=tbl.HR_PPG_welch.to_numpy(float) if arm=='WELCH' else tbl.HR_CNN.to_numpy(float)
   err=np.abs(hr-shifts_for(right,0)[1]);missing=~np.isfinite(hr)|(~tbl.device_present.to_numpy(bool))
   try:summary=summary_point(err,subs,tbl['score_'+arm+'_'+method].to_numpy(float),idx,paired,missing,get_tau(models,arm,method),ids,galaxy_draws)
   except RuntimeError as e:summary={'E1':np.nan,'E2':np.nan,'reason':str(e)}
   extra.append(dict(arm=arm,method=method,device=dev,coverage_at_tau=summary['E1'],p90_bpm=summary['E2']))
 table=pd.DataFrame(rows);return table,pd.DataFrame(extra),left,right


def optional_secondary(left,right,grid,models,out):
 # At zero grid report filtering effect, MAE, medAE and risk-coverage 60..100.
 zero=grid[(grid.delta_e4_s==0)&(grid.delta_gw5_s==0)]
 def q(arm,method,endpoint,quantity):
  x=zero[(zero.arm==arm)&(zero.method==method)&(zero.endpoint==endpoint)&(zero.quantity==quantity)]
  return float(x.iloc[0]['value']) if len(x) and np.isfinite(x.iloc[0]['value']) else np.nan
 outrows=[]
 for arm in ('WELCH','CNN'):
  for device in ('S','T_E4','T_GW5'):
   outrows.append(dict(arm=arm,device=device,filter_effect_p90_acc_minus_combined_bpm=q(arm,'ACC','E2',device)-q(arm,'COMBINED','E2',device)))
  outrows.append(dict(arm=arm,device='DiD_T_GW5_minus_T_E4',filter_effect_p90_acc_minus_combined_bpm=(q(arm,'ACC','E2','T_GW5')-q(arm,'COMBINED','E2','T_GW5'))-(q(arm,'ACC','E2','T_E4')-q(arm,'COMBINED','E2','T_E4'))))
 return pd.DataFrame(outrows)


def save_results(root,primary,spol,grid,steady_grid,spol_summary,secondary,groups,curves,availability,models,schema,locks):
 out=root/'outputs/T04';out.mkdir(parents=True,exist_ok=True)
 df=pd.DataFrame(recode(primary))
 # Unicode-independent, deterministic formatting. CSV contains derived metrics and no raw signal values.
 safe_text(out/'windows_galaxy.csv',df.to_csv(index=False,lineterminator='\n',na_rep=NA,float_format='%.12g'))
 csv=grid.replace([np.inf,-np.inf],np.nan).fillna(NA+'; insufficient ECG-valid or reported HR windows')
 safe_text(out/'grid_81.csv',csv.to_csv(index=False,lineterminator='\n',float_format='%.12g'))
 if len(steady_grid):safe_text(out/'secondary_steady_grid_81.csv',steady_grid.replace([np.inf,-np.inf],np.nan).fillna(NA+'; insufficient steady ECG windows').to_csv(index=False,lineterminator='\n',float_format='%.12g'))
 primary_rows=csv[(csv.delta_e4_s==0)&(csv.delta_gw5_s==0)&(csv.arm=='WELCH')&(csv.method=='COMBINED')]
 safe_text(out/'endpoints_primary.csv',primary_rows.to_csv(index=False,lineterminator='\n',float_format='%.12g'))
 safe_text(out/'secondary_polarity.csv',spol_summary.to_csv(index=False,lineterminator='\n',na_rep=NA,float_format='%.12g'))
 safe_text(out/'secondary_filter_effect.csv',secondary.to_csv(index=False,lineterminator='\n',na_rep=NA,float_format='%.12g'))
 safe_text(out/'secondary_per_subject_activity.csv',groups.to_csv(index=False,lineterminator='\n',na_rep=NA,float_format='%.12g'))
 safe_text(out/'risk_coverage_galaxy.csv',curves.to_csv(index=False,lineterminator='\n',na_rep=NA,float_format='%.12g'))
 safe_text(out/'secondary_window_availability.csv',availability.to_csv(index=False,lineterminator='\n',na_rep=NA,float_format='%.12g'))
 # Source per-subject/activity and source risk-curves are copied from frozen outputs,
 # never recomputed or fitted on GalaxyPPG.
 frozen_source=[];frozen_curves=[]
 for fn,arm in [('source_arm_summary.csv','T03'),('source_arm_summary_t03b.csv','T03B')]:
  p=root/'outputs'/arm/fn
  if p.is_file():
   q=pd.read_csv(p);q.insert(0,'source_file',fn);frozen_source.append(q)
 for fn,arm in [('risk_coverage_source.csv','T03'),('risk_coverage_t03b.csv','T03B')]:
  p=root/'outputs'/arm/fn
  if p.is_file():
   q=pd.read_csv(p);q.insert(0,'source_file',fn);frozen_curves.append(q)
 if frozen_source:safe_text(out/'secondary_source_frozen.csv',pd.concat(frozen_source,ignore_index=True).to_csv(index=False,lineterminator='\n',na_rep=NA,float_format='%.12g'))
 if frozen_curves:safe_text(out/'secondary_source_risk_frozen.csv',pd.concat(frozen_curves,ignore_index=True).to_csv(index=False,lineterminator='\n',na_rep=NA,float_format='%.12g'))
 # Grid summary flags only, no interpretation.
 flags=[]
 for arm in ('WELCH','CNN'):
  for meth in METHODS:
   for e,threshold in [('E1',10.),('E2',2.)]:
    for quantity in ('delta_cohort','delta_device'):
     y=grid[(grid.arm==arm)&(grid.method==meth)&(grid.endpoint==e)&(grid.quantity==quantity)]
     f,z=check_flags(y.value.to_numpy(float),y.ci_low.to_numpy(float),y.ci_high.to_numpy(float),threshold)
     flags.append(dict(arm=arm,method=meth,endpoint=e,quantity=quantity,ci_excludes_zero_all_81=f,practical_threshold_all_81=z,
                      point_min=y.value.min(),point_max=y.value.max(),unit='pp' if e=='E1' else 'bpm'))
 safe_text(out/'secondary_decision_flags.csv',pd.DataFrame(flags).to_csv(index=False,lineterminator='\n',na_rep=NA,float_format='%.12g'))
 safe_text(out/'config_t04.yaml',f'project_id: {PID}\ntask_id: {TASK}\ngate: G2_LOCKED\nplan_sha256: {PLAN_SHA}\nbootstrap_seed: {SEED}\nbootstrap_resamples: {N_BOOT}\nwindow_seconds: 8\nstride_seconds: 2\nfft_and_filters: FROZEN_T03_T03B\nprimary: WELCH_COMBINED\ngw5_ppg_column: {schema["ppg_column"]}\ngw5_polarity_primary: {schema["gw5_primary_polarity"]}\nno_model_fitting: true\n')
 # Re-verify actual writes; then immutable output manifest excludes itself.
 names=[p for p in out.iterdir() if p.is_file() and p.name not in ('SHA256SUMS.txt','FILE_OPEN_AUDIT.txt')]
 safe_text(out/'SHA256SUMS.txt',''.join(sha(p)+'  '+p.relative_to(out).as_posix()+'\n' for p in sorted(names)))
 print('T04_OUTPUT_SHA256_PASS files='+str(len(names)),flush=True)
 return flags


def report_and_bundle(root,summary,schema,flags,locks):
 out=root/'outputs/T04';report=root/'reports/NCHU_5090_A01-T04_REPORT.md'
 schema_text=(root/'data_registry/galaxyppg_schema_quote.txt').read_text('utf8')
 def number(q):
  try:return f'{float(q):.9g}'
  except Exception:return str(q)
 z=pd.read_csv(out/'endpoints_primary.csv',na_values=[NA])
 lines=[f'# EXECUTOR REPORT | {TASK}','',f'- PROJECT_ID: {PID}',f'- TASK_ID: {TASK}',
        '- TECHNICAL_STATUS: COMPLETE_FOR_G3_DIRECTOR_REVIEW',
        '- G2_MANIFEST_VERIFIED: 20/20',f'- G1_PLAN_SHA256: {PLAN_SHA}',
        f'- GW5_PPG_COLUMN: {schema["ppg_column"]}',f'- GW5_PRIMARY_POLARITY: {schema["gw5_primary_polarity"]}',
        f'- GW5_POLARITY_DOCUMENTATION: {schema["decision"]}',
        '- TIMING_SUBSECOND_NOT_VERIFIED: limitation retained, 81-point sensitivity mandatory',
        '- SOURCE_VALUES_UNALTERED: YES; MODEL_FITTING_ON_GALAXY: NONE',
        '- PRIMARY: WELCH × COMBINED; zero timing shift',
        '', '## Zero-shift primary E1 / E2, source and target arm / differences', '',
        '| Endpoint | Quantity | Value | CI low | CI high | Unit |','|---|---|---:|---:|---:|---|']
 for _,r in z.iterrows():
  lines.append('| '+str(r['endpoint'])+' | '+str(r['quantity'])+' | '+number(r['value'])+' | '+number(r['ci_low'])+' | '+number(r['ci_high'])+' | '+str(r['unit'])+' |')
 lines+=['','## Director-fixed 81-point C5 flags', '', '| Arm | Score | Endpoint | Delta | CI excludes 0 at all 81 | Magnitude above threshold at all 81 | Min | Max |',
         '|---|---|---|---|---|---|---:|---:|']
 for x in flags:
  if x['method']!='COMBINED':continue
  lines.append('| '+ ' | '.join(str(x[k]) for k in ('arm','method','endpoint','quantity','ci_excludes_zero_all_81','practical_threshold_all_81','point_min','point_max'))+' |')
 lines+=['','## Dataset and audit limitations','',
         '- GalaxyPPG: 23/24 subjects with paired E4 and GalaxyWatch and Event.csv; P01 excluded by G1 plan.',
         '- No HR.csv or IBI.csv read. Polar UTC = phoneTimestamp − 32,400,000 ms.',
         '- ECG reference/defects use unchanged T03 detection and HF4 defect definitions.',
         '- No empirical per-subject time correction. All sensitivity points are estimates under clock shifts.',
         '- No model trained, restandardised, recalibrated, retuned, or fitted on GalaxyPPG.',
         '- CNN 7 final weight files loaded in inference mode, with verified frozen SHA-256.',
         '- All outputs are derived. No raw ECG, PPG, or ACC signals redistributed in this report or bundle.',
         '', '## Files', '',f'- Report: `{report}`',f'- Outputs: `{out}`',
         f'- README schema evidence: `{root/"data_registry/galaxyppg_schema_quote.txt"}`',
         '', '## DIRECTOR HANDOFF | T04 G3 DECISION REQUIRED', '',
         f'PROJECT_ID={PID} TASK_ID={TASK} G2_HASHES_VERIFIED=20/20',
         f'Project root: `{root}`',
         'Review the pre-registered E1/E2 decomposition and C5 flags across all 81 timing points.',
         'Do not reinterpret timing as sub-second verified. Do not change any threshold on the basis of Galaxy results.',
         'Only Director and Tuan can decide G3 claims, STOP/REORIENT, and dissemination.','']
 safe_text(report,'\n'.join(lines))
 files=[report,root/'data_registry/galaxyppg_schema_quote.txt']+[p for p in out.iterdir() if p.is_file()]
 dst=pathlib.Path.home()/'Downloads/NCHU_5090_A01_T04_REVIEW_BUNDLE.zip';dst.parent.mkdir(parents=True,exist_ok=True)
 mapping={('reports/'+p.name if p==report else ('data_registry/'+p.name if p.parent.name=='data_registry' else 'outputs/T04/'+p.name)):p for p in files}
 if dst.exists():
  with zipfile.ZipFile(dst) as z:
   found={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
  require(found=={n:sha(p) for n,p in mapping.items()},'REVIEW_BUNDLE_CONFLICT_NO_OVERWRITE')
 else:
  with zipfile.ZipFile(dst,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
   for name,p in sorted(mapping.items()):z.write(p,name)
 print('T04_REVIEW_BUNDLE_PASS '+str(dst)+' SHA256='+sha(dst)+' BYTES='+str(dst.stat().st_size),flush=True)
 print('T04_TASK_PASS EXIT_CODE=0 G3_PENDING_DIRECTOR',flush=True)
 return dst


def main(args=None):
 parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--package',required=True)
 parser.add_argument('--mode',choices=['preflight','execute'],default='execute');q=parser.parse_args(args)
 root=pathlib.Path(q.root).resolve();shared=root.parent/'Shared_Data';package=pathlib.Path(q.package).resolve()
 require(root.name==PID and root.parent.name=='NCHU_5090_Research','PROJECT_CONTEXT_MISMATCH: BLOCKED')
 # Run actual G2 check before any access to Galaxy signal file values.
 external_guard();locks,device,models=preflight(root,shared,package)
 inject_frozen(root)
 if q.mode=='preflight':
  print('T04_PREFLIGHT_PASS_WITHOUT_OPENING_GALAXY_SIGNAL_VALUES',flush=True);return 0
 # Do not recompute a completed confirmatory run, even with identical code.
 report_done=root/'reports/NCHU_5090_A01-T04_REPORT.md'
 existing=root/'outputs/T04/SHA256SUMS.txt'
 if report_done.exists() or existing.exists():
  require(report_done.is_file() and existing.is_file(),'T04_FINAL_ARTIFACT_PARTIAL_CONFLICT')
  for line in existing.read_text('utf8').splitlines():
   h,rel=line.split(None,1);p=root/'outputs/T04'/rel.strip()
   require(p.is_file() and sha(p)==h,'T04_EXISTING_RESULT_HASH_CONFLICT:'+rel)
  print('T04_ALREADY_COMPLETE_REUSED_NO_DATA_RERUN',flush=True)
  return 0
 print('T04_PHASE SCHEMA',flush=True)
 registry=source_registry(root);galaxy=shared/'extracted/GalaxyPPG_zenodo14635823'
 schema,text=schema_audit(galaxy,registry['P02'])
 safe_text(root/'data_registry/galaxyppg_schema_quote.txt',text)
 print('T04_SCHEMA_QUOTE_PASS: '+schema['ppg_column']+' polarity='+str(schema['gw5_primary_polarity']),flush=True)
 # Byte-level extraction verification begins only after README and headers have been audited.
 manifest_verify(shared,'both')
 print('T04_PHASE SIGNALS_WELCH_CNN',flush=True)
 primary,spol=rows_table(root,PAIR_SUBS,SOURCE_HASH,locks,registry,models,(schema['ppg_column'],schema['gw5_primary_polarity']),device)
 print('T04_PHASE ENDPOINTS_GRID_BOOTSTRAP',flush=True)
 left,right=table_paired(primary)
 source=source_data(root)
 out=root/'outputs/T04';out.mkdir(parents=True,exist_ok=True)
 grid,spol_summary,_,_=grid_statistics(left,right,spol,source,models,out,scope='ALL')
 steady_l=left[left.steady].reset_index(drop=True);steady_r=right[right.steady].reset_index(drop=True)
 steady_grid,_,_,_=grid_statistics(steady_l,steady_r,spol,source,models,out,scope='STEADY')
 secondary=optional_secondary(left,right,grid,models,out)
 groups,curves,availability=secondary_group_tables(left,right,source,models)
 flags=save_results(root,primary,spol,grid,steady_grid,spol_summary,secondary,groups,curves,availability,models,schema,locks)
 # Stable audit consists of all source paths processed OR listed by verified per-subject checkpoints.
 from pathlib import PurePosixPath
 all_sources={str((galaxy.joinpath(*PurePosixPath(rel).parts)).resolve()).replace('\\','/')
               for sub in PAIR_SUBS for rel in registry[sub].values()}
 all_sources.update(str((galaxy/'Dataset'/sub/'Event.csv').resolve()).replace('\\','/') for sub in PAIR_SUBS)
 require(all(not x.lower().endswith('/hr.csv') and not x.lower().endswith('/ibi.csv') for x in all_sources),'HR_IBI_PATH_AUDIT_FAIL')
 safe_text(out/'FILE_OPEN_AUDIT.txt','\n'.join(sorted(all_sources))+'\nHR_IBI_OPEN_COUNT=0\nSOURCE_OPEN_MODE=READ_ONLY; verified checkpoints reused on resume\n')
 report_and_bundle(root,primary,schema,flags,locks)
 return 0

def cli_main():
 """Return the process status; only genuine pipeline errors count as failures.

 HF1: sys.exit(0) raises SystemExit, a BaseException rather than Exception.
 Calling sys.exit() inside a BaseException handler therefore converted a
 successful PREFLIGHT into T04_TASK_FAIL EXIT_CODE=21. Keep exit outside the
 handler, and catch only ordinary exceptions. No signal processing is changed.
 """
 try:
  return main()
 except Exception as e:
  print('T04_TASK_FAIL',type(e).__name__,str(e),flush=True)
  traceback.print_exc()
  return 21


if __name__=='__main__':
 sys.exit(cli_main())
