#!/usr/bin/env python3
"""NCHU_5090_A01-T02: neutral G0 intake only; never calculate HR or score PPG.
Requires verified original source ZIPs. Derived tables contain technical metadata only.
"""
from __future__ import annotations
import csv, datetime as dt, hashlib, io, json, math, os, pathlib, pickle, platform, re, shutil, subprocess, sys, tempfile, urllib.request, zipfile
import numpy as np
from scipy import signal

PID='NCHU_5090_A01'; TASK=f'{PID}-T02'; NA='NOT_AVAILABLE'
RAW={
 'PPG-DaLiA_UCI495':('ppg+dalia.zip','5772387956e34e2e2dc4c2ddbeb98cb70569d5112fa4c13ee98a17680b84a1f3',2865111320),
 'GalaxyPPG_zenodo14635823':('GalaxyPPG.zip','3f69385eb9955dc239800bd87c0a51c12e545f16d9de4ef9572589bf41523975',481594233)}
MODELS={'e4':{'BVP':('Empatica E4',64,'BVP signal unit not documented','UTC, µs'), 'ACC':('Empatica E4',32,'1/64 g per count','UTC, µs')},
 'galaxy':{'PPG':('Galaxy Watch 5',25,'Raw sensor counts; check README','UTC, ms'), 'ACC':('Galaxy Watch 5',25,'m/s^2','UTC, ms')},
 'polar':{'ECG':('Polar H10',130,'mV','sensor ns + phone UTC+09, ms'), 'ACC':('Polar H10',200,'mg','sensor ns + phone UTC+09, ms')}}
CSV_KEYS=['subject','activity','device','signal','present','duration_s','n_samples','expected_fs_hz','observed_fs_hz','gap_count','gap_duration_s','nan_count','inf_count','duplicate_timestamps','nonmonotonic_timestamps','timestamp_source','source_path','note']


def fail(reason):
 print(f'TASK_BLOCKED: {reason}',flush=True); raise RuntimeError(reason)
def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def dumpcsv(path,rows,fields):
 path.parent.mkdir(parents=True,exist_ok=True)
 with open(path,'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows([{k: (r.get(k) if r.get(k) is not None else NA) for k in fields} for r in rows])
def norm_path_member(z):
 p=pathlib.PurePosixPath(z.filename.replace('\\','/'))
 if p.is_absolute() or '..' in p.parts or not p.parts or ':' in p.parts[0] or '\x00' in z.filename: fail('ZIP_PATH_UNSAFE: '+z.filename)
 if (z.external_attr >> 16)&0o170000==0o120000: fail('ZIP_SYMLINK_UNSAFE: '+z.filename)
 return p

def safe_extract(zpath,target):
 with zipfile.ZipFile(zpath) as z:
  allinfos=z.infolist(); members=[(v,norm_path_member(v)) for v in allinfos]
  total=sum(v.file_size for v,p in members if not v.is_dir())
  if total>45*1024**3:fail('ZIP_EXTRACT_SIZE_LIMIT_45_GiB')
  for v,p in members:
   if v.is_dir(): continue
   if v.file_size>15*1024**3:fail('ZIP_MEMBER_TOO_LARGE')
   dest=target.joinpath(*p.parts)
   if dest.exists():fail('EXTRACT_CONFLICT: '+str(dest))
   dest.parent.mkdir(parents=True,exist_ok=True)
   with z.open(v) as src,open(dest,'xb') as dst:shutil.copyfileobj(src,dst,1024*1024)

def build_manifest(folder):
 return [(p.relative_to(folder).as_posix(),p.stat().st_size,sha256(p)) for p in sorted(folder.rglob('*')) if p.is_file()]
def verify_manifest(folder,manifest):
 if not manifest.exists() or not folder.is_dir():return False
 try:
  with open(manifest,newline='',encoding='utf-8') as f:
   rows=list(csv.DictReader(f,delimiter='\t'))
  if not rows:return False
  for r in rows:
   p=folder/r['path']
   if not p.is_file() or p.stat().st_size!=int(r['size_bytes']) or sha256(p)!=r['sha256']:return False
  actual={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
  return actual=={r['path'] for r in rows}
 except (OSError,KeyError,ValueError):return False

def prepare(shared):
 results={}
 for dataset,(filename,digest,nbytes) in RAW.items():
  src=shared/'raw'/dataset/filename
  if not src.is_file(): fail('MISSING_SOURCE: '+str(src))
  if src.stat().st_size!=nbytes or sha256(src)!=digest:fail('RAW_SHA256_MISMATCH: '+dataset)
  print('RAW_SHA256_PASS',dataset,flush=True)
  results[dataset]=src
 for dataset in RAW:
  dst=shared/'extracted'/dataset; mf=shared/'checksums'/(dataset+'_extracted_manifest.tsv')
  if verify_manifest(dst,mf):print('REUSED_VERIFIED_EXTRACT',dataset,flush=True);continue
  if dst.exists() or mf.exists():fail('EXTRACTED_CONFLICT_OR_BAD_MANIFEST: '+dataset)
  dst.parent.mkdir(parents=True,exist_ok=True)
  if shutil.disk_usage(dst.parent).free<9*1024**3:fail('DISK_FREE_BELOW_9_GiB')
  with tempfile.TemporaryDirectory(prefix='T02_extract_',dir=dst.parent) as scratch:
   temp=pathlib.Path(scratch)/dataset;temp.mkdir()
   safe_extract(results[dataset],temp)
   if dataset.startswith('PPG-DaLiA'):
    nested=list(temp.rglob('data.zip'))
    if len(nested)!=1:fail('DALIA_INNER_DATA_ZIP_NOT_UNIQUE: '+str(len(nested)))
    inner=temp/'inner_data';inner.mkdir()
    safe_extract(nested[0],inner)
   items=build_manifest(temp)
   if not items:fail('EMPTY_EXTRACTION: '+dataset)
   shutil.move(str(temp),str(dst))
   mf.parent.mkdir(parents=True,exist_ok=True)
   tmp_mf=mf.with_suffix('.tsv.tmp')
   with open(tmp_mf,'w',newline='',encoding='utf-8') as f:
    w=csv.writer(f,delimiter='\t');w.writerow(['path','size_bytes','sha256']);w.writerows(items)
   os.replace(tmp_mf,mf)
   if not verify_manifest(dst,mf):fail('EXTRACT_VERIFY_FAILED: '+dataset)
   print('EXTRACT_MANIFEST_PASS',dataset,'files',len(items),flush=True)
 return {ds:shared/'extracted'/ds for ds in RAW}

def pull_evidence(root):
 evid=root/'data_registry'/'license_evidence';evid.mkdir(parents=True,exist_ok=True)
 endpoints={
 'zenodo_api.json':'https://zenodo.org/api/records/14635823',
 'zenodo_record.html':'https://zenodo.org/records/14635823',
 'uci_license.html':'https://archive.ics.uci.edu/dataset/495/ppg+dalia',
 'nlm_catalog.html':'https://datasetcatalog.nlm.nih.gov/dataset?q=0001992214',
 'github_commit.json':'https://api.github.com/repos/Kaist-ICLab/GalaxyPPG-Supplementary-Code/commits/main',
 'github_license.json':'https://api.github.com/repos/Kaist-ICLab/GalaxyPPG-Supplementary-Code/license'}
 records=[];commit=NA
 for name,url in endpoints.items():
  dest=evid/name
  try:
   req=urllib.request.Request(url,headers={'User-Agent':'NCHU-A01-G0-audit/1.0','Accept':'application/json, text/html'})
   with urllib.request.urlopen(req,timeout=25) as r:blob=r.read(6*1024*1024)
   dest.write_bytes(blob)
   records.append((name,url,dt.datetime.now(dt.timezone.utc).isoformat(),'FETCH_OK',sha256(dest)))
   if name=='zenodo_api.json':(root/'data_registry'/'zenodo_14635823.json').write_bytes(blob)
   if name=='github_commit.json':
    commit=json.loads(blob)['sha'];(root/'data_registry'/'galaxyppg_code_commit.txt').write_text(commit+'\n',encoding='utf-8')
  except Exception as e:
   records.append((name,url,dt.datetime.now(dt.timezone.utc).isoformat(),'NOT_AVAILABLE: '+type(e).__name__,'NOT_AVAILABLE'))
   print('EVIDENCE_NOT_AVAILABLE',name,type(e).__name__,flush=True)
 dumpcsv(evid/'source_access_log.csv',[dict(zip(['file','url','access_utc','status','sha256'],r)) for r in records],['file','url','access_utc','status','sha256'])
 if commit==NA:(root/'data_registry'/'galaxyppg_code_commit.txt').write_text(NA+'; commit lookup inaccessible\n',encoding='utf-8')
 return records

def parse_epoch(value, col=''):
 if value is None:return None
 s=str(value).strip();cl=col.lower()
 if not s:return None
 try:
  x=float(s)
  if not math.isfinite(x):return None
  # Numeric Unix time scale. Sensor monotonic timestamps without epoch must NOT be mapped to UTC.
  if 'sensortime' in cl or 'devicetime' in cl or 'nanos' in cl or '_ns' in cl:return None
  if x>=1e17:return x/1e9
  if x>=1e14:return x/1e6
  if x>=1e11:return x/1e3
  if x>=1e9:return x
  return None
 except ValueError:pass
 try:
  d=dt.datetime.fromisoformat(s.replace('Z','+00:00'))
  if d.tzinfo is None:return None
  return d.timestamp()
 except ValueError:return None

def get_csv(path):
 with path.open('r',newline='',encoding='utf-8-sig',errors='replace') as f:
  r=csv.DictReader(f)
  if not r.fieldnames:return [],[]
  return r.fieldnames,list(r)

def ts_and_columns(cols,rows,device):
 names={re.sub(r'[^a-z0-9]','',x.lower()):x for x in cols}
 if device=='polar':pref=['timestampPhone','phoneTime','phone_timestamp','phoneTimestamp','timestamp','time','datetime','date','recordedAt']
 else:pref=['timestamp','time','datetime','date','time_utc','timestamp_utc']
 key=next((names[re.sub(r'[^a-z0-9]','',k.lower())] for k in pref if re.sub(r'[^a-z0-9]','',k.lower()) in names),None)
 if key is None:
  key=next((c for c in cols if 'timestamp' in c.lower() and 'received' not in c.lower() and 'sensor' not in c.lower()),None)
 if key is None:return np.array([],float),NA
 times=np.array([parse_epoch(x.get(key),key) if parse_epoch(x.get(key),key) is not None else np.nan for x in rows],float)
 return times,key

def classify_file(path):
 s=path.stem.upper(); parts=[p.lower() for p in path.parts]
 if not path.suffix.lower()=='.csv':return None
 if 'event' in s.lower() or 'event' in [p.lower() for p in path.parts]:return ('events','Event')
 if 'galaxywatch' in parts or 'galaxy' in parts or any('galaxy' in p for p in parts): dev='galaxy'
 elif any(p in ('empaticae4','e4','empatica_e4') for p in parts):dev='e4'
 elif any(p in ('polarh10','polar','polar_h10') for p in parts):dev='polar'
 else:return None
 for sig in ('BVP','PPG','ACC','ECG'):
  if re.search(r'(^|[_\-])'+sig+r'([_\-]|$)',s) or s==sig:return(dev,sig)
 return None

def stats_from_times(times,fs):
 finite=times[np.isfinite(times)];dur=(float(np.max(finite))-float(np.min(finite))) if finite.size>=2 else None
 d=np.diff(times);valid=d[np.isfinite(d)];positive=valid[valid>0];med=float(np.median(positive)) if positive.size else None
 return dict(duration_s=dur if dur is not None else NA,observed_fs_hz=round(1/med,6) if med else NA,
  gap_count=int(np.sum(valid>2/fs)) if fs else NA,gap_duration_s=round(float(np.sum(np.maximum(valid[valid>2/fs]-1/fs,0))),6) if fs else NA,
  duplicate_timestamps=int(np.sum(valid==0)),nonmonotonic_timestamps=int(np.sum(valid<0)))
def signal_values(cols,rows,signal_name):
 keys=[c for c in cols if re.sub(r'[^a-z0-9]','',c.lower()) in ('value','bvp','ppg','green','ecg','ecgvalue','ecgdata','data','x','y','z','accx','accy','accz','axisx','axisy','axisz')]
 if not keys:
  return np.empty((0,0),float),NA
 vec=[]
 for row in rows:
  vv=[]
  for key in keys:
   try:vv.append(float(row[key]))
   except (TypeError,ValueError):vv.append(np.nan)
  vec.append(vv)
 return np.array(vec,dtype=float),','.join(keys)

def ecg_stats(time,values,fs):
 if values.size==0:return dict(ecg_present_fraction=NA,ecg_no_gap_fraction=NA,ecg_no_flatline_fraction=NA,ecg_clipping_fraction=NA,note='ECG numeric samples not parsed')
 yy=values[:,0];finite=np.isfinite(yy)
 present=float(finite.mean()) if len(yy) else NA
 # Consecutive identical finite observations >= 2 s; exact digital flat line only.
 flats=np.zeros(len(yy),bool);runs=np.where(np.diff(np.r_[False,finite,False]))[0].reshape(-1,2)
 for s,e in runs:
  v=yy[s:e];d=np.flatnonzero(np.r_[True,np.diff(v)!=0,True])
  for a,b in zip(d[:-1],d[1:]):
   if b-a>=int(math.ceil(2*fs)):flats[s+a:s+b]=True
 if time.size==len(yy) and np.isfinite(time).sum()>1:
  total=time[np.isfinite(time)];span=total.max()-total.min()+1/fs
  present_time=min(float(finite.sum()/fs),float(span))/span if span>0 else NA
  gap_frac=max(0.0,1-float(np.sum(np.maximum(np.diff(total)-1/fs,0)))/span) if span>0 else NA
 else:present_time=present;gap_frac=NA
 return dict(ecg_present_fraction=round(present_time,6) if isinstance(present_time,float) else present_time,
  ecg_no_gap_fraction=round(gap_frac,6) if isinstance(gap_frac,float) else gap_frac,
  ecg_no_flatline_fraction=round(float(1-flats.mean()),6),ecg_clipping_fraction=NA,
  note='Clipping NOT_AVAILABLE: ADC rails not documented; exact flat-line criterion >=2 s')

def event_intervals(root,subject):
 # Event CSV contains ENTER/EXIT and session; do not synthesize labels from filenames.
 out=[]
 for p in root.rglob('*.csv'):
  if subject not in p.parts or 'event' not in p.name.lower():continue
  cols,rr=get_csv(p)
  if not cols:continue
  low={c.lower():c for c in cols}
  status=low.get('status');session=low.get('session');time=low.get('timestamp') or low.get('time')
  if not all([status,session,time]):continue
  starts={}
  for r in rr:
   label=r[session];s=r[status].strip().upper();t=parse_epoch(r[time],time)
   if t is None:continue
   if s=='ENTER':starts[label]=t
   if s=='EXIT' and label in starts and t>starts[label]:out.append((label,starts.pop(label),t))
 return out

def intersect_activities(t,intervals):
 if t.size==0 or not np.isfinite(t).any():return [(NA+'; no parseable UTC event/timestamp',np.ones(len(t),bool))]
 masks=[(name,(t>=a)&(t<=b)) for name,a,b in intervals if b>a]
 return masks if masks else [(NA+'; event intervals not parsed',np.ones(len(t),bool))]

def audit_galaxy(root):
 allrows=[];devices=[];ecgs=[];acc={};actual_subs=set();activities=set()
 paths=list(root.rglob('*.csv'))
 for p in paths:
  sub=next((a for a in p.parts if re.fullmatch(r'P\d{2}',a,re.I)),None)
  if sub:actual_subs.add(sub)
 intervals={s:event_intervals(root,s) for s in actual_subs}
 for p in paths:
  sub=next((a for a in p.parts if re.fullmatch(r'P\d{2}',a,re.I)),None)
  classification=classify_file(p)
  if not sub or classification is None or classification[0]=='events':continue
  dev,ss=classification
  if ss not in MODELS.get(dev,{}):continue
  cols,rr=get_csv(p);t,tk=ts_and_columns(cols,rr,dev);vals,val_keys=signal_values(cols,rr,ss)
  fs=MODELS[dev][ss][1]
  for act,mask in intersect_activities(t,intervals.get(sub,[])):
   if len(t) and not mask.any():continue
   activities.add(act)
   this=t[mask] if len(t)==len(mask) else t
   v=vals[mask] if vals.shape[0]==len(mask) else vals
   st=stats_from_times(this,fs) if this.size else {}
   row=dict(subject=sub,activity=act,device=dev,signal=ss,present='YES' if len(this)>0 else 'NO',
    n_samples=len(this),expected_fs_hz=fs,nan_count=int(np.isnan(v).sum()) if v.size else NA,
    inf_count=int(np.isinf(v).sum()) if v.size else NA,timestamp_source=tk,source_path=str(p.relative_to(root)),
    note='Numeric signal columns: '+val_keys)
   row.update(st);allrows.append(row)
   devices.append(dict(dataset='GalaxyPPG',device=dev,signal=ss,model=MODELS[dev][ss][0],declared_fs_hz=fs,
    observed_fs_hz=row.get('observed_fs_hz',NA),units=MODELS[dev][ss][2],time_descriptor=MODELS[dev][ss][3],
    timestamp_column=tk,source_path=str(p.relative_to(root))))
   if ss=='ECG':ecgs.append(dict(dataset='GalaxyPPG',subject=sub,activity=act,**ecg_stats(this,v,fs)))
  if ss=='ACC' and len(t)>1 and vals.shape[1]>=3:
   if sub not in acc:acc[sub]={}
   # Avoid ambiguous multi-file merged data, retain each recording separately.
   acc[sub].setdefault(dev,[]).append((t,vals[:,:3],p.name))
 # Explicit missing-signal rows: never confuse absence of a row with missingness.
 present={(r['subject'],r['activity'],r['device'],r['signal']) for r in allrows}
 required=[('e4','BVP'),('e4','ACC'),('galaxy','PPG'),('galaxy','ACC'),('polar','ECG'),('polar','ACC')]
 for sub in sorted(actual_subs):
  activity_names={r['activity'] for r in allrows if r['subject']==sub}
  activity_names.update(a for a,_,_ in intervals.get(sub,[]))
  if not activity_names:activity_names={NA+'; events unavailable'}
  for activity in activity_names:
   for dev,ss in required:
    if (sub,activity,dev,ss) in present:continue
    allrows.append(dict(subject=sub,activity=activity,device=dev,signal=ss,present='NO',duration_s=NA,
      n_samples=0,expected_fs_hz=MODELS[dev][ss][1],observed_fs_hz=NA,gap_count=NA,gap_duration_s=NA,
      nan_count=NA,inf_count=NA,duplicate_timestamps=NA,nonmonotonic_timestamps=NA,
      timestamp_source=NA,source_path=NA,note='NOT_AVAILABLE; no matching parsed recording during activity'))
 print('GALAXY_SUBJECTS_OBSERVED',len(actual_subs),'DOCUMENTED_24',flush=True)
 return allrows,devices,ecgs,acc,sorted(actual_subs),sorted(activities)

def estimate_offset(a,b):
 # Exploratory synchronization audit using ACC-vs-ACC only, never a PPG or ECG correlation.
 t1,v1,_=a;t2,v2,_=b
 good1=np.isfinite(t1)&np.all(np.isfinite(v1),axis=1);good2=np.isfinite(t2)&np.all(np.isfinite(v2),axis=1)
 t1,v1=t1[good1],v1[good1];t2,v2=t2[good2],v2[good2]
 if len(t1)<50 or len(t2)<50:return None
 i1=np.argsort(t1);i2=np.argsort(t2);t1,v1=t1[i1],v1[i1];t2,v2=t2[i2],v2[i2]
 start=max(t1[0],t2[0]);stop=min(t1[-1],t2[-1]);windows=[]
 if stop-start<180:return None
 for s in np.arange(start,stop-179,180):
  grid=s+np.arange(1800)/10
  q=[]
  for t,v in ((t1,v1),(t2,v2)):
   uniq,ix=np.unique(t,return_index=True);v=v[ix]
   if len(uniq)<2 or (np.diff(uniq)>1).sum()>120:break
   mag=np.sqrt(np.sum(v*v,axis=1));z=np.interp(grid,uniq,mag,left=np.nan,right=np.nan)
   if not np.isfinite(z).all():break
   z=np.diff(z);z=z-z.mean();std=z.std()
   if std<1e-10:break
   q.append(z/std)
  if len(q)!=2:continue
  corr=signal.correlate(q[0],q[1],mode='full',method='fft');lags=signal.correlation_lags(len(q[0]),len(q[1]),mode='full')
  use=np.abs(lags)<=100; ix=np.argmax(corr[use]); lag=float(lags[use][ix])/10
  peak=float(corr[use][ix]/len(q[0]));windows.append(((s+90)-start,lag,peak))
 if len(windows)<2:return None
 xx=np.array([r[0] for r in windows]);yy=np.array([r[1] for r in windows]);pp=np.array([r[2] for r in windows])
 slope,intercept=np.polyfit(xx,yy,1)
 return dict(offset_s=round(float(intercept),4),drift_s_per_hour=round(float(slope*3600),4),
  windows=int(len(windows)),mean_normalized_xcorr=round(float(pp.mean()),5),
  note='ACC magnitude temporal difference; 10 Hz interpolation; 180 s nonoverlap; lag search ±10 s; exploratory; no data corrected')

def sync_table(acc,subs):
 out=[]
 for sub in subs:
  group=acc.get(sub,{})
  for aa,bb in (('e4','galaxy'),('polar','e4'),('polar','galaxy')):
   c1=group.get(aa,[]);c2=group.get(bb,[])
   status='NOT_AVAILABLE; ACC pair absent/UTC not parseable';r=None
   if c1 and c2:
    # Only use single-file recordings to avoid silently joining discontinuous sessions.
    r=estimate_offset(c1[0],c2[0]);status='NOT_AVAILABLE; insufficient shared motion/recording length' if not r else 'ESTIMATED'
   out.append(dict(subject=sub,pair=aa+' vs '+bb,status=status,**(r or dict(offset_s=NA,drift_s_per_hour=NA,windows=NA,mean_normalized_xcorr=NA,note=status))))
 return out

def audit_dalia(root):
 # Original dataset provides subject pickle arrays, including a 700 Hz chest-label stream.
 pickles=sorted(root.rglob('S[0-9]*.pkl'))
 subjects=[];availability=[];devices=[];ecgs=[];labels_seen=set()
 for p in pickles:
  match=re.fullmatch(r'S\d+',p.stem,re.I)
  if not match:continue
  # Trusted, hash-verified official dataset only. Pickle is not safe for arbitrary untrusted inputs.
  try:
   with open(p,'rb') as f:payload=pickle.load(f,encoding='latin1')
  except Exception as e:
   print('DALIA_PICKLE_NOT_LOADED',p.name,type(e).__name__,flush=True);continue
  sub=p.stem;subjects.append(sub)
  sig=payload.get('signal',{});wrist=sig.get('wrist',{});chest=sig.get('chest',{})
  labs=np.asarray(payload.get('activity',[])).ravel()  # activity=4 Hz; NEVER read 'label' (ECG-derived HR ground truth)
  act_types=payload.get('activity_types',None)
  if labs.size:
   change=np.r_[0,np.where(np.diff(labs)!=0)[0]+1,len(labs)]
   spans=[]
   for s,e in zip(change[:-1],change[1:]):
    if e<=s:continue
    code=labs[s]; label=str(code)
    if isinstance(act_types,(list,tuple,np.ndarray)):
     try:
      ix=int(code)
      if 0<=ix<len(act_types):label=str(act_types[ix])+' [code='+str(code)+']'
     except (ValueError,TypeError):pass
    elif isinstance(act_types,dict):
     label=str(act_types.get(int(code),act_types.get(str(int(code)),label)))+' [code='+str(code)+']'
    spans.append((label,int(s),int(e)))
  else:spans=[(NA,0,0)]
  for lbl,ls,le in spans:
   labels_seen.add(lbl)
   for dev,sig_name,dd,fs in [('wrist','BVP',wrist,64),('wrist','ACC',wrist,32),('chest','ECG',chest,700)]:
    arr=np.asarray(dd.get(sig_name,[]));fs_ref=700
    a=int(round(ls*fs/4));b=int(round(le*fs/4));segment=arr[a:b]
    if segment.ndim==1:segment=segment[:,None]
    cnt=len(segment);span=(le-ls)/4
    vals=segment.astype(float) if cnt else np.empty((0,1))
    observed=NA+'; no per-sample timestamps in pickle'
    availability.append(dict(subject=sub,activity=lbl,device=dev,signal=sig_name,present='YES' if cnt else 'NO',
      duration_s=round(span,5),n_samples=cnt,expected_fs_hz=fs,observed_fs_hz=observed,
      gap_count=NA,gap_duration_s=NA,nan_count=int(np.isnan(vals).sum()),inf_count=int(np.isinf(vals).sum()),
      duplicate_timestamps=NA,nonmonotonic_timestamps=NA,timestamp_source='Uniform inferred 0-based index; no UTC',source_path=str(p.relative_to(root)),note='Original 4 Hz activity label; mapping only from dataset activity_types if available'))
    devices.append(dict(dataset='DaLiA',device=dev,signal=sig_name,model='Empatica E4' if dev=='wrist' else 'RespiBAN Professional',
      declared_fs_hz=fs,observed_fs_hz=observed,units=NA+'; source README needed',time_descriptor='Inferred relative index; no absolute epoch',timestamp_column=NA,source_path=str(p.relative_to(root))))
    if sig_name=='ECG':ecgs.append(dict(dataset='DaLiA',subject=sub,activity=lbl,**ecg_stats(np.array([]),vals,fs)))
  del payload
 print('DALIA_SUBJECTS_OBSERVED',len(subjects),'DOCUMENTED_15',flush=True)
 return availability,devices,ecgs,subjects,sorted(labels_seen)

def main(root):
 root=root.resolve();project_state=root/'PROJECT_STATE.md'
 if not project_state.is_file() or PID not in project_state.read_text(encoding='utf-8',errors='replace'):fail('PROJECT_CONTEXT_UNVERIFIED: PROJECT_STATE.md missing/wrong project')
 plan=root/'plan'/'01_Ke_hoach_PPG_co_tay.md'
 if not plan.exists():fail('FROZEN_PLAN_NOT_FOUND')
 shared=root.parent/'Shared_Data'
 if not shared.exists():fail('SHARED_DATA_NOT_FOUND')
 print('TASK',TASK,'START_UTC',dt.datetime.now(dt.timezone.utc).isoformat(),flush=True)
 print('PYTHON',sys.version.split()[0],'NUMPY',np.__version__,'SCIPY',__import__('scipy').__version__,'OS',platform.platform(),flush=True)
 print('SCRIPT_SHA256',sha256(pathlib.Path(__file__)),flush=True)
 # Do not write to workspace before verifying BOTH raw ZIPs.
 for ds,(fn,h,size) in RAW.items():
  z=shared/'raw'/ds/fn
  if not z.is_file() or z.stat().st_size!=size or sha256(z)!=h:fail('RAW_HASH_OR_SIZE_MISMATCH: '+ds)
 print('RAW_INTEGRITY_GATE_PASS',flush=True)
 outdirs=prepare(shared)
 print('PHASE_EXTRACT_PASS',flush=True)
 evidence=pull_evidence(root)
 gal,gd,ge,acc,gsubs,gact=audit_galaxy(outdirs['GalaxyPPG_zenodo14635823'])
 dal,dd,de,dsubs,dlabs=audit_dalia(outdirs['PPG-DaLiA_UCI495'])
 if not gsubs or not dsubs:fail('AUDIT_ZERO_SUBJECTS: inspect extracted structure/schema')
 output=root/'outputs'/'T02';output.mkdir(parents=True,exist_ok=True)
 dumpcsv(output/'availability_galaxyppg.csv',gal,CSV_KEYS)
 dumpcsv(output/'availability_dalia.csv',dal,CSV_KEYS)
 dumpcsv(output/'device_sampling.csv',gd+dd,['dataset','device','signal','model','declared_fs_hz','observed_fs_hz','units','time_descriptor','timestamp_column','source_path'])
 dumpcsv(output/'ecg_technical.csv',ge+de,['dataset','subject','activity','ecg_present_fraction','ecg_no_gap_fraction','ecg_no_flatline_fraction','ecg_clipping_fraction','note'])
 sync=sync_table(acc,gsubs)
 dumpcsv(output/'timing_offsets.csv',sync,['subject','pair','status','offset_s','drift_s_per_hour','windows','mean_normalized_xcorr','note'])
 docs='https://www.nature.com/articles/s41597-025-05152-z ; Data Records, Technical Validation; accessed 2026-11-19'
 report=f'''# EXECUTOR REPORT | {TASK}\n\n- TECHNICAL_STATUS: PARTIAL pending completeness/manual confirmation; not scientific PASS\n- PROJECT_ID: {PID}\n- START/END: {dt.datetime.now(dt.timezone.utc).isoformat()}\n- DATA: Both source ZIPs matched frozen expected SHA-256 and sizes before extraction.\n- LOCKED_ITEMS_UNCHANGED: No writes to raw/ or plan/ or PROJECT_STATE.md.\n- OBSERVED SUBJECTS: DaLiA {len(dsubs)} (documented 15); GalaxyPPG {len(gsubs)} (documented 24).\n- ACTIVITIES_DALIA_RAW_LABELS: {', '.join(dlabs) if dlabs else NA}\n- ACTIVITIES_GALAXY_EVENT_LABELS: {', '.join(gact) if gact else NA}\n- DECLARED GALAXY DEVICE/RATES: E4 BVP 64 Hz, E4 ACC 32 Hz (1/64 g); GW5 PPG+ACC 25 Hz (ACC m/s²); Polar ECG 130 Hz, ACC 200 Hz (mg). Source: {docs}\n- DECLARED DALIA DEVICE: wrist Empatica E4 = YES (GalaxyPPG Scientific Data, Dataset Comparison; original DaLiA readme PDF must be manually checked); chest RespiBAN.\n- TIMESTAMP NOTE: Galaxy E4 UTC microseconds; Galaxy Watch UTC milliseconds; Polar sensor nanoseconds and phone UTC+09 milliseconds. Values and alignment require CSV verification.\n- ECG CLIPPING: NOT_AVAILABLE until source documents quantify ADC rails. Exact-value flat lines >=2 s reported separately. Do not treat observed finite samples as ECG-valid windows.\n- TIMING METHOD: ECG/PPG NOT used in correlation. ACC-vs-ACC only; estimates are exploratory and never applied to stored signals.\n- LICENSE: API/HTML provenance files in data_registry/license_evidence; inspect exact license terms before redistribution.\n- Galaxy P01 documented no Galaxy Watch/event data: paper Technical Validation, Dataset Completeness; audit does not exclude subjects.\n- OUTPUTS: outputs/T02/*.csv ; data_registry/license_evidence ; Shared_Data/checksums/*_extracted_manifest.tsv\n- NEXT_ACTION: Director reviews missing signal/time/clip evidence and confirms G0 inclusion and alignment decisions.\n\n## File registry\n'''
 for p in sorted(output.glob('*.csv')):report+=f'- {p.relative_to(root)} ; SHA256={sha256(p)}\n'
 report+='\n## Source access evidence\n'
 for row in evidence:report+=f'- {row[0]}: {row[3]} ; {row[1]}\n'
 report+='\n## Important limits\n- Do NOT infer local PC passed prior to observing complete pipeline log.\n- PPG-DaLiA pickle has no explicit UTC timestamps: gap, duplicated timestamp and observed timing are NOT_AVAILABLE.\n- Missing/unparsed files and event annotations remain NOT_AVAILABLE, no invented values.\n'
 rp=root/'reports'/(TASK+'_DATA_INTAKE_REPORT.md');rp.parent.mkdir(parents=True,exist_ok=True);rp.write_text(report,encoding='utf-8')
 print('REPORT_PATH',rp,'SHA256',sha256(rp),flush=True)
 # Engineering complete does not assert full G0 acceptance when required data missing.
 print('TASK_PASS: pipeline technical execution completed; inspect NOT_AVAILABLE fields',flush=True)
 print('NEXT_ACTION: send reports/NCHU_5090_A01-T02_DATA_INTAKE_REPORT.md to Director',flush=True)

if __name__=='__main__':
 try:
  if len(sys.argv)!=2:fail('USAGE: t02.py PROJECT_ROOT')
  main(pathlib.Path(sys.argv[1]))
 except Exception as e:
  print(f'TASK_FAIL: {type(e).__name__}: {e}',file=sys.stderr,flush=True)
  sys.exit(2)
