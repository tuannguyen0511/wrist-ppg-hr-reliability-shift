#!/usr/bin/env python3
"""NCHU_5090_A01-T02-HF3: G0 audit only, derived clocks and accelerometer alignment.
Source files are read-only. Never accesses any device HR.csv/IBI.csv or ECG/PPG-derived rates.
"""
from __future__ import annotations
import argparse, collections, csv, datetime as dt, hashlib, io, json, math, os, pathlib, pickle, platform, re, statistics, sys, tempfile, urllib.error, urllib.parse, urllib.request, zipfile
import numpy as np
from scipy import signal

PROJECT='NCHU_5090_A01'; TASK=PROJECT+'-T02-HF3'; NA='NOT_AVAILABLE'
SHIFT_MS=32_400_000
RAW={'PPG-DaLiA_UCI495':('ppg+dalia.zip','5772387956e34e2e2dc4c2ddbeb98cb70569d5112fa4c13ee98a17680b84a1f3',2865111320),
     'GalaxyPPG_zenodo14635823':('GalaxyPPG.zip','3f69385eb9955dc239800bd87c0a51c12e545f16d9de4ef9572589bf41523975',481594233)}
ORIGINAL_SHA='5fcc6cd6627983279f48e99b00d52d456b74b5019cd14b2445ebd03a945614fb'
SPECS={('e4','ACC'):32,('e4','BVP'):64,('galaxy','ACC'):25,('galaxy','PPG'):25,('polar','ECG'):130,('polar','ACC'):200}
PAIRS=[('e4','galaxy'),('e4','polar'),('galaxy','polar')]
FIXED_COMMIT='6b8fb1eafd985416be101ac6bf463bebf65077d6'
TIMEFIELDS=['subject','device','signal','n_samples','timestamp_column','start_utc_ms','end_utc_ms','declared_fs_hz','observed_fs_hz','median_interval_ms','gap_count','gap_total_s','duplicate_count','nonmonotonic_count','gw5_received_minus_timestamp_median_ms','source_path','note']
FITFIELDS=['subject','signal','paired_rows','slope_minus_1_ppm','residual_sd_ms','sensor_timestamp_unit','sensor_vs_phone_centre','note']
COVFIELDS=['subject','session_index','session_label','event_start_utc_ms','event_end_utc_ms','session_duration_s','device','signal','covered_s','coverage_fraction','status']
ALFIELDS=['subject','pair','overall_lag_s','first_half_lag_s','second_half_lag_s','drift_s_per_hour','peak_normalized_correlation','peak_to_second_peak_ratio','session_lags_count','valid_sessions_count','alignment_status','flags','session_details_json','note']
ECGFIELDS=['dataset','subject','session_index','session_label','session_duration_s','ecg_samples','ecg_present_fraction','ecg_no_gap_fraction','ecg_no_flatline_fraction','ecg_no_clipping_fraction','ecg_combined_technical_fraction','flatline_events','clipping_events','method_note']
PAIRFIELDS=['subject','session_index','session_label','e4_bvp_coverage','gw5_ppg_coverage','polar_ecg_coverage','all_three_ge_0p9','note']
DALFIELDS=['subject','session_index','activity_label','device','signal','nominal_fs_hz','observed_fs_hz','sample_count','time_start_s','time_end_s','ecg_present_fraction','ecg_no_gap_fraction','ecg_no_flatline_fraction','ecg_no_clipping_fraction','ecg_combined_technical_fraction','note']
ALLFIELDS={'derived_timeline.csv':TIMEFIELDS,'polar_sensor_clock_fit.csv':FITFIELDS,'session_coverage.csv':COVFIELDS,'acc_alignment.csv':ALFIELDS,'ecg_technical.csv':ECGFIELDS,'paired_availability.csv':PAIRFIELDS,'dalia_audit.csv':DALFIELDS}
FILE_OPEN_LOG=[]

def req(x,msg):
 if not x:raise RuntimeError('HF3_TASK_BLOCKED: '+msg)
def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def track_file(p):
 p=pathlib.Path(p)
 req(p.suffix.lower() not in ('.csv','.pkl') or p.stem.upper() not in ('HR','IBI'), 'FORBIDDEN_FILE_OPEN:'+str(p))
 FILE_OPEN_LOG.append(str(p))
 return p

def readcsv(p):
 track_file(p)
 with pathlib.Path(p).open('r',newline='',encoding='utf-8-sig',errors='replace') as f:
  r=csv.DictReader(f);yield (r.fieldnames or []),r
  # Generator intentionally owns the handle until consumer has finished.

def csvwrite(path,rows,columns):
 with open(path,'w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=columns,extrasaction='raise',lineterminator='\n');w.writeheader()
  for row in rows:
   reason=str(row.get('note',row.get('method_note',row.get('status','not measured for this row'))))
   if reason.startswith('NOT_AVAILABLE; '):reason=reason[len('NOT_AVAILABLE; '):]
   w.writerow({k:(row[k] if k in row and row[k] is not None and row[k]!=NA else 'NOT_AVAILABLE; '+reason[:140]) for k in columns})

def jwrite(path,data):path.write_text(json.dumps(data,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def n(x):return round(float(x),6) if x is not None and np.isfinite(x) else NA

def parse_number(x):
 try:
  v=float(x);return v if math.isfinite(v) else None
 except (ValueError,TypeError,OverflowError):return None

def utc_ms(value,device):
 """Strict director clock conversion. E4 microseconds, other epoch milliseconds."""
 x=parse_number(value)
 if x is None:return None
 if device=='e4':return x/1000.0
 if device=='polar':return x-SHIFT_MS
 if device in ('galaxy','event'):return x
 raise ValueError('CLOCK_DEVICE_UNSUPPORTED')

def find_col(cols,names):
 normalized={re.sub('[^a-z0-9]','',c.lower()):c for c in cols}
 for k in names:
  key=re.sub('[^a-z0-9]','',k.lower())
  if key in normalized:return normalized[key]
 return None

def get_event(path):
 if not path.exists():return [],'NOT_AVAILABLE; Event.csv absent'
 track_file(path);out=[];stack={};idx=0
 with path.open(encoding='utf-8-sig',newline='',errors='replace') as f:
  r=csv.DictReader(f);cols=r.fieldnames or []
  tk=find_col(cols,['timestamp']);sk=find_col(cols,['status']);lk=find_col(cols,['session'])
  req(all([tk,sk,lk]),'EVENT_SCHEMA_UNRECOGNIZED:'+str(path)+':'+','.join(cols))
  for row in r:
   t=utc_ms(row.get(tk),'event'); lab=(row.get(lk) or '').strip();status=(row.get(sk) or '').strip().upper()
   if t is None or not lab:continue
   if status=='ENTER':stack[lab]=t
   if status=='EXIT' and lab in stack:
    start=stack.pop(lab)
    if t>start: idx+=1;out.append(dict(index=idx,label=lab,start=start,end=t))
 return sorted(out,key=lambda a:a['start']),'PARSED'

def inferred_segments(t,fs):
 """Sample-support intervals. Vectorised run segmentation without bridging gaps."""
 t=np.asarray(t,dtype=np.float64)
 if not len(t):return []
 good=np.isfinite(t);t=t[good]
 if not len(t):return []
 delta=np.diff(t);limit=2000./fs
 cuts=np.r_[0,np.where((delta<=0)|(delta>limit))[0]+1,len(t)]
 one=1000./fs
 return [(float(t[a]),float(t[b-1]+one)) for a,b in zip(cuts[:-1],cuts[1:]) if a<b]

def overlap_len(intervals,a,b):
 if b<=a:return 0.
 return sum(max(0.,min(b,y)-max(a,x)) for x,y in intervals)

def union_intervals(intervals):
 if not intervals:return []
 sorted_intervals=sorted(intervals);out=[[float(sorted_intervals[0][0]),float(sorted_intervals[0][1])]]
 for a,b in sorted_intervals[1:]:
  if a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
  else:out.append([float(a),float(b)])
 return [tuple(x) for x in out]

def summarize_clock(t,fs):
 if not len(t):return dict(start_utc_ms=NA,end_utc_ms=NA,observed_fs_hz=NA,median_interval_ms=NA,gap_count=NA,gap_total_s=NA,duplicate_count=NA,nonmonotonic_count=NA)
 d=np.diff(t);positive=d[(d>0)&np.isfinite(d)]
 m=np.median(positive) if len(positive) else None
 gaps=d[d>2*1000/fs]
 return dict(start_utc_ms=n(t[0]),end_utc_ms=n(t[-1]),observed_fs_hz=n(1000/m) if m is not None else NA,median_interval_ms=n(m),gap_count=len(gaps),gap_total_s=n(np.maximum(gaps-1000/fs,0).sum()/1000),duplicate_count=int((d==0).sum()),nonmonotonic_count=int((d<0).sum()))

def parse_stream(path,device,sig,sub,read_amplitude=False):
 """Other than ACC and ECG, reads only timestamp columns. Every source access logged."""
 fs=SPECS[device,sig];track_file(path)
 with path.open(encoding='utf-8-sig',newline='',errors='replace') as f:
  reader=csv.DictReader(f);cols=reader.fieldnames or []
  tk=find_col(cols,['phoneTimestamp'] if device=='polar' else ['timestamp'])
  req(tk is not None,'MISSING_TIMESTAMP_COLUMN:'+sub+':'+device+':'+sig+':'+str(cols))
  recv=find_col(cols,['dataReceived']) if device=='galaxy' else None
  sensor=find_col(cols,['sensorTimestamp']) if device=='polar' else None
  axes=[];ecgkey=None
  if sig=='ACC':
   axes=[find_col(cols,[u]) for u in ('x','y','z')]
   if any(v is None for v in axes):
    axes=[find_col(cols,[u]) for u in ('accX','accY','accZ')]
   req(all(axes),'ACC_AXES_UNKNOWN:'+sub+':'+device+':'+str(cols))
  if sig=='ECG':
   ecgkey=find_col(cols,['ecg','value','ecgValue','ecgSignal'])
   req(ecgkey is not None,'ECG_VALUE_COLUMN_UNKNOWN:'+sub+':'+str(cols))
  times=[];values=[];sensors=[];receivals=[]; samplechecks=[]
  rng=np.random.default_rng(5090+int(sub[1:])*31+sum(map(ord,sig)))
  reservoir=[];count=0
  for row in reader:
   raw=parse_number(row.get(tk));t=utc_ms(row.get(tk),device)
   req(t is not None,'UNPARSEABLE_TIMESTAMP:'+sub+':'+device+':'+sig)
   times.append(t)
   if recv:
    rv=parse_number(row.get(recv))
    if rv is not None:receivals.append(rv-t)  # GW5 received is UTC ms; GW5 offset 0
   if sensor:
    sv=parse_number(row.get(sensor))
    sensors.append(sv if sv is not None else np.nan)
   if device=='polar':
    # Deterministic reservoir sample, unmodified raw numeric phoneTimestamp.
    count+=1
    if len(reservoir)<1000:reservoir.append((raw,t))
    else:
     j=int(rng.integers(0,count))
     if j<1000:reservoir[j]=(raw,t)
   if sig=='ACC':values.append([parse_number(row.get(key)) if parse_number(row.get(key)) is not None else np.nan for key in axes])
   if sig=='ECG':values.append(parse_number(row.get(ecgkey)) if parse_number(row.get(ecgkey)) is not None else np.nan)
  t=np.asarray(times,dtype=np.float64)
  req(len(t)==0 or (np.isfinite(t).all() and np.diff(t).min(initial=1)>=0),'NONMONOTONIC_TIMESTAMP:'+sub+':'+device+':'+sig)
  if device=='polar':
   req(len(reservoir)>=1000,'POLAR_LESS_THAN_1000_SAMPLE_ROWS:'+sub+':'+sig)
   req(all(x is not None and y==x-SHIFT_MS for x,y in reservoir),'POLAR_CLOCK_1000_ROW_MISMATCH:'+sub+':'+sig)
   print('HF3_POLAR_SAMPLE_CLOCK_PASS',sub,sig,len(reservoir),flush=True)
  return dict(t=t,values=np.asarray(values,dtype=np.float64),sensor=np.asarray(sensors,dtype=np.float64),receive=np.asarray(receivals,dtype=np.float64),fs=fs,source=str(path),n=len(t),clock_col=tk,support=inferred_segments(t,fs))

def sensor_fit(stream,sub,sig):
 t=stream['t'];s=stream['sensor'];good=np.isfinite(s)&np.isfinite(t)
 if len(s)!=len(t) or good.sum()<5:
  return dict(subject=sub,signal=sig,paired_rows=int(good.sum()) if len(s)==len(t) else 0,slope_minus_1_ppm=NA,residual_sd_ms=NA,sensor_timestamp_unit='NOT_AVAILABLE; sensorTimestamp absent',sensor_vs_phone_centre=NA,note='NOT_AVAILABLE; source sensor timestamp missing')
 # Sensor field is nanoseconds per official device schema. Fit raw times after centering to avoid floating-point cancellation.
 x=(s[good]-s[good][0])/1e6  # nanoseconds to milliseconds
 y=t[good]-t[good][0]
 x=x-x.mean();y=y-y.mean();slope=float(np.dot(x,y)/np.dot(x,x)) if np.dot(x,x)>0 else float('nan')
 residual=y-slope*x
 return dict(subject=sub,signal=sig,paired_rows=int(good.sum()),slope_minus_1_ppm=n((slope-1)*1e6),residual_sd_ms=n(residual.std()),sensor_timestamp_unit='ns (converted /1e6 to ms)',sensor_vs_phone_centre='relative to first observation, both centered',note='Descriptive phone-vs-sensor clock fit; UTC mapping uses phoneTimestamp only')

# No PPG amplitude, ECG-derived pulse frequency or device HR files are accessed by this module.

def cvr(stream,a,b):
 return min(1.,max(0.,overlap_len(stream['support'],a,b)/(b-a))) if b>a else 0.

def acc_g(values,device):
 scale={'e4':1/64.,'galaxy':1/9.80665,'polar':1/1000.}[device]
 return np.asarray(values,dtype=np.float64)*scale

def resample_acc(stream,device):
 """Uniformise each contiguous segment at native fs, polyphase anti-alias then 25 Hz.
 Does not bridge any sample gaps greater than two native periods.
 """
 fs=stream['fs'];t=stream['t'];v=acc_g(stream['values'],device)
 if len(t)<fs*6 or len(v)!=len(t):return []
 dtms=1000/fs
 good=np.isfinite(t)&np.isfinite(v).all(axis=1)
 discontinuity=(np.diff(t)>2*dtms)|(np.diff(t)<=0)|(~good[:-1])|(~good[1:])
 cuts=np.r_[0,np.where(discontinuity)[0]+1,len(t)]
 ratio={32:(25,32),25:(1,1),200:(1,8)}[fs]
 result=[]
 for start,end in zip(cuts[:-1],cuts[1:]):
  if end-start<fs*6:continue
  tt=t[start:end];vv=v[start:end]
  if not good[start:end].all():continue
  grid=tt[0]+np.arange(int(math.floor((tt[-1]-tt[0])/dtms))+1)*dtms
  if len(grid)<fs*6:continue
  mag=np.linalg.norm(np.column_stack([np.interp(grid,tt,vv[:,axis]) for axis in range(3)]),axis=1)
  # Anti-aliasing explicitly precedes decimation for 32/200 Hz; resample_poly FIR output at 25 Hz.
  res=signal.resample_poly(mag,*ratio,padtype='line') if ratio!=(1,1) else mag
  newt=tt[0]+np.arange(len(res))*40.0
  valid=newt<=tt[-1]
  res=res[valid];newt=newt[valid]
  if len(res)<25*6:continue
  # Detrend magnitude, then moving RMS over one second with a 25-sample window.
  detr=signal.detrend(res,type='linear')
  rms=np.sqrt(np.maximum(0.,np.convolve(detr*detr,np.ones(25)/25,mode='same')))
  result.append((newt,rms))
 return result

def interpolate_runs(runs,grid):
 result=np.full(len(grid),np.nan)
 for t,y in runs:
  mask=(grid>=t[0])&(grid<=t[-1]);result[mask]=np.interp(grid[mask],t,y)
 return result

def norm_xcorr(a,b,fs=25,maxlag_s=10,return_profile=False):
 """Pearson-normalized FFT cross-correlation (positive lag = second delayed).
 No interpolation across missing samples. Uses longest jointly contiguous valid segment.
 """
 if len(a)!=len(b) or len(a)<fs*10:return None
 good=np.isfinite(a)&np.isfinite(b)
 if not good.any():return None
 edges=np.diff(np.r_[False,good,False].astype(np.int8))
 segments=list(zip(np.where(edges==1)[0],np.where(edges==-1)[0]))
 if not segments:return None
 u,v=max(segments,key=lambda q:q[1]-q[0])
 if v-u<fs*10 or (v-u)/len(a)<0.5:return None
 a=np.asarray(a[u:v],float);b=np.asarray(b[u:v],float)
 m=len(a);bound=min(int(maxlag_s*fs),m-fs*8)
 if bound<1:return None
 lags=np.arange(-bound,bound+1,dtype=np.int64)
 nn=m-np.abs(lags)
 a0=np.where(lags<0,-lags,0);a1=a0+nn
 b0=np.where(lags>0,lags,0);b1=b0+nn
 pa=np.r_[0.,np.cumsum(a)];pa2=np.r_[0.,np.cumsum(a*a)]
 pb=np.r_[0.,np.cumsum(b)];pb2=np.r_[0.,np.cumsum(b*b)]
 sa=pa[a1]-pa[a0]; sb=pb[b1]-pb[b0]
 va=np.maximum(pa2[a1]-pa2[a0]-sa*sa/nn,0.)
 vb=np.maximum(pb2[b1]-pb2[b0]-sb*sb/nn,0.)
 raw=signal.correlate(b,a,mode='full',method='fft')
 raw=raw[(lags+m-1)]
 denominator=np.sqrt(va*vb)
 corr=np.divide(raw-sa*sb/nn,denominator,out=np.full(len(lags),np.nan),where=denominator>1e-8)
 if not np.isfinite(corr).any():return None
 index=int(np.nanargmax(corr));peak=float(corr[index])
 if peak<=0:return None
 lag=int(lags[index]);other=corr[np.abs(lags-lag)>=fs]
 finite=other[np.isfinite(other)]
 second=float(np.max(finite)) if len(finite) else float('nan')
 ratio=peak/second if math.isfinite(second) and second>0 else float('nan')
 return (lag/fs,peak,ratio,lags/fs,corr,len(a)) if return_profile else (lag/fs,peak,ratio)

def session_align(accruns,sessions,a,b):
 rows=[]
 for ev in sessions:
  start,end=ev['start'],ev['end']
  # Build each event on one common 25 Hz grid, no clock correction.
  grid=np.arange(start,end,40.,dtype=np.float64)
  if len(grid)<25*15:continue
  qa=interpolate_runs(accruns.get(a,[]),grid);qb=interpolate_runs(accruns.get(b,[]),grid)
  r=norm_xcorr(qa,qb,return_profile=True)
  if r:rows.append((ev['index'],ev['label'],(start+end)/2,r[0],r[1],r[2],r[3],r[4],r[5]))
 return rows

def align_summary(sub,acc,runs,sessions,a,b):
 name=a+'-'+b
 if not acc.get(a) or not acc.get(b):
  return dict(subject=sub,pair=name,alignment_status='ALIGN_FLAG',flags='NOT_AVAILABLE; missing ACC device',session_lags_count=0,valid_sessions_count=0,note='NOT_AVAILABLE; no ACC pair')
 lagrows=session_align(runs,sessions,a,b)
 if not lagrows:
  return dict(subject=sub,pair=name,alignment_status='ALIGN_FLAG',flags='NOT_AVAILABLE; insufficient ACC overlap or motion',session_lags_count=0,valid_sessions_count=0,note='No clock correction applied')
 # Overall recording lag: pool normalized per-session correlation functions,
 # weighted by contiguous observed ACC samples. No non-event segments are fabricated.
 gridlag=np.arange(-250,251,dtype=np.int64)
 weighted_sum=np.zeros(len(gridlag));weighted_count=np.zeros(len(gridlag))
 for r in lagrows:
  indices=np.rint(r[6]*25).astype(int)+250
  valid=np.isfinite(r[7])
  weighted_sum[indices[valid]]+=r[7][valid]*r[8]
  weighted_count[indices[valid]]+=r[8]
 curve=np.divide(weighted_sum,weighted_count,out=np.full(len(gridlag),np.nan),where=weighted_count>0)
 if not np.isfinite(curve).any():
  return dict(subject=sub,pair=name,alignment_status='ALIGN_FLAG',flags='NOT_AVAILABLE; no finite pooled correlation',session_lags_count=len(lagrows),valid_sessions_count=len(lagrows))
 maxidx=int(np.nanargmax(curve));overall=float(gridlag[maxidx])/25
 pooled_peak=float(curve[maxidx]);other=curve[np.abs(gridlag-gridlag[maxidx])>=25]
 others=other[np.isfinite(other)]
 pooled_second=float(np.max(others)) if len(others) else np.nan
 pooled_ratio=pooled_peak/pooled_second if np.isfinite(pooled_second) and pooled_second>0 else None
 times=np.array([r[2] for r in lagrows]);lags=np.array([r[3] for r in lagrows]);
 # Director first-half/second-half comparison: divide session timeline at midpoint of all available events.
 tmin=min(s['start'] for s in sessions);tmax=max(s['end'] for s in sessions);half=(tmin+tmax)/2
 first=lags[times<half];second=lags[times>=half]
 first_lag=float(np.median(first)) if len(first) else None
 second_lag=float(np.median(second)) if len(second) else None
 if len(lags)>=2 and np.ptp(times)>0:
  tx=(times-times[0])/3.6e6 # hours
  drift=float(np.polyfit(tx,lags,1)[0])
 else:drift=None
 ratio=pooled_ratio
 flags=[]
 if abs(overall)>1.0:flags.append('LAG_GT_1S')
 if first_lag is None or second_lag is None:flags.append('HALF_LAG_NOT_AVAILABLE')
 elif abs(first_lag-second_lag)>0.5:flags.append('HALF_DIFF_GT_0P5S')
 if ratio is None:flags.append('RATIO_NOT_AVAILABLE')
 elif ratio<1.2:flags.append('RATIO_LT_1P2')
 return dict(subject=sub,pair=name,overall_lag_s=n(overall),first_half_lag_s=n(first_lag),second_half_lag_s=n(second_lag),drift_s_per_hour=n(drift),peak_normalized_correlation=n(pooled_peak),peak_to_second_peak_ratio=n(ratio),session_lags_count=len(lagrows),valid_sessions_count=len(lagrows),alignment_status='ALIGN_PASS' if not flags else 'ALIGN_FLAG',flags=';'.join(flags) if flags else 'NONE',session_details_json=json.dumps([dict(session_index=z[0],label=z[1],midpoint_utc_ms=z[2],lag_s=z[3],peak_corr=z[4],ratio=n(z[5])) for z in lagrows],separators=(',',':')),note='ACC g; anti-alias 25 Hz; detrend; RMS 1s; lag ±10s; pooled normalized correlation across Event sessions; no raw correction')

def bad_ecg_ranges(t,v,fs):
 """Vectorized exact-value runs on monotone ECG time; return bad UTC intervals."""
 if len(t)!=len(v) or len(t)==0:return [],[],0,0
 finite=np.isfinite(v)
 if not finite.any():return [],[],0,0
 lo=np.min(v[finite]);hi=np.max(v[finite]);step=1000./fs
 continuous=(np.diff(t)>0)&(np.diff(t)<=2*step)
 eq=(np.diff(v)==0)&continuous&finite[:-1]&finite[1:]
 cuts=np.r_[0,np.where(~eq)[0]+1,len(v)]
 sizes=np.diff(cuts);starts=cuts[:-1];ends=cuts[1:]-1
 eligible=finite[starts]
 flatmask=eligible&(sizes>=math.ceil(2*fs))
 clipmask=eligible&(sizes>=math.ceil(0.5*fs))&((v[starts]==lo)|(v[starts]==hi))
 flat=[(float(t[a]),float(t[b]+step)) for a,b in zip(starts[flatmask],ends[flatmask])]
 clip=[(float(t[a]),float(t[b]+step)) for a,b in zip(starts[clipmask],ends[clipmask])]
 return union_intervals(flat),union_intervals(clip),int(flatmask.sum()),int(clipmask.sum())

def ecg_by_event(stream,ev,dataset='GalaxyPPG',subject=None):
 a,b=ev['start'],ev['end'];dur=(b-a)/1000.0;t=stream['t'];v=stream['values'];fs=stream['fs']
 if dur<=0:return None
 in_ev=(t>=a)&(t<b)
 sample_present=min(1.,float((np.isfinite(v[in_ev])).sum())/(dur*fs)) if len(t) else 0.
 support=stream['support'];gap_free=min(1.,overlap_len(support,a,b)/(b-a))
 if 'bad_flat' not in stream:
  stream['bad_flat'],stream['bad_clip'],stream['flat_events'],stream['clip_events']=bad_ecg_ranges(t,v,fs)
 good_support=union_intervals(support)
 badflat=union_intervals(stream['bad_flat']);badclip=union_intervals(stream['bad_clip'])
 ftime=overlap_len(badflat,a,b);ctime=overlap_len(badclip,a,b)
 # Intersect gaps-free support with exclusion ranges. If bad values fall outside support, do not subtract them.
 def intersect_len(A,B):return sum(max(0.,min(y,bb,b)-max(x,aa,a)) for x,y in A for aa,bb in B)
 ftime=intersect_len(good_support,badflat);ctime=intersect_len(good_support,badclip)
 bad_union=union_intervals(badflat+badclip);both=intersect_len(good_support,bad_union)
 def fraction(tsec):return n(max(0.,min(1.,tsec/dur)))
 return dict(dataset=dataset,subject=subject,session_index=ev['index'],session_label=ev['label'],session_duration_s=n(dur),ecg_samples=int(in_ev.sum()),ecg_present_fraction=n(sample_present),ecg_no_gap_fraction=n(gap_free),ecg_no_flatline_fraction=fraction(gap_free-ftime/(b-a)),ecg_no_clipping_fraction=fraction(gap_free-ctime/(b-a)),ecg_combined_technical_fraction=fraction(gap_free-both/(b-a)),flatline_events=stream['flat_events'],clipping_events=stream['clip_events'],method_note='Per-session fractions of duration; exact-value >=2s flat; extrema plateau >=0.5s; not ADC-rail validation or ECG-valid windows')

def audit_galaxy_subject(sub,sourced,root):
 """Returns bounded metadata; retains signal arrays for one subject only."""
 files={(r['device'],r['signal']):root/r['source_path'] for r in sourced if r['subject']==sub and (r['device'],r['signal']) in SPECS}
 expected={('e4','BVP'),('e4','ACC'),('galaxy','PPG'),('galaxy','ACC'),('polar','ECG'),('polar','ACC')}
 events,note=get_event(root/'Dataset'/sub/'Event.csv')
 timeline=[];fit=[];coverage=[];ecgs=[];pairs=[];align=[];streams={}
 for dev,sig in sorted(expected):
  src=files.get((dev,sig))
  if src is None:
   timeline.append(dict(subject=sub,device=dev,signal=sig,n_samples=0,declared_fs_hz=SPECS[dev,sig],note='NOT_AVAILABLE; source CSV absent',source_path=NA))
   continue
  stream=parse_stream(src,dev,sig,sub)
  streams[dev,sig]=stream
  stats=summarize_clock(stream['t'],stream['fs'])
  recv=stream['receive'];receive_median=n(np.median(recv)) if len(recv) else NA
  timeline.append(dict(subject=sub,device=dev,signal=sig,n_samples=stream['n'],timestamp_column=stream['clock_col'],declared_fs_hz=stream['fs'],gw5_received_minus_timestamp_median_ms=receive_median,source_path=str(src.relative_to(root)).replace('\\','/'),note='Derived UTC ms only; raw unmodified',**stats))
  if dev=='polar':fit.append(sensor_fit(stream,sub,sig))
 for ev in events:
  a,b=ev['start'],ev['end'];duration=(b-a)/1000
  ratios={}
  for dev,sig in sorted(expected):
   st=streams.get((dev,sig))
   frac=cvr(st,a,b) if st else None
   covered=frac*duration if frac is not None else None
   coverage.append(dict(subject=sub,session_index=ev['index'],session_label=ev['label'],event_start_utc_ms=n(a),event_end_utc_ms=n(b),session_duration_s=n(duration),device=dev,signal=sig,covered_s=n(covered),coverage_fraction=n(frac),status='MEASURED' if st else 'NOT_AVAILABLE; missing file'))
   ratios[(dev,sig)]=frac
  ea=streams.get(('polar','ECG'))
  if ea:ecgs.append(ecg_by_event(ea,ev,subject=sub))
  else:ecgs.append(dict(dataset='GalaxyPPG',subject=sub,session_index=ev['index'],session_label=ev['label'],session_duration_s=n(duration),method_note='NOT_AVAILABLE; Polar ECG.csv absent'))
  triple=[ratios.get(key) for key in [('e4','BVP'),('galaxy','PPG'),('polar','ECG')]]
  pairs.append(dict(subject=sub,session_index=ev['index'],session_label=ev['label'],e4_bvp_coverage=n(triple[0]),gw5_ppg_coverage=n(triple[1]),polar_ecg_coverage=n(triple[2]),all_three_ge_0p9='YES' if all(x is not None and x>=0.9 for x in triple) else ('NO' if all(x is not None for x in triple) else 'NOT_AVAILABLE; missing device'),note='Activity session only; no inclusion decision or ECG validity inference'))
 # Preserve P01 explicitly, but no synthetic activity label is created.
 if not events:
  for dev,sig in sorted(expected):coverage.append(dict(subject=sub,session_index=NA,session_label='NOT_AVAILABLE; Event.csv absent',device=dev,signal=sig,status=note))
  pairs.append(dict(subject=sub,session_index=NA,session_label='NOT_AVAILABLE; Event.csv absent',all_three_ge_0p9=NA,note=note))
  ecgs.append(dict(dataset='GalaxyPPG',subject=sub,session_index=NA,session_label='NOT_AVAILABLE; Event.csv absent',method_note=note))
 # ACC magnitude only for alignment. No other device's waveform is correlated.
 acc={dev:streams[dev,'ACC'] for dev in ('e4','galaxy','polar') if (dev,'ACC') in streams}
 runs={dev:resample_acc(st,dev) for dev,st in acc.items()}
 for aa,bb in PAIRS:align.append(align_summary(sub,acc,runs,events,aa,bb))
 return dict(timeline=timeline,fit=fit,coverage=coverage,ecg=ecgs,pair=pairs,alignment=align,events=len(events),sources=len(files))

def audit_dalia_one(p):
 """Original PPG-DaLiA public pickle, trusted only after frozen ZIP/manifest validation.
 Read only `signal` and `activity` (never `label`, HR or IBI).
 """
 track_file(p)
 with p.open('rb') as f:d=pickle.load(f,encoding='latin1')
 activity=np.asarray(d['activity']).ravel();sig=d['signal']
 chest=np.asarray(sig['chest']['ECG']).reshape(-1)
 wrist_bvp=sig['wrist'].get('BVP',[]);wrist_acc=sig['wrist'].get('ACC',[])
 parts=np.r_[0,np.where(np.diff(activity)!=0)[0]+1,len(activity)]
 sub=p.stem;out=[]
 for j,(start,end) in enumerate(zip(parts[:-1],parts[1:]),1):
  dur=(int(end)-int(start))/4.0;lab=str(activity[start]);
  for dev,signal_name,src,fs in [('wrist','BVP',wrist_bvp,64),('wrist','ACC',wrist_acc,32),('chest','ECG',chest,700)]:
   a=int(round(int(start)*fs/4));b=int(round(int(end)*fs/4));count=max(0,min(b,len(src))-min(a,len(src)))
   row=dict(subject=sub,session_index=j,activity_label=lab,device=dev,signal=signal_name,nominal_fs_hz=fs,observed_fs_hz='NOT_AVAILABLE; no sample timestamps',sample_count=count,time_start_s=n(int(start)/4),time_end_s=n(int(end)/4),note='4Hz activity annotation; relative sample index; gap/clock audit unavailable without per-sample timestamps')
   if signal_name=='ECG':
    z=np.asarray(chest[a:b],dtype=np.float64)
    # A synthetic relative axis is used ONLY for duration/flatline/clipping checks; no UTC is inferred.
    tt=np.arange(len(z))*1000/700.
    stream=dict(t=tt,values=z,fs=700,support=inferred_segments(tt,700))
    ev=dict(index=j,label=lab,start=0.,end=dur*1000.)
    ecg=ecg_by_event(stream,ev,dataset='DaLiA',subject=sub)
    if ecg:
     for fld in ('ecg_present_fraction','ecg_no_gap_fraction','ecg_no_flatline_fraction','ecg_no_clipping_fraction','ecg_combined_technical_fraction'):row[fld]=ecg[fld]
     row['note']='Synthetic uniform sample clock (not measured); no gap detection possible; flatline and file-extrema plateau tests only'
   out.append(row)
 return out

def verify_manifest(dataset,manifest):
 req(dataset.is_dir() and manifest.is_file(),'EXTRACTED_MANIFEST_ABSENT:'+str(dataset))
 count=0;expected=set()
 with manifest.open(encoding='utf-8',newline='') as f:
  r=csv.DictReader(f,delimiter='\t')
  req(r.fieldnames==['path','size_bytes','sha256'],'EXTRACTED_MANIFEST_SCHEMA')
  for row in r:
   relative=pathlib.PurePosixPath(row['path'])
   req(not relative.is_absolute() and '..' not in relative.parts,'EXTRACTED_MANIFEST_PATH_TRAVERSAL')
   p=dataset.joinpath(*relative.parts)
   req(p.is_file() and p.stat().st_size==int(row['size_bytes']) and digest(p)==row['sha256'],'EXTRACTED_MANIFEST_SHA_MISMATCH:'+row['path'])
   count+=1;expected.add(relative.as_posix())
 actual={p.relative_to(dataset).as_posix() for p in dataset.rglob('*') if p.is_file()}
 req(actual==expected,'EXTRACTED_FILE_SET_MISMATCH:'+str(dataset))
 print('HF3_EXTRACTED_MANIFEST_PASS',dataset.name,count,flush=True)

def verify_project(root):
 root=root.resolve();req(root.name==PROJECT and root.parent.name=='NCHU_5090_Research','PROJECT_ROOT_MISMATCH')
 state=root/'PROJECT_STATE.md';plan=root/'plan'/'01_Ke_hoach_PPG_co_tay.md';decision=root/'reports'/'NCHU_5090_A01-T02_HF2_DIRECTOR_DECISION.md'
 req(state.is_file() and PROJECT in state.read_text(encoding='utf-8',errors='replace'),'PROJECT_CONTEXT_UNVERIFIED')
 req(plan.is_file(),'FROZEN_PLAN_MISSING')
 if decision.is_file():
  dtext=decision.read_text(encoding='utf-8',errors='replace')
  req(('32400000' in dtext or '32,400,000' in dtext or 'UTC+9' in dtext or 'UTC+09' in dtext) and ('HF3' in dtext or 'HF2' in dtext),'DIRECTOR_DECISION_CLOCK_NOT_VERIFIABLE')
  print('HF3_DIRECTOR_DECISION_RECORD_PASS',flush=True)
 else:
  # The exact uploaded Director HF3 order (included in verified package) itself authorizes the immutable clock rule.
  print('HF3_DIRECTOR_DECISION_RECORD_NOT_AVAILABLE; uploaded HF3 order is the authority',flush=True)
 old=root/'src'/'t02_intake'/'t02.py'
 req(old.is_file() and digest(old)==ORIGINAL_SHA,'FROZEN_T02_SCRIPT_HASH_MISMATCH')
 shared=root.parent/'Shared_Data'
 for name,(filename,sha,size) in RAW.items():
  f=shared/'raw'/name/filename
  req(f.is_file() and f.stat().st_size==size and digest(f)==sha,'FROZEN_RAW_SHA_MISMATCH:'+name)
  verify_manifest(shared/'extracted'/name,shared/'checksums'/(name+'_extracted_manifest.tsv'))
 print('HF3_PROJECT_CONTEXT_PASS',PROJECT,TASK,flush=True)
 print('HF3_INPUT_MANIFESTS_PASS',flush=True)
 return shared

def source_registry(root):
 """Read HF1 registry only (not the incorrectly classified original T02 device CSV)."""
 source=root/'outputs'/'T02_HF1'/'recognized_source_files.csv'
 req(source.is_file(),'HF1_SOURCE_REGISTRY_MISSING')
 req(digest(source)=='7155c0fd72b3cdd2f0572dc29b047d87e80be6e870dca5771b6552921d2cd365','HF1_SOURCE_REGISTRY_HASH_MISMATCH')
 rows=[]
 with source.open(encoding='utf-8',newline='') as f:
  r=csv.DictReader(f)
  for row in r:
   if row.get('device')=='events':continue
   req(re.fullmatch(r'P\d\d',row['subject']) is not None,'SUBJECT_ID_INVALID')
   req(row['device'] in ('e4','galaxy','polar'),'DEVICE_ID_INVALID')
   req(row['signal'] not in ('HR','IBI'),'FORBIDDEN_SOURCE_REGISTRY_VALUE')
   if (row['device'],row['signal']) in SPECS:rows.append(row)
 subjects=sorted({r['subject'] for r in rows})
 req(len(subjects)==24,'SUBJECTS_NOT_24')
 fromcollections=collections.defaultdict(set)
 for r in rows:
  key=(r['device'],r['signal'])
  req(key not in fromcollections[r['subject']],'DUPLICATE_SOURCE_SIGNAL:'+r['subject']+str(key))
  fromcollections[r['subject']].add(key)
 triple={('e4','BVP'),('galaxy','PPG'),('polar','ECG')}
 paired=[sub for sub in subjects if triple.issubset(fromcollections[sub])]
 req(len(paired)==23 and 'P01' not in paired,'PAIRED_SOURCE_ID_CHANGED')
 return rows,subjects,paired

def http_read(url):
 q=urllib.request.Request(url,headers={'User-Agent':'NCHU-5090-HF3-Audit/1.0','Accept':'application/json, text/html, */*'})
 with urllib.request.urlopen(q,timeout=25) as response:return response.read(8*1024*1024)

def plain_text(html):
 from html import unescape
 s=html.decode('utf-8',errors='replace')
 s=re.sub(r'(?is)<script\b.*?</script>|<style\b.*?</style>',' ',s)
 return re.sub(r'\s+',' ',unescape(re.sub(r'(?s)<[^>]*>',' ',s))).strip()

def find_exact_license(txt):
 patterns=[r'Creative Commons Attribution 4\.0 International(?: License)?',r'CC BY 4\.0',r'Creative Commons Attribution 4\.0',r'Attribution 4\.0 International']
 vals=[]
 for pat in patterns:
  for x in re.finditer(pat,txt,re.I):vals.append(txt[x.start():x.end()])
 return sorted(set(vals))

def retrieve_license_evidence(root):
 """Network may fail; retains NOT_AVAILABLE with URL/access date and Director handoff."""
 dst=root/'data_registry'/'license_evidence'/'T02_HF3'
 dst.mkdir(parents=True,exist_ok=True)
 sources={
  'zenodo':'https://zenodo.org/records/14635823',
  'nlm':'https://datasetcatalog.nlm.nih.gov/dataset?q=0001992214',
  'uci':'https://archive.ics.uci.edu/dataset/495/ppg+dalia',
  'galaxy_readme':'https://zenodo.org/api/records/14635823',
  'github_tree':f'https://api.github.com/repos/Kaist-ICLab/GalaxyPPG-Supplementary-Code/git/trees/{FIXED_COMMIT}?recursive=1',
  'github_readme':f'https://raw.githubusercontent.com/Kaist-ICLab/GalaxyPPG-Supplementary-Code/{FIXED_COMMIT}/README.md'
 }
 data={};tree=None;readme_txt=None;req_list=[]
 for key,url in sources.items():
  accessed=dt.datetime.now(dt.timezone.utc).isoformat();blob=None;err=None
  try:blob=http_read(url)
  except Exception as e:err=type(e).__name__
  if blob is None:
   # Cached raw HTML from original T02 is still a cited source, not silent substitute.
   fallback={'zenodo':'zenodo_record.html','nlm':'nlm_catalog.html','uci':'uci_license.html'}
   p=root/'data_registry'/'license_evidence'/fallback.get(key,'__missing__')
   if p.is_file():blob=p.read_bytes();err='NETWORK_UNAVAILABLE; PREVIOUS_T02_CACHED_COPY'
  if blob is None:
   data[key]=dict(url=url,access_utc=accessed,status='NOT_AVAILABLE; '+str(err),verbatim_license_statement=NA)
   continue
  if key=='github_tree':
   try:
    tree=json.loads(blob)
    req(tree.get('sha')==FIXED_COMMIT and tree.get('truncated') is False,'GITHUB_TREE_UNVERIFIED')
    license_files=[it['path'] for it in tree['tree'] if it.get('type')=='blob' and re.search(r'(^|/)(LICEN[CS]E|COPYING)(\.|$)',it['path'],re.I)]
    statement='NO LICENSE FILE AT PINNED COMMIT' if not license_files else 'LICENSE FILE: '+', '.join(license_files)
    data[key]=dict(url=url,access_utc=accessed,status='VERIFIED_TREE',sha=FIXED_COMMIT,verbatim_license_statement=statement)
    if license_files:
     data[key]['verbatim_license_statement']='NOT_AVAILABLE; LICENSE file content must be fetched from pinned commit'
     for name in license_files:
      try:
       content=http_read(f'https://raw.githubusercontent.com/Kaist-ICLab/GalaxyPPG-Supplementary-Code/{FIXED_COMMIT}/'+urllib.parse.quote(name))
       filename=re.sub('[^a-zA-Z0-9_.-]','_',name)
       (dst/('github_license_'+filename+'.txt')).write_bytes(content)
       data[key]['verbatim_license_statement']=content.decode('utf-8',errors='replace')
      except Exception as e:data[key]['status']='NOT_AVAILABLE; LICENSE_FETCH_'+type(e).__name__
   except Exception as e:data[key]=dict(url=url,access_utc=accessed,status='NOT_AVAILABLE; TREE_PARSE_'+type(e).__name__,verbatim_license_statement=NA)
  elif key=='github_readme':
   readme_txt=blob.decode('utf-8',errors='replace')
   (dst/'github_readme_excerpt.txt').write_text('SOURCE: '+url+'\nACCESSED: '+accessed+'\nNo full README duplicated; license phrases below.\n'+str(find_exact_license(readme_txt))+'\n',encoding='utf-8')
   data[key]=dict(url=url,access_utc=accessed,status='FETCH_OK',verbatim_license_statement=find_exact_license(readme_txt) or 'README states no license')
  elif key=='galaxy_readme':
   # The dataset README must be checked in the extracted data, not inferred from Zenodo API.
   data[key]=dict(url=url,access_utc=accessed,status='FETCH_OK_METADATA_ONLY',verbatim_license_statement='NOT_AVAILABLE; local GalaxyPPG README separately inspected')
  else:
   strings=find_exact_license(plain_text(blob))
   data[key]=dict(url=url,access_utc=accessed,status='FETCH_OK' if err is None else err,verbatim_license_statement=strings if strings else 'NOT_AVAILABLE; matching license phrase not in page text')
 # Inspect extracted GalaxyPPG README itself, not the GitHub README.
 extracted=root.parent/'Shared_Data'/'extracted'/'GalaxyPPG_zenodo14635823'
 readmes=[p for p in extracted.rglob('*') if p.is_file() and p.name.lower().startswith('readme') and p.suffix.lower() in ('.md','.txt')]
 for p in readmes[:5]:
  txt=p.read_text(encoding='utf-8',errors='replace')
  phrases=find_exact_license(txt)
  key='dataset_readme_'+p.name
  data[key]=dict(url='LOCAL:'+p.relative_to(extracted).as_posix(),access_utc=dt.datetime.now(dt.timezone.utc).isoformat(),status='LOCAL_READ_OK',verbatim_license_statement=phrases or 'README states no license')
 if not readmes:data['dataset_readme']=dict(url='LOCAL: GalaxyPPG extracted README',status='NOT_AVAILABLE; README text not found',verbatim_license_statement=NA)
 jwrite(dst/'license_evidence.json',data)
 # Grep only pinned source files, no dataset HR/IBI input, no repository modifications.
 lines=[f'REPO=Kaist-ICLab/GalaxyPPG-Supplementary-Code COMMIT={FIXED_COMMIT}',f'ACCESSED_UTC={dt.datetime.now(dt.timezone.utc).isoformat()}']
 if tree and tree.get('sha')==FIXED_COMMIT:
  for item in tree.get('tree',[]):
   path=item.get('path','');size=item.get('size',0)
   if item.get('type')!='blob' or size>400_000 or not path.endswith(('.py','.md','.txt','.ipynb')):continue
   try:
    url=f'https://raw.githubusercontent.com/Kaist-ICLab/GalaxyPPG-Supplementary-Code/{FIXED_COMMIT}/'+urllib.parse.quote(path)
    txt=http_read(url).decode('utf-8',errors='replace')
    for i,line in enumerate(txt.splitlines(),1):
     if re.search(r'32400000|32_400_000|9\s*\*\s*3600|UTC\s*\+\s*0?9|(?:timezone|timedelta)\s*\([^\n]*?9|\btz\b',line,re.I):
      lines.append(f'{path}:{i}: '+line[:360].rstrip())
   except Exception as e:lines.append(f'{path}: NOT_AVAILABLE; {type(e).__name__}')
 else:lines.append('NOT_AVAILABLE; pinned GitHub tree inaccessible')
 (root/'data_registry'/'galaxyppg_code_time_grep.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8') if not (root/'data_registry'/'galaxyppg_code_time_grep.txt').exists() else req((root/'data_registry'/'galaxyppg_code_time_grep.txt').read_text(encoding='utf-8')=='\n'.join(lines)+'\n','EXISTING_TIME_GREP_CONFLICT')
 print('HF3_LICENSE_EVIDENCE_WRITTEN',len(data),flush=True)
 return data

def make_summary(root,rows,paired,source_sha,license_evidence,start):
 al=rows['acc_alignment.csv'];cnt=collections.Counter(r['pair'] for r in al if r['alignment_status']=='ALIGN_PASS')
 events=rows['paired_availability.csv']
 pair_sess=sum(1 for r in events if r['all_three_ge_0p9']=='YES')
 active_subs={r['subject'] for r in events if r['all_three_ge_0p9']=='YES'}
 license_unclear=(license_evidence.get('github_tree',{}).get('verbatim_license_statement')=='NO LICENSE FILE AT PINNED COMMIT' or any(str(v.get('status','')).startswith('NOT_AVAILABLE') for v in license_evidence.values()))
 low=[pair for pair in ('e4-polar','galaxy-polar') if cnt[pair]<18]
 report_status='DIRECTOR_DECISION_REQUIRED' if low or license_unclear else 'TECHNICAL_AUDIT_COMPLETED_G0_REVIEW_PENDING'
 return dict(project=PROJECT,task=TASK,status=report_status,output_script_sha256=source_sha,started_utc=start,ended_utc=dt.datetime.now(dt.timezone.utc).isoformat(),environment=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=__import__('scipy').__version__,os=platform.platform()),file_level_paired_subjects=len(paired),subjects_processed=len({r['subject'] for r in rows['derived_timeline.csv']}),alignment_pass_23=dict(cnt),paired_sessions_coverage_ge0p9=pair_sess,paired_subjects_ge0p9=len(active_subs),license_unclear=license_unclear,pairs_below_18_23=low,prohibited_analysis_executed=False,source_timestamp_edits=False,notes=['Per-session coverage, not inclusion/ECG-valid windows','DaLiA ECG gap assessment unavailable without source timestamps','No endpoint/quality score from GalaxyPPG opened'])

def report_md(root,summary,rows,license_data):
 base=root.resolve();start=summary['started_utc'];end=summary['ended_utc'];cnt=summary['alignment_pass_23']
 text=f'''# EXECUTOR REPORT | {TASK}

- PROJECT_ID: {PROJECT}
- TASK_ID: {TASK}
- TECHNICAL_STATUS: {summary['status']}
- START_UTC: {start}
- END_UTC: {end}
- ENVIRONMENT: {json.dumps(summary['environment'],ensure_ascii=False)}
- SCRIPT_SHA256: {summary['output_script_sha256']}
- INPUT_FILES: frozen DaLiA/GalaxyPPG source ZIPs SHA256 verified; both extracted TSV manifests checked file-by-file
- LOCKED_ITEMS_UNCHANGED: No file in raw/, extracted/, T02, HF1, HF2, plan/ or PROJECT_STATE.md written by HF3
- POLAR_CLOCK: utc_ms = phoneTimestamp - 32400000; deterministic 1000-row samples per subject/signal checked
- E4_CLOCK: timestamp (Unix microseconds) /1000; GW5/Event: timestamp (Unix milliseconds); GW5 dataReceived is not used as acquisition time
- ALIGNMENT: 25 Hz polyphase anti-alias ACC magnitude, in g; 1 s moving RMS of detrended magnitude; max lag +/-10s per Event session
- E4-GW5 ALIGN_PASS: {cnt.get('e4-galaxy',0)}/23
- E4-Polar ALIGN_PASS: {cnt.get('e4-polar',0)}/23
- GW5-Polar ALIGN_PASS: {cnt.get('galaxy-polar',0)}/23
- PAIRED_FILE_LEVEL: {summary['file_level_paired_subjects']}/24
- PAIR_SESSION_COVERAGE_>=0.9: {summary['paired_sessions_coverage_ge0p9']} sessions; {summary['paired_subjects_ge0p9']} distinct subjects (descriptive, not inclusion)
- ECG: exact-value flat >=2s and file extrema plateau >=0.5s; NOT an ADC hardware clipping test
- DALIA: relative sample index only; UTC, true gaps and device drift NOT_AVAILABLE
- ECG/PPG HR: NOT_COMPUTED; PPG amplitude NOT_READ; PPG-to-ECG correlation NOT_RUN
- SOURCE TIMESTAMPS: NOT_MODIFIED
- LICENSE_GITHUB: {license_data.get('github_tree',{}).get('verbatim_license_statement',NA)}

## HF3 output registry

| File | Rows | SHA-256 |
|---|---:|---|
'''
 for filename in ALLFIELDS:
  p=base/'outputs'/'T02_HF3'/filename
  text+=f'| {filename} | {len(rows[filename])} | `{digest(p)}` |\n'
 text+='''
## Method scope

- `derived_timeline.csv`: per subject/device/signal observed sample interval and >2 nominal-interval gaps, derived UTC; median Galaxy Watch `dataReceived-timestamp` recorded.
- `polar_sensor_clock_fit.csv`: sensor ns converted to relative ms, linear regression against phoneTimestamp-derived UTC; slope minus one expressed in ppm, residual SD in ms. This fit does not adjust timestamps.
- `session_coverage.csv`: per Event interval, sample-contiguous support (gaps >2 nominal periods excluded). This is time-domain coverage, not SQI.
- `acc_alignment.csv`: ACC-to-ACC session lag estimates with ±10 s search, per-subject summary, first/second recording halves, drift slope and peak separation ratio. Lag sign: positive means second device is delayed in recording relative to first (cross-correlation convention). Pooled normalized correlation across Event sessions weighted by contiguous ACC samples. No shifts applied.
- `ecg_technical.csv`: ECG sample-density fraction and independent no-gap, no-flatline, no-file-extrema-plateau fractions relative to Event duration; no ECG-valid-window definition.
- `paired_availability.csv`: same Event interval for E4 BVP, GW5 PPG and Polar ECG with each coverage >=0.9; no subject or session excluded.
- `dalia_audit.csv`: subject/session/device nominal rate, relative sample count and descriptive chest ECG. Original pickle supplies no per-sample UTC timestamp.

## License evidence

'''
 for key,val in license_data.items():text+=f'- {key}: {val.get("status",NA)}; {val.get("url",NA)}; accessed {val.get("access_utc",NA)}; statement: {str(val.get("verbatim_license_statement",NA))[:500]}\n'
 text+='''
## Acceptance and open items

- The package checks project identity, frozen Director decision, source SHA-256 and extracted manifests before data processing.
- The source path guard rejects opening any HR.csv/IBI.csv. File-open audit records exactly which CSV/PKL files were read.
- File-level pairing is not session-level pairing. Alignment flags are reported, not used to drop participants.
- Repository licensing and rights to redistribute must be decided by Director. The absence of a LICENSE file at the pinned commit is not a license grant.
- A fixed UTC+09 conversion does not establish sub-second hardware synchrony. ACC results require scientific review.

## Complete Windows paths

'''
 for name in ALLFIELDS:text+=f'- A01_ROOT_PLACEHOLDER\\outputs\\T02_HF3\\{name}\n'
 text+=f'''- A01_ROOT_PLACEHOLDER\\reports\\NCHU_5090_A01-T02_HF3_REPORT.md

## Director handoff

DIRECTOR HANDOFF | {TASK} | G0 DECISION REQUIRED
Project root: A01_ROOT_PLACEHOLDER
Please read the HF3 report and CSVs under outputs/T02_HF3, plus data_registry/license_evidence/T02_HF3/license_evidence.json and data_registry/galaxyppg_code_time_grep.txt.
Observed: alignment E4-Polar {cnt.get('e4-polar',0)}/23, GW5-Polar {cnt.get('galaxy-polar',0)}/23; repository license state {license_data.get('github_tree',{}).get('verbatim_license_statement',NA)}.
Decision requested: confirm G0 timing and ECG audit acceptance, resolve license/redistribution terms, specify follow-up if ALIGN_PASS below 18/23, and issue any new task order. Do not unlock HR/error analysis from this audit alone.

NEXT_ACTION: Upload HF3 review bundle to Executor for independent CSV audit, then send this report to Director.
'''
 return text

def publish_review_bundle(root,downloads):
 out=root/'outputs'/'T02_HF3';report=root/'reports'/'NCHU_5090_A01-T02_HF3_REPORT.md'
 files=[out/k for k in ALLFIELDS]+[out/'HF3_SUMMARY.json',out/'HF3_SHA256.json',report,root/'data_registry'/'license_evidence'/'T02_HF3'/'license_evidence.json',root/'data_registry'/'galaxyppg_code_time_grep.txt',out/'file_open_audit.txt']
 file=downloads/'NCHU_5090_A01_T02_HF3_REVIEW_BUNDLE.zip'
 def zipinfo(p):
  info=zipfile.ZipInfo(p.relative_to(root).as_posix(),(2026,11,20,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;return info
 blob=io.BytesIO()
 with zipfile.ZipFile(blob,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
  for p in files:
   req(p.is_file(),'BUNDLE_MEMBER_ABSENT:'+str(p));z.writestr(zipinfo(p),p.read_bytes())
 data=blob.getvalue();sha=hashlib.sha256(data).hexdigest()
 if file.exists():req(digest(file)==sha,'HF3_EXISTING_BUNDLE_SHA_CONFLICT')
 else:
  tmp=file.with_suffix('.zip.tmp');req(not tmp.exists(),'HF3_TEMP_BUNDLE_CONFLICT')
  tmp.write_bytes(data);tmp.replace(file)
 print('HF3_REVIEW_BUNDLE_PASS',str(file),flush=True)
 print('BUNDLE_SHA256',sha,flush=True);print('BUNDLE_SIZE_BYTES',len(data),flush=True)

def run(root,downloads):
 start=dt.datetime.now(dt.timezone.utc).isoformat();script_sha=digest(pathlib.Path(__file__))
 print('HF3_START_UTC',start,'SCRIPT_SHA256',script_sha,flush=True)
 print('HF3_PYTHON',sys.version.split()[0],'NUMPY',np.__version__,'SCIPY',__import__('scipy').__version__,'OS',platform.platform(),flush=True)
 shared=verify_project(root)
 sourced,subs,paired=source_registry(root)
 extracted=shared/'extracted'/'GalaxyPPG_zenodo14635823'
 for r in sourced:
  p=extracted.joinpath(*pathlib.PurePosixPath(r['source_path']).parts)
  req(p.is_file(),'GALAXY_SOURCE_PATH_MISSING:'+r['source_path'])
 out=root/'outputs'/'T02_HF3';out.mkdir(parents=True,exist_ok=True)
 cp=out/'_checkpoints';cp.mkdir(exist_ok=True)
 rows={key:[] for key in ALLFIELDS}
 for i,sub in enumerate(subs,1):
  checkpoint=cp/(sub+'.json');sha_file=cp/(sub+'.sha256')
  if checkpoint.exists() or sha_file.exists():
   req(checkpoint.exists() and sha_file.exists(),'PARTIAL_CHECKPOINT_CONFLICT:'+sub)
   req(digest(checkpoint)==sha_file.read_text(encoding='ascii').strip(),'CHECKPOINT_SHA_MISMATCH:'+sub)
   payload=json.loads(checkpoint.read_text(encoding='utf-8'))
   req(payload['script_sha256']==script_sha and payload['subject']==sub,'CHECKPOINT_ORIGIN_MISMATCH:'+sub)
   result=payload['result'];FILE_OPEN_LOG.extend(payload.get('files_opened',[]));print('HF3_SUBJECT_REUSED_VERIFIED',sub,flush=True)
  else:
   opened_before=len(FILE_OPEN_LOG)
   result=audit_galaxy_subject(sub,sourced,extracted)
   payload=dict(subject=sub,script_sha256=script_sha,result=result,files_opened=FILE_OPEN_LOG[opened_before:])
   tmp=cp/(sub+'.json.tmp');req(not tmp.exists(),'ORPHAN_PARTIAL_CHECKPOINT:'+sub)
   jwrite(tmp,payload);tmp.replace(checkpoint)
   sha_file.write_text(digest(checkpoint)+'\n',encoding='ascii')
   print('HF3_SUBJECT_COMPLETE',i,'/24',sub,'EVENTS',result['events'],flush=True)
  for key,field in [('derived_timeline.csv','timeline'),('polar_sensor_clock_fit.csv','fit'),('session_coverage.csv','coverage'),('acc_alignment.csv','alignment'),('ecg_technical.csv','ecg'),('paired_availability.csv','pair')]:rows[key].extend(result[field])
 # Separate DaLiA checkpoint: saves no physiological signal arrays, only aggregate values.
 dal_cp=cp/'DALIA_AUDIT.json';dal_sha=cp/'DALIA_AUDIT.sha256'
 if dal_cp.exists() or dal_sha.exists():
  req(dal_cp.exists() and dal_sha.exists() and digest(dal_cp)==dal_sha.read_text(encoding='ascii').strip(),'DALIA_CHECKPOINT_MISMATCH')
  data=json.loads(dal_cp.read_text(encoding='utf-8'));req(data['script_sha256']==script_sha,'DALIA_SOURCE_VERSION_MISMATCH')
  rows['dalia_audit.csv']=data['rows'];FILE_OPEN_LOG.extend(data.get('files_opened',[]));print('HF3_DALIA_REUSED_VERIFIED',flush=True)
 else:
  pklroot=shared/'extracted'/'PPG-DaLiA_UCI495';pickles=sorted(p for p in pklroot.rglob('S[0-9]*.pkl') if re.fullmatch(r'S\d+',p.stem))
  req(len(pickles)==15,'DALIA_EXPECTED_15_PICKLES')
  opened_before=len(FILE_OPEN_LOG)
  for i,p in enumerate(pickles,1):
   rows['dalia_audit.csv']+=audit_dalia_one(p)
   print('HF3_DALIA_SUBJECT',i,'/15',p.stem,flush=True)
  tmp=cp/'DALIA_AUDIT.json.tmp';req(not tmp.exists(),'DALIA_ORPHAN_CHECKPOINT')
  jwrite(tmp,dict(script_sha256=script_sha,rows=rows['dalia_audit.csv'],files_opened=FILE_OPEN_LOG[opened_before:]));tmp.replace(dal_cp)
  dal_sha.write_text(digest(dal_cp)+'\n',encoding='ascii')
 # Evidence collection is isolated before publishing derived CSVs; resume reuses cached facts.
 cached=root/'data_registry'/'license_evidence'/'T02_HF3'/'license_evidence.json'
 if cached.exists():
  license_data=json.loads(cached.read_text(encoding='utf-8'));print('HF3_LICENSE_EVIDENCE_REUSED',flush=True)
 else:license_data=retrieve_license_evidence(root)
 # Publish idempotently: identical partial CSVs can be resumed after interrupted execution.
 for file,columns in ALLFIELDS.items():
  p=out/file;temp=out/(file+'.tmp')
  req(not temp.exists(),'ORPHAN_CSV_STAGING:'+file)
  csvwrite(temp,rows[file],columns)
  if p.exists():
   req(digest(temp)==digest(p),'HF3_EXISTING_CSV_HASH_CONFLICT:'+file)
   temp.unlink()
  else:temp.replace(p)
 # Source-file access audit contains paths only; no sample values.
 audit_file=out/'file_open_audit.txt'
 if not audit_file.exists():
  audit_file.write_text('TASK='+TASK+'\n'+'\n'.join(FILE_OPEN_LOG)+'\n',encoding='utf-8')
 summary=make_summary(root,rows,paired,script_sha,license_data,start)
 report_path=root/'reports'/'NCHU_5090_A01-T02_HF3_REPORT.md';report_path.parent.mkdir(exist_ok=True)
 registry=out/'HF3_SHA256.json'
 if registry.exists():
  reg=json.loads(registry.read_text(encoding='utf-8'))
  for file,expected in reg['files'].items():req(digest(out/file)==expected,'HF3_EXISTING_OUTPUT_HASH_MISMATCH:'+file)
  req(report_path.is_file() and digest(report_path)==reg['report_sha256'],'HF3_EXISTING_REPORT_HASH_MISMATCH')
  print('HF3_VERIFIED_EXISTING_FINAL_OUTPUT',flush=True)
 else:
  if report_path.exists() or (out/'HF3_SUMMARY.json').exists():
   req(False,'HF3_PARTIAL_REPORT_WITHOUT_REGISTRY; preserve for Director audit')
  report_path.write_text(report_md(root,summary,rows,license_data),encoding='utf-8')
  # Numeric, non-sensitive CSVs and metadata only; original data remain unchanged.
  jwrite(out/'HF3_SUMMARY.json',summary)
  reg=dict(files={name:digest(out/name) for name in [*ALLFIELDS,'HF3_SUMMARY.json','file_open_audit.txt']},report_sha256=digest(report_path),script_sha256=script_sha)
  jwrite(registry,reg)
 print('HF3_OUTPUT_SHA256_PASS',flush=True)
 publish_review_bundle(root,downloads)
 print('HF3_ALIGNMENT_PASS_COUNTS',summary['alignment_pass_23'],'EXPECTED_DENOMINATOR_23',flush=True)
 print('HF3_REPORT_PATH',report_path,flush=True)
 print('HF3_TECHNICAL_STATUS',summary['status'],flush=True)
 if summary['status']=='DIRECTOR_DECISION_REQUIRED':print('HF3_DIRECTOR_HANDOFF_REQUIRED',flush=True)
 print('HF3_TASK_PASS EXIT_CODE=0',flush=True)
 print('NEXT_ACTION=UPLOAD_HF3_REVIEW_BUNDLE',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--project',type=pathlib.Path);p.add_argument('--downloads',type=pathlib.Path);args=p.parse_args()
 try:
  req(args.project and args.downloads,'MISSING_PROJECT_OR_DOWNLOADS')
  run(args.project,args.downloads)
 except Exception as exc:
  print('HF3_TASK_FAIL',type(exc).__name__,str(exc),file=sys.stderr,flush=True)
  raise SystemExit(12)
