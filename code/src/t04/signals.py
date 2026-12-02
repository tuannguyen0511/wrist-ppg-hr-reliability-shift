"""GalaxyPPG signal handling; science parameters are imported unchanged from T03/T03B.
Each call accepts only a source-relative path from the verified T02 registry.
"""
from __future__ import annotations
import csv, math, pathlib, re
import numpy as np
import pandas as pd
from scipy import signal
from locked import require,NA,safe_text,T03_NAMES,MOS_NAMES

SPEC={'e4':{'BVP':64,'ACC':32},'galaxy':{'PPG':25,'ACC':25},'polar':{'ECG':130}}
NSAMP=200;STRIDE=50;STEP_MS=40.;POLAR_SHIFT_MS=32400000.


def schema_audit(root, registry_path):
 """Read ONLY README and one CSV header per signal, then save verbatim source quotes.
 Delay opening values until this file is committed.
 """
 root=pathlib.Path(root)
 candidates=sorted((p for p in root.rglob('*') if p.is_file() and re.search(r'read[ _-]?me',p.name,re.I) and p.suffix.lower() in ('.txt','.md')),key=lambda p:p.as_posix())
 require(candidates,'SCHEMA_README_TEXT_NOT_FOUND; no GalaxyPPG signals opened')
 docs=[]
 for p in candidates:
  text=p.read_text(encoding='utf-8-sig',errors='replace')
  docs.append((p.relative_to(root).as_posix(),text))
 # Only exact README excerpts can determine column and polarity.
 lines=[]
 for name,doc in docs:
  for i,line in enumerate(doc.splitlines(),1):
   if re.search(r'PPG|BVP|ECG|ACC|green|phoneTimestamp|timestamp|reflect|inten|\bunits?\b|\bmg\b|\bm/s',line,re.I):
    lines.append(f'{name}:{i}: {line}')
 all_text='\n'.join(t for _,t in docs)
 # HF2: 'green' can identify the LED wavelength rather than a CSV field name.
 # Never infer a data column solely from the colour mentioned in the README.
 # Inspect headers only; no numerical GalaxyPPG signal values are opened here.
 green_is_named_field=any(
  re.search(r'\bgreen\b\s+(?:ppg\s+)?(?:column|field)\b',line,re.I)
  or re.search(r'\b(?:column|field)\s*(?:name\s*)?[:=]?\s*[`\"\']?green\b',line,re.I)
  or re.search(r'\b(?:columns|fields)\s*[:=]\s*[^;]*\bgreen\b',line,re.I)
  for _,doc in docs for line in doc.splitlines()
 )
 polarity_claim=bool(re.search(r'(raw\s+reflect\w*\s+light\s+intens\w*|intens\w*[^\n]{0,110}decreas\w*[^\n]{0,110}blood\s+volume|reflect\w*[^\n]{0,110}decreas\w*[^\n]{0,110}blood\s+volume)',all_text,re.I))
 polarity=-1 if polarity_claim else 1
 # Read only CSV headers, retaining exact spelling and source order.
 headers={}
 for key,rel in registry_path.items():
  p=root.joinpath(*pathlib.PurePosixPath(rel).parts)
  require(p.is_file(),'SCHEMA_FILE_MISSING:'+rel)
  with p.open(encoding='utf-8-sig',errors='replace',newline='') as f:head=next(csv.reader(f))
  headers[key]=head
  require('timestamp' in head if key[0]!='polar' else 'phoneTimestamp' in head,'SCHEMA_TIMESTAMP_MISSING:'+rel)

 gw_header=headers['galaxy','PPG']
 gw_names=[v for v in gw_header if v.lower() in ('green','ppg')]
 require(len(gw_names)>0,'GW5_PPG_DOCUMENTED_CHANNEL_ABSENT_IN_CSV: no green/ppg header')
 require(len(gw_names)==len(set(gw_names)),'GW5_PPG_DUPLICATE_CANDIDATE_FIELDS')
 green_fields=[v for v in gw_names if v.lower()=='green']
 ppg_fields=[v for v in gw_names if v.lower()=='ppg']
 if green_fields:
  # Explicit green field wins if present in both README (green-led channel)
  # and CSV header. No numerical inspection or channel-performance selection.
  require(bool(re.search(r'\bgreen\b',all_text,re.I)),
          'GW5_GREEN_FIELD_NOT_DOCUMENTED_IN_README')
  ppg_column=green_fields[0]
  ppg_field_evidence='README_GREEN_LED_PLUS_CSV_GREEN_FIELD'
 elif ppg_fields:
  # The official GalaxyPPG supplementary code describes the single green-LED
  # signal as a field literally named 'ppg'. A wavelength mention is not a
  # field name. The local README must independently document a PPG signal.
  require(not green_is_named_field,'GW5_README_EXPLICIT_GREEN_FIELD_MISSING_IN_CSV')
  require(bool(re.search(r'\bPPG\b',all_text,re.I)),
          'GW5_PPG_FIELD_NOT_DOCUMENTED_IN_README')
  ppg_column=ppg_fields[0]
  ppg_field_evidence='README_PPG_SIGNAL_PLUS_CSV_PPG_FIELD;GREEN_IS_WAVELENGTH_NOT_FIELD'
 else:
  raise RuntimeError('GW5_PPG_CHANNEL_AMBIGUOUS')
 require('value' in headers['e4','BVP'],'E4_BVP_VALUE_COLUMN_UNSUPPORTED')
 require('value' in headers['polar','ECG'] or 'ecg' in headers['polar','ECG'],'POLAR_ECG_VALUE_COLUMN_UNSUPPORTED')
 for dev in ('e4','galaxy'):
  require({'x','y','z'}<=set(headers[dev,'ACC']),'ACC_AXES_MISSING:'+dev)
 record={ 'ppg_column':ppg_column,'gw5_primary_polarity':polarity,
          'ppg_field_evidence':ppg_field_evidence,
          'decision':('INVERT_FROM_README_RAW_REFLECTED_INTENSITY' if polarity==-1 else 'POLARITY_NOT_DOCUMENTED'),
          'readmes':[a for a,_ in docs],'headers':{f'{d}/{s}':h for (d,s),h in headers.items()},
          'quotes':lines}
 text='# T04 GalaxyPPG schema audit (before signal value access)\n'
 text+=f'GW5_PPG_COLUMN={ppg_column}\nGW5_PPG_FIELD_EVIDENCE={ppg_field_evidence}\nGW5_POLARITY={polarity}\nPOLARITY_STATUS={record["decision"]}\n'
 text+='README_EXCERPTS_VERBATIM_WITH_LINE_NUMBERS:\n'+'\n'.join(lines)+'\n'
 text+='CSV_HEADERS_ONLY:\n'+'\n'.join(f'{a}/{b}: {h}' for (a,b),h in headers.items())+'\n'
 return record,text


def read_stream(path,dev,sig,ppg_column,open_log):
 path=pathlib.Path(path)
 require(path.name.lower() not in ('hr.csv','ibi.csv'),'FORBIDDEN_HR_IBI_SOURCE')
 require(path.is_file(),'SOURCE_FILE_MISSING:'+str(path))
 names={'ACC':['x','y','z'],'BVP':['value'],'PPG':[ppg_column],'ECG':['value']}
 use=['phoneTimestamp' if dev=='polar' else 'timestamp']+names[sig]
 if dev=='polar' and sig=='ECG':
  with path.open('r',newline='',encoding='utf-8-sig') as f:hdr=next(csv.reader(f))
  if 'value' not in hdr and 'ecg' in hdr:use[-1]='ecg'
 open_log.add(str(path.resolve()))
 frame=pd.read_csv(path,usecols=use,low_memory=False)
 require(all(x in frame for x in use),'STREAM_SCHEMA_FAIL:'+str(path))
 t=pd.to_numeric(frame[use[0]],errors='coerce').to_numpy(dtype=np.float64).copy()
 if dev=='e4':t/=1000.
 elif dev=='polar':t-=POLAR_SHIFT_MS
 arr=frame[use[1:]].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=np.float64).copy()
 require(len(t)>0 and np.isfinite(t).all() and np.all(np.diff(t)>0),'TIMESTAMP_INVALID:'+str(path))
 if dev=='polar':
  raw=pd.to_numeric(frame[use[0]],errors='coerce').to_numpy(dtype=float)
  ids=np.random.default_rng(5090).choice(len(raw),size=min(1000,len(raw)),replace=False)
  require(len(ids)==1000 and np.all(t[ids]==raw[ids]-POLAR_SHIFT_MS),'POLAR_CLOCK_RULE_1000_SAMPLE_FAIL')
 fs=SPEC[dev][sig]
 if sig=='ACC':arr*= (1/64. if dev=='e4' else 1/9.80665)
 return {'t':t,'v':arr,'fs':fs,'path':str(path)}


def spans(t,v,fs,min_seconds=4):
 t=np.asarray(t,float);v=np.asarray(v,float)
 good=np.isfinite(t) & np.isfinite(v).all(axis=1)
 bad=(np.diff(t)>2*1000/fs)|(np.diff(t)<=0)|(~good[:-1])|(~good[1:])
 cuts=np.r_[0,np.where(bad)[0]+1,len(t)]
 return [(int(a),int(b)) for a,b in zip(cuts[:-1],cuts[1:]) if b-a>=min_seconds*fs and good[a:b].all()]


def onto_session_grid(stream,session_start,session_end,filter_ppg=False,polarity=1):
 """Resample within contiguous source runs; no interpolation across long gaps.
 The 25Hz UTC grid has origin session.start, shared across E4 and GW5.
 """
 import algorithms
 fs=stream['fs'];t=stream['t'];v=stream['v']
 n=int(np.floor((session_end-session_start)/STEP_MS))
 grid=session_start+STEP_MS*np.arange(n,dtype=float)
 y=np.full((n,v.shape[1]),np.nan,dtype=float)
 for a,b in spans(t,v,fs,min_seconds=4):
  tt=t[a:b];val=v[a:b].copy()
  val=algorithms.resample25(val,fs) if fs!=25 else val
  t25=tt[0]+STEP_MS*np.arange(len(val),dtype=float)
  # Trim to actual sampling extent without manufacturing extra samples.
  ok=t25<=tt[-1];t25=t25[ok];val=val[ok]
  lo=int(np.searchsorted(grid,t25[0],side='left'));hi=int(np.searchsorted(grid,t25[-1],side='right'))
  if hi<=lo:continue
  g=grid[lo:hi]
  # Only interpolate within a source run. Source-run interpolation is alignment of 25Hz grids.
  for j in range(val.shape[1]):y[lo:hi,j]=np.interp(g,t25,val[:,j])
 # The 25Hz PPG filter is identical to T03, but applied per uninterrupted run, not across gaps.
 if filter_ppg:
  sos=signal.butter(4,[.5,4],fs=25,btype='bandpass',output='sos')
  finite=np.isfinite(y).all(axis=1);cuts=np.r_[0,np.where(np.diff(finite.astype(int))!=0)[0]+1,len(finite)]
  out=np.full_like(y,np.nan)
  for a,b in zip(cuts[:-1],cuts[1:]):
   if finite[a] and b-a>=50:out[a:b]=signal.sosfiltfilt(sos,y[a:b],axis=0)
  y=out
 return grid,y*polarity


def prep_moscato(ppg_raw,acc_grid):
 """Moscato bandpass once per contiguous session run, matching T03B filter."""
 from features import bp25
 yy=np.full_like(ppg_raw,np.nan,dtype=float)
 mag=np.linalg.norm(acc_grid,axis=1)
 zz=np.full_like(mag,np.nan)
 for orig,dest,limits,order in ((ppg_raw,yy,(.5,8.),2),(mag,zz,(.025,10.),4)):
  ok=np.isfinite(orig);cuts=np.r_[0,np.where(np.diff(ok.astype(int))!=0)[0]+1,len(ok)]
  for a,b in zip(cuts[:-1],cuts[1:]):
   if ok[a] and b-a>=75:dest[a:b]=bp25(orig[a:b],*limits,order)
 return yy,zz


def extract_ecg(stream):
 """Detect with the frozen T03 detector on contiguous 130Hz runs and map peaks to stored UTC."""
 import algorithms
 from scipy import signal
 t=stream['t'];v=stream['v'].ravel();fs=130
 peaks=[]
 for a,b in spans(t,v[:,None],fs,min_seconds=8):
  pts=algorithms.detect_rpeaks(v[a:b],fs=fs)
  peaks.extend(t[a+pts])
 # Map HF4 gap/flat/extrema defects from untouched source sampling.
 from hf4_source import support_from_finite,ecg_defect_runs
 support=support_from_finite(t,v,fs)
 flat,extrema=ecg_defect_runs(t,v,fs)
 gap=[];dt=1000/fs
 for i in np.flatnonzero(np.diff(t)>2*dt):gap.append((float(t[i]+dt),float(t[i+1])))
 return {'peaks':np.asarray(sorted(set(peaks)),dtype=float),'flat':flat,'extrema':extrema,'gaps':gap,
         't_start':float(t[0]),'t_end':float(t[-1])+dt,'support':support}


def ecg_window(ecg,start,end):
 """T03 B2 validity on actual-UTC peak timestamps; ECG only, no PPG data dependency."""
 t=ecg['peaks'];a=int(np.searchsorted(t,start));b=int(np.searchsorted(t,end))
 ps=t[a:b];why=[]
 if len(ps)<4:why.append('R_PEAK_LT4')
 rr=np.diff(ps)/1000.
 if len(rr):
  if np.any((rr<.3)|(rr>2.)):why.append('RR_OUT_OF_RANGE')
  med=np.median(rr)
  if not np.isfinite(med) or np.mean(np.abs(rr-med)<=.3*med)<.8:why.append('RR_MEDIAN_INCONSISTENT')
 from hf4_source import duration
 # No extrapolation outside source ECG and no source timestamp gap bridged.
 if duration(ecg['support'],start,end)<(end-start)-1e-6:why.append('HF4_ECG_GAP_OVERLAP')
 if any(x<end and y>start for x,y in ecg['flat']):why.append('HF4_FLATLINE_OVERLAP')
 if any(x<end and y>start for x,y in ecg['extrema']):why.append('HF4_EXTREMA_PLATEAU_OVERLAP')
 valid=not why
 return valid,float(60/np.mean(rr)) if valid and len(rr)>0 else np.nan, ('OK' if valid else '|'.join(why))


def windows_session(subject,session,streams,ecg,ppg_column,primary_polarity,cnn_predictions):
 """Generate common 8s/2s windows per session and frozen features/scores.
 CNN inference is called once by caller (batch), then attached via cnn_predictions.
 """
 import algorithms
 from features import feature_window,fft_grid
 n=int(np.floor(((session['end']-session['start'])/1000.-8.)/2.+1e-9))+1
 if n<=0:return [],{},{}
 # Event-specific, identical UTC windows for both devices, with sample-presence decisions.
 shifts_by_window=[]
 for i in range(n):
  t0=session['start']+i*2000.
  shifts_by_window.append({str(delta):ecg_window(ecg,t0+1000*delta,t0+8000+1000*delta) for delta in range(-4,5)})
 outputs={};spectra={};buffers={}
 for dev in ('e4','galaxy'):
  ppg_sig='BVP' if dev=='e4' else 'PPG'
  src_ppg=streams[dev,ppg_sig];src_acc=streams[dev,'ACC']
  pol=1 if dev=='e4' else primary_polarity
  grid,ppg_filtered=onto_session_grid(src_ppg,session['start'],session['end'],True,pol)
  _,acc=onto_session_grid(src_acc,session['start'],session['end'])
  _,ppg_unfiltered=onto_session_grid(src_ppg,session['start'],session['end'],False,pol)
  # Adapted SQIs use 0.5--8 Hz order2, separate from Welch filtering.
  mppg,macc=prep_moscato(ppg_unfiltered.ravel(),acc)
  outputs[dev]=[];spectra[dev]=[]
  valid_spectrum=[]
  for i in range(n):
   ia=STRIDE*i;ib=ia+NSAMP
   if ib>len(grid):raise RuntimeError('SESSION_GRID_LENGTH_INSUFFICIENT')
   p=ppg_filtered[ia:ib,0];a=acc[ia:ib]
   p_presence=float(np.mean(np.isfinite(ppg_unfiltered[ia:ib,0])))
   a_presence=float(np.mean(np.isfinite(a).all(axis=1)))
   presence=(p_presence>=.95-1e-12 and a_presence>=.95-1e-12)
   # Exact frozen estimator accepts only finite 8s arrays.
   ready=presence and np.isfinite(p).all() and np.isfinite(a).all()
   if ready:
    hr,feat=algorithms.ppg_hr_features(p,a)
    mos=feature_window(mppg[ia:ib],macc[ia:ib])
    x=np.vstack([p,a.T])
    spec=fft_grid(x) if np.isfinite(x).all() else None
   else:
    hr=np.nan;feat={k:np.nan for k in T03_NAMES};mos={k:np.nan for k in MOS_NAMES};spec=None
   # same ECG-only shifted arrays used by both arms. PPG not in denominator.
   t0=session['start']+i*2000.
   shift={k:(bool(valid),None if not np.isfinite(ref) else float(ref),reason)
          for k,(valid,ref,reason) in shifts_by_window[i].items()}
   steady=(t0-session['start']>=30000 and session['end']-(t0+8000)>=30000)
   outputs[dev].append(dict(subject=subject,session_index=session['index'],session=session['label'],
     activity=session['label'],window_i=i,t_start_utc_ms=t0,t_end_utc_ms=t0+8000,steady=steady,
     device=dev,device_present=presence,ppg_present_fraction=p_presence,acc_present_fraction=a_presence,
     HR_PPG_welch=float(hr) if np.isfinite(hr) else None,
     hr_missing=not np.isfinite(hr),**{k:float(feat[k]) if np.isfinite(feat[k]) else None for k in T03_NAMES},
     **{k:float(mos[k]) if np.isfinite(mos[k]) else None for k in MOS_NAMES},ecg_shifts=shift))
   spectra[dev].append(spec)
  buffers[dev]=dict(spectra=spectra[dev],n=n)
 return [z for dev in ('e4','galaxy') for z in outputs[dev]],buffers,{}
