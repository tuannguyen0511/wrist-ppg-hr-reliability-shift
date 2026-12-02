#!/usr/bin/env python3
"""NCHU_5090_A01-T02-HF4, audit only. Derived ECG fractions and ACC transition timings.
Does not access PPG amplitudes, pulse/heart-rate files, or alter source timestamps.
"""
from __future__ import annotations
import argparse
import collections
import csv
import datetime as datetime
import hashlib
import importlib.util
import io
import json
import math
import os
import pathlib
import pickle
import platform
import re
import shutil
import sys
import tempfile
import zipfile

import numpy as np
from scipy import signal

PROJECT = 'NCHU_5090_A01'
TASK = PROJECT+'-T02-HF4'
BASELINE_SHA = 'd171b617de2866207d598c2b60683df3a77136089a449a498e1c7185b0f9044a'
SHIFT_MS = 32400000
NATIVE = {'e4':32, 'galaxy':25, 'polar':200}
DEVICES = ('e4','galaxy','polar')
PAIRS = (('e4','galaxy'),('e4','polar'),('galaxy','polar'))
ACTIVITIES = ('walking','jogging','running')
BOUNDS = ('ENTER','EXIT')
NA = 'NOT_AVAILABLE; '

ECG_FIELDS = ['dataset','subject','session_index','session_label','session_start_utc_ms','session_end_utc_ms','session_duration_s',
              'ecg_samples','ecg_present_fraction','ecg_no_gap_fraction','ecg_no_flatline_fraction',
              'ecg_no_extrema_plateau_fraction','ecg_combined_technical_fraction','flatline_runs',
              'flatline_overlap_s','extrema_plateau_runs','extrema_plateau_overlap_s','defect_union_overlap_s',
              'source_clock','note']
ONSET_FIELDS = ['subject','activity_label','boundary','event_time_utc_ms','device','onset_utc_ms',
                'onset_minus_event_s','pre_rms_g','post_rms_g','rest_side_mad_g','level_difference_g',
                'valid','failure_reason','source_file']
LAG_FIELDS = ['subject','pair','n_valid','median_lag_s','mad_lag_s','min_lag_s','max_lag_s',
              'lags_by_boundary_json','transition_status','offset_estimable','failure_reason']
CSV_FIELDS = {'ecg_technical_v2.csv':ECG_FIELDS,'dalia_ecg_technical_v2.csv':ECG_FIELDS,
              'transition_onsets.csv':ONSET_FIELDS,'transition_lags.csv':LAG_FIELDS}


def require(condition,message):
    if not condition:raise RuntimeError('HF4_TASK_BLOCKED: '+message)

def sha256(path):
    d=hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):d.update(chunk)
    return d.hexdigest()

def iso():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def fval(x):
    if x is None:return NA+'insufficient data'
    v=float(x)
    return round(v,9) if math.isfinite(v) else NA+'nonfinite result'

def nonempty(x,reason='unavailable'):
    return x if x is not None else NA+reason

def append_intervals(arr):
    """Union of positive-duration half-open intervals in the same units."""
    arr=sorted((float(a),float(b)) for a,b in arr if b>a)
    if not arr:return []
    out=[list(arr[0])]
    for a,b in arr[1:]:
        if a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
        else:out.append([a,b])
    return [tuple(p) for p in out]

def intersect_intervals(a,b,clip=None):
    """Return intersection intervals, without counting overlapping intervals twice."""
    a=append_intervals(a);b=append_intervals(b)
    i=j=0;out=[]
    while i<len(a) and j<len(b):
        lo=max(a[i][0],b[j][0]);hi=min(a[i][1],b[j][1])
        if clip is not None:lo=max(lo,clip[0]);hi=min(hi,clip[1])
        if hi>lo:out.append((lo,hi))
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return out

def duration(intervals,a,b):
    return sum(max(0.,min(y,b)-max(x,a)) for x,y in append_intervals(intervals))

def support_from_finite(t,v,fs):
    """Support of finite ECG samples. Do not bridge >2 native sample intervals."""
    t=np.asarray(t,dtype=float).ravel();v=np.asarray(v,dtype=float).ravel()
    require(len(t)==len(v),'ECG_TIME_VALUE_SIZE_MISMATCH')
    if not len(t):return []
    step=1000./fs
    valid=np.isfinite(t)&np.isfinite(v)
    # Valid contiguous finite points have sample support [t, t + nominal dt).
    cut=(np.diff(t)<=0)|(np.diff(t)>2*step)|(~valid[:-1])|(~valid[1:])
    cuts=np.r_[0,np.where(cut)[0]+1,len(t)]
    ranges=[]
    for a,b in zip(cuts[:-1],cuts[1:]):
        if a<b and valid[a:b].all():ranges.append((t[a],t[b-1]+step))
    return append_intervals(ranges)

def ecg_defect_runs(t,v,fs):
    """Exact-value plateaus; use global file min/max, return individual runs in ms.

    Flat >=2 s and file-extrema plateau >=0.5 s can overlap. No ADC-rail claim.
    """
    t=np.asarray(t,dtype=float).ravel();v=np.asarray(v,dtype=float).ravel()
    require(len(t)==len(v),'ECG_DEFECT_LENGTH_MISMATCH')
    if not len(t):return [],[]
    finite=np.isfinite(t)&np.isfinite(v)
    if not finite.any():return [],[]
    step=1000./fs
    lo=float(np.min(v[finite]));hi=float(np.max(v[finite]))
    same=np.equal(v[1:],v[:-1])&finite[1:]&finite[:-1]& (np.diff(t)>0)& (np.diff(t)<=2*step)
    cuts=np.r_[0,np.where(~same)[0]+1,len(v)]
    starts=cuts[:-1];ends=cuts[1:]
    durations=(t[ends-1]+step-t[starts])/1000.
    elig=finite[starts]
    fmask=elig&(durations>=2.-1e-9)
    emask=elig&(durations>=0.5-1e-9)&((v[starts]==lo)|(v[starts]==hi))
    flats=list(zip(t[starts[fmask]].astype(float).tolist(),(t[ends[fmask]-1]+step).astype(float).tolist()))
    extrema=list(zip(t[starts[emask]].astype(float).tolist(),(t[ends[emask]-1]+step).astype(float).tolist()))
    return flats,extrema

def ecg_session_metrics(t,v,fs,a_ms,b_ms,precomputed=None):
    """Time fractions, each divided exactly once by session duration.

    All interval arithmetic uses milliseconds, divided by 1000 once to seconds,
    then each fraction divided by the same session duration in seconds.
    """
    a=float(a_ms);b=float(b_ms);ds=(b-a)/1000.
    require(ds>0 and fs>0,'INVALID_ECG_SESSION_DURATION')
    t=np.asarray(t,dtype=float).ravel();v=np.asarray(v,dtype=float).ravel()
    require(len(t)==len(v),'INVALID_ECG_STREAM')
    if precomputed is None:
        support=support_from_finite(t,v,fs)
        flat,extreme=ecg_defect_runs(t,v,fs)
    else:support,flat,extreme=precomputed
    supp_ms=duration(support,a,b)
    # Time axis is monotone: count finite samples using only the session slice.
    ia=int(np.searchsorted(t,a,side='left'));ib=int(np.searchsorted(t,b,side='left'))
    present=int(np.isfinite(v[ia:ib]).sum())
    present_s=min(ds,present/fs)
    union=append_intervals(flat+extreme)
    flat_in_support=intersect_intervals(support,flat,(a,b))
    extreme_in_support=intersect_intervals(support,extreme,(a,b))
    union_in_support=intersect_intervals(support,union,(a,b))
    fs_flat=sum(hi-lo for lo,hi in flat_in_support)/1000.
    fs_extreme=sum(hi-lo for lo,hi in extreme_in_support)/1000.
    fs_union=sum(hi-lo for lo,hi in union_in_support)/1000.
    sg=supp_ms/1000.
    counts_flat=sum(min(y,b)>max(x,a) for x,y in flat)
    counts_extreme=sum(min(y,b)>max(x,a) for x,y in extreme)
    fracs=[present_s/ds, sg/ds, (sg-fs_flat)/ds,(sg-fs_extreme)/ds,(sg-fs_union)/ds]
    fracs=[float(min(1.,max(0.,x))) for x in fracs]
    return dict(ecg_samples=present,ecg_present_fraction=fval(fracs[0]),ecg_no_gap_fraction=fval(fracs[1]),
                ecg_no_flatline_fraction=fval(fracs[2]),ecg_no_extrema_plateau_fraction=fval(fracs[3]),
                ecg_combined_technical_fraction=fval(fracs[4]),flatline_runs=counts_flat,
                flatline_overlap_s=fval(duration(flat_in_support,a,b)/1000.),
                extrema_plateau_runs=counts_extreme,extrema_plateau_overlap_s=fval(duration(extreme_in_support,a,b)/1000.),
                defect_union_overlap_s=fval(fs_union))

def ecg_session_row(dataset,sub,session,t,v,fs,pre=None,clock='derived UTC milliseconds',note=''):
    a=session['start'];b=session['end'];dur=(b-a)/1000.
    metrics=ecg_session_metrics(t,v,fs,a,b,pre)
    return dict(dataset=dataset,subject=sub,session_index=session['index'],session_label=session['label'],
                session_start_utc_ms=fval(a) if clock=='derived UTC milliseconds' else NA+'relative sample clock',
                session_end_utc_ms=fval(b) if clock=='derived UTC milliseconds' else NA+'relative sample clock',
                session_duration_s=fval(dur),source_clock=clock,
                note=note or 'Nominal sampling support; file-extrema plateau not verified ADC clipping',**metrics)

def parse_event(path, hf3):
    ev,note=hf3.get_event(path)
    return ev,note

def make_boundary_list(events):
    out=[]
    for lab in ACTIVITIES:
        ss=[x for x in events if x['label']==lab]
        for side in BOUNDS:
            if not ss:
                out.append(dict(label=lab,boundary=side,t=None,reason='activity label absent from Event.csv'))
            elif len(ss)>1:
                out.append(dict(label=lab,boundary=side,t=None,reason='multiple activity sessions; boundary ambiguous'))
            else:
                out.append(dict(label=lab,boundary=side,t=ss[0]['start'] if side=='ENTER' else ss[0]['end'],reason=''))
    return out

def median_abs_dev(x):
    x=np.asarray(x,dtype=float)
    x=x[np.isfinite(x)]
    if not len(x):return float('nan')
    m=np.median(x)
    return float(np.median(np.abs(x-m)))

def detect_onset(runs, t_ms, boundary):
    """Deterministic transition-onset detection on HF3's 25 Hz RMS runs.

    No interpolation across gaps; nearest 25-Hz grid chosen for medians.
    A crossing must follow pre->post direction, be bracketed by two valid samples.
    """
    if t_ms is None:return dict(valid='NO',reason='missing event boundary')
    a=float(t_ms)
    if boundary not in BOUNDS:raise ValueError('INVALID_BOUNDARY')
    # Compute medians across all valid native 25-Hz output points in absolute-time windows.
    before=[];after=[];around=[]
    for times, rms in runs:
        times=np.asarray(times,dtype=float);rms=np.asarray(rms,dtype=float)
        p=(times>=a-30000)&(times<=a-5000)&np.isfinite(rms)
        q=(times>=a+5000)&(times<=a+30000)&np.isfinite(rms)
        c=(times>=a-10000)&(times<=a+10000)&np.isfinite(rms)
        if p.any():before.extend(rms[p])
        if q.any():after.extend(rms[q])
        if c.sum()>=2:around.append((times[c],rms[c]))
    if len(before)<25*5 or len(after)<25*5:
        return dict(valid='NO',reason='insufficient pre/post RMS samples')
    pre=float(np.median(before));post=float(np.median(after))
    rest=np.asarray(before if boundary=='ENTER' else after,float)
    mad=median_abs_dev(rest)
    diff=abs(post-pre)
    base=dict(pre_rms_g=fval(pre),post_rms_g=fval(post),rest_side_mad_g=fval(mad),level_difference_g=fval(diff))
    if not all(math.isfinite(x) for x in (pre,post,mad)):
        return dict(valid='NO',reason='invalid RMS statistics',**base)
    if not ((post>pre) if boundary=='ENTER' else (pre>post)):
        return dict(valid='NO',reason='direction inconsistent with rest-to-activity transition',**base)
    if diff+1e-12<0.05 or diff+1e-12<5*mad:
        return dict(valid='NO',reason='level difference below 0.05 g or 5x rest MAD',**base)
    threshold=(pre+post)/2.
    candidates=[]
    for times,rms in around:
        # Evaluate only successive 25-Hz samples, never bridge a missing interval.
        for j in range(1,len(times)):
            if times[j]-times[j-1]>80.0:continue
            y0=float(rms[j-1]);y1=float(rms[j])
            crossed=(y0<threshold<=y1) if boundary=='ENTER' else (y0>threshold>=y1)
            if crossed and y1!=y0:
                crossing=float(times[j-1]+(threshold-y0)*(times[j]-times[j-1])/(y1-y0))
                if a-10000<=crossing<=a+10000:candidates.append(crossing)
    if not candidates:return dict(valid='NO',reason='no directional threshold crossing within ±10 s',**base)
    onset=min(candidates)
    return dict(valid='YES',reason='NONE',onset_utc_ms=fval(onset),onset_minus_event_s=fval((onset-a)/1000.),**base)

def make_onset_rows(sub, boundaries, runs, paths):
    rows=[]
    for boundary in boundaries:
        for dev in DEVICES:
            source=paths.get(dev)
            result=(detect_onset(runs.get(dev,[]),boundary['t'],boundary['boundary'])
                    if source and boundary['t'] is not None else
                    dict(valid='NO',reason=boundary['reason'] or 'device ACC source absent'))
            row=dict(subject=sub,activity_label=boundary['label'],boundary=boundary['boundary'],
                     event_time_utc_ms=fval(boundary['t']) if boundary['t'] is not None else NA+boundary['reason'],
                     device=dev,source_file=source or NA+'device ACC source absent',
                     onset_utc_ms=NA+result['reason'],onset_minus_event_s=NA+result['reason'],
                     pre_rms_g=NA+result['reason'],post_rms_g=NA+result['reason'],
                     rest_side_mad_g=NA+result['reason'],level_difference_g=NA+result['reason'],
                     valid=result['valid'],failure_reason=result['reason'])
            row.update(result)
            if row.get('reason') is not None:row.pop('reason')
            rows.append(row)
    return rows

def median_and_mad(values):
    if not values:return None,None
    a=np.asarray(values,float)
    m=float(np.median(a));return m,float(np.median(np.abs(a-m)))

def make_lag_rows(sub,onsets):
    keyed={(r['activity_label'],r['boundary'],r['device']):r for r in onsets}
    out=[]
    for d1,d2 in PAIRS:
        lags=[];reasons=[]
        for act in ACTIVITIES:
            for bound in BOUNDS:
                a=keyed.get((act,bound,d1));b=keyed.get((act,bound,d2))
                k=f'{act}:{bound}'
                if a and b and a['valid']=='YES' and b['valid']=='YES':
                    lag=(float(b['onset_utc_ms'])-float(a['onset_utc_ms']))/1000.
                    lags.append((k,float(lag)))
                else:
                    reason='; '.join([f'{d1}: {a["failure_reason"] if a else "missing row"}',f'{d2}: {b["failure_reason"] if b else "missing row"}'])
                    reasons.append(f'{k}: {reason}')
        vals=[v for _,v in lags];med,mad=median_and_mad(vals);n=len(vals)
        status='TRANSITION_PASS' if n>=3 and abs(med)<=1.0+1e-12 and mad<=0.5+1e-12 else 'TRANSITION_FLAG'
        estimable='YES' if n>=3 and mad<=0.5+1e-12 else 'NO'
        reason='NONE' if status=='TRANSITION_PASS' else ('n_valid<3' if n<3 else ('|median_lag|>1.0 s' if abs(med)>1.0 else 'MAD>0.5 s'))
        out.append(dict(subject=sub,pair=f'{d1}-{d2}',n_valid=n,
                        median_lag_s=fval(med) if med is not None else NA+'fewer than one paired valid onset',
                        mad_lag_s=fval(mad) if mad is not None else NA+'fewer than one paired valid onset',
                        min_lag_s=fval(min(vals)) if vals else NA+'no valid paired onset',
                        max_lag_s=fval(max(vals)) if vals else NA+'no valid paired onset',
                        lags_by_boundary_json=json.dumps({k:fval(v) for k,v in lags},sort_keys=True),
                        transition_status=status,offset_estimable=estimable,
                        failure_reason=reason+'; invalid boundaries: '+('|'.join(reasons) if reasons else 'none')))
    return out

def verify_frozen(root):
    root=pathlib.Path(root).resolve()
    require(root.name==PROJECT and root.parent.name=='NCHU_5090_Research','PROJECT_ROOT_ID_MISMATCH')
    state=root/'PROJECT_STATE.md'
    require(state.exists() and PROJECT in state.read_text(encoding='utf-8',errors='replace'),'PROJECT_STATE_MISMATCH')
    require((root/'plan'/'01_Ke_hoach_PPG_co_tay.md').is_file(),'FROZEN_PLAN_MISSING')
    decision=root/'reports'/'NCHU_5090_A01-T02_HF3_DIRECTOR_DECISION.md'
    print('HF4_DIRECTOR_DECISION_RECORD', 'PRESENT' if decision.exists() else 'NOT_AVAILABLE; attached HF4 order authoritative',flush=True)
    hf3file=root/'src'/'t02_hf3'/'hf3.py'
    require(hf3file.is_file() and sha256(hf3file)==BASELINE_SHA,'FROZEN_HF3_SCRIPT_SHA_MISMATCH')
    spec=importlib.util.spec_from_file_location('t02hf3_locked',hf3file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    shared=module.verify_project(root)
    sourced,subs,paired=module.source_registry(root)
    require(len(subs)==24 and len(paired)==23,'HF4_SUBJECT_COUNT_OR_PAIR_REGISTRY_MISMATCH')
    print('HF4_PROJECT_CONTEXT_PASS',PROJECT,TASK,flush=True)
    print('HF4_FROZEN_INPUT_MANIFEST_PASS',flush=True)
    return module,shared,sourced,subs,paired

def trusted_stream(module,source,dev,sig,sub):
    require(source.is_file(),'SOURCE_FILE_MISSING:'+str(source))
    return module.parse_stream(source,dev,sig,sub)

def process_subject(sub,sourced,galaxyroot,hf3):
    rows=[r for r in sourced if r['subject']==sub]
    source_map={(r['device'],r['signal']):galaxyroot.joinpath(*pathlib.PurePosixPath(r['source_path']).parts) for r in rows}
    events,note=parse_event(galaxyroot/'Dataset'/sub/'Event.csv',hf3)
    boundaries=make_boundary_list(events)
    ecgs=[];opened_before=len(hf3.FILE_OPEN_LOG)
    source=source_map.get(('polar','ECG'))
    if source:
        stream=trusted_stream(hf3,source,'polar','ECG',sub)
        pre=(support_from_finite(stream['t'],stream['values'],130),*ecg_defect_runs(stream['t'],stream['values'],130))
        for event in events:
            ecgs.append(ecg_session_row('GalaxyPPG',sub,event,stream['t'],stream['values'],130,pre,
                                        note='Polar phoneTimestamp-32400000 ms; session-specific defects; file extrema != ADC clipping'))
    else:
        for ev in events:
            ecgs.append(dict(dataset='GalaxyPPG',subject=sub,session_index=ev['index'],session_label=ev['label'],
                             session_duration_s=fval((ev['end']-ev['start'])/1000.),note=NA+'Polar ECG.csv absent'))
    if not events:
        ecgs.append(dict(dataset='GalaxyPPG',subject=sub,session_index=NA+'Event.csv absent',
                         session_label=NA+'Event.csv absent',note=NA+'no labelled sessions'))
    paths={};runs={}
    for dev in DEVICES:
        source=source_map.get((dev,'ACC'))
        if source:
            st=trusted_stream(hf3,source,dev,'ACC',sub)
            paths[dev]=str(source.relative_to(galaxyroot)).replace('\\','/')
            runs[dev]=hf3.resample_acc(st,dev)
    onset_rows=make_onset_rows(sub,boundaries,runs,paths)
    lag_rows=make_lag_rows(sub,onset_rows)
    # Verify Polar clock conversion from 1,000 deterministic sampled rows, delegated to frozen HF3 parse_stream.
    if sub in {r['subject'] for r in rows if r['device']=='polar'}:
        require(any(x.endswith('/PolarH10/ECG.csv') or x.endswith('\\PolarH10\\ECG.csv') for x in hf3.FILE_OPEN_LOG[opened_before:]),'POLAR_ECG_NOT_OPENED:'+sub)
    return dict(ecg=ecgs,onsets=onset_rows,lags=lag_rows,opened=hf3.FILE_OPEN_LOG[opened_before:],events=len(events))

def process_dalia_subject(src,hf3):
    hf3.track_file(src)
    with src.open('rb') as file:record=pickle.load(file,encoding='latin1')
    require(isinstance(record,dict) and 'activity' in record and 'signal' in record,'DALIA_SCHEMA_MISSING')
    labs=np.asarray(record['activity']).ravel()
    chest=np.asarray(record['signal']['chest']['ECG'],dtype=float).ravel()
    require(len(labs)>0 and len(chest)>0,'DALIA_EMPTY_ECG_OR_ACTIVITY')
    # Source has no sample times: relative grid inferred at nominal ECG 700 Hz only.
    changes=np.r_[0,np.where(np.diff(labs)!=0)[0]+1,len(labs)]
    output=[]
    for k,(aidx,bidx) in enumerate(zip(changes[:-1],changes[1:]),1):
        a=int(round(aidx*700/4));b=int(round(bidx*700/4));dur=(bidx-aidx)/4.
        sess=dict(index=k,label=str(labs[aidx]),start=0.,end=dur*1000.)
        # File-extrema plateau is computed against the global source ECG min/max,
        # not each segmented session min/max. A possible run spanning the boundary
        # must be counted on each side; use globally derived runs and clip to session.
        output.append((k,sess,a,b))
    # Full-length DaLiA ECG can be large; compute run support once and share it.
    sample_t=np.arange(len(chest),dtype=float)*1000./700
    full_support=support_from_finite(sample_t,chest,700)
    flat,extrema=ecg_defect_runs(sample_t,chest,700)
    pre=(full_support,flat,extrema)
    rows=[]
    for k,sess,a,b in output:
        sess=dict(sess,start=a*1000./700,end=b*1000./700)
        rr=ecg_session_row('PPG-DaLiA',src.stem,sess,sample_t,chest,700,pre,
             clock='nominal 700 Hz sample-index clock (not observed timestamp)',
             note='No measured sample timestamps. Gap-free fraction reflects assumed uniform sample spacing, not observed packet-loss; PPG amplitudes not inspected')
        rr['session_duration_s']=fval((b-a)/700.)
        rows.append(rr)
    return rows

def extract_dalia_quote(shared):
    """Text extraction only. All text attributed to original readme.pdf page."""
    root=shared/'extracted'/'PPG-DaLiA_UCI495'
    files=[p for p in root.rglob('*') if p.is_file() and p.name.lower()=='readme.pdf']
    if not files:return 'SOURCE=NOT_AVAILABLE; readme.pdf absent in verified extracted manifest\nDEVICE_QUOTES=NOT_AVAILABLE; source absent\n'
    require(len(files)==1,'MULTIPLE_DALIA_README_PDFS')
    try:
        from pypdf import PdfReader
    except ImportError:raise RuntimeError('PYPDF_REQUIRED_FOR_ORIGINAL_README')
    p=files[0]
    reader=PdfReader(str(p),strict=False)
    found=[]
    # Preserve extracted sentence characters. PDF line wraps are whitespace-normalised.
    for page_idx,page in enumerate(reader.pages,1):
        txt=page.extract_text() or ''
        if not txt.strip():continue
        clean=re.sub(r'\s+',' ',txt)
        parts=re.split(r'(?<=[.?!])\s+(?=[A-Z])',clean)
        for sentence in parts:
            sent=sentence.strip()
            if re.search(r'Empatica|RespiBAN|\bwrist\b|\bchest\b|sampling rate|sampling frequency|\b(?:64|32|700)\s*Hz\b',sent,re.I):
                if sent and sent not in [s for pg,s in found]:found.append((page_idx,sent))
    if not found:return f'SOURCE={p}\nDEVICE_QUOTES=NOT_AVAILABLE; no extractable matching sentences, PDF page inspection needed\n'
    out=[f'SOURCE={p}','METHOD=pypdf PDF text extraction; whitespace-normalised only; quoted text originates in page text']
    for idx,sentence in found:out.append('PAGE='+str(idx)+'\nVERBATIM_PDF_TEXT='+sentence)
    return '\n'.join(out)+'\n'

def write_csv(path,rows,fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    require(not tmp.exists(),'ORPHAN_CSV_TMP:'+str(tmp))
    with tmp.open('w',encoding='utf-8',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=fields,extrasaction='raise',lineterminator='\n');w.writeheader()
        for row in rows:
            reason=str(row.get('failure_reason',row.get('note','source evidence unavailable')))
            w.writerow({c:row[c] if c in row and row[c] is not None else NA+reason[:140] for c in fields})
    if path.exists():
        require(sha256(tmp)==sha256(path),'EXISTING_CSV_HASH_CONFLICT:'+path.name)
        tmp.unlink()
    else:tmp.replace(path)

def write_fixed(path,blob):
    blob=blob.encode('utf-8') if isinstance(blob,str) else blob
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():require(path.read_bytes()==blob,'EXISTING_FILE_CONFLICT:'+str(path));return
    tmp=path.with_name(path.name+'.tmp')
    require(not tmp.exists(),'ORPHAN_TEMP_FILE:'+str(tmp))
    tmp.write_bytes(blob);tmp.replace(path)

def make_report(root,rows,meta,manifest,quote_path):
    sums=collections.defaultdict(lambda:{'pass':0,'estimable':0,'n':0})
    for r in rows['transition_lags.csv']:
        p=r['pair'];sums[p]['n']+=1
        sums[p]['pass']+=r['transition_status']=='TRANSITION_PASS'
        sums[p]['estimable']+=r['offset_estimable']=='YES'
    names=('e4-galaxy','e4-polar','galaxy-polar')
    header='\n'.join(f'- {p} TRANSITION_PASS: {sums[p]["pass"]}/23 ; OFFSET_ESTIMABLE: {sums[p]["estimable"]}/23' for p in names)
    counts='\n'.join(f'| `{key}` | {len(rows[key])} | `{sha256(root/"outputs"/"T02_HF4"/key)}` |' for key in CSV_FIELDS)
    text=f'''# EXECUTOR REPORT | {TASK}

- PROJECT_ID: {PROJECT}
- TASK_ID: {TASK}
- TECHNICAL_STATUS: COMPLETE_FOR_DIRECTOR_REVIEW (scientific gate NOT_DECIDED)
- CREATED_UTC: {iso()}
- SCRIPT_SHA256: {meta['script_sha256']}
- ENVIRONMENT: Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {__import__('scipy').__version__}, OS {platform.platform()}
- INPUT_FILES: both source ZIP SHA-256 and extracted file manifests verified by frozen HF3 verifier
- FROZEN_ITEMS_UNCHANGED: no writes to raw/, extracted/, T02/HF1/HF2/HF3 reports/outputs, or src/t02_hf3
- POLAR_UTC: phoneTimestamp - 32400000 ms (re-tested for 1000 rows per subject/signal by frozen HF3 parser)
- ECG_AUDIT: session-specific gap-free fractions and defect-run overlap, denominator once; file-extrema plateau != ADC clipping
- HF3_ECG_TECHNICAL_COLUMNS: VOID (do not use the fractions or per-session run counts in HF3 ECG output)
- DA_LIA_CLOCK: relative nominal sample index at 700 Hz, not hardware timestamps; sample gap absence cannot be established
- PPG/ECG HR, R-peak, HR error, PPG amplitude, PPG/ECG correlation: NOT_COMPUTED
- SOURCE_TIMESTAMPS_CORRECTED: NO
- SUBJECTS_PAIRED_AT_FILE_LEVEL: {len(meta['paired'])}/24; P01 retained with NOT_AVAILABLE event boundaries
- TRANSITIONS: ENTER and EXIT of walking, jogging, running; fixed pre/post 25-s windows, threshold 0.05 g and 5x rest MAD, first directional crossing within +/-10 s
- PAIR_OFFSET: second minus first, in seconds; TRANSITION_PASS and OFFSET_ESTIMABLE use Director-fixed thresholds
- NO_INCLUSION/EXCLUSION: no participant/session excluded
- LICENSE: frozen HF3 evidence retained; no new license conclusion

## Transition summary (denominator 23, event-annotated paired subjects)

{header}

## Outputs

| File | CSV rows | SHA-256 |
|---|---:|---|
{counts}

## DaLiA device source

Verbatim text excerpts and PDF page numbers are stored at `{quote_path}`.
Source: original PPG-DaLiA `readme.pdf`, not a secondary citation. If the file has no selectable text, status is NOT_AVAILABLE, not inferred.

## Audit limitations

- Synthetic DaLiA sample grid assumes nominal 700 Hz; this cannot demonstrate true sample gaps or UTC synchronization.
- Flat-line definition uses exact equal values for >=2 s; extrema plateaus use file minimum/maximum for >=0.5 s. No ADC hardware rail data was supplied.
- The transition procedure assesses a limited set of six annotated boundaries per subject. Failed onset does not mean the recording is unusable.
- No shift was applied to any raw signal or stored timestamp. Only the Director can interpret readiness for downstream protocol.

## Full Windows paths

- REPORT_PATH: `{root / 'reports' / (TASK+'_REPORT.md')}`
- OUTPUT_FOLDER: `{root / 'outputs' / 'T02_HF4'}`
- DALIA_DEVICE_QUOTE: `{quote_path}`
- LOG_FOLDER: `{root / 'logs'}`

## DIRECTOR HANDOFF | {TASK} | G0 DECISION REQUIRED

Project root: `{root}`
Director: inspect `reports/{TASK}_REPORT.md`, `outputs/T02_HF4/transition_lags.csv`, `outputs/T02_HF4/transition_onsets.csv`, `outputs/T02_HF4/ecg_technical_v2.csv`, `outputs/T02_HF4/dalia_ecg_technical_v2.csv`, and `data_registry/dalia_device_quote.txt`.
Observed: {header.replace(chr(10),' ; ')}.
HF3 ECG technical fields: VOID. HF4 ECG results replace these fields for G0 audit.
Open questions: Which pre-registered decision outcome (a/b/c) is met? Is ECG evidence sufficient despite nominal-only DaLiA sampling? Are transition pass counts adequate to proceed? Confirm license restrictions before any redistribution.
Executor action is stopped pending explicit Director approval. Do not unlock HR/error estimation, alter thresholds or add subjects.
'''
    return text,sums

def make_bundle(root,downloads,quote):
    out=root/'outputs'/'T02_HF4';report=root/'reports'/f'{TASK}_REPORT.md'
    files=[out/n for n in CSV_FIELDS]+[out/'SHA256SUMS.txt',out/'FILE_OPEN_AUDIT.txt',quote,report]
    bundle=downloads/'NCHU_5090_A01_T02_HF4_REVIEW_BUNDLE.zip'
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for p in files:
            require(p.is_file(),'BUNDLE_MEMBER_MISSING:'+str(p))
            info=zipfile.ZipInfo(p.relative_to(root).as_posix(),(2026,11,20,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,p.read_bytes())
    raw=mem.getvalue()
    if bundle.exists():require(sha256(bundle)==hashlib.sha256(raw).hexdigest(),'BUNDLE_CONFLICT')
    else:bundle.write_bytes(raw)
    with zipfile.ZipFile(bundle) as z:require(z.testzip() is None,'HF4_BUNDLE_INTEGRITY_FAIL')
    print('HF4_REVIEW_BUNDLE_PASS',str(bundle),flush=True)
    print('BUNDLE_SHA256',sha256(bundle),'BUNDLE_SIZE_BYTES',len(raw),flush=True)

def run(root,downloads):
    root=root.resolve();downloads=downloads.resolve()
    start=iso();script_sha=sha256(pathlib.Path(__file__))
    print('HF4_START_UTC',start,'SCRIPT_SHA256',script_sha,flush=True)
    print('HF4_ENV',sys.version.split()[0],np.__version__,__import__('scipy').__version__,platform.platform(),flush=True)
    hf3,shared,sourced,subs,paired=verify_frozen(root)
    gal=shared/'extracted'/'GalaxyPPG_zenodo14635823'
    out=root/'outputs'/'T02_HF4';out.mkdir(parents=True,exist_ok=True)
    cp=out/'_checkpoints';cp.mkdir(exist_ok=True)
    rows={k:[] for k in CSV_FIELDS};opened=[]
    for i,sub in enumerate(subs,1):
        chk=cp/(sub+'.json');sha=cp/(sub+'.sha256')
        if chk.exists() or sha.exists():
            require(chk.is_file() and sha.is_file() and sha256(chk)==sha.read_text(encoding='ascii').strip(),'CHECKPOINT_SHA_CONFLICT:'+sub)
            obj=json.loads(chk.read_text(encoding='utf-8'))
            require(obj.get('script_sha256')==script_sha and obj.get('subject')==sub,'CHECKPOINT_VERSION_OR_SUBJECT_MISMATCH:'+sub)
            print('HF4_SUBJECT_RESUME_VERIFIED',i,'/24',sub,flush=True)
        else:
            result=process_subject(sub,sourced,gal,hf3)
            obj=dict(subject=sub,script_sha256=script_sha,result=result)
            write_fixed(chk,json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
            write_fixed(sha,sha256(chk)+'\n')
            print('HF4_SUBJECT_COMPLETE',i,'/24',sub,'EVENTS',result['events'],flush=True)
        res=obj['result'];rows['ecg_technical_v2.csv'].extend(res['ecg'])
        rows['transition_onsets.csv'].extend(res['onsets'])
        rows['transition_lags.csv'].extend(res['lags'])
        opened.extend(res['opened'])
    dalroot=shared/'extracted'/'PPG-DaLiA_UCI495'
    pickles=sorted([p for p in dalroot.rglob('*.pkl') if re.fullmatch(r'S\d+',p.stem)])
    require(len(pickles)==15,'DALIA_SUBJECT_COUNT_NOT_15')
    for i,p in enumerate(pickles,1):
        sub=p.stem;chk=cp/('DALIA_'+sub+'.json');sha=cp/('DALIA_'+sub+'.sha256')
        if chk.exists() or sha.exists():
            require(chk.is_file() and sha.is_file() and sha256(chk)==sha.read_text(encoding='ascii').strip(),'DALIA_CHECKPOINT_SHA_CONFLICT:'+sub)
            obj=json.loads(chk.read_text(encoding='utf-8'))
            require(obj.get('script_sha256')==script_sha and obj.get('subject')==sub,'DALIA_CHECKPOINT_ORIGIN_MISMATCH:'+sub)
            print('HF4_DALIA_RESUME_VERIFIED',i,'/15',sub,flush=True)
        else:
            obj=dict(subject=sub,script_sha256=script_sha,result=process_dalia_subject(p,hf3),opened=[str(p)])
            write_fixed(chk,json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
            write_fixed(sha,sha256(chk)+'\n')
            print('HF4_DALIA_SUBJECT_COMPLETE',i,'/15',sub,flush=True)
        rows['dalia_ecg_technical_v2.csv'].extend(obj['result']);opened.extend(obj['opened'])
    # Guard forbidden paths in ALL checkpoint-derived or newly observed provenance.
    require(all(pathlib.Path(p).stem.lower() not in ('hr','ibi') for p in opened),'FORBIDDEN_OPEN_PATH_IN_AUDIT')
    require(len([r for r in rows['transition_lags.csv'] if r['subject'] in paired])==23*3,'PAIRED_SUBJECT_PAIR_ROWS_NOT_69')
    require(len(rows['transition_onsets.csv'])==24*6*3,'TRANSITION_BOUNDARY_ROW_COUNT_NOT_432')
    quote=root/'data_registry'/'dalia_device_quote.txt'
    write_fixed(quote,extract_dalia_quote(shared))
    for name,fields in CSV_FIELDS.items():write_csv(out/name,rows[name],fields)
    filelog='TASK='+TASK+'\nOPENED_SOURCE_FILES (validated, no HR.csv/IBI.csv):\n'+'\n'.join(sorted(set(opened)))+'\n'
    write_fixed(out/'FILE_OPEN_AUDIT.txt',filelog)
    sums='\n'.join(f'{sha256(out/k)}  {k}' for k in [*CSV_FIELDS,'FILE_OPEN_AUDIT.txt'])+'\n'
    write_fixed(out/'SHA256SUMS.txt',sums)
    # Report generated once; any repeat confirms input/output hashes and never overwrites report.
    report=root/'reports'/f'{TASK}_REPORT.md'
    if report.exists():
        registry=out/'HF4_FINAL_SHA256.json'
        require(registry.is_file(),'EXISTING_REPORT_WITHOUT_REGISTRY')
        state=json.loads(registry.read_text(encoding='utf-8'))
        require(state['script_sha256']==script_sha and sha256(report)==state['report_sha256'],'EXISTING_REPORT_HASH_CONFLICT')
    else:
        report.parent.mkdir(parents=True,exist_ok=True)
        text,sums=make_report(root,rows,dict(script_sha256=script_sha,paired=paired),{},quote)
        write_fixed(report,text)
        registry=out/'HF4_FINAL_SHA256.json'
        write_fixed(registry,json.dumps(dict(script_sha256=script_sha,report_sha256=sha256(report),
                        files={k:sha256(out/k) for k in [*CSV_FIELDS,'SHA256SUMS.txt','FILE_OPEN_AUDIT.txt']},
                        quote_sha256=sha256(quote),created_utc=iso()),indent=2,sort_keys=True)+'\n')
    for filename in CSV_FIELDS:
        require(sha256(out/filename)==json.loads((out/'HF4_FINAL_SHA256.json').read_text(encoding='utf-8'))['files'][filename],'POST_RUN_SHA_MISMATCH:'+filename)
    print('HF4_OUTPUT_SHA256_PASS',flush=True)
    make_bundle(root,downloads,quote)
    print('HF4_REPORT_PATH',str(report),flush=True)
    r=list(csv.DictReader((out/'transition_lags.csv').open(encoding='utf-8',newline='')))
    for pair in ('e4-galaxy','e4-polar','galaxy-polar'):
        pa=sum(x['pair']==pair and x['transition_status']=='TRANSITION_PASS' for x in r)
        oe=sum(x['pair']==pair and x['offset_estimable']=='YES' for x in r)
        print('HF4_TRANSITION_SUMMARY',pair,'TRANSITION_PASS',f'{pa}/23','OFFSET_ESTIMABLE',f'{oe}/23',flush=True)
    print('HF4_TECHNICAL_STATUS DIRECTOR_DECISION_REQUIRED',flush=True)
    print('HF4_TASK_PASS EXIT_CODE=0',flush=True)
    print('NEXT_ACTION=UPLOAD_HF4_REVIEW_BUNDLE_TO_CHAT',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',required=True,type=pathlib.Path)
    parser.add_argument('--downloads',required=True,type=pathlib.Path)
    args=parser.parse_args()
    try:run(args.project,args.downloads)
    except Exception as error:
        print('HF4_TASK_FAIL',type(error).__name__,str(error),file=sys.stderr,flush=True)
        raise SystemExit(12)
