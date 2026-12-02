"""Full B2 synthetic path with actual frozen T04 signal functions and locked adapter.
Called with the real GPU decoder in production; sandbox uses deterministic surrogate.
No synthetic artifacts retained in project output.
"""
import json, tempfile, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import run_b2 as b

def dry_run(signals,adapter,prep,decode,b1,temp_parent=None):
    with tempfile.TemporaryDirectory(prefix='x06_b2_dry_',dir=temp_parent) as tmp:
        root=Path(tmp);raw=root/'synthetic_raw';raw.mkdir();sub='P02';origin=1710812041683.;spec=[('A',origin,22,1),('B',origin+60000,22,2)]
        data=[];streams={};paths=[];registry_rows=[]
        for dev,sig in b.SIGS:
            fs=signals.SPEC[dev][sig];t=origin-2000+1000*np.arange(fs*115)/fs;u=(t-origin)/1000
            val=(np.sin(2*np.pi*1.17*u)+.05*np.cos(2*np.pi*.77*u))[:,None] if sig!='ACC' else np.stack([np.sin(2*np.pi*(.7+j*.1)*u+j) for j in range(3)],1)
            if dev=='galaxy' and sig=='PPG':keep=(u<26)|(u>=32);t=t[keep];val=val[keep]
            # T04 reader converts E4 microsecond timestamps and native accelerometer units.
            names=['x','y','z'] if sig=='ACC' else ['value' if sig=='BVP' else 'ppg'];rawval=val*(64 if dev=='e4' and sig=='ACC' else (9.80665 if sig=='ACC' else 1))
            rel=f'Dataset/{sub}/{dev}/{sig}.csv';p=raw/rel;p.parent.mkdir(parents=True,exist_ok=True);q=pd.DataFrame(rawval,columns=names);q.insert(0,'timestamp',t*1000 if dev=='e4' else t);q.to_csv(p,index=False,float_format='%.17g');paths.append(p)
            streams[dev,sig]={'t':t,'v':val,'fs':fs};registry_rows.append(dict(subject=sub,device=dev,signal=sig,source_path=rel))
        # This is deliberate synthetic poison data, not an actual ECG stream or outcome.
        registry_rows.append(dict(subject=sub,device='polar',signal='ECG',source_path='FORBIDDEN'))
        rp=root/'registry.csv';pd.DataFrame(registry_rows).to_csv(rp,index=False);maps,allowed=b.registry(rp,raw,{sub});b.need(set(paths)==allowed,'DRY_REGISTRY')
        for lab,start,n,j in spec:
            for dev in b.DEVS:
                end=start+8000+2000*(n-1);_,p=signals.onto_session_grid(streams[dev,'BVP' if dev=='e4' else 'PPG'],start,end);_,a=signals.onto_session_grid(streams[dev,'ACC'],start,end)
                for i in range(n):
                    pf=float(np.isfinite(p[i*50:i*50+200]).all(axis=1).mean());af=float(np.isfinite(a[i*50:i*50+200]).all(axis=1).mean())
                    data.append(dict(subject=sub,device=dev,session=lab,session_index=j,window_i=i,t_start_utc_ms=start+2000*i,t_end_utc_ms=start+2000*i+8000,device_present=pf>=.95 and af>=.95,ppg_present_fraction=pf,acc_present_fraction=af,HR_ECG_bpm='DO_NOT_PARSE',ecg_shift_results_json='DO_NOT_PARSE'))
        cp=(json.dumps(dict(primary=data,source_paths=['synthetic'],spol=[]),sort_keys=True,separators=(',',':'))+'\n').encode();meta=b.project_timing(cp)
        gp=root/'grid.csv';pd.DataFrame(data).to_csv(gp,index=False,float_format='%.12g')
        real=pd.read_csv;calls=[]
        def guarded(p,*args,**kwargs):
            if Path(p)==gp:
                b.need(kwargs.get('usecols')==b.COLS,'DRY_USECOLS_GUARD');calls.append(True)
            return real(p,*args,**kwargs)
        with patch.object(pd,'read_csv',side_effect=guarded):grid=b.read_grid(gp,{sub},44)
        b.need(calls==[True],'DRY_USECOLS_CALL_COUNT');sessions=b.exact_sessions(grid,meta);b.need(sessions[sub,'A'][0]==origin and grid.t_start_utc_ms.iloc[0]!=origin,'DRY_EXACT_CLOCK')
        # A deny-first audit on the synthetic raw directory, separate from the production audit.
        log=root/'audit.txt';guard=b.Audit(raw,allowed,log,named_root=False);sys.addaudithook(guard.hook)
        try:
            with paths[0].open('rb'):pass
        except b.Stop:pass
        else:raise AssertionError('DRY_PREOPEN_NOT_BLOCKED')
        guard.enabled=True;seen=set();rows=b.process_subject(sub,maps[sub],grid,sessions,signals,adapter,prep,decode,seen);guard.enabled=False
        b.need(guard.seen==allowed and len(seen)==4,'DRY_RAW_ACCOUNTING')
        guard.enabled=True
        try:
            with paths[0].open('rb'):pass
        except b.Stop:pass
        else:raise AssertionError('DRY_REPEAT_NOT_BLOCKED')
        finally:guard.enabled=False
        m,na,passed=b.counts(grid,rows);b.need(m=={'e4':44,'galaxy':44} and na['e4']==0 and na['galaxy']>0,'DRY_COUNTS')
        b.need(np.isnan(rows[sub,'galaxy','A',14]).all(),'DRY_GAP_NOT_MISSING')
        b.need(np.isfinite(rows[sub,'galaxy','B',0]).all(),'DRY_SESSION_RESET')
        st=root/'stage';st.mkdir();(st/'old').write_text('frozen');entries={'old':b.sha(st/'old')};(st/'SHA256SUMS.txt').write_text(f'{entries["old"]}  old\n');b.need(b.publish(st,entries,grid,rows,log,b1)==3,'DRY_PUBLISH')
        saved=pd.read_csv(st/b.OUT,keep_default_na=False);b.need(list(saved.columns)==b.OUTPUT and len(saved)==88 and (saved.HR_BELIEF==b.NA).sum()==na['galaxy'],'DRY_OUTPUT_SCHEMA')
        try:b.publish(st,entries,grid,rows,log,b1)
        except b.Stop:pass
        else:raise AssertionError('DRY_REPEAT_OUTPUT_NOT_BLOCKED')
        print('SYNTHETIC_DRY_RUN_PASS MATCHED_E4=44 MATCHED_GW5=44 RAW_OPENS=4 UNMATCHED=0',flush=True)
        print('SYNTHETIC_USECOLS_EXACT_CLOCK_GAP_PUBLISH_PASS',flush=True)
