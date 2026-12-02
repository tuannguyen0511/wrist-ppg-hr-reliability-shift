"""Synthetic-only end-to-end schema -> clocks -> 25Hz signals -> ECG/PPG windows."""
from __future__ import annotations
import importlib.util,os,pathlib,sys,tempfile,unittest
import numpy as np
from scipy import signal
from signals import schema_audit,read_stream,extract_ecg,windows_session

class TestSyntheticSession(unittest.TestCase):
 def test_75_bpm_two_devices_one_session(self):
  import hf4_source
  with tempfile.TemporaryDirectory() as folder:
   root=pathlib.Path(folder);(root/'README.md').write_text('E4 BVP value timestamp µs; ACC x y z. GalaxyWatch PPG green value and timestamp ms, ACC x y z m/s2. Polar ECG value phoneTimestamp in UTC+9.\n',encoding='utf8')
   tbase=1700000000000.
   names={}
   for dev,sig,fs in [('e4','BVP',64),('e4','ACC',32),('galaxy','PPG',25),('galaxy','ACC',25),('polar','ECG',130)]:
    n=75*fs;t=np.arange(n)/fs
    ms=tbase+t*1000.;ts=(ms*1000 if dev=='e4' else ms+32400000 if dev=='polar' else ms)
    if sig in ('BVP','PPG'):
     val=np.sin(2*np.pi*1.25*t)
     csv='timestamp,value\n' if sig=='BVP' else 'timestamp,green\n'
     csv+='\n'.join(f'{t0:.3f},{v:.12g}' for t0,v in zip(ts,val))
    elif sig=='ACC':
     x=np.sin(2*np.pi*.5*t)*.01
     scale=64 if dev=='e4' else 9.80665
     csv='timestamp,x,y,z\n'+'\n'.join(f'{t0:.3f},{v*scale:.9g},0,0' for t0,v in zip(ts,x))
    else:
     v=np.zeros(n)
     for peak in np.arange(1.,74.,.8):v+=np.exp(-((t-peak)/.022)**2)
     csv='phoneTimestamp,value\n'+'\n'.join(f'{t0:.3f},{y:.10g}' for t0,y in zip(ts,v))
    path=root/(dev+'_'+sig+'.csv');path.write_text(csv,encoding='utf8')
    names[dev,sig]=path.name
   cfg,txt=schema_audit(root,names)
   self.assertEqual(cfg['ppg_column'],'green')
   streams={(d,s):read_stream(root/names[d,s],d,s,'green',set()) for d,s in names}
   ecg=extract_ecg(streams['polar','ECG'])
   event=dict(start=tbase+5000.,end=tbase+65000.,index=1,label='walking')
   rows,buffers,_=windows_session('P02',event,streams,ecg,'green',1,None)
   self.assertEqual(len(rows),54)
   self.assertEqual(sum(r['device_present'] for r in rows),54)
   self.assertTrue(all(r['ecg_shifts']['0'][0] for r in rows))
   self.assertTrue(all(abs(r['HR_PPG_welch']-75)<1. for r in rows))
   self.assertTrue(all(r['ecg_shifts']['0'][1] is not None for r in rows))
   self.assertEqual(len(buffers['galaxy']['spectra']),27)

if __name__=='__main__':unittest.main(verbosity=2)
