"""T04 pre-data synthetic acceptance tests. No real GalaxyPPG signal values opened."""
from __future__ import annotations
import io,json,os,pathlib,sys,tempfile,unittest
import numpy as np
from scipy import signal
from locked import (infer,parse_sha_lines,weighted_quantile,rank_keep,require,
                    PLAN_SHA,NA,ck_save,ck_check,sha)
from signals import (schema_audit,extract_ecg,ecg_window,onto_session_grid,read_stream,
                     POLAR_SHIFT_MS)
from statistics import bootstrap_p90,ci

class TestT04(unittest.TestCase):
 def test_g2_manifest_parser_20(self):
  text='\n'.join(f'| `src/t03/foo{i}.py` | `{i:064x}` |' for i in range(1,21))
  m=parse_sha_lines(text)
  self.assertEqual(len(m),20)

 def test_ecg_75_bpm_130(self):
  import algorithms
  fs=130;t=np.arange(0,80,1/fs)
  x=np.zeros(len(t))
  for peak in np.arange(1.,79.,.8):x+=np.exp(-((t-peak)/.022)**2)
  x+=np.random.default_rng(49).normal(0,.0005,len(t))
  pts=algorithms.detect_rpeaks(x,fs=130)
  rr=np.diff(pts)/fs
  self.assertGreater(len(pts),80)
  self.assertAlmostEqual(60/np.mean(rr),75,delta=.5)

 def test_welch_75_bpm_e4_and_gw5(self):
  import algorithms
  for fs in (64,25):
   t=np.arange(fs*16)/fs
   p=np.sin(2*np.pi*1.25*t)
   if fs==64:p=algorithms.resample25(p,64)
   sos=signal.butter(4,[.5,4],fs=25,btype='bandpass',output='sos')
   p=signal.sosfiltfilt(sos,p)
   for k in [0,200]:
    a=np.full((200,3),0.02)
    hr,_=algorithms.ppg_hr_features(p[k:k+200],a)
    self.assertAlmostEqual(hr,75,delta=1)

 def test_clock_polar_exact(self):
  v=1_700_000_000_000.0;self.assertEqual((v-POLAR_SHIFT_MS)-(v-32400000),0.)

 def test_timing_grid_two_second_shift(self):
  times=np.arange(50.,150.,2.)
  f=lambda t:75+0.3*t+np.sin(t/4.)
  ppg=f(times)
  # ECG observed +2s relative to device; ask for ECG at times+delta.
  ecg_obs=lambda t:f(t-2.)
  errs={d:np.mean(np.abs(ppg-ecg_obs(times+d))) for d in range(-4,5)}
  self.assertEqual(min(errs,key=errs.get),2)
  self.assertAlmostEqual(errs[2],0.,delta=1e-12)

 def test_bootstrap_identical_paired_exact_zero(self):
  e=np.array([2.,3.,4.,5.,6.,7.]);subs=np.array(['P02','P02','P03','P03','P04','P04'])
  draws=np.random.default_rng(20261120).integers(0,3,size=(2000,3))
  a=bootstrap_p90(e,subs,np.ones(6,bool),['P02','P03','P04'],draws)
  b=bootstrap_p90(e.copy(),subs.copy(),np.ones(6,bool),['P02','P03','P04'],draws)
  self.assertEqual(ci(b-a),(0.,0.))

 def test_opposite_polarity(self):
  self.assertTrue(np.allclose(-np.array([1.,-1.,2.]),[-1.,1.,-2.]))
  # Both Welch-filtered and unfiltered Moscato input must flip.
  t=np.arange(0,12000,40.,dtype=float)+1700000000000
  v=np.sin(np.arange(len(t))*.125).reshape(-1,1)
  src={'t':t,'v':v,'fs':25}
  for filt in (True,False):
   x,a=onto_session_grid(src,t[0],t[-1],filt,1)
   y,b=onto_session_grid(src,t[0],t[-1],filt,-1)
   np.testing.assert_allclose(a,-b,atol=1e-12,equal_nan=True)


 def test_locked_model_inference_no_fit(self):
  x=np.array([[3.,4.],[np.nan,8.]])
  m=dict(classes=[0,1],coef=[[2.,-1.]],intercept=[0.],features=['a','b'],
       transform=dict(imputation_medians=[7.,8.],scaler_mean=[0.,0.],scaler_scale=[1.,1.],boxcox=False))
  s=infer(m,x)
  self.assertTrue(np.all((s>=0)&(s<=1)))
  self.assertAlmostEqual(s[0],1/(1+np.exp(2)),places=10)

 def test_schema_header_only(self):
  with tempfile.TemporaryDirectory() as folder:
   root=pathlib.Path(folder);(root/'README.md').write_text('GalaxyWatch PPG.csv contains timestamp and green PPG.\nE4 BVP value, timestamp in µs. ACC x,y,z. Polar ECG value, phoneTimestamp.\n',encoding='utf8')
   files={('e4','BVP'):('timestamp,value'),('e4','ACC'):('timestamp,x,y,z'),('galaxy','PPG'):('timestamp,green'),('galaxy','ACC'):('timestamp,x,y,z'),('polar','ECG'):('phoneTimestamp,value')}
   mapping={}
   for (dev,sig),hdr in files.items():
    p=root/(dev+'_'+sig+'.csv');p.write_text(hdr+'\n',encoding='utf8');mapping[dev,sig]=p.name
   s,txt=schema_audit(root,mapping)
   self.assertEqual(s['ppg_column'],'green');self.assertEqual(s['gw5_primary_polarity'],1)

 def test_checkpoint_resume_sha(self):
  with tempfile.TemporaryDirectory() as folder:
   p=pathlib.Path(folder)/'one.json';meta={'g2':'lock20'}
   self.assertTrue(ck_save(p,b'{"one":1}\n',meta))
   self.assertTrue(ck_check(p,meta))
   self.assertFalse(ck_save(p,b'{"one":1}\n',meta))
   with self.assertRaises(RuntimeError):ck_check(p,{'g2':'different'})

 def test_no_fitting_imported(self):
  import inspect
  import locked
  src=inspect.getsource(locked.infer)
  self.assertNotIn('.fit(',src)

if __name__=='__main__':unittest.main(verbosity=2)
