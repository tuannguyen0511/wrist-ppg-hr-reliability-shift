import csv, importlib.util, math, pathlib, tempfile, unittest, sys
import numpy as np

SRC=pathlib.Path(__file__).resolve().parents[2]/'src'/'t02_hf3'/'hf3.py'
spec=importlib.util.spec_from_file_location('hf3_under_test',SRC)
hf3=importlib.util.module_from_spec(spec);spec.loader.exec_module(hf3)

class TestHF3(unittest.TestCase):
 def test_clock_conventions(self):
  x=1710811941683.0
  self.assertEqual(hf3.utc_ms(x,'event'),x)
  self.assertEqual(hf3.utc_ms(x,'galaxy'),x)
  self.assertEqual(hf3.utc_ms(x*1000,'e4'),x)
  self.assertEqual(hf3.utc_ms(x+32_400_000,'polar'),x)
  self.assertNotEqual(hf3.utc_ms(x,'galaxy'),hf3.utc_ms(x,'polar'))
 def test_units_to_g(self):
  for dev,val in [('e4',64.),('galaxy',9.80665),('polar',1000.)]:
   self.assertAlmostEqual(hf3.acc_g(np.array([[val,0.,0.]]),dev)[0,0],1.,places=10)
 def test_gap_exclusion(self):
  t=np.array([0.,40.,80.,300.,340.]);r=hf3.inferred_segments(t,25)
  self.assertEqual(len(r),2)
  self.assertAlmostEqual(hf3.overlap_len(r,0,400),200.)
  d=hf3.summarize_clock(t,25)
  self.assertEqual(d['gap_count'],1)
  self.assertAlmostEqual(d['gap_total_s'],0.18)
 def test_polar_1000_rows(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=pathlib.Path(tmp)/'ECG.csv'
   with p.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['phoneTimestamp','sensorTimestamp','ecg'])
    for i in range(1100):w.writerow([1710811941683.+32_400_000+i*1000/130,1_000_000_000_000+i*1e9/130, float(i%3)])
   s=hf3.parse_stream(p,'polar','ECG','P02')
   self.assertEqual(s['n'],1100)
   self.assertAlmostEqual(s['t'][0],1710811941683.)
   f=hf3.sensor_fit(s,'P02','ECG')
   self.assertNotIn('NOT_AVAILABLE',str(f['slope_minus_1_ppm']))
 def test_prohibited_file_access(self):
  with self.assertRaises(RuntimeError):hf3.track_file('/fake/P02/PolarH10/HR.csv')
  with self.assertRaises(RuntimeError):hf3.track_file('/fake/P02/E4/IBI.csv')
 def test_event_labels_preserved(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=pathlib.Path(tmp)/'Event.csv'
   with p.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['timestamp','session','status']);w.writerows([[1000,'keyboard-typing','ENTER'],[6000,'keyboard-typing','EXIT'],[7000,'rest-2','ENTER'],[9000,'rest-2','EXIT']])
   ev,status=hf3.get_event(p)
   self.assertEqual([e['label'] for e in ev],['keyboard-typing','rest-2'])
   self.assertEqual(ev[0]['end']-ev[0]['start'],5000)
 def test_acc_correlation_sign(self):
  rng=np.random.default_rng(19);a=rng.normal(size=700);b=np.r_[np.zeros(25),a[:-25]]
  lag,peak,ratio=hf3.norm_xcorr(a,b)
  self.assertAlmostEqual(lag,1.0,delta=0.08)
  self.assertGreater(peak,0.9)
  self.assertGreater(ratio,1.2)
 def test_gap_does_not_bridge_in_correlation(self):
  a=np.sin(np.arange(1000)/10);b=a.copy();a[450:650]=np.nan;b[450:650]=np.nan
  result=hf3.norm_xcorr(a,b)
  self.assertIsNone(result)  # longest valid <50% of full Event
 def test_ecg_flat_and_plateau(self):
  fs=100;t=np.arange(500)/fs*1000.;v=np.sin(np.arange(500)/8.)
  v[100:350]=5.0
  fl,clip,fc,cc=hf3.bad_ecg_ranges(t,v,fs)
  self.assertEqual(fc,1);self.assertEqual(cc,1)
  self.assertGreater(hf3.overlap_len(fl,1000,3500),2000.)
 def test_no_ppg_amplitude_use(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=pathlib.Path(tmp)/'PPG.csv'
   with p.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['timestamp','green']);w.writerows([[1000+i*40,'invalid_ppg_value'] for i in range(10)])
   d=hf3.parse_stream(p,'galaxy','PPG','P02')
   self.assertEqual(d['n'],10);self.assertEqual(len(d['values']),0)
 def test_alignment_flag_uses_director_thresholds(self):
  rng=np.random.default_rng(1);a=rng.normal(size=1000);b=np.r_[np.zeros(25),a[:-25]]
  # Offset lag 1.0 s is allowed, ratio condition still required.
  l,p,r=hf3.norm_xcorr(a,b)
  self.assertLessEqual(abs(l),1.0);self.assertGreaterEqual(r,1.2)
 def test_csv_contract(self):
  self.assertEqual(len(hf3.ALLFIELDS),7)
  for name,cols in hf3.ALLFIELDS.items():self.assertTrue(name.endswith('.csv') and len(set(cols))==len(cols))

if __name__=='__main__':unittest.main(verbosity=2)
