#!/usr/bin/env python3
"""Synthetic-only X01-HF1 tests; before any derived-data access."""
import pathlib,sys,unittest,tempfile,json
import numpy as np,pandas as pd
HERE=pathlib.Path(__file__).resolve();sys.path.insert(0,str(HERE.parents[2]/'src/x01_hf1'))
from core import canonical,draws,draw_counts,point_ci,sha,require
from identity import Shifted
from x1 import activity_group,DALIA,GA_ST,evaluate
from x5 import nested_fit
from metadata import apply

class Tests(unittest.TestCase):
 def test_boot_id_permutations(self):
  ids=[f'S{i}' for i in range(1,16)]
  a=draws(ids);b=draws(list(reversed(ids)));c=draws(sorted(ids))
  self.assertTrue(np.array_equal(a,b) and np.array_equal(a,c))
 def test_boot_full_numeric_ids(self):
  ids=[f'S{i}' for i in range(1,16)];d=draws(ids)
  self.assertTrue(set(ids)<=set(d.ravel()))
  self.assertEqual(draw_counts(d,ids).shape,(2000,15))
 def test_boot_shuffle_ci(self):
  ids=[f'S{i}' for i in range(1,16)];d=draws(ids)
  vals={s:float(i) for i,s in enumerate(ids)}
  ci=lambda order:point_ci([np.median([vals[x] for x in row]) for row in draws(order)])
  self.assertEqual(ci(ids),ci(sorted(ids)))
 def test_unknown_id_stop(self):
  with self.assertRaisesRegex(RuntimeError,'UNKNOWN_SUBJECT'):
   draw_counts(np.array([['S1','S99']]),['S1','S2'])
 def test_source_activity_map(self):
  z=pd.DataFrame({'activity':np.arange(9,dtype=float)})
  names,grp=activity_group(z,'S')
  self.assertEqual(names.tolist(),[DALIA[i] for i in range(9)])
  self.assertEqual(grp[1],'STATIONARY');self.assertEqual(grp[7],'WALKING')
  self.assertEqual(grp[6],'EXCLUDED')
 def test_lunch_sensitivity_only(self):
  z=pd.DataFrame({'activity':[6,7,5]})
  self.assertEqual(activity_group(z,'S',True)[1].tolist(),['STATIONARY','WALKING','STATIONARY'])
 def test_galaxy_group_unknown_stop(self):
  with self.assertRaisesRegex(RuntimeError,'UNKNOWN_ACTIVITY'):
   activity_group(pd.DataFrame({'activity':['irrelevant']}),'T')
 def test_shift_identity(self):
  z={'0':[True,70.,'OK']}
  z.update({str(x):[True,float(70+x),'OK'] for x in range(-4,5)})
  d=pd.DataFrame({'ecg_shift_results_json':[json.dumps(z)],'HR_ECG_bpm':[70.], 'HR_PPG_welch':[80.], 'HR_CNN':[75.],'device_present':['True']})
  sh=Shifted(d)
  self.assertEqual(sh.error(-2,'WELCH')[0],12.)
 def test_shift_identity_fail(self):
  z={str(x):[True,float(70+x),'OK'] for x in range(-4,5)}
  d=pd.DataFrame({'ecg_shift_results_json':[json.dumps(z)],'HR_ECG_bpm':[71.]})
  with self.assertRaisesRegex(RuntimeError,'JSON0_IDENTITY_FAIL'):Shifted(d)
 def test_shift_missing_flag(self):
  z={str(x):[False,None,'NOT_VALID'] for x in range(-4,5)}
  d=pd.DataFrame({'ecg_shift_results_json':[json.dumps(z)],'HR_ECG_bpm':[np.nan]})
  sh=Shifted(d);self.assertFalse(sh.valid[0][0])
 def test_subject_canonical(self):
  self.assertEqual(sorted(['S10','S2','S1'],key=canonical),['S1','S2','S10'])
 def test_nan_guard(self):
  with self.assertRaisesRegex(RuntimeError,'NONFINITE'):point_ci([np.nan]*2000)
 def test_nested_outer_separation(self):
  # Small synthetic 23 subjects with 2 classes in every subject.
  from sklearn.linear_model import LogisticRegression
  from sklearn.impute import SimpleImputer
  from sklearn.preprocessing import StandardScaler
  subs=np.repeat([f'P{i:02d}' for i in range(2,25)],4)
  rng=np.random.default_rng(2);x=rng.normal(size=(len(subs),10));y=np.tile([0,1,0,1],23)
  def fit(a,b,c):
   im=SimpleImputer().fit(a);ss=StandardScaler().fit(im.transform(a));m=LogisticRegression(C=c,solver='liblinear').fit(ss.transform(im.transform(a)),b);return im,ss,m
  def score(params,xx):
   im,ss,m=params;return m.predict_proba(ss.transform(im.transform(xx)))[:,0]
  k=subs!='P02';model,c,loss=nested_fit(x[k],y[k],subs[k],fit,score,'P02')
  self.assertIn(c,[.01,.1,1.,10.]);self.assertEqual(len(loss),4)
 def test_164_gate_protected_perturbation(self):
  from identity import run_gate,Shifted
  n=30
  keys=[f'P{i:02d}' for i in range(2,5) for j in range(10)]
  sc=np.linspace(.1,.9,n)
  src=[]
  for i in range(n):
   z={str(d):[True,float(75+d),'OK'] for d in range(-4,5)}
   src.append(json.dumps(z))
  data=dict(subject=keys,t_start_utc_ms=np.arange(n)*2000.,ecg_shift_results_json=src,HR_ECG_bpm=[75.]*n,HR_PPG_welch=[80.]*n,HR_CNN=[84.]*n,device_present=['True']*n,score_WELCH_COMBINED=sc,score_CNN_COMBINED=sc)
  a=pd.DataFrame(data);b=a.copy()
  sa=Shifted(a);sb=Shifted(b)
  def rk(scores,subs,indices,valid,missing,fraction):
   ok=np.asarray(valid)&~np.asarray(missing)
   ix=np.lexsort((subs,indices,-scores));ii=ix[ok[ix]]
   sel=np.zeros(len(scores),bool);sel[ii[:int(np.ceil(fraction*len(ii)))]]=True
   return sel,np.sum(sel)/len(ii)
  def wq(errors,subs,q):
   vals=np.asarray(errors,float);return float(np.quantile(vals,q))
  rows=[]
  for de in range(-4,5):
   for dg in range(-4,5):
    for arm in ('WELCH','CNN'):
     if arm=='CNN' and (de,dg)!=(0,0):continue
     for dev,tab,shift,delta in [('T_E4',a,sa,de),('T_GW5',b,sb,dg)]:
      error=shift.error(delta,arm);selected,_=rk(tab['score_'+arm+'_COMBINED'].to_numpy(float),np.asarray(keys),np.arange(n),np.ones(n,bool),np.zeros(n,bool),.8)
      rows.append(dict(scope='ALL',delta_e4_s=de,delta_gw5_s=dg,arm=arm,method='COMBINED',endpoint='E2',quantity=dev,value=wq(error[selected],np.asarray(keys)[selected],.9)))
  with tempfile.TemporaryDirectory() as tmp:
   root=pathlib.Path(tmp);p=root/'outputs/T04_HF6/grid_81.csv';p.parent.mkdir(parents=True);pd.DataFrame(rows).to_csv(p,index=False)
   self.assertLess(run_gate(root,a,b,sa,sb,rk,wq),1e-12)
   wrong=pd.DataFrame(rows);wrong.loc[0,'value']+=.01;wrong.to_csv(p,index=False)
   with self.assertRaisesRegex(RuntimeError,'IDENTITY_GATE_FAIL'):run_gate(root,a,b,sa,sb,rk,wq)
 def test_L1_inventory_mapping_count(self):
  d=pd.DataFrame({'activity':[0,1,1,5,7,6,8]})
  _,g=activity_group(d,'S')
  self.assertEqual(int((g=='STATIONARY').sum()),4)
  self.assertEqual(int((g=='WALKING').sum()),1)
  self.assertEqual(int((g=='EXCLUDED').sum()),2)
 def test_no_raw_source_in_main(self):
  source=(HERE.parents[2]/'src/x01_hf1/main.py').read_text()
  self.assertNotIn("'Shared_Data/",source)
 def test_e3_patches_only_new_files(self):
  self.assertIn('SUPERSESSION_LEDGER_X01.csv',(HERE.parents[2]/'src/x01_hf1/main.py').read_text())

if __name__=='__main__':
 result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
 if not result.wasSuccessful():sys.exit(1)
 print('X01_HF1_SYNTHETIC_TEST_PASS count='+str(result.testsRun),flush=True)
