import csv,pathlib,sys,tempfile,unittest
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]/'src/x01'))
from stats import subject_draw_ids,subject_boot_median,bootstrap_weighted_p90,weighted_p90,percentile_ci
from inventory import count_file,valid
from x3_x4 import smd,ks_distance
from x5_protocol import nested_loso_ids
from verify import require

class Tests(unittest.TestCase):
 def test_numeric_vs_lex_order_same_ci(self):
  ids=[f'S{i}' for i in range(1,16)]
  draws=subject_draw_ids(ids,20261123,250)
  a={s:float(i) for i,s in enumerate(ids)}
  b={s:a[s] for s in sorted(ids)}
  c={s:a[s] for s in ids[::-1]}
  self.assertEqual(percentile_ci(subject_boot_median(a,draws)),percentile_ci(subject_boot_median(b,draws)))
  self.assertEqual(percentile_ci(subject_boot_median(a,draws)),percentile_ci(subject_boot_median(c,draws)))
 def test_bootstrap_explicit_mapping_s10_s15(self):
  ids=[f'S{i}' for i in range(1,16)]
  errs=np.arange(1.,16.)
  draws=subject_draw_ids(ids,20261123,25)
  out=bootstrap_weighted_p90(errs,ids,draws)
  self.assertTrue(np.isfinite(out).all());self.assertEqual(len(out),25)
  self.assertTrue(np.all((out>=1)&(out<=15)))
 def test_bootstrap_id_shuffling(self):
  ids=[f'S{i}' for i in range(1,16)]
  e=np.arange(15,dtype=float)
  draws=subject_draw_ids(ids,20261123,100)
  a=bootstrap_weighted_p90(e,ids,draws)
  ix=np.argsort(ids)
  b=bootstrap_weighted_p90(e[ix],np.array(ids)[ix],draws)
  np.testing.assert_allclose(a,b,rtol=0,atol=0)
 def test_unknown_id_guard(self):
  ids=np.array([f'S{i}' for i in range(1,16)])
  with self.assertRaisesRegex(RuntimeError,'UNKNOWN_SUBJECT'):
   bootstrap_weighted_p90(np.arange(15,dtype=float),ids,[['S99']*15])
 def test_known_p90(self):
  e=[1,2,3,4,5,6,7,8,9,10]
  self.assertEqual(weighted_p90(e,[f'S{i}' for i in range(1,11)]),9)
 def test_known_bootstrap_p90_mean(self):
  ids=[f'S{i}' for i in range(1,16)]
  draws=subject_draw_ids(ids,20261123,300)
  vals=bootstrap_weighted_p90(np.full(15,7.5),ids,draws)
  self.assertAlmostEqual(np.mean(vals),7.5,places=12)
 def test_valid_boolean(self):
  self.assertTrue(valid('YES'));self.assertTrue(valid('True'))
  self.assertFalse(valid('NO'));self.assertFalse(valid('False'))
  with self.assertRaisesRegex(RuntimeError,'UNRECOGNISED'):valid('MISSING')
 def test_x1_counts(self):
  with tempfile.TemporaryDirectory() as t:
   path=pathlib.Path(t)/'mock.csv'
   path.write_text('activity,ecg_valid,device\nwalk,YES,e4\nwalk,NO,e4\nrest,TRUE,e4\nwalk,YES,galaxy\n')
   rows=count_file(path,'GalaxyPPG','T_E4','e4')
   self.assertEqual([(r['activity_label'],r['all_windows'],r['ecg_valid_windows']) for r in rows],[('rest',1,1),('walk',2,1)])
 def test_x3_smd_equal(self):
  v,n=smd([1,2,3],[1,2,3]);self.assertEqual(v,0);self.assertEqual(n,3)
 def test_x3_ks_equal(self):
  self.assertEqual(ks_distance([0.1,.2,.4],[.4,.2,.1]),0)
 def test_x3_ks_disjoint(self):
  self.assertEqual(ks_distance([1,2,3],[4,5,6]),1)
 def test_x5_no_leakage(self):
  ids=[f'P{i:02}' for i in range(2,25)]
  folds=list(nested_loso_ids(ids));self.assertEqual(len(folds),23)
  for x in folds:
   self.assertEqual(len(x['inner_folds']),22)
   for f in x['inner_folds']:
    self.assertNotIn(x['outer_held_out'],f['train_subjects'])
    self.assertNotIn(f['inner_held_out'],f['train_subjects'])
 def test_x5_subject_order_invariance(self):
  ids=[f'P{i:02}' for i in range(2,25)]
  a=[x['outer_held_out'] for x in nested_loso_ids(ids)]
  b=[x['outer_held_out'] for x in nested_loso_ids(ids[::-1])]
  self.assertEqual(a,b)
 def test_strict_require(self):
  with self.assertRaisesRegex(RuntimeError,'SENTINEL'):require(False,'SENTINEL')
 def test_ci_nonfinite_guard(self):
  with self.assertRaisesRegex(RuntimeError,'NONFINITE'):percentile_ci([1,np.nan])

if __name__=='__main__':unittest.main(verbosity=2)
