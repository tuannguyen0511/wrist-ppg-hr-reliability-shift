"""Bounded self-tests; DO NOT assert any real-data experiment completion."""
import importlib.util, pathlib, sys, tempfile, unittest, zipfile
SRC=pathlib.Path(__file__).resolve().parents[2]/'src'/'t02_intake'/'t02.py'
spec=importlib.util.spec_from_file_location('t02',SRC);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class TechnicalTests(unittest.TestCase):
 def test_project_contract(self):
  self.assertEqual(mod.PID,'NCHU_5090_A01');self.assertEqual(len(mod.RAW),2)
 def test_epoch_us_ms_ns(self):
  self.assertEqual(mod.parse_epoch('1700000000000','timestamp'),1700000000)
  self.assertEqual(mod.parse_epoch('1700000000000000','timestamp'),1700000000)
  self.assertEqual(mod.parse_epoch('1700000000000000000','timestamp'),1700000000)
  self.assertIsNone(mod.parse_epoch('13400000000','sensorNanos'))
 def test_timestamps(self):
  import numpy as np
  v=mod.stats_from_times(np.array([1.,1.1,1.2,1.6,1.6,1.5]),10)
  self.assertEqual(v['gap_count'],1);self.assertEqual(v['duplicate_timestamps'],1)
  self.assertEqual(v['nonmonotonic_timestamps'],1)
 def test_reject_traversal_and_symlink(self):
  z=zipfile.ZipInfo('../escape.csv')
  with self.assertRaises(RuntimeError):mod.norm_path_member(z)
  z=zipfile.ZipInfo('bad.csv');z.external_attr=(0o120777<<16)
  with self.assertRaises(RuntimeError):mod.norm_path_member(z)
 def test_flatline_two_seconds(self):
  import numpy as np
  r=mod.ecg_stats(np.array([]),np.r_[np.arange(10.),np.ones(25)*3][:,None],10)
  self.assertLess(r['ecg_no_flatline_fraction'],1)
  self.assertEqual(r['ecg_clipping_fraction'],mod.NA)
 def test_classification(self):
  p=pathlib.Path('/tmp/P01/GalaxyWatch/ACC.csv')
  self.assertEqual(mod.classify_file(p),('galaxy','ACC'))
  self.assertIsNone(mod.classify_file(pathlib.Path('/tmp/P01/GalaxyWatch/HR.csv')))
 def test_no_hr_estimation_code_paths(self):
  import ast
  tree=ast.parse(SRC.read_text(encoding='utf-8'))
  funcs={n.name for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
  self.assertFalse(funcs.intersection({'estimate_hr','compute_hr','detect_r_peaks','find_peaks','calc_sqi','compute_error'}))
if __name__=='__main__':unittest.main()
