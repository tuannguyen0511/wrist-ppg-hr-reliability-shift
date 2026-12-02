#!/usr/bin/env python3
"""T04 synthetic-only tests; do not open GalaxyPPG signals."""
from __future__ import annotations
import argparse,importlib.util,pathlib,sys,unittest
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--package',required=True)
a=p.parse_args();root=pathlib.Path(a.root);package=pathlib.Path(a.package)
for rel in ['src/t03','src/t03b','src/t02_hf4','src/t04']:
 q=package/rel if rel=='src/t04' else root/rel
 sys.path.insert(0,str(q))
file=root/'src/t02_hf4/hf4.py';spec=importlib.util.spec_from_file_location('hf4_source',file)
mod=importlib.util.module_from_spec(spec);sys.modules['hf4_source']=mod;spec.loader.exec_module(mod)
suite=unittest.defaultTestLoader.discover(str(package/'tests/t04'),pattern='test_*.py')
result=unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful():sys.exit(11)
print('T04_SYNTHETIC_TEST_PASS count='+str(result.testsRun),flush=True)
