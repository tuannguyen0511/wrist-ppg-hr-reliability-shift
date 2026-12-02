#!/usr/bin/env python3
"""Regression: frozen T04 pipeline must win its name collision with T03.

Uses only module source files. Does not import signal data or run inference.
"""
from __future__ import annotations
import argparse,hashlib,json,os,pathlib,sys,tempfile,zipfile
p=argparse.ArgumentParser()
p.add_argument('--root',required=True)
p.add_argument('--package',required=True)
a=p.parse_args()
root=pathlib.Path(a.root).resolve();pkg=pathlib.Path(a.package).resolve()
assert root.name=='NCHU_5090_A01' and root.parent.name=='NCHU_5090_Research', 'PROJECT_CONTEXT_MISMATCH'
sys.path.insert(0,str(pkg/'src/t04_hf6'))
from execute import load_frozen_t04_modules,EXPECTED_T04_CODE,guard_files

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

# Protected G2 code must already be on disk and match the frozen T04 hash.
for rel,expected in EXPECTED_T04_CODE.items():
    assert sha(root/rel)==expected, 'G2_FROZEN_MODULE_CHANGED:'+rel
# Strong audit hook: even a mistaken input read would fail the test.
guard_files()
stats,pipe=load_frozen_t04_modules(root)
assert pathlib.Path(pipe.__file__).resolve()==(root/'src/t04/pipeline.py').resolve()
assert pathlib.Path(stats.__file__).resolve()==(root/'src/t04/statistics.py').resolve()
assert sys.path.index(str((root/'src/t04').resolve())) < sys.path.index(str((root/'src/t03').resolve()))
# No methods patched by mere import. The runtime bootstrap patch is applied only by execute().
assert pipe.bootstrap_p90 is stats.bootstrap_p90, 'FROZEN_BOOTSTRAP_IMPORT_NOT_ORIGINAL'
assert callable(pipe.grid_statistics) and callable(stats.source_data)
assert pipe.bootstrap_p90.__module__=='statistics'
print('T04_HF6_HF1_REAL_FROZEN_IMPORT_REGRESSION_PASS T04_pipeline_loaded=YES T03_pipeline_loaded=NO',flush=True)
