#!/usr/bin/env python3
"""Independent single command to rebuild T05 from a packaged frozen release."""
from __future__ import annotations
import json,pathlib,re,shutil,sys,tempfile
# run_all.py lives at reproducibility root; src/t05/generate.py is bundled.
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src/t05'))
from generate import do_generate,required,sha
from validate import verify_ledger
from verify import ANCHORS

def main():
    # File-only validation. Do not require the original NCHU working directory.
    for task,(manifest_hash,count) in ANCHORS.items():
        folder=ROOT/'outputs'/task;mf=folder/'SHA256SUMS.txt'
        required(mf.is_file(),'T05_REPRO_FROZEN_MANIFEST_MISSING:'+task)
        if manifest_hash:required(sha(mf)==manifest_hash,'T05_REPRO_MANIFEST_ANCHOR_FAIL:'+task)
        lines=[x for x in mf.read_text('utf8').splitlines() if x.strip()]
        required(len(lines)==count,'T05_REPRO_MANIFEST_COUNT_INVALID:'+task)
        for line in lines:
            h,rel=line.split(None,1);p=folder/pathlib.PurePosixPath(rel.strip())
            required(p.is_file() and sha(p)==h,'T05_REPRO_FROZEN_HASH_FAIL:'+str(p))
    locks=json.loads((ROOT/'G2_LOCKS.json').read_text('utf8'))
    required(len(locks)==20,'T05_REPRO_G2_ENTRY_COUNT_NOT_20')
    for rel,h in locks.items():
        p=ROOT/pathlib.PurePosixPath(rel)
        required(p.is_file() and sha(p)==h,'T05_REPRO_G2_HASH_FAIL:'+rel)
    required(len((ROOT/'final_cnn_weights_SHA256SUMS.txt').read_text('ascii').splitlines())==7,
             'T05_REPRO_FINAL_WEIGHT_COUNT_NOT_7')
    expected=ROOT/'expected_t05';required(expected.is_dir(),'T05_REPRO_EXPECTED_REFERENCE_MISSING')
    generated=ROOT/'regenerated';generated.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='t05_runall_',dir=generated) as tmp:
        destination=pathlib.Path(tmp)/'T05'
        do_generate(ROOT,destination)
        verify_ledger(ROOT,destination)
        # CSV tables and the ledger MUST match byte for byte, regardless of host.
        candidates=list((expected/'tables').glob('*.csv'))+[expected/'numbers_ledger.csv']
        required(bool(candidates),'T05_REPRO_EXPECTED_CSV_MISSING')
        for orig in candidates:
            rel=orig.relative_to(expected);new=destination/rel
            required(new.is_file() and new.read_bytes()==orig.read_bytes(),
                     'T05_REPRO_TABLE_OR_LEDGER_NOT_BYTE_IDENTICAL:'+str(rel))
        final=generated/'T05'
        if final.exists():
            for f in destination.rglob('*'):
                if f.is_file():
                    old=final/f.relative_to(destination)
                    required(old.is_file() and (old.suffix.lower() not in ('.csv','.md','.png','.pdf') or old.stat().st_size>0),
                             'T05_REPRO_PREVIOUS_PARTIAL_GENERATION')
            shutil.rmtree(final)
        shutil.copytree(destination,final)
    print('T05_REPRO_RUN_ALL_PASS CSV_TABLES_BYTE_IDENTICAL ledger=IDENTICAL figures=REGENERATED',flush=True)
if __name__=='__main__':
    try:main()
    except Exception as ex:
        import traceback;print('T05_REPRO_RUN_ALL_FAIL '+str(ex),flush=True);traceback.print_exc();sys.exit(21)
