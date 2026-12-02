#!/usr/bin/env python3
"""NCHU_5090_A01-T04-HF6: stat-only, immutable source E2 bootstrap correction.

Never reads any GalaxyPPG raw signals or HR/IBI files. No model inference.
The only measured data consumed are previously frozen source OOF outputs and
23 frozen derived T04 subject checkpoints.
"""
from __future__ import annotations
import argparse
import ast
import csv
import datetime as dt
import hashlib
import importlib
import io
import json
import os
import pathlib
import re
import sys
import tempfile
import traceback
import zipfile
import numpy as np
import pandas as pd
from patch import (bootstrap_p90_idmap, check_bootstrap_guard, compare_and_patch_grid,
                   patch_flags, numeric_or_none, sha, csv_encode, KEY)

PID='NCHU_5090_A01'
TASK=PID+'-T04-HF6'
EXPECTED_SOURCES={
    'T03':'27affc9d76332bf17db642ef47f237cda4c1143e32c78ce54e8513c38295a6b1',
    'T03B':'3eeef790f0bc679dc3ec589eae371dffcf8f0cd80ca2f8ac8eb1941515af257c',
    'T04':'de20c458238c9eb0ae271676e9d95f268b3f8484625167fb0c01c65355219094',
}
EXPECTED_T04_CODE={
    'src/t04/pipeline.py':'e9d3b0bf5853e3874dfebbe62b15c5a1b2a174cd5a31f89ba6c6f84b60c48ba5',
    'src/t04/statistics.py':'4fc1cc8ed019b5b596fcc50918639343e887b267bcaf4a952767f58b95a55eb7',
    'src/t04/signals.py':'b8c2735f26366e074e4353220ec48883914ea2fd31b46f98e3ff4c995ac4b31e',
    'src/t04/locked.py':'4642e55a19e03ca4ff277e7c98a47b4cb769bdeb8097228d46d847cdb9f95fe3',
}
FILES=('grid_81.csv','secondary_steady_grid_81.csv','secondary_decision_flags.csv','endpoints_primary.csv',
       'SUPERSESSION_LEDGER.csv','searchsorted_audit.md')
opened=set()


def guard_files():
    def observer(event,args):
        if event!='open' or not args:return
        try:path=os.fsdecode(args[0]).replace('\\','/')
        except (TypeError,ValueError):return
        folded=path.casefold()
        # Stronger than the original T04 guard: NO GalaxyPPG-extracted content at all.
        if 'galaxyppg_zenodo14635823' in folded or folded.endswith('/hr.csv') or folded.endswith('/ibi.csv'):
            raise RuntimeError('HF6_PROHIBITED_SIGNAL_FILE_OPEN:'+path)
        if '/outputs/' in folded or '/reports/' in folded:
            opened.add(path)
    sys.addaudithook(observer)


def required(condition,why):
    if not condition:raise RuntimeError(why)


def write_once(path,data):
    path=pathlib.Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        required(path.is_file() and sha(path)==hashlib.sha256(data).hexdigest(),
                 'HF6_OUTPUT_CONFLICT_NO_OVERWRITE:'+str(path))
        return False
    tmp=path.with_name(path.name+'.hf6tmp')
    required(not tmp.exists(),'HF6_STALE_TMP:'+str(tmp))
    with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    return True


def verify_manifest(folder,expected_manifest_hash):
    name=folder.name
    mf=folder/'SHA256SUMS.txt'
    required(mf.is_file() and (expected_manifest_hash is None or sha(mf)==expected_manifest_hash),
             'HF6_FROZEN_MANIFEST_SHA_MISMATCH:'+name)
    n=0
    seen=set()
    for ln in mf.read_text('utf8').splitlines():
        m=re.fullmatch(r'([a-f0-9]{64})\s+(.+)',ln.strip())
        required(m is not None,'HF6_MANIFEST_LINE_INVALID:'+name)
        h,rel=m.groups();rp=pathlib.PurePosixPath(rel)
        required(not rp.is_absolute() and '..' not in rp.parts,'HF6_UNSAFE_MANIFEST_PATH')
        required(rel not in seen,'HF6_DUPLICATE_MANIFEST_FILE:'+rel)
        seen.add(rel)
        p=folder.joinpath(*rp.parts)
        required(p.is_file() and not p.is_symlink() and sha(p)==h,'HF6_FROZEN_HASH_MISMATCH:'+str(p))
        n+=1
    if name=='T03':required(n==10,'HF6_T03_FILE_COUNT_NOT_10')
    elif name=='T03B':required(n==28,'HF6_T03B_FILE_COUNT_NOT_28')
    elif name=='T04':required(n==14,'HF6_T04_FILE_COUNT_NOT_14')
    elif name=='T04_HF6':required(n==6,'HF6_RESULT_FILE_COUNT_NOT_6')
    print(f'T04_HF6_FROZEN_SHA256_PASS {name} {n}/{n}',flush=True)
    return n


def verify_checkpoints(root,locks):
    cfg=(root/'outputs/T04/config_t04.yaml').read_text('utf8')
    def scalar(k):
        m=re.search(r'^'+re.escape(k)+r':\s*(\S+)\s*$',cfg,re.M)
        required(m is not None,'HF6_CONFIG_FIELD_MISSING:'+k)
        return m.group(1)
    required(scalar('project_id')==PID and scalar('task_id')==PID+'-T04','HF6_T04_CONFIG_CONTEXT_MISMATCH')
    required(scalar('bootstrap_seed')=='20261120' and scalar('bootstrap_resamples')=='2000','HF6_BOOTSTRAP_CONFIG_MISMATCH')
    channel=scalar('gw5_ppg_column')
    pol=int(scalar('gw5_polarity_primary'))
    required(channel in ('ppg','green') and pol in (-1,1),'HF6_POLARITY_METADATA_INVALID')
    g2id=hashlib.sha256(json.dumps(locks,sort_keys=True).encode()).hexdigest()
    registry_hash=sha(root/'outputs/T02_HF3/derived_timeline.csv')
    pipeline_hash=sha(root/'src/t04/pipeline.py')
    results=[]
    cp_root=root/'outputs/T04/checkpoints'
    expected={f'P{i:02}' for i in range(2,25)}
    found={p.stem for p in cp_root.glob('P*.json') if not p.name.endswith('.manifest.json')}
    required(found==expected,'HF6_CHECKPOINT_SUBJECT_SET_MISMATCH')
    for sub in sorted(expected):
        p=cp_root/(sub+'.json');mp=cp_root/(sub+'.json.manifest.json')
        required(p.is_file() and mp.is_file() and not p.is_symlink() and not mp.is_symlink(),
                 'HF6_CHECKPOINT_PAIR_MISSING:'+sub)
        manifest=json.loads(mp.read_text('utf8'))
        metadata=dict(project=PID,task=PID+'-T04',subject=sub,g2_lock=g2id,script_sha256=pipeline_hash,
                      polarity=[channel,pol],t02_registry_sha256=registry_hash)
        required(manifest.get('metadata')==metadata,'HF6_CHECKPOINT_METADATA_MISMATCH:'+sub)
        actual=sha(p)
        required(manifest.get('sha256')==actual,'HF6_CHECKPOINT_SHA_MISMATCH:'+sub)
        results.append(dict(subject=sub,sha256=actual,manifest_sha256=sha(mp)))
    print('T04_HF6_CHECKPOINTS_VERIFIED 23/23',flush=True)
    return results


def audit_searchsorted(root):
    expected={
        ('src/t04/statistics.py',22):('FIX','numeric-order S1..S15 did not satisfy searchsorted subject lookup; use explicit ID->original draw-index dict in HF6'),
        ('src/t04/signals.py',142):('PASS','grid is arithmetically increasing in UTC; lookup targets ordered time positions, not subjects'),
        ('src/t04/signals.py',192):('PASS','ECG peaks are explicitly sorted in extract_ecg; search by UTC time, not subjects'),
        ('src/t04/locked.py',176):('PASS','search cumulative weighted CDF generated on sorted errors, not subject IDs'),
    }
    report=['# HF6 static order-dependent lookup audit','','Frozen `src/t04/` modules were inspected by AST. No module was edited.','','| File:line | Operation | Verdict | Reason |','|---|---|---|---|']
    seen={}
    expected_counts={('src/t04/statistics.py',22):1,('src/t04/signals.py',142):2,
                     ('src/t04/signals.py',192):2,('src/t04/locked.py',176):1}
    for rel in EXPECTED_T04_CODE:
        code=(root/rel).read_text('utf8')
        tree=ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='searchsorted':
                key=(rel,node.lineno)
                required(key in expected,'HF6_UNAUDITED_SEARCHSORTED:'+str(key))
                verdict,reason=expected[key]
                snippet=ast.get_source_segment(code,node) or 'np.searchsorted(...)'
                snippet=snippet.replace('|','\\|').replace('\n',' ')
                report.append(f'| `{rel}:{node.lineno}` | `{snippet}` | {verdict} | {reason} |')
                seen[key]=seen.get(key,0)+1
    required(seen==expected_counts,'HF6_SEARCHSORTED_AUDIT_MISSING_OR_EXTRA_SITE')
    report+=['','Other order-dependent subject or sample operations:',
             '- `statistics.py:24`: `np.argsort(v, kind="stable")` sorts errors and applies the identical permutation to mapped subject indices; **PASS**.',
             '- `statistics.py:57`: numeric source IDs `S1..S15` define the unchanged draw-index order; **PASS**, no reordering.',
             '- `pipeline.py:335`: `PAIR_SUBS=P02..P24`, Galaxy draws are indexed in this fixed numerical order; **PASS**, no change.',
             '- `locked.py:168`: `sorted(np.unique(sub))` creates an internal, consistent local ID/weight mapping for a weighted point quantile; **PASS**, no cross-array draw-index lookup.',
             '- `signals.py:186`: ECG peaks sorted in UTC before the time lookup; **PASS**.',
             '- No other `np.searchsorted` calls exist in frozen `src/t04/` modules at the verified SHA-256 versions.',
             '- HF6 replaces only the subject-index lookup in `bootstrap_p90` at runtime for derived calculations.',
             '']
    print('T04_HF6_SEARCHSORTED_AUDIT_PASS call_sites=6 lines=4 FIX=1',flush=True)
    return '\n'.join(report)


def exact_original_csv(root,name):
    return pd.read_csv(root/'outputs/T04'/name,dtype=str,keep_default_na=False)


def subject_rows(root):
    primary=[];spol=[]
    for i in range(2,25):
        p=root/'outputs/T04/checkpoints'/f'P{i:02}.json'
        content=json.loads(p.read_text('utf8'))
        required('primary' in content and 'spol' in content,'HF6_CHECKPOINT_CONTENT_SCHEMA_MISSING')
        primary.extend(content['primary']);spol.extend(content['spol'])
    required(len(primary)==71318 and len(spol)==35659,'HF6_CHECKPOINT_ROWS_MISMATCH')
    print('T04_HF6_DERIVED_CHECKPOINT_ROWS_PASS primary=71318 spol=35659',flush=True)
    return primary,spol


def flags_steady(grid,check_flags):
    rows=[]
    for arm in ('WELCH','CNN'):
        for method in ('NONE','ACC','PPG_SQI','COMBINED','MOSCATO_ADAPT'):
            for endpoint,thr in [('E1',10.),('E2',2.)]:
                for quantity in ('delta_cohort','delta_device'):
                    q=grid[(grid.arm==arm)&(grid.method==method)&(grid.endpoint==endpoint)&(grid.quantity==quantity)]
                    if len(q)!=81:raise RuntimeError('HF6_STEADY_FLAG_ROWCOUNT_MISMATCH')
                    estimate=pd.to_numeric(q.value,errors='coerce').to_numpy(float)
                    low=pd.to_numeric(q.ci_low,errors='coerce').to_numpy(float)
                    high=pd.to_numeric(q.ci_high,errors='coerce').to_numpy(float)
                    rows.append((arm,method,endpoint,quantity,check_flags(estimate,low,high,thr)))
    return rows


def load_frozen_t04_modules(root):
    """Resolve frozen T04 modules before T03's identically named pipeline.

    This changes import precedence only, never the frozen modules or data.
    """
    root=pathlib.Path(root)
    # T03 algorithms must remain available to frozen T04 at runtime.
    t03=str((root/'src/t03').resolve())
    t04=str((root/'src/t04').resolve())
    # sys.path.insert(0, ...) prepends: T04 MUST be inserted after T03.
    for path in (t03,t04):
        while path in sys.path:sys.path.remove(path)
        sys.path.insert(0,path)
    import statistics as old_stats
    import pipeline as old_pipeline
    required(pathlib.Path(old_stats.__file__).resolve()==(root/'src/t04/statistics.py').resolve(),
             'HF6_FROZEN_STATS_MODULE_NOT_LOADED')
    required(pathlib.Path(old_pipeline.__file__).resolve()==(root/'src/t04/pipeline.py').resolve(),
             'HF6_FROZEN_PIPELINE_MODULE_NOT_LOADED')
    print('T04_HF6_HF1_FROZEN_MODULE_IMPORT_PASS statistics=T04 pipeline=T04 t03_algorithms_available=YES',flush=True)
    return old_stats,old_pipeline


def execute(root):
    import locked as lk
    old_stats,old_pipeline=load_frozen_t04_modules(root)
    # The only behavior modified in memory. Original src/t04/ remains byte-for-byte locked.
    old_stats.bootstrap_p90=bootstrap_p90_idmap
    old_pipeline.bootstrap_p90=bootstrap_p90_idmap
    original_summary=old_stats.summary_point
    def guarded_summary(*args,**kwargs):
        value=original_summary(*args,**kwargs)
        check_bootstrap_guard(value['E2'],value['E2_boot'],'T04_TARGET_GRID')
        return value
    old_pipeline.summary_point=guarded_summary

    print('T04_HF6_DERIVED_STATS_ONLY_START',flush=True)
    # T03B source loader verifies its own OOF checkpoint payload SHA-256.
    source=old_stats.source_data(root)
    print('T04_HF6_FROZEN_OOF_LOADED subjects=15 windows=64697',flush=True)
    # Guard finite source E2 points across ALL and STEADY using original generator/draw IDs.
    source_seed=np.random.SeedSequence(20261120).spawn(2)[1]
    source_draws=np.random.default_rng(source_seed).integers(0,15,size=(2000,15),dtype=np.int16)
    for scope in ('ALL','STEADY'):
        for arm in ('WELCH','CNN'):
            s=source[arm]
            for method in lk.METHODS:
                valid=s['valid'] & (s['steady'] if scope=='STEADY' else np.ones(len(s['valid']),bool))
                selected,_=lk.rank_keep(s['scores'][method],s['subject'],s['indices'],valid,s['missing'],.8)
                draws=bootstrap_p90_idmap(s['error'],s['subject'],selected,s['ids'],source_draws)
                estimate=old_stats.get_locked_source_point(source,arm,method,'E2',scope)
                check_bootstrap_guard(estimate,draws,'SOURCE:'+scope+':'+arm+':'+method)
    print('T04_HF6_SOURCE_E2_BOOTSTRAP_FINITE_GUARD_PASS 20/20',flush=True)

    main,spol=subject_rows(root)
    left,right=old_pipeline.table_paired(main)
    # Load locked JSON parameters for tau lookups only. Do not invoke model inference.
    models=old_pipeline.models_from_frozen(root)
    newout=root/'outputs/T04_HF6'
    newout.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.stat_compute_',dir=newout) as calcdir:
        calc=pathlib.Path(calcdir)
        # grid_statistics performs only derived statistics on frozen per-window checkpoint arrays.
        grid,_,_,_=old_pipeline.grid_statistics(left,right,spol,source,models,calc,scope='ALL')
        steady_l=left[left.steady].reset_index(drop=True)
        steady_r=right[right.steady].reset_index(drop=True)
        steady,_,_,_=old_pipeline.grid_statistics(steady_l,steady_r,spol,source,models,calc,scope='STEADY')
        print('T04_HF6_GRID_RECOMPUTED ALL=81 STEADY=81',flush=True)
    ledger=[];corrected={}
    for name,generated in [('grid_81.csv',grid),('secondary_steady_grid_81.csv',steady)]:
        original=exact_original_csv(root,name)
        transformed,items=compare_and_patch_grid(original,generated,name,sha(root/'outputs/T04'/name))
        corrected[name]=transformed;ledger.extend(items)
        print(f'T04_HF6_IDENTITY_PASS {name} rows={len(transformed)} ledger_cells={len(items)}',flush=True)
    origflags=exact_original_csv(root,'secondary_decision_flags.csv')
    f,fl=patch_flags(origflags,corrected['grid_81.csv'],old_stats.check_flags,
                    sha(root/'outputs/T04/secondary_decision_flags.csv'))
    corrected['secondary_decision_flags.csv']=f;ledger.extend(fl)
    base=exact_original_csv(root,'endpoints_primary.csv')
    zero=corrected['grid_81.csv']
    zero=zero[(zero.delta_e4_s=='0')&(zero.delta_gw5_s=='0')&(zero.arm=='WELCH')&(zero.method=='COMBINED')]
    required(len(zero)==12 and len(base)==12,'HF6_PRIMARY_ZERO_GRID_ROWS_INVALID')
    for col in base.columns:
        if col not in zero.columns:raise RuntimeError('HF6_PRIMARY_SCHEMA_MISMATCH:'+col)
    for col in KEY:
        if not base[col].astype(str).equals(zero[col].astype(str).reset_index(drop=True)):
            raise RuntimeError('HF6_PRIMARY_GRID_IDENTITY_FAIL:'+col)
    pri=base.copy(deep=True)
    for i in range(len(pri)):
        for field in ('ci_low','ci_high'):
            newval=str(zero.iloc[i][field]);oldval=str(pri.iloc[i][field])
            allowed=(pri.loc[i,'endpoint']=='E2' and pri.loc[i,'quantity'] in ('S','delta_cohort','delta_total'))
            if allowed:
                pri.at[i,field]=newval
                if newval!=oldval:
                    ledger.append(dict(file='endpoints_primary.csv',field=field,
                                       row_key='|'.join(str(pri.loc[i,k]) for k in KEY),
                                       old_value_or_label=oldval,new_value=newval,
                                       original_sha256=sha(root/'outputs/T04/endpoints_primary.csv')))
            elif newval!=oldval:
                raise RuntimeError('HF6_PRIMARY_PROTECTED_CI_CHANGED:'+str(i))
        for col in pri.columns:
            if col not in ('ci_low','ci_high') and str(pri.loc[i,col])!=str(zero.iloc[i][col]):
                raise RuntimeError('HF6_PRIMARY_PROTECTED_COLUMN_CHANGED:'+col)
    corrected['endpoints_primary.csv']=pri
    print('T04_HF6_SECONDARY_FLAGS_PASS rows='+str(len(f)),flush=True)

    # Output only after all identity checks pass. Original T04 never touched.
    summary_ledger=pd.DataFrame(ledger,columns=['file','field','row_key','old_value_or_label','new_value','original_sha256'])
    corrected['SUPERSESSION_LEDGER.csv']=summary_ledger
    for name,df in corrected.items():
        write_once(newout/name,csv_encode(df))
    audit= audit_searchsorted(root)
    write_once(newout/'searchsorted_audit.md',audit.encode('utf8'))
    # Re-verify originals after derived write to detect unintended source changes.
    verify_manifest(root/'outputs/T04',EXPECTED_SOURCES['T04'])
    for rel,h in EXPECTED_T04_CODE.items():
        required(sha(root/rel)==h,'HF6_POSTRUN_FROZEN_CODE_CHANGED:'+rel)
    print('T04_HF6_ORIGINAL_T04_UNCHANGED_PASS 14/14',flush=True)

    all_flags=flags_steady(corrected['secondary_steady_grid_81.csv'],old_stats.check_flags)
    w=pri[(pri.arm=='WELCH')&(pri.method=='COMBINED')&(pri.endpoint=='E2')]
    required(len(w)==6,'HF6_PRIMARY_E2_SIX_QUANTITIES_REQUIRED')
    def metric(q):
        t=w[w.quantity==q].iloc[0]
        return f"{t['value']} bpm [{t['ci_low']}, {t['ci_high']}]"
    wflags=f[(f.arm=='WELCH')&(f.method=='COMBINED')]
    report=[f'# EXECUTOR REPORT | {TASK}','',f'- PROJECT_ID: {PID}',f'- TASK_ID: {TASK}',
            '- GATE: G3 HOLD; G2 LOCKED, NOT REOPENED',
            '- TECHNICAL_STATUS: CORRECTED_DERIVED_CI_FOR_DIRECTOR_REVIEW',
            '- G2_MANIFEST: 20/20 PASS','- FROZEN T03/T03B/T04: 10/28/14 SHA-256 PASS',
            '- T04_CHECKPOINTS: 23/23 metadata + payload SHA-256 PASS',
            '- SOURCE_FILES_OPENED: GalaxyPPG=0, HR/IBI=0',
            '- SCIENTIFIC_MODELS_OR_THRESHOLDS_CHANGED: NO',
            '- BOOTSTRAP: 2,000 resamples, seed 20261120, original numeric ID and draw indices preserved',
            '- ORIGINAL_T04_OUTPUTS_OVERWRITTEN: NO',
            f'- E2_SOURCE_S_0_0: {metric("S")}',
            f'- E2_DELTA_COHORT_0_0: {metric("delta_cohort")}',
            f'- E2_DELTA_TOTAL_0_0: {metric("delta_total")}',
            '- UPDATED_C5_FLAGS: WELCH COMBINED E2 rows listed below',
            '', '## All-81 C5 flags for WELCH COMBINED E2', '',
            '| Quantity | CI excludes zero across 81 | Practical threshold across 81 |',
            '|---|---|---|']
    for _,r in wflags[wflags.endpoint=='E2'].iterrows():
        report.append(f"| {r['quantity']} | {r['ci_excludes_zero_all_81']} | {r['practical_threshold_all_81']} |")
    report += ['', '## STEADY E2 flags (supplemental, same fixed criteria)', '',
               '| Quantity | CI excludes zero across 81 | Practical threshold across 81 |',
               '|---|---|---|']
    for arm,method,endpt,qty,flags in all_flags:
        if arm=='WELCH' and method=='COMBINED' and endpt=='E2':report.append(f'| {qty} | {flags[0]} | {flags[1]} |')
    report += ['', '## Scope and methods', '',
               '- The HF6 correction uses an explicit ID→index dict based on the original numeric-order `S1..S15` list. It does not sort or remap the bootstrap draw matrix.',
               '- Original error sorting and subject-weighted P90/CIs remain unchanged.',
               '- ALL and STEADY (81 timing points each) were recomputed from frozen DaLiA OOF and already computed T04 subject checkpoints only.',
               '- Identity checked for every point estimate, E1 estimate/CI, target E2 CI and delta_device CI at absolute tolerance 1e-9; non-affected fields copied from original T04 files.',
               '- All file:field-level changes, their original values and original file SHA-256 are recorded in `SUPERSESSION_LEDGER.csv`.',
               '- Frozen `src/t04/` was audited for `searchsorted` and order-dependent ID access; see `searchsorted_audit.md`.',
               '- No ECG/PPG/ACC waveform was read, and no CNN/Welch/model inference, tuning, fitting, subject exclusion, or timestamp change was performed.',
               '- Timing remains `TIMING_SUBSECOND_NOT_VERIFIED`; this technical report does not interpret G3 scientific conclusions.',
               '', '## Outputs (absolute Windows paths)', '',
               f'- DERIVED_FOLDER: `{newout}`',
               f'- ORIGINAL_T04_FOLDER (FROZEN): `{root/"outputs/T04"}`',
               f'- REPORT: `{root/"reports/NCHU_5090_A01-T04-HF6_REPORT.md"}`',
               '', '## DIRECTOR HANDOFF | G3 HOLD', '',
               f'PROJECT_ID={PID}',f'TASK_ID={TASK}',
               'Derived-only HF6 source bootstrap ID mapping fix complete. Inspect corrected source/cohort/total E2 CIs across ALL and STEADY, updated C5 flags, and the complete supersession ledger.',
               'Original T04 output and the 23 subject checkpoints remain immutable. No new GalaxyPPG signal reading or model inference.',
               'Director must decide G3 under frozen plan v3. Executor does not authorize scientific claims.','']
    report_path=root/'reports/NCHU_5090_A01-T04-HF6_REPORT.md'
    write_once(report_path,'\n'.join(report).encode('utf8'))
    source_hashes=[(name,sha(newout/name)) for name in FILES]
    manifest=''.join(f'{h}  {name}\n' for name,h in source_hashes)
    write_once(newout/'SHA256SUMS.txt',manifest.encode('ascii'))
    print('T04_HF6_OUTPUT_SHA256_PASS files=6',flush=True)
    return newout,report_path,summary_ledger


def bundle(root,out,report,patch_record):
    archive=pathlib.Path.home()/'Downloads/NCHU_5090_A01_T04_HF6_REVIEW_BUNDLE.zip'
    archive.parent.mkdir(parents=True,exist_ok=True)
    items={}
    for name in FILES+('SHA256SUMS.txt',):items['outputs/T04_HF6/'+name]=out/name
    items['reports/'+report.name]=report
    items['configs/T04_HF6_PATCH_RECORD.json']=patch_record
    items['outputs/T04_HF6/FILE_OPEN_AUDIT.txt']=out/'FILE_OPEN_AUDIT.txt'
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            actual={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
        required(actual=={n:sha(p) for n,p in items.items()},'HF6_REVIEW_BUNDLE_CONFLICT')
    else:
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for name,path in sorted(items.items()):z.write(path,arcname=name)
    print('T04_HF6_REVIEW_BUNDLE_PASS '+str(archive)+' SHA256='+sha(archive)+' BYTES='+str(archive.stat().st_size),flush=True)
    return archive


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--patch-record',required=True)
    parser.add_argument('--module-hashes',required=True)
    parser.add_argument('--mode',choices=['verify','execute'],default='execute')
    opt=parser.parse_args()
    root=pathlib.Path(opt.root).resolve()
    required(root.name==PID and root.parent.name=='NCHU_5090_Research','PROJECT_CONTEXT_MISMATCH: BLOCKED')
    guard_files()
    for rel,h in EXPECTED_T04_CODE.items():
        required(sha(root/rel)==h,'HF6_FROZEN_T04_MODULE_SHA_MISMATCH:'+rel)
    sys.path.insert(0,str(root/'src/t04'))
    import locked as lk
    from locked import g2_verify,verify_modules
    locks=g2_verify(root)
    frozen_hashes=json.loads(pathlib.Path(opt.module_hashes).read_text('utf8'))
    verify_modules(root,frozen_hashes)
    for task,anchor in EXPECTED_SOURCES.items():verify_manifest(root/'outputs'/task,anchor)
    checkpoints=verify_checkpoints(root,locks)
    print('T04_HF6_VERIFY_PASS G2=20/20 T03=10/10 T03B=28/28 T04=14/14 CP=23/23',flush=True)
    audit_searchsorted(root)
    if opt.mode=='verify':
        print('T04_HF6_VERIFY_ONLY_PASS_NO_STATISTICS_OR_SOURCE_SIGNALS',flush=True)
        return 0
    out_manifest=root/'outputs/T04_HF6/SHA256SUMS.txt'
    report_path=root/'reports/NCHU_5090_A01-T04-HF6_REPORT.md'
    if out_manifest.exists() and report_path.exists():
        verify_manifest(root/'outputs/T04_HF6',None)
        print('T04_HF6_ALREADY_COMPLETE_REUSE_VERIFIED',flush=True)
        bundle(root,root/'outputs/T04_HF6',report_path,pathlib.Path(opt.patch_record))
        print('T04_HF6_TASK_PASS EXIT_CODE=0 G3_HOLD_DIRECTOR',flush=True)
        return 0
    if out_manifest.exists() or report_path.exists():
        raise RuntimeError('HF6_PARTIAL_FINAL_ARTIFACT_CONFLICT')
    # The shell executes synthetic tests before this derived-only phase.
    out,report,ledger=execute(root)
    after=verify_checkpoints(root,locks)
    required(after==checkpoints,'HF6_FROZEN_CHECKPOINTS_CHANGED_DURING_STATISTICS')
    print('T04_HF6_CHECKPOINTS_UNCHANGED_POSTRUN 23/23',flush=True)
    audit_text=('PROJECT_ID='+PID+'\nTASK_ID='+TASK+'\nAUDIT_HOOK=ENFORCED_ON_ALL_FILE_OPEN_CALLS\n'
                'GALAXYPPG_RAW_OPEN_COUNT=0\nHR_IBI_OPEN_COUNT=0\nSIGNAL_REPROCESSING=NO\n')
    write_once(out/'FILE_OPEN_AUDIT.txt',audit_text.encode('utf8'))
    bundle(root,out,report,pathlib.Path(opt.patch_record))
    print('T04_HF6_TASK_PASS EXIT_CODE=0 G3_HOLD_DIRECTOR',flush=True)
    print('T04_HF6_LEDGER_CELLS='+str(len(ledger)),flush=True)
    print('DIRECTOR_HANDOFF_REQUIRED=YES',flush=True)
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as ex:
        print('T04_HF6_TASK_FAIL',type(ex).__name__,str(ex),flush=True)
        traceback.print_exc()
        sys.exit(21)
