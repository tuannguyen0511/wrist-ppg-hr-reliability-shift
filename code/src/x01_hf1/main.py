#!/usr/bin/env python3
"""NCHU_5090_A01 X01-HF1 (E1-E3); only derived inputs; no frozen writes."""
from __future__ import annotations
import os,sys,json,traceback,pathlib,shutil,datetime,csv,zipfile,argparse
import numpy as np,pandas as pd
from core import *
from identity import Shifted,run_gate,frozen_t03_algorithms
from metadata import apply as fix_metadata
from ledger import append as append_ledger
from figures import plot


def frozen_source(root):
 # Import via verifiable path, avoiding the T03/T04 pipeline name collision.
 t04=root/'src/t04';t03=root/'src/t03'
 for p in (t04,t03):require(p.is_dir(),'X01_HF1_MISSING_FROZEN_MODULE_DIR')
 sys.path.insert(0,str(t03));sys.path.insert(0,str(t04))
 mod=external_module(t04/'statistics.py','x01_hf1_frozen_t04_statistics')
 require(pathlib.Path(sys.modules['locked'].__file__).resolve()==(t04/'locked.py').resolve(),'X01_HF1_FROZEN_LOCKED_MODULE_MISMATCH')
 obj=mod.source_data(root)
 require(set(['WELCH','CNN','summary'])<=set(obj),'X01_HF1_OOF_SOURCE_MISSING')
 return obj


def group_x3(root,a,b):
 sys.path.insert(0,str(root/'src/x01'))
 # Original frozen X3 implementation from already-installed X01, not refitted.
 from x3_x4 import x3,valid_pair
 from x1 import activity_group
 ga,group=activity_group(a,'T');gb,group_b=activity_group(b,'T')
 require(np.array_equal(group,group_b),'X01_HF1_X3_GROUP_PAIRED_MISMATCH')
 ft=[];kt=[]
 for grp in ('STATIONARY','WALKING'):
  keep=(group==grp)
  q,ks=x3(a.loc[keep].reset_index(drop=True),b.loc[keep].reset_index(drop=True))
  q.insert(0,'group',grp);ks.insert(0,'group',grp)
  ft.append(q);kt.append(ks)
 print('X01_HF1_X3_PER_GROUP_PASS groups=2 features=10 bootstrap=2000',flush=True)
 return {'X3_feature_shift_per_group.csv':pd.concat(ft,ignore_index=True),'X3_score_ks_per_group.csv':pd.concat(kt,ignore_index=True)}


def verify_numbers(old,stage,table_dict,ledger):
 require(ledger.analysis_class.eq(CLASS).all(),'X01_HF1_LEDGER_CLASS_FAIL')
 # Independent table-cell verification: all finite numeric fields present in this ledger.
 lookup=set((x.output_file,x.row_key,x.column,str(x.value)) for x in ledger.itertuples(index=False))
 verified=0
 for name,df in table_dict.items():
  for i,row in df.iterrows():
   key='|'.join(str(row.get(c,'')) for c in ['subject','sensitivity','scenario','level','device','arm','group','feature','endpoint','quantity','contrast','bin','outer_heldout'] if c in row.index)
   key=key or f'row={i}'
   for col,val in row.items():
    if isinstance(val,(bool,np.bool_)):continue
    try:f=float(val)
    except (TypeError,ValueError):continue
    if not np.isfinite(f):continue
    require((name,key,col,str(val)) in lookup,'X01_HF1_LEDGER_NUMERIC_VALUE_MISSING:'+name+':'+key+':'+col)
    verified+=1
 print('X01_HF1_LEDGER_SOURCE_CHECK_PASS numeric_cells='+str(verified),flush=True)
 return verified


def summary_report(root,stage,prov,gate,tables,files,nfig,original_sha):
 version=prov['decision']
 t={k:len(v) for k,v in tables.items()}
 lines=['# NCHU_5090_A01-X01-HF1 | Executor technical report','',
 '- ANALYSIS_CLASS: EXPLORATORY_POST_G3',
 '- STATUS: TECHNICAL_EXECUTION_COMPLETE_PENDING_INDEPENDENT_QA',
 '- G3_FROZEN_RESULTS_UNCHANGED: YES',
 '- DIRECTOR_DECISION_SHA256: '+version,
 '- ADDENDUM_A_SHA256: '+prov['addendum'],
 '- ORIGINAL_X01_SHA256SUMS_SHA256: '+original_sha,
 '- FROZEN_CHECKS: X01 14/14, T03 10/10, T03B 28/28, T04 14/14, T04_HF6 6/6, G2 20/20, checkpoints 23/23',
 f'- E2_IDENTITY_GATE: 164/164 PASS, max_abs_difference={gate:.15g} bpm',
 '- BOOTSTRAP: 2,000 subject draws, seed 20261123, independent S versus paired E4/GW5',
 '- ORIGINAL_X3_OVERALL_AND_X4_STATS_RECOMPUTED: NO',
 '- FILE_OPEN_RAW_COUNT: 0',
 '', '## Erratum E3: source metadata',
 'Original X01 remains immutable. Row keys, CNN KS source names, X4 n_kept_windows and W01 report correction are provided only in new files.',
 'The supersession ledger records old/new values and original SHA256.',
 '', '## Erratum E2: error columns',
 'Errors derive only from frozen HR_PPG_welch / HR_CNN and ecg_shift_results_json at the device-specific offset.',
 'Every finite HR_ECG_bpm equals JSON shift 0; the frozen HF6 E2 identity was required before X1/X2/X5.',
 '', '## X1 activity mapping',
 'DaLiA integer IDs 0–8: verified against UCI 495 readme.pdf, Section II, p. 2.',
 'UCI source: https://archive.ics.uci.edu/ml/machine-learning-databases/00495/readme.pdf',
 'STATIONARY and WALKING groups use Director erratum E1. EXCLUDED is reported separately.',
 'For source subjects with an absent group, L2 normalises pooled target group weights over the groups observed within that subject; the subject is not excluded.',
 'X1 L0 identity at the frozen value is required at delta=(0,0).',
 'X1 bootstrap uses fixed 2,000 draw subject-ID maps; source and target independent; same target IDs for E4/GW5.',
 '', '## X2',
 'Bad-error label = abs(HR PPG minus ECG) > 5 bpm. The original frozen score is not retrained.',
 'Source T03 y_error_gt5 label counts are checked. Subject-weighted AUROC/AUPRC and 10 equal-width reliability bins are reported.',
 'Calibration slope and intercept regress observed error on logit(1 - frozen good-quality score).',
 '', '## X5',
 'Exploratory L2 logistic on 10 COMBINED features. Inner LOSO C-grid 0.01/0.1/1/10 selected by subject-mean log-loss (T03 convention).',
 'Outer LOSO excludes held-out subject from every inner training and validation fold.',
 'E4-trained models apply without fitting to same held-out subject GW5. The E4 OOF tau is applied unchanged.',
 'Trained models saved locally under outputs/X01_HF1/models only and excluded from the Review Bundle.',
 '', '## Outputs (CSV)', '', '| File | Rows |','|---|---:|']
 for k,v in sorted(t.items()):lines.append(f'| {k} | {v} |')
 lines+=['',f'- PDF/PNG figure pairs: {nfig}',f'- Output manifest files: {files}',
 '- Timing limitation: TIMING_SUBSECOND_NOT_VERIFIED; 81-point ±4 s grid is sensitivity only.',
 '- Interpretation: NONE; exploratory, not confirmatory.',
 '', '## DIRECTOR HANDOFF',
 'X01-HF1 outputs are ready for independent QA. G3 remains APPROVED and unchanged. Director determines any downstream use.','']
 return '\n'.join(lines)


def bundle(root,out,report):
 zpath=root.parents[2]/'Downloads'/'NCHU_5090_A01_X01_HF1_REVIEW_BUNDLE.zip'
 zpath.parent.mkdir(parents=True,exist_ok=True)
 files=[p for p in out.rglob('*') if p.is_file() and 'models' not in p.relative_to(out).parts]
 extra=[report,root/'plan/03_Addendum_A_post_G3.md',root/'reports/NCHU_5090_A01-X01_DIRECTOR_DECISION.md']
 req=['outputs/T03/windows_dalia.csv','outputs/T03B/cnn_oof.csv','outputs/T03B/moscato_oof_scores.csv','outputs/T04/windows_galaxy.csv','outputs/T04/secondary_per_subject_activity.csv','outputs/T04_HF6/grid_81.csv','outputs/T04_HF6/endpoints_primary.csv','outputs/X01/X1_activity_inventory.csv','outputs/X01/X3_feature_shift.csv','outputs/X01/X3_score_ks.csv','outputs/X01/X4_per_subject_delta.csv','outputs/X01/numbers_ledger_X01.csv']
 extra += [root/p for p in req]
 payload=sorted({p.relative_to(root).as_posix():p for p in files+extra}.items())
 for name,p in payload:require(p.is_file(),'X01_HF1_REVIEW_REQUIRED_FILE_MISSING:'+name)
 # Never overwrite a review bundle with different bytes.
 if zpath.exists():
  with zipfile.ZipFile(zpath) as z:
   require(set(z.namelist())=={name for name,_ in payload},'X01_HF1_EXISTING_BUNDLE_FILELIST_CONFLICT')
   for name,p in payload:require(hashlib_sha(z.read(name))==sha(p),'X01_HF1_EXISTING_BUNDLE_CONFLICT:'+name)
 else:
  with zipfile.ZipFile(zpath,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
   for name,p in payload:z.write(p,name)
 with zipfile.ZipFile(zpath) as z:require(z.testzip() is None,'X01_HF1_REVIEW_ZIP_CRC_FAIL')
 print('X01_HF1_REVIEW_BUNDLE_PASS '+str(zpath)+' SHA256='+sha(zpath)+' BYTES='+str(zpath.stat().st_size),flush=True)
 return zpath

def hashlib_sha(blob):
 import hashlib
 return hashlib.sha256(blob).hexdigest()


def run(root):
 root=pathlib.Path(root).resolve()
 prov=preflight(root)
 out=root/'outputs/X01_HF1'
 if out.exists():
  require((out/'SHA256SUMS.txt').is_file(),'X01_HF1_EXISTING_OUTPUT_UNVERIFIED')
  n=len((out/'SHA256SUMS.txt').read_text('ascii').splitlines());verify_manifest(out,out/'SHA256SUMS.txt',n)
  report=root/'reports/NCHU_5090_A01-X01-HF1_REPORT.md';require(report.is_file(),'X01_HF1_REPORT_MISSING')
  preflight(root);bundle(root,out,report)
  print('X01_HF1_ALREADY_COMPLETE_REUSE_VERIFIED',flush=True);return 0
 rank,quantile,thresh,fit_model,score_model=frozen_t03_algorithms(root)
 a,b,s=load_input(root)
 sa=Shifted(a);sb=Shifted(b)
 print('X01_HF1_ECG_JSON0_PASS e4='+str(sa.n_checked)+' gw5='+str(sb.n_checked),flush=True)
 maxdiff=run_gate(root,a,b,sa,sb,rank,quantile)
 # All changes are staged and atomically moved to outputs/X01_HF1/ only.
 stage=root/'outputs'/('.X01_HF1_STAGING_'+str(os.getpid()))
 require(not stage.exists(),'X01_HF1_STALE_STAGE');stage.mkdir(parents=True)
 try:
  old,x4,superledger,w01=fix_metadata(root)
  src=frozen_source(root)
  from x1 import calculate as calc_x1
  from x2 import calculate as calc_x2
  from x5 import calculate as calc_x5
  tables={}
  tables['X4_per_subject_delta.csv']=x4
  x1=calc_x1(root,a,b,s,sa,sb,src,rank,quantile);tables.update(x1)
  x2=calc_x2(root,a,b,s,sa,sb,src);tables.update(x2)
  tables.update(group_x3(root,a,b))
  x5=calc_x5(root,stage,a,b,sa,sb,rank,quantile,thresh,fit_model,score_model);tables.update(x5)
  tables['SUPERSESSION_LEDGER_X01.csv']=superledger
  ledger=append_ledger(root,old,tables)
  for k,v in tables.items():
   require(v.analysis_class.eq(CLASS).all(),'X01_HF1_TABLE_CLASS_MISSING:'+k)
   no_write_replace(stage/k,as_csv(v))
  no_write_replace(stage/'numbers_ledger_X01_HF1.csv',as_csv(ledger))
  verify_numbers(old,stage,tables,ledger)
  nfig=plot(stage/'figures',tables)
  no_write_replace(stage/'FILE_OPEN_AUDIT.txt','X01_HF1_DERIVED_ONLY\nRAW_DATASET_PATH_OPEN_COUNT=0\nHR_IBI_OPEN_COUNT=0\nAUDIT_HOOK_ACTIVE=YES\n')
  count=manifest(stage)
  require(not out.exists(),'X01_HF1_OUTPUT_APPEARED_CONCURRENTLY')
  os.replace(stage,out)
  rep=root/'reports/NCHU_5090_A01-X01-HF1_REPORT.md'
  no_write_replace(rep,summary_report(root,out,prov,maxdiff,tables,count,nfig,prov['x01']))
  preflight(root)  # frozen original files independently rechecked after output creation
  bundle(root,out,rep)
  print('X01_HF1_TASK_PASS EXIT_CODE=0 G3_UNCHANGED DIRECTOR_HANDOFF',flush=True)
  return 0
 finally:
  if stage.exists():shutil.rmtree(stage)

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);args=p.parse_args()
 guard()
 try:return run(args.root)
 except Exception as e:
  print('X01_HF1_TASK_FAIL '+type(e).__name__+' '+str(e),flush=True)
  traceback.print_exc();return 21

if __name__=='__main__':sys.exit(main())
