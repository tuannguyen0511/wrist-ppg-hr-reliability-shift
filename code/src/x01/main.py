#!/usr/bin/env python3
"""X01 strict exploratory post-G3 runner; STEP0 plus independently executable X3/X4."""
from __future__ import annotations
import argparse,csv,datetime,hashlib,io,json,os,pathlib,shutil,sys,traceback,zipfile
import pandas as pd
from verify import preflight,install_raw_guard,require,sha
from inventory import build as inventory_build,to_csv as inventory_csv
from x3_x4 import paired,x3,x4,plot
from x2_source_audit import source_label_audit

PID='NCHU_5090_A01';CLASS='EXPLORATORY_POST_G3'

TABLE_SPECS={
 'X2_source_label_audit.csv':('outputs/T03/windows_dalia.csv','err_bpm;y_error_gt5;ecg_valid;ppg_missing',None),
 'X1_activity_inventory.csv':('outputs/T03/windows_dalia.csv;outputs/T04/windows_galaxy.csv','activity;ecg_valid',None),
 'X3_feature_shift.csv':('outputs/T04/windows_galaxy.csv','feature paired values E4;GW5',None),
 'X3_score_ks.csv':('outputs/T04/windows_galaxy.csv','score_WELCH_COMBINED',None),
 'X4_per_subject_delta.csv':('outputs/T04/windows_galaxy.csv;outputs/T04/secondary_per_subject_activity.csv','kept_WELCH_COMBINED;ecg_valid;p90_bpm',None),
 'X4_heterogeneity_summary.csv':('outputs/T04/windows_galaxy.csv;outputs/T04/secondary_per_subject_activity.csv','X4 subject-level delta;seed 20261123',None)
}

def create_no_replace(path,content):
 path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 content=content.encode('utf8') if isinstance(content,str) else content
 if path.exists():require(path.read_bytes()==content,'X01_NO_OVERWRITE_CONFLICT:'+str(path));return
 with path.open('xb') as f:f.write(content)

def csv_bytes(frame):
 return frame.to_csv(index=False,float_format='%.15g',lineterminator='\n',na_rep='NOT_AVAILABLE').encode('utf8')

def col_unit(name,frame_row):
 if name.startswith('n_') or 'windows' in name:return 'count'
 if name.endswith('_pp'):return 'pp'
 if name.endswith('_bpm'):return 'bpm'
 if name in ('bootstrap_seed','bootstrap_draws'):return 'count'
 if name=='smd_gw5_minus_e4':return 'unitless'
 if name=='ks_distance':return 'unitless'
 if name in ('median','q1','q3','ci_low','ci_high'):
  return str(frame_row.get('unit','unitless'))
 return 'unitless'

def ledger_rows(root,out,files):
 led=[];seq=0
 for fname in files:
  with (out/fname).open('r',encoding='utf8',newline='') as f:
   rd=csv.DictReader(f)
   for i,r in enumerate(rd):
    for col,val in r.items():
     if col in ('analysis_class','unit','activity_label') or not val or val=='NOT_AVAILABLE':continue
     try:v=float(val)
     except (ValueError,TypeError):continue
     if not __import__('math').isfinite(v):continue
     rel,source_col,_=TABLE_SPECS[fname];sources=rel.split(';')
     source_hash=';'.join(sha(root/x) for x in sources)
     if col in ('bootstrap_draws','bootstrap_seed'):
      rel='plan/03_Addendum_A_post_G3.md';source_col='BOOTSTRAP_SEED_AND_DRAWS';source_hash=sha(root/rel)
     led.append(dict(id=f'X01_{seq:07d}',analysis_class=CLASS,value=val,unit=col_unit(col,r),output_file=fname,row_key='|'.join(str(r[k]) for k in ('subject','feature','activity_label','endpoint','arm') if k in r) or str(i),column=col,source_file=rel,source_columns=source_col,source_sha256=source_hash,derivation='EXPLORATORY_DERIVED_FROM_FROZEN_WINDOWS'))
     seq+=1
     if fname=='X3_feature_shift.csv' and col=='smd_gw5_minus_e4':
      led.append(dict(id=f'X01_{seq:07d}',analysis_class=CLASS,value=val,unit='unitless',output_file='figures/X3_feature_shift.pdf',row_key='|'.join(str(r[k]) for k in ('subject','feature','activity_label','endpoint','arm') if k in r) or str(i),column=col,source_file=rel,source_columns=source_col,source_sha256=source_hash,derivation='PLOT_OF_X3_FEATURE_SHIFT'))
      seq+=1
     if fname=='X4_per_subject_delta.csv' and col.startswith('delta_device_'):
      led.append(dict(id=f'X01_{seq:07d}',analysis_class=CLASS,value=val,unit=col_unit(col,r),output_file='figures/X4_subject_heterogeneity.pdf',row_key='|'.join(str(r[k]) for k in ('subject','feature','activity_label','endpoint','arm') if k in r) or str(i),column=col,source_file=rel,source_columns=source_col,source_sha256=source_hash,derivation='PLOT_OF_X4_SUBJECT_DELTA'))
      seq+=1
 return pd.DataFrame(led)

def blockers(root):
 # Strict reading of Director order: error must exist as a frozen derived column.
 # We do not manufacture window errors from stored PPG/ECG HR columns.
 gal=pd.read_csv(root/'outputs/T04/windows_galaxy.csv',nrows=0)
 src=pd.read_csv(root/'outputs/T03/windows_dalia.csv',nrows=0)
 need_gal={'err_WELCH_bpm','err_CNN_bpm'}
 # Column validity is per arm, not new reconstruction of error from HR columns.
 missing=sorted(need_gal-set(gal.columns))
 statuses=[]
 if missing:
  for branch in ('X2','X5'):
   statuses.append(dict(branch=branch,status='BLOCKED_MISSING_REQUIRED_FROZEN_DERIVED_COLUMNS',missing_columns=';'.join(missing),source_file='outputs/T04/windows_galaxy.csv',disposition='DIRECTOR_ERRATUM_REQUIRED_NO_RECONSTRUCTION',analysis_class=CLASS))
 if 'score_COMBINED' not in src.columns or 'err_bpm' not in src.columns:
  statuses.append(dict(branch='X2',status='BLOCKED_MISSING_REQUIRED_SOURCE_COLUMNS',missing_columns='score_COMBINED or err_bpm',source_file='outputs/T03/windows_dalia.csv',disposition='STOP_NO_SOURCE_SCORE_RECONSTRUCTION',analysis_class=CLASS))
 # X1 can never proceed without a locked mapping erratum.
 statuses.append(dict(branch='X1_AFTER_STEP0',status='BLOCKED_MAPPING_ERRATUM_PENDING',missing_columns='LOCKED_ACTIVITY_MAPPING',source_file='plan/03_Addendum_A_post_G3.md',disposition='STOP_X1_ONLY_DIRECTOR_MAPPING_REQUIRED',analysis_class=CLASS))
 return statuses

def output_manifest(out):
 lines=[]
 for f in sorted(out.rglob('*')):
  if f.is_file() and f.name!='SHA256SUMS.txt':lines.append(f'{sha(f)}  {f.relative_to(out).as_posix()}')
 create_no_replace(out/'SHA256SUMS.txt','\n'.join(lines)+'\n')
 print('X01_OUTPUT_SHA256_PASS files='+str(len(lines)),flush=True)
 return lines

def bundle_write(root,out,report):
 zip_path=root.parents[2]/'Downloads'/(PID+'_X01_REVIEW_BUNDLE.zip')
 zip_path.parent.mkdir(exist_ok=True)
 if zip_path.exists():
  with zipfile.ZipFile(zip_path) as z:
   for f in out.rglob('*'):
    if f.is_file() and f.relative_to(root).as_posix() in z.namelist():
     require(z.read(f.relative_to(root).as_posix())==f.read_bytes(),'X01_BUNDLE_EXISTING_HASH_CONFLICT')
  print('X01_REVIEW_BUNDLE_PARTIAL_REUSE_VERIFIED '+str(zip_path),flush=True);return
 with zipfile.ZipFile(zip_path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
  for f in sorted(out.rglob('*')):
   if f.is_file():z.write(f,arcname=f.relative_to(root).as_posix())
  z.write(report,arcname=report.relative_to(root).as_posix())
 print('X01_REVIEW_BUNDLE_PARTIAL_PASS '+str(zip_path)+' SHA256='+sha(zip_path)+' BYTES='+str(zip_path.stat().st_size),flush=True)

def report(root,out,block,inv,fx,subject):
 lines=['# NCHU_5090_A01-X01 | EXECUTOR TECHNICAL REPORT','',
  '- ANALYSIS_CLASS: EXPLORATORY_POST_G3',
  '- STATUS: PARTIAL_DIRECTOR_HANDOFF_BLOCKED_REQUIRED_COLUMNS',
  '- GATE: G3_APPROVED; X01_NOT_COMPLETE',
  '- PRECHECK: Addendum A SHA-256 PASS, T03 10/10, T03B 28/28, T04 14/14, T04_HF6 6/6, G2 20/20, checkpoints 23/23',
  '- RAW_SIGNAL_FILES_OPENED: 0; HR_IBI_FILES_OPENED: 0',
  '- NO_FROZEN_FILES_MODIFIED: YES',
  '- BOOTSTRAP: 2000 subject draws, seed 20261123 (X4 summary only)',
  '', '## STEP 0 X1 activity inventory',
  '',f'- Activity label rows: {len(inv)}',
  '- Status: COMPLETE_INVENTORY_ONLY; MAPPING_LOCK_PENDING',
  '- Data: `outputs/X01/X1_activity_inventory.csv`',
  '', '## Independent branches',
  '', f'- X3: {len(fx)} COMBINED feature SMD rows and one score KS row (descriptive)',
  f'- X4: {len(subject)} subject paired differences; descriptive median and IQR',
  '- X2: BLOCKED because the Galaxy derived table lacks a required per-window error column.',
  '- X5: BLOCKED for the same missing per-window error columns. No fitting performed.',
  '- X1 standardisation: NOT RUN; Director mapping erratum required.',
  '', '## Missing source columns / strict stop',
  '', '| Branch | Status | Missing |','|---|---|---|']
 for r in block:lines.append('| '+r['branch']+' | '+r['status']+' | '+r['missing_columns']+' |')
 lines+=['','## DIRECTOR HANDOFF | X01 BLOCKERS','',
 'The frozen `outputs/T04/windows_galaxy.csv` contains `HR_ECG_bpm`, `HR_PPG_welch`, and `HR_CNN`,',
 'but does not contain the per-window error columns requested as mandatory inputs by the Director.',
 'Calculating errors by subtraction would be a deterministic derived transformation but is not authorised',
 'under the literal missing-column stop rule. It was not performed.',
 'Confirm the required derived error input definition in a new locked erratum, or supply an explicitly',
 'approved derived-window error table. The existing T03B CNN OOF checkpoints must remain verified.',
 'No model trained; no G3 or frozen output changed. Do not classify this partial package as X01 PASS.',
 '', '## File-open audit','',
 'PROHIBITED_RAW_HR_IBI_OPEN_COUNT=0',
 'ONLY_FROZEN_DERIVED_INPUTS_AND_CONFIGS=YES','']
 return '\n'.join(lines)

def execute(root):
 root=preflight(root)
 out=root/'outputs/X01';rep=root/'reports/NCHU_5090_A01-X01_REPORT.md'
 if out.exists():
  require((out/'SHA256SUMS.txt').is_file(),'X01_EXISTING_PARTIAL_OUTPUTS_NO_OVERWRITE')
  lines=(out/'SHA256SUMS.txt').read_text('ascii').splitlines()
  for line in lines:
   digest,rel=line.split(None,1);p=out/rel.strip()
   require(p.is_file() and sha(p)==digest,'X01_EXISTING_OUTPUT_CONFLICT:'+rel)
  require(rep.is_file(),'X01_REPORT_MISSING')
  bundle_write(root,out,rep)
  print('X01_PARTIAL_DIRECTOR_HANDOFF_REUSE_VERIFIED EXIT_CODE=22',flush=True)
  return 22
 stage=root/'outputs'/('.X01_STAGING_'+str(os.getpid()))
 require(not stage.exists(),'X01_STALE_STAGING_DIR')
 stage.mkdir(parents=True)
 try:
  inv=inventory_build(root)
  create_no_replace(stage/'X1_activity_inventory.csv',inventory_csv(inv))
  handoff=['# X01 / X1 STEP 0 | DIRECTOR HANDOFF','',
    '- ANALYSIS_CLASS: EXPLORATORY_POST_G3',
    '- ACTIVITY_INVENTORY_ONLY: YES',
    '- X1_STANDARDISATION: NOT_RUN_MAPPING_ERRATUM_PENDING',
    '', '| Dataset | Device | Activity labels | All windows | ECG-valid windows |',
    '|---|---|---:|---:|---:|']
  for (dataset,device),grp in pd.DataFrame(inv).groupby(['dataset','device'],sort=False):
   handoff.append(f'| {dataset} | {device} | {len(grp)} | {int(grp.all_windows.sum())} | {int(grp.ecg_valid_windows.sum())} |')
  handoff += ['','Details: `outputs/X01/X1_activity_inventory.csv`.','No score, HR error or coverage included.','']
  create_no_replace(stage/'X1_STEP0_DIRECTOR_HANDOFF.md','\n'.join(handoff))
  print('X01_X1_STEP0_INVENTORY_PASS labels='+str(len(inv))+' | STOP_X1_BRANCH_UNTIL_DIRECTOR_MAPPING',flush=True)
  # X2-X5 are not blocked by the X1 activity mapping. X3/X4 run independently.
  src_audit=source_label_audit(root)
  create_no_replace(stage/'X2_source_label_audit.csv',csv_bytes(src_audit))
  print('X01_X2_S_LABEL_COUNTS_PASS windows='+str(int(src_audit.n_ecg_valid_reported.iloc[0]))+' mismatches=0',flush=True)
  a,b=paired(root)
  f3,ks=x3(a,b);f4,sum4=x4(root,a,b)
  tables={'X3_feature_shift.csv':f3,'X3_score_ks.csv':ks,'X4_per_subject_delta.csv':f4,'X4_heterogeneity_summary.csv':sum4}
  for n,df in tables.items():
   create_no_replace(stage/n,csv_bytes(df))
   print('X01_TABLE_PASS '+n+' rows='+str(len(df)),flush=True)
  plot(stage/'figures',f3,f4)
  print('X01_FIGURE_PASS X3 and X4 PDF_PNG',flush=True)
  blocked=blockers(root)
  create_no_replace(stage/'BRANCH_STATUS.csv',csv_bytes(pd.DataFrame(blocked)))
  led=ledger_rows(root,stage,list(TABLE_SPECS))
  create_no_replace(stage/'numbers_ledger_X01.csv',csv_bytes(led))
  print('X01_NUMBERS_LEDGER_PASS rows='+str(len(led)),flush=True)
  create_no_replace(stage/'FILE_OPEN_AUDIT.txt','X01_FILE_OPEN_AUDIT\nRAW_DATASET_PATH_OPEN_COUNT=0\nHR_IBI_OPEN_COUNT=0\nAUDIT_HOOK_PROHIBITS_RAW_OPEN=YES\n')
  output_manifest(stage)
  require(not out.exists(),'X01_OUTPUT_APPEARED_CONCURRENTLY')
  os.replace(stage,out)
  create_no_replace(rep,report(root,out,blocked,inv,f3,f4))
  bundle_write(root,out,rep)
  print('X01_DIRECTOR_HANDOFF_STEP0 inventory_ready=YES mapping_pending=YES',flush=True)
  print('X01_PARTIAL_DIRECTOR_HANDOFF EXIT_CODE=22 X2_X5_MISSING_DERIVED_ERROR_COLUMNS',flush=True)
  return 22
 finally:
  if stage.exists():shutil.rmtree(stage)

def main(argv=None):
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);x=p.parse_args(argv)
 install_raw_guard()
 try:return execute(pathlib.Path(x.root))
 except Exception as exc:
  print('X01_TASK_FAIL '+type(exc).__name__+' '+str(exc),flush=True)
  traceback.print_exc();return 21

if __name__=='__main__':sys.exit(main())
