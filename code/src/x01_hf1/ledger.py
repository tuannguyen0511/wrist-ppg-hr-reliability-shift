"""Numbers ledger across original corrected metadata and exploratory X1/X2/X3/X5 tables."""
from __future__ import annotations
import pandas as pd,numpy as np
from core import CLASS,require,sha

def source_for(fname):
 if fname.startswith('X1_'):return 'outputs/T03/windows_dalia.csv;outputs/T04/windows_galaxy.csv;outputs/T04_HF6/grid_81.csv'
 if fname.startswith('X2_'):return 'outputs/T03/windows_dalia.csv;outputs/T03B/cnn_oof.csv;outputs/T04/windows_galaxy.csv'
 if fname.startswith('X3_'):return 'outputs/T04/windows_galaxy.csv'
 if fname.startswith('X4_'):return 'outputs/T04/secondary_per_subject_activity.csv'
 if fname.startswith('X5_'):return 'outputs/T04/windows_galaxy.csv;outputs/T04_HF6/grid_81.csv'
 return 'outputs/X01/numbers_ledger_X01.csv'

def units(col):
 if 'bpm' in col or 'e2_' in col.lower() or col=='E2':return 'bpm'
 if col.endswith('_pp') or col=='E1' or 'coverage' in col or 'percent' in col:return 'pp'
 if col.startswith('n_') or 'windows' in col or 'draw' in col or 'fold' in col or 'grid' in col or col=='bin' or col=='activity_code':return 'count'
 if col in ('delta_e4_s','delta_gw5_s'):return 's'
 if col in ('tau','chosen_C','slope','intercept','value','ci_low','ci_high'):return 'as_specified_in_row'
 return 'unitless'

def append(root,old,table_dict):
 records=old.to_dict(orient='records');new=[];seq=len(records)
 for name,df in sorted(table_dict.items()):
  source=source_for(name);paths=source.split(';');h=';'.join(sha(root/p) for p in paths)
  for i,row in df.reset_index(drop=True).iterrows():
   meta=row.to_dict()
   key='|'.join(str(meta.get(c,'')) for c in ['subject','sensitivity','scenario','level','device','arm','group','feature','endpoint','quantity','contrast','bin','outer_heldout'] if c in meta)
   key=key or f'row={i}'
   for c,v in meta.items():
    if isinstance(v,(bool,np.bool_)) or v is None:continue
    try:f=float(v)
    except (TypeError,ValueError):continue
    if not np.isfinite(f):continue
    unit=str(meta.get('unit',units(c))) if c in ('value','ci_low','ci_high','median','q1','q3','delta_device') else units(c)
    new.append(dict(id=f'X01_HF1_{seq:09d}',analysis_class=CLASS,value=str(v),unit=unit,output_file=name,row_key=key or str(i),column=c,source_file=source,source_columns='derived from immutable window-level table and locked errata',source_sha256=h,derivation='EXPLORATORY_POST_G3_DERIVED_ONLY'))
    seq+=1
 out=pd.DataFrame(records+new)
 require(out['id'].is_unique,'X01_HF1_LEDGER_ID_DUPLICATE')
 require(out.analysis_class.eq(CLASS).all(),'X01_HF1_LEDGER_CLASS_MISSING')
 require((out.source_sha256.astype(str).str.len()>0).all(),'X01_HF1_LEDGER_SOURCE_HASH_MISSING')
 print('X01_HF1_LEDGER_PASS total='+str(len(out))+' new='+str(len(new)),flush=True)
 return out
