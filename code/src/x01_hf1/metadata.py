"""E3 original-X01 provenance-only corrections, every changed field ledgered."""
from __future__ import annotations
import pathlib,io,pandas as pd
from core import require,sha,CLASS

def apply(root):
 src=root/'outputs/X01';old=pd.read_csv(src/'numbers_ledger_X01.csv',dtype=str,keep_default_na=False)
 inv=pd.read_csv(src/'X1_activity_inventory.csv',dtype=str,keep_default_na=False)
 x4=pd.read_csv(src/'X4_per_subject_delta.csv',keep_default_na=False)
 subj=pd.read_csv(root/'outputs/T04/secondary_per_subject_activity.csv',keep_default_na=False)
 ledger=old.copy();changes=[]
 hledger=sha(src/'numbers_ledger_X01.csv');hx4=sha(src/'X4_per_subject_delta.csv')
 def change(index,col,new,original_hash=hledger,output_file='numbers_ledger_X01.csv'):
  prev=str(ledger.at[index,col]);new=str(new)
  if prev==new:return
  changes.append(dict(output_file=output_file,row_id=ledger.at[index,'id'],field=col,old_value=prev,new_value=new,original_sha256=original_hash,analysis_class=CLASS))
  ledger.at[index,col]=new
 idx=ledger.index[ledger.output_file=='X1_activity_inventory.csv'].tolist()
 require(len(idx)==len(inv)*2,'X01_HF1_E3_INVENTORY_LEDGER_CARDINALITY_FAIL')
 for row_number,row in inv.iterrows():
  device=row['device'];dataset=row['dataset'];label=row['activity_label']
  key=f'{dataset}|{device}|{label}'
  path='outputs/T03/windows_dalia.csv' if dataset=='PPG-DaLiA' else 'outputs/T04/windows_galaxy.csv'
  for ii in idx[2*row_number:2*row_number+2]:
   change(ii,'row_key',key)
   change(ii,'source_file',path)
   change(ii,'source_sha256',sha(root/path))
   change(ii,'source_columns','activity;ecg_valid;'+('subject' if dataset=='PPG-DaLiA' else 'device;subject'))
 cidx=ledger.index[(ledger.output_file=='X3_score_ks.csv')&(ledger.row_key.str.startswith('CNN'))&(ledger.source_columns=='score_WELCH_COMBINED')].tolist()
 require(len(cidx)==5,'X01_HF1_E3_CNN_KS_LEDGER_ROWS_NOT_FIVE')
 for i in cidx:change(i,'source_columns','score_CNN_COMBINED')
 for dev,col in [('T_E4','n_kept_windows_e4'),('T_GW5','n_kept_windows_gw5')]:
  vals=[]
  for sid in x4.subject:
   q=subj[(subj.device==dev)&(subj.arm=='WELCH')&(subj.method=='COMBINED')&(subj.scope=='SUBJECT_'+sid)]
   require(len(q)==1,'X01_HF1_E3_FROZEN_NKEPT_MISSING:'+sid+':'+dev)
   vals.append(int(q.iloc[0].kept_windows))
  x4[col]=vals
  for sid,val in zip(x4.subject,vals):
   changes.append(dict(output_file='X4_per_subject_delta.csv',row_id=str(sid),field=col,old_value='ABSENT',new_value=str(val),original_sha256=hx4,analysis_class=CLASS))
 rep=root/'reports/NCHU_5090_A01-X01_REPORT.md';require(rep.is_file(),'X01_HF1_E3_OLD_REPORT_MISSING')
 text=rep.read_text('utf8')
 # W01 is a report-only supersession; original remains immutable.
 changes.append(dict(output_file='NCHU_5090_A01-X01_REPORT.md',row_id='W01',field='X3_SCORE_KS_ROW_COUNT',old_value='one score KS row',new_value='two score KS rows',original_sha256=sha(rep),analysis_class=CLASS))
 reportline='W01_REPLACEMENT: X3 contains 2 score KS rows (WELCH and CNN).'
 print('X01_HF1_E3_METADATA_PASS ledger_rows='+str(len(ledger))+' amendments='+str(len(changes)),flush=True)
 return ledger,x4,pd.DataFrame(changes),reportline
