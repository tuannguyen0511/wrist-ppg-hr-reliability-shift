"""X1 Step 0: activity-label counts only. No score, error, coverage output."""
from __future__ import annotations
import csv,pathlib
from verify import require

COLS=['dataset','device','activity_label','all_windows','ecg_valid_windows','analysis_class']
CLASS='EXPLORATORY_POST_G3'

def valid(value):
 v=str(value).strip().upper()
 require(v in ('YES','NO','TRUE','FALSE','1','0'),'X01_ECG_VALID_FLAG_UNRECOGNISED:'+v)
 return v in ('YES','TRUE','1')

def count_file(path,dataset,device,device_key=None):
 with pathlib.Path(path).open('r',newline='',encoding='utf8') as f:
  rd=csv.DictReader(f)
  needed={'activity','ecg_valid'}|({'device'} if device_key else set())
  require(needed<=set(rd.fieldnames or []),'X01_X1_REQUIRED_COLUMNS_MISSING:'+str(needed-set(rd.fieldnames or [])))
  totals={}
  for row in rd:
   if device_key and row['device']!=device_key:continue
   label=str(row['activity'])
   require(label and label not in ('NOT_AVAILABLE','nan','None'),'X01_X1_ACTIVITY_LABEL_MISSING')
   q=totals.setdefault(label,[0,0]);q[0]+=1;q[1]+=int(valid(row['ecg_valid']))
 return [dict(dataset=dataset,device=device,activity_label=k,all_windows=v[0],ecg_valid_windows=v[1],analysis_class=CLASS) for k,v in sorted(totals.items())]

def build(root):
 root=pathlib.Path(root)
 a=count_file(root/'outputs/T03/windows_dalia.csv','PPG-DaLiA','E4')
 b=count_file(root/'outputs/T04/windows_galaxy.csv','GalaxyPPG','T_E4','e4')
 c=count_file(root/'outputs/T04/windows_galaxy.csv','GalaxyPPG','T_GW5','galaxy')
 require(len(a)>0 and len(b)>0 and len(c)>0,'X01_X1_EMPTY_ACTIVITY_INVENTORY')
 return a+b+c

def to_csv(rows):
 import io
 f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=COLS,lineterminator='\n');w.writeheader();w.writerows(rows)
 return f.getvalue()
