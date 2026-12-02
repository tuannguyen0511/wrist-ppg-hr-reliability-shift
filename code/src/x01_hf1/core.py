"""X01-HF1: derived-only, fail-fast source verification and data contracts."""
from __future__ import annotations
import sys,os,re,json,hashlib,pathlib,importlib.util,datetime,csv
import numpy as np
import pandas as pd
PID='NCHU_5090_A01';CLASS='EXPLORATORY_POST_G3';SEED=20261123;B=2000
ADDENDUM='005bdd18b648c4fd5f414963037d1d20ec4dfb3ddd6485d07de5185dc7abe49d'
FEATURES=['SC','R21','SE','SK','KU','AC','A_RMS','A_SDMAX','A_SC','A_DIST']
ID=['subject','session_index','window_i']
NA_VALUES=['NOT_AVAILABLE','NOT_AVAILABLE; not measurable under frozen pipeline','NOT_AVAILABLE; insufficient ECG-valid or reported HR windows']

def require(x,msg):
 if not bool(x):raise RuntimeError(msg)

def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(2<<20),b''):h.update(chunk)
 return h.hexdigest()

def guard():
 def audit(event,args):
  if event!='open' or not args:return
  try:name=os.fsdecode(args[0]).replace('\\','/').lower()
  except (TypeError,ValueError):return
  if any(t in name for t in ['/shared_data/','/raw/','/extracted/']) or name.endswith(('/hr.csv','/ibi.csv')):
   raise RuntimeError('X01_HF1_PROHIBITED_OPEN:'+name)
 sys.addaudithook(audit)

def external_module(path,name):
 spec=importlib.util.spec_from_file_location(name,path)
 require(spec is not None and spec.loader is not None,'MODULE_NOT_FOUND:'+str(path))
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 require(pathlib.Path(mod.__file__).resolve()==pathlib.Path(path).resolve(),'MODULE_PATH_MISMATCH:'+name)
 return mod

def preflight(root):
 root=pathlib.Path(root).resolve()
 require(root.name==PID and root.parent.name=='NCHU_5090_Research','X01_HF1_WRONG_WORKSPACE')
 p=root/'plan/03_Addendum_A_post_G3.md'
 require(p.is_file() and sha(p)==ADDENDUM,'X01_HF1_ADDENDUM_HASH_FAIL')
 print('X01_HF1_ADDENDUM_SHA256_PASS '+ADDENDUM,flush=True)
 d=root/'reports/NCHU_5090_A01-X01_DIRECTOR_DECISION.md'
 require(d.is_file(),'X01_HF1_DIRECTOR_DECISION_MISSING')
 txt=d.read_text('utf8');require(all(re.search(r'\b'+e+r'\b',txt,re.I) for e in ('E1','E2','E3')),'X01_HF1_DECISION_ERRATA_NOT_PRESENT')
 print('X01_HF1_DIRECTOR_DECISION_SHA256 '+sha(d),flush=True)
 x=root/'outputs/X01/SHA256SUMS.txt';require(x.is_file(),'X01_HF1_ORIGINAL_MANIFEST_MISSING')
 verify_manifest(root/'outputs/X01',x,14)
 print('X01_HF1_FROZEN_SHA256_PASS X01=14/14',flush=True)
 t05=external_module(root/'src/t05/verify.py','x01_hf1_t05_frozen_verifier')
 for key,num in [('T03',10),('T03B',28),('T04',14),('T04_HF6',6)]:
  t05.manifest_verify(root,key)
 locks=t05.g2_verify(root)
 t05.checkpoint_verify(root,locks)
 print('X01_HF1_PREFLIGHT_PASS X01=14/14 T03=10/10 T03B=28/28 T04=14/14 HF6=6/6 G2=20/20 CP=23/23',flush=True)
 return dict(addendum=sha(p),decision=sha(d),x01=sha(x))

def verify_manifest(folder,manifest,n):
 lines=[x for x in manifest.read_text('utf8').splitlines() if x.strip()]
 require(len(lines)==n,'MANIFEST_COUNT_MISMATCH:'+str(folder))
 seen=set()
 for line in lines:
  m=re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(.+)',line)
  require(m is not None,'MANIFEST_FORMAT_BAD')
  h,rel=m.groups();q=pathlib.PurePosixPath(rel.strip())
  require(not q.is_absolute() and '..' not in q.parts and rel not in seen,'MANIFEST_UNSAFE_OR_DUPLICATE')
  seen.add(rel)
  path=folder.joinpath(*q.parts);require(path.is_file() and sha(path)==h.lower(),'SHA256_MISMATCH:'+str(path))

def load_input(root):
 d=pd.read_csv(root/'outputs/T04/windows_galaxy.csv',low_memory=False,na_values=NA_VALUES)
 required=set(ID+FEATURES+['device','activity','ecg_valid','ecg_shift_results_json','HR_ECG_bpm','HR_CNN','HR_PPG_welch','device_present','t_start_utc_ms','score_WELCH_COMBINED','score_CNN_COMBINED','steady'])
 require(required<=set(d.columns),'X01_HF1_REQUIRED_WINDOW_COLUMN_MISSING:'+','.join(sorted(required-set(d.columns))))
 a=d[d.device=='e4'].sort_values(ID).reset_index(drop=True)
 b=d[d.device=='galaxy'].sort_values(ID).reset_index(drop=True)
 require(len(a)==len(b)==35659 and np.array_equal(a[ID].to_numpy(),b[ID].to_numpy()),'X01_HF1_PAIRED_KEY_MISMATCH')
 require(a.subject.nunique()==b.subject.nunique()==23,'X01_HF1_PAIRED_SUBJECT_COUNT_MISMATCH')
 s=pd.read_csv(root/'outputs/T03/windows_dalia.csv',low_memory=False,na_values=NA_VALUES)
 require(set(['subject','window_i','activity','ecg_valid','err_bpm','score_COMBINED','HR_PPG','ppg_missing','steady','t_start_s'])<=set(s.columns),'X01_HF1_DALIA_COLUMNS_MISSING')
 return a,b,s

def yes(s):
 return np.isin(np.char.upper(np.asarray(s,dtype=str)),['YES','TRUE','1'])

def canonical(x):
 t=str(x);m=re.search(r'(\d+)$',t);return (t[:m.start()],int(m.group(1))) if m else (t,-1)

def draws(ids,n=B,seed=SEED,stream=0):
 ids=sorted([str(s) for s in ids],key=canonical);require(len(ids)==len(set(ids)),'BOOTSTRAP_DUPLICATE_ID')
 # independent streams; target E4 and GW5 share stream 1
 rng=np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[stream]);return np.asarray(ids,dtype=object)[rng.integers(0,len(ids),(n,len(ids)))]

def draw_counts(drawn,ids):
 ids=list(map(str,ids));mapper={v:i for i,v in enumerate(ids)}
 require(len(mapper)==len(ids),'BOOTSTRAP_DUPLICATE_ID')
 flat=np.asarray(drawn,dtype=str)
 require(all(v in mapper for v in flat.flat),'BOOTSTRAP_UNKNOWN_SUBJECT')
 return np.asarray([[np.bincount(np.asarray([mapper[v] for v in row]),minlength=len(ids))] for row in flat],dtype=int).reshape(len(flat),len(ids))

def numeric(d,col):return pd.to_numeric(d[col],errors='coerce').to_numpy(dtype=float)

def point_ci(samples):
 x=np.asarray(samples,float);require(x.size==B and np.isfinite(x).all(),'X01_HF1_BOOTSTRAP_NONFINITE')
 return [float(v) for v in np.quantile(x,[.025,.975])]

def as_csv(df):return df.to_csv(index=False,float_format='%.15g',lineterminator='\n',na_rep='NOT_AVAILABLE').encode('utf8')

def no_write_replace(path,data):
 path=pathlib.Path(path);data=data.encode('utf8') if isinstance(data,str) else data
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():require(path.read_bytes()==data,'X01_HF1_NO_OVERWRITE_CONFLICT:'+str(path));return
 with path.open('xb') as f:f.write(data)

def manifest(out):
 files=sorted(x for x in out.rglob('*') if x.is_file() and x.name!='SHA256SUMS.txt')
 no_write_replace(out/'SHA256SUMS.txt','\n'.join(f'{sha(x)}  {x.relative_to(out).as_posix()}' for x in files)+'\n')
 verify_manifest(out,out/'SHA256SUMS.txt',len(files))
 return len(files)
