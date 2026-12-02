"""NCHU_5090_A01-T04 immutable G2 checks and inference-only statistics."""
from __future__ import annotations
import hashlib, json, os, pathlib, re
import numpy as np
from scipy.special import expit

PID='NCHU_5090_A01'; TASK=PID+'-T04'
PLAN_SHA='a687e628c23cae09c7ada8157de920032c98f25c0ff09424a09bd32c30f9c6d0'
NA='NOT_AVAILABLE'
METHODS=['NONE','ACC','PPG_SQI','COMBINED','MOSCATO_ADAPT']
T03_NAMES=['SC','R21','SE','SK','KU','AC','A_RMS','A_SDMAX','A_SC','A_DIST']
MOS_NAMES=['Peak2peakACC','MeanACC','SigSim','Entropy','Kurtosis','Skewness','SNR','RelPower','ZR','Width','MedianPulse','Npeaks','ZDR']
BASE='A01_ROOT_PLACEHOLDER'

def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()

def require(cond,reason):
 if not cond:raise RuntimeError(reason)

def safe_bytes(p,data):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():
  require(p.is_file() and sha(p)==hashlib.sha256(data).hexdigest(),'OUTPUT_CONFLICT_NO_OVERWRITE:'+str(p))
  return False
 tmp=p.with_name(p.name+'.tmp')
 require(not tmp.exists(),'STALE_TMP_FILE:'+str(tmp))
 with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p);return True

def safe_text(p,txt):return safe_bytes(p,txt.encode('utf-8'))
def safe_json(p,doc):return safe_text(p,json.dumps(doc,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False,default=_json)+'\n')
def _json(x):
 if isinstance(x,np.integer):return int(x)
 if isinstance(x,np.floating):return float(x)
 if isinstance(x,np.bool_):return bool(x)
 raise TypeError(str(type(x)))

def _checkpoint_metadata_for_json(meta):
 """Normalise only JSON's tuple->list conversion for the locked PPG channel/polarity key.

 Do not relax equality for g2_lock, script_sha256, source registry SHA,
 subject or any other metadata. This is a representation fix, not migration.
 """
 require(isinstance(meta,dict),'CHECKPOINT_METADATA_TYPE_INVALID')
 obj=meta.copy()
 if isinstance(obj.get('polarity'),tuple):
  p=obj['polarity']
  require(len(p)==2 and isinstance(p[0],str) and isinstance(p[1],int)
          and p[1] in (-1,1),'CHECKPOINT_POLARITY_INVALID')
  obj['polarity']=list(p)
 return obj


def ck_save(p,data,meta):
 meta=_checkpoint_metadata_for_json(meta)
 p=pathlib.Path(p);m=p.with_name(p.name+'.manifest.json')
 if os.environ.get('T04_HF5_STRICT_RESUME')=='1':
  require(p.is_file() and m.is_file(),'HF5_NEW_CHECKPOINT_PROHIBITED:'+str(p))
 if p.exists() or m.exists():
  require(p.is_file() and m.is_file(),'CHECKPOINT_INCOMPLETE:'+str(p))
  mm=json.loads(m.read_text('utf8'))
  require(mm.get('metadata')==meta and mm.get('sha256')==sha(p),'CHECKPOINT_VERSION_MISMATCH:'+str(p))
  return False
 safe_bytes(p,data);safe_json(m,{'metadata':meta,'sha256':sha(p)})
 return True

def ck_check(p,meta):
 meta=_checkpoint_metadata_for_json(meta)
 p=pathlib.Path(p);m=p.with_name(p.name+'.manifest.json')
 if not p.exists() and not m.exists():
  require(os.environ.get('T04_HF5_STRICT_RESUME')!='1','HF5_CHECKPOINT_MISSING_NO_REPROCESS:'+str(p))
  return False
 require(p.is_file() and m.is_file(),'CHECKPOINT_PARTIAL:'+str(p))
 d=json.loads(m.read_text('utf8'))
 require(d.get('metadata')==meta and d.get('sha256')==sha(p),'CHECKPOINT_VERSION_MISMATCH:'+str(p))
 return True

def parse_sha_lines(content):
 """Strictly parse hash-to-file or file-to-hash entries, including Markdown table cells.
 Only the first unambiguous path/hash pair on each line is used. Ambiguity is fatal.
 """
 result={}
 rx=re.compile(r'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])',re.I)
 paths=re.compile(r'(?:(?:src|outputs|reports|plan|data_registry|tests)/[A-Za-z0-9_.+\-/]+)',re.I)
 for line in content.splitlines():
  hs=rx.findall(line);ps=paths.findall(line.replace('\\','/'))
  ps=[p.strip('`*|:()[]{}.,;') for p in ps]
  if len(hs)==1 and len(ps)==1:
   path=ps[0];h=hs[0].lower()
   require(path not in result or result[path]==h,'G2_MANIFEST_CONFLICT:'+path)
   result[path]=h
 return result

def g2_verify(root):
 """Do not open signal values unless all 20 Director lock entries are verified."""
 root=pathlib.Path(root).resolve()
 require(root.name==PID and root.parent.name=='NCHU_5090_Research','PROJECT_CONTEXT_MISMATCH: BLOCKED')
 state=root/'PROJECT_STATE.md';plan=root/'plan/02_Ke_hoach_v3_reframe_A.md'
 require(state.is_file() and PID in state.read_text('utf8'),'PROJECT_CONTEXT_UNVERIFIED: BLOCKED STATE')
 require(plan.is_file() and sha(plan)==PLAN_SHA,'G1_FROZEN_PLAN_HASH_FAIL')
 decision=root/'reports/NCHU_5090_A01-T03B_DIRECTOR_DECISION.md'
 require(decision.is_file(),'G2_LOCK_DECISION_RECORD_MISSING')
 content=decision.read_text('utf8')
 require('G2' in content and re.search(r'LOCK|APPROV|DUYỆT|KHÓA',content,re.I),'G2_NOT_LOCKED')
 locks=parse_sha_lines(content)
 # Accept a separate explicit manifest only if the decision names a real path to it.
 if len(locks)!=20:
  for rel in re.findall(r'(?:outputs|reports|data_registry|plan)/[\w./-]*[Mm][Aa][Nn][Ii][Ff][Ee][Ss][Tt][\w./-]*\.(?:txt|json|md)',content):
   if '..' in pathlib.PurePosixPath(rel).parts:continue
   p=root.joinpath(*pathlib.PurePosixPath(rel).parts)
   if p.is_file():
    obj=json.loads(p.read_text('utf8')) if p.suffix.lower()=='.json' else p.read_text('utf8')
    extra={k:v for k,v in obj.items() if isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v)} if isinstance(obj,dict) else parse_sha_lines(obj)
    if len(extra)==20:locks=extra;break
 require(len(locks)==20,f'G2_MANIFEST_20_ENTRIES_REQUIRED found={len(locks)}; do not open GalaxyPPG')
 for rel,d in sorted(locks.items()):
  pp=pathlib.PurePosixPath(rel)
  require(not pp.is_absolute() and '..' not in pp.parts,'G2_MANIFEST_UNSAFE_PATH')
  path=root.joinpath(*pp.parts)
  require(path.is_file() and sha(path)==d,'G2_SHA256_FAIL:'+rel)
 print('T04_G2_HASH_CHECK_PASS 20/20',flush=True)
 return locks

def verify_modules(root,reference):
 locked={}
 # SHA from locally known T03 and T03B frozen packages; independent of user-written G2 record.
 for rel,expect in reference.items():
  p=pathlib.Path(root).joinpath(*pathlib.PurePosixPath(rel).parts)
  require(p.is_file() and sha(p)==expect,'FROZEN_IMPORTED_MODULE_HASH_FAIL:'+rel)
  locked[rel]=expect
 print('T04_IMPORTED_MODULES_SHA256_PASS count='+str(len(locked)),flush=True)
 return locked

def infer(model, features):
 """Only apply immutable final models. No sklearn estimators are fitted or instantiated."""
 x=np.asarray(features,dtype=np.float64)
 if x.ndim==1:x=x.reshape(1,-1)
 if 'transform' in model:
  trans=model['transform'];med=np.asarray(trans['imputation_medians'],float)
  require(x.shape[1]==len(med),'LOCKED_MODEL_FEATURE_DIM_MISMATCH')
  x=np.where(np.isfinite(x),x,med)
  if trans.get('boxcox'):
   from scipy.special import boxcox as bc
   shift=np.asarray(trans['boxcox_shift'],float);lam=np.asarray(trans['boxcox_lambda'],float)
   x=np.maximum(x+shift,1e-6)
   x=np.column_stack([bc(x[:,j],lam[j]) for j in range(x.shape[1])])
  mu=np.asarray(trans['scaler_mean'],float);sd=np.asarray(trans['scaler_scale'],float)
  co=np.asarray(model['coef'],float).ravel();inter=np.asarray(model['intercept'],float).ravel()[0]
 else:
  med=np.asarray(model['impute_medians'],float)
  require(x.shape[1]==len(med),'LOCKED_MODEL_FEATURE_DIM_MISMATCH')
  x=np.where(np.isfinite(x),x,med)
  mu=np.asarray(model['scaler_mean'],float);sd=np.asarray(model['scaler_scale'],float)
  co=np.asarray(model['coefficients'],float).ravel();inter=np.asarray(model['intercept'],float).ravel()[0]
 require(np.all(sd>0),'LOCKED_SCALER_INVALID')
 z=((x-mu)/sd)@co + inter
 require(list(model.get('classes',[]))==[0,1],'LOCKED_MODEL_CLASS_ORDER_MISMATCH')
 return expit(-z)

def weighted_quantile(errors,subject,q,ids=None,draw=None):
 e=np.asarray(errors,float);sub=np.asarray(subject,dtype=str)
 mask=np.isfinite(e);e=e[mask];sub=sub[mask]
 if not len(e):return np.nan
 ids=np.asarray(sorted(np.unique(sub)) if ids is None else ids,dtype=str)
 c=np.ones(len(ids),dtype=int) if draw is None else np.bincount(np.asarray(draw,int),minlength=len(ids))
 users={v:i for i,v in enumerate(ids)}
 w=np.zeros(len(e));den=np.array([np.sum(sub==v) for v in ids])
 for s,i in users.items():
  if den[i]>0:w[sub==s]=c[i]/den[i]
 if w.sum()==0:return np.nan
 order=np.argsort(e,kind='stable');vals=e[order];w=w[order]/w.sum()
 return float(vals[min(np.searchsorted(np.cumsum(w),q,side='left'),len(vals)-1)])

def rank_keep(score,sub,indices,eligible,missing,coverage=.8):
 """Direct delegation to frozen T03 algorithm in production, simple fallback only tests."""
 import algorithms
 return algorithms.rank_keep(score,sub,indices,eligible,missing,coverage)
