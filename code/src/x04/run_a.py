import sys, pathlib, json, pickle, csv, re, hashlib, importlib.util, contextlib, io, tempfile
import numpy as np
from scipy import signal
P=pathlib.Path
sys.dont_write_bytecode=True

def modules(root):
 sys.path.insert(0,str(root/'src/t03'))
 import algorithms as alg
 def load(name,path):
  s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
 return alg,load('x04_locked',root/'src/t04/locked.py')
def process(path,alg,locked,model):
 with path.open('rb') as f:r=pickle.load(f,encoding='latin1')
 s=r['signal']; e=np.asarray(s['chest']['ECG'],float).ravel(); b=np.asarray(s['wrist']['BVP'],float).ravel(); a=np.asarray(s['wrist']['ACC'],float); l=np.asarray(r['label']).ravel()
 assert len(l)==len(e) and a.ndim==2 and a.shape[1]==3 and str(r['subject'])==path.stem
 n=int(np.floor((min(len(e)/700,len(b)/64,len(a)/32)-8)/2+1e-9))+1
 changes=(np.flatnonzero(l[1:]!=l[:-1])+1)/700
 flat,ext=alg.ecg_defect_intervals(e); info=alg.ecg_windows(alg.detect_rpeaks(e),flat,ext,n)
 b=signal.sosfiltfilt(signal.butter(4,[.5,4],fs=25,btype='bandpass',output='sos'),alg.resample25(b,64));a=alg.resample25(a/64.,32)
 rows=[]
 for i,(valid,reason,hr,nr) in enumerate(info):
  start=2*i; lab=l[1400*i:1400*i+5600]
  if lab[0] not in (1,2,3,4) or not np.all(lab==lab[0]):continue
  h,f=alg.ppg_hr_features(b[50*i:50*i+200],a[50*i:50*i+200]);missing=not np.isfinite(h);err=abs(h-hr) if valid and not missing else None
  score=float(locked.infer(model,[f[k] for k in alg.FEATURES])[0]) 
  rows.append(dict(subject=path.stem,window_i=i,t_start_s=start,label=int(lab[0]),steady='NO' if np.any((changes>=max(0,start-30))&(changes<=start+38)) else 'YES',ecg_valid='YES' if valid else 'NO',ecg_reason=reason,n_rpeaks=nr,HR_ECG=hr,HR_PPG=None if missing else h,ppg_missing='YES' if missing else 'NO',err_bpm=err,score_COMBINED=score,score_NONE=1,score_ACC=-f['A_RMS'] if np.isfinite(f['A_RMS']) else None,score_PPG_SQI=f['SC'] if np.isfinite(f['SC']) else None,label_HR=None,label_minus_HR_ECG=None,source_note='NONE',y_error_gt5=None if err is None else int(err>5),**{k:float(v) if np.isfinite(v) else None for k,v in f.items()}))
 return rows

def write(path,rows,fields=None):
 with path.open('x',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=fields or sorted(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def finish(out,rows):
 write(out/'windows_wesad_welch.csv',rows)
 lines=[];passed=0
 for s in sorted({r['subject'] for r in rows},key=lambda s:int(s[1:])):
  rr=[r for r in rows if r['subject']==s];v=sum(r['ecg_valid']=='YES' for r in rr);passed+=v/len(rr)>=.5
  lines.append(f'{s}: n={len(rr)} ECG_valid={v/len(rr):.12g} labels='+str({k:sum(r['label']==k for r in rr) for k in range(1,5)}))
 for line in lines:print(line)
 sums=''.join(f'{sha(p)}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file());(out/'SHA256SUMS.txt').write_text(sums);print(sums,end='');return passed,lines

def metadata(text):
 # X04_A_HF2_COMMENT_PREFIX_FIX
 text = '\n'.join(line.lstrip().lstrip('#').lstrip() for line in text.splitlines())
 from decimal import Decimal
 aliases={'age':'age','sex':'sex','gender':'sex','height':'height','weight':'weight','dominant hand':'hand','handedness':'hand','hand':'hand'}
 def key(v):
  return aliases.get(re.sub(r'\s*\([^)]*\)\s*','',v).strip().lower())
 def normalize(k,v):
  v=v.strip().lower()
  if k in ('age','height','weight'):
   m=re.fullmatch(r'(\d+(?:[.,]\d+)?)\s*(?:years?|cm|kg|m)?',v)
   if not m: raise ValueError('UNSUPPORTED_NUMERIC_METADATA '+k)
   n=Decimal(m[1].replace(',','.'))
   if k=='height' and n<3:n*=100
   return str(n.normalize())
  if k=='sex':v={'m':'male','f':'female'}.get(v,v); allowed=('male','female')
  else:v={'r':'right','l':'left','right-handed':'right','left-handed':'left'}.get(v,v);allowed=('right','left','ambidextrous')
  if v not in allowed:raise ValueError('UNSUPPORTED_CATEGORY '+k)
  return v
 d={}
 def add(k,v):
  if not k or not v.strip() or v.strip().lower() in ('na','n/a','not reported','nan'):return
  v=normalize(k,v)
  if k in d and d[k]!=v:raise ValueError('CONFLICTING_METADATA '+k)
  d[k]=v
 for line in text.splitlines():
  m=re.match(r'^\s*([^:=]+)[:=]\s*(.+)$',line)
  if m:add(key(m[1]),m[2])
 for sep in (';',',','\t'):
  rows=list(csv.reader(io.StringIO(text),delimiter=sep))
  for row in rows:
   if len(row)==2 and key(row[0]) and not key(row[1]):add(key(row[0]),row[1])
  for h,r in zip(rows,rows[1:]):
   if len(h)==len(r) and len(h)>=3 and sum(key(v) is not None for v in h)>=3:
    for k,v in zip(h,r):add(key(k),v)
 return d

def main():
 root=P.cwd()/'NCHU_5090_A01';shared=root.parent/'Shared_Data';out=root/'outputs/X04_STAGE';assert not out.exists() and not (root/'outputs/X04').exists()
 # Execute unchanged preflight checks, excluding its diagnostic-only tail.
 spec=importlib.util.spec_from_file_location('preflight',root/'src/x04/run.py');pre=importlib.util.module_from_spec(spec);spec.loader.exec_module(pre)
 src=(root/'src/x04/run.py').read_text();prefix=src.split(" print('=== G2 LOCK SCHEMA ===')")[0];assert prefix!=src
 ns={'__name__':'preflight'};exec(compile(prefix,'preflight','exec'),ns);ns['main']()
 m=pre.manifest(pre.R/'REPRO_SHA256SUMS.txt',pre.R);assert sha(root/'src/t04/locked.py')==m['src/t04/locked.py']
 alg,locked=modules(root);model=json.loads((root/'outputs/T03/model_final.json').read_text());assert model['tau']==0.2284122303600185
 paths=sorted((shared/'extracted/WESAD_ICMI2018').rglob('S*.pkl'));assert len(paths)==15
 # Metadata must be readable per subject; fail closed before signal processing.
 def docs(base,ids,suffix):
  result={}
  for sid in ids:
   files=list(base.rglob(sid+suffix))
   assert len(files)==1, 'METADATA_FILE_COUNT '+sid+suffix+' '+str(len(files))
   result[sid]=metadata(files[0].read_text(encoding='utf-8-sig',errors='strict'))
  return result
 w=docs(shared/'extracted/WESAD_ICMI2018',[p.stem for p in paths],'_readme.txt');d=docs(shared/'extracted/PPG-DaLiA_UCI495',[f'S{i}' for i in range(1,16)],'_quest.csv')
 required={'age','sex','height','weight'}
 assert all(required<=x.keys() for x in [*w.values(),*d.values()]), 'METADATA_FORMAT_UNSUPPORTED: no signal opened'
 overlap=[]
 for ws,x in w.items():
  for ds,y in d.items():
   common=sorted(x.keys()&y.keys());overlap.append(dict(wesad=ws,dalia=ds,fields=';'.join(common),status='POSSIBLE_OVERLAP' if common and all(x[k]==y[k] for k in common) else 'NO_MATCH' if common else 'NOT_REPORTED'))
 out.mkdir();write(out/'overlap_check.csv',overlap)
 rows=[]
 for p in paths:rows.extend(process(p,alg,locked,model))
 passed,lines=finish(out,rows);print('STOP_CHECK',passed,'/15');rc=0 if passed>=12 else 30
 (root/'reports/NCHU_5090_A01-X04-A_REPORT.md').open('x').write('# X04-A\n\n'+'\n'.join(lines)+f'\nSTOP_CHECK={passed}/15 RC={rc}\n\nDIRECTOR HANDOFF (PROJECT=NCHU_5090_A01, TASK=X04-A)\n');return rc
if __name__=='__main__':sys.exit(main())
