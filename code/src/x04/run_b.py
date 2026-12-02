import sys, pathlib, csv, json, hashlib, pickle, re, os, importlib.util, ast
import numpy as np
from scipy import signal
P=pathlib.Path
sys.dont_write_bytecode=True

def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def num(v):return float('nan') if v is None or str(v).strip() in ('','NOT_AVAILABLE','None','nan') else float(v)
def equal(a,b):
 a,b=num(a),num(b);return (np.isnan(a) and np.isnan(b)) or (np.isfinite(a) and np.isfinite(b) and abs(a-b)<=1e-9)
def modules(root):
 sys.path[:0]=[str(root/'src/t03'),str(root/'src/t03b')]
 import algorithms,features,cnn
 return algorithms,features,cnn,load('locked_b',root/'src/t04/locked.py')
def raw(p):
 with p.open('rb') as f:r=pickle.load(f,encoding='latin1')
 assert str(r['subject'])==p.stem
 return r

def dalia_rows(p,a,alg,locked,model):
 # Derive the actual installed A function, changing only label selection and reader.
 import inspect
 src=inspect.getsource(a.process)
 src=src.replace("r['label']","r['activity']").replace('len(l)==len(e) and ','').replace('/700\n flat','/4\n flat')
 src=src.replace('lab=l[1400*i:1400*i+5600]','lab=l[min(8*i+16,len(l)-1):min(8*i+16,len(l)-1)+1]')
 src=src.replace('if lab[0] not in (1,2,3,4) or not np.all(lab==lab[0]):continue','if not len(lab):raise RuntimeError("EMPTY_ACTIVITY")')
 assert "r['activity']" in src and '1400*i' not in src
 ns=dict(vars(a));exec(compile(src,'A_reader_adapter','exec'),ns)
 return ns['process'](p,alg,locked,model)

def cnn_path(r,n,alg,features,cnn,weights,device):
 import torch
 s=r['signal']['wrist'];b=alg.resample25(np.asarray(s['BVP'],float).ravel(),64);a=alg.resample25(np.asarray(s['ACC'],float)/64.,32)
 b=features.bp25(b,.5,4.,4);spec=np.zeros((n,4,1025),np.float32);ready=np.zeros(n,bool)
 for i in range(n):
  x=np.vstack([b[50*i:50*i+200],a[50*i:50*i+200].T]);assert x.shape==(4,200)
  if np.isfinite(x).all():spec[i]=features.fft_grid(x);ready[i]=True
 hist=np.maximum(np.arange(n)[:,None]+np.arange(-6,1),0);idx=np.flatnonzero(ready[hist].all(axis=1));out=np.full(n,np.nan)
 if len(idx):
  x=torch.as_tensor(spec,device=device);h=torch.as_tensor(hist,device=device,dtype=torch.long)
  out[idx]=np.mean(np.asarray([cnn.predict(p,x,h,idx,device) for p in weights],float),axis=0)
 return out

def main():
 root=P.cwd()/'NCHU_5090_A01';out=root/'outputs/X04_STAGE';shared=root.parent/'Shared_Data';assert not (root/'outputs/X04').exists()
 manifest=out/'SHA256SUMS.txt';original=manifest.read_text(encoding='utf-8-sig');entries=dict((n.strip(),h) for h,n in (l.split(None,1) for l in original.splitlines() if l.strip()));assert set(entries)=={'overlap_check.csv','windows_wesad_welch.csv'} and all(sha(out/n)==h for n,h in entries.items())
 assert not (out/'dalia_equivalence.csv').exists() and not (out/'windows_wesad_cnn.csv').exists()
 pre=load('pre_b',root/'src/x04/run.py');src=(root/'src/x04/run.py').read_text();prefix=src.split(" print('=== G2 LOCK SCHEMA ===')")[0];assert prefix!=src;ns={'__name__':'preflight'};exec(compile(prefix,'preflight','exec'),ns);ns['main']()
 m=pre.manifest(pre.R/'REPRO_SHA256SUMS.txt',pre.R);assert sha(root/'src/t04/locked.py')==m['src/t04/locked.py']
 ap=root/'src/x04/run_a.py';assert sha(ap)=='74445fdd3aec6a8d000d3d8c0dbe2e62f9f4f7c6b8733c355cee70f6355c90ca'
 a=load('a_verified',ap);alg,features,cnn,locked=modules(root);model=json.loads((root/'outputs/T03/model_final.json').read_text());ref=read(root/'outputs/T03/windows_dalia.csv');checks=[]
 for sid in ('S1','S2'):
  paths=list((shared/'extracted/PPG-DaLiA_UCI495').rglob(sid+'.pkl'));assert len(paths)==1
  got={int(r['window_i']):r for r in dalia_rows(paths[0],a,alg,locked,model)};expected={int(r['window_i']):r for r in ref if r['subject']==sid}
  for i in sorted(got.keys()|expected.keys()):
   x=got.get(i);y=expected.get(i);fields=['ecg_valid','HR_ECG','HR_PPG','n_rpeaks',*alg.FEATURES];bad=fields if x is None or y is None else [k for k in fields if not (x[k]==y[k] if k=='ecg_valid' else equal(x[k],y[k]))];checks.append(dict(subject=sid,window_i=i,status='FAIL' if bad else 'PASS',failed_fields=';'.join(bad)))
 write(out/'dalia_equivalence.csv',checks);fail=sum(r['status']=='FAIL' for r in checks);print('EQUIVALENCE_PASS',len(checks)-fail,'FAIL',fail)
 if fail:return 40
 import torch
 cnn.seed_all(20261121);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');mb=json.loads((root/'outputs/T03B/models_cnn_arm.json').read_text());cm=mb['cnn_combined'];tau=json.loads((root/'outputs/T03B/thresholds_t03b.json').read_text())['CNN']['COMBINED']['tau'];assert cm['features']==alg.FEATURES and tau==0.4502288417296061
 weights=[root/'outputs/T03B'/p for p in mb['final_cnn_weights']];assert len(weights)==7 and len(set(weights))==7
 rows=read(out/'windows_wesad_welch.csv');result=[]
 for sid in sorted({r['subject'] for r in rows},key=lambda x:int(x[1:])):
  p=list((shared/'extracted/WESAD_ICMI2018').rglob(sid+'.pkl'));assert len(p)==1;r=raw(p[0]);s=r['signal'];n=int(np.floor((min(len(s['chest']['ECG'])/700,len(s['wrist']['BVP'])/64,len(s['wrist']['ACC'])/32)-8)/2+1e-9))+1
  hr=cnn_path(r,n,alg,features,cnn,weights,device);rr=[q for q in rows if q['subject']==sid];scores=locked.infer(cm,[[num(q[k]) for k in cm['features']] for q in rr])
  for q,score in zip(rr,scores):
   i=int(q['window_i']);h=hr[i];refhr=num(q['HR_ECG']);result.append(dict(subject=sid,window_i=i,HR_CNN=h if np.isfinite(h) else '',score_CNN_COMBINED=score,err_CNN=abs(h-refhr) if q['ecg_valid']=='YES' and np.isfinite(h) and np.isfinite(refhr) else '',cnn_missing='NO' if np.isfinite(h) else 'YES'))
  print('CNN_WINDOWS',sid,len(rr))
 assert len(result)==len(rows) and len({(r['subject'],r['window_i']) for r in result})==len(rows)
 write(out/'windows_wesad_cnn.csv',result);assert all(sha(out/n)==h for n,h in entries.items());text=original.rstrip()+'\n'+''.join(f'{sha(out/n)}  {n}\n' for n in ('dalia_equivalence.csv','windows_wesad_cnn.csv'));tmp=manifest.with_suffix('.tmp');tmp.write_text(text,encoding='utf-8');os.replace(tmp,manifest);print(text,end='')
 (root/'reports/NCHU_5090_A01-X04-B_REPORT.md').open('x',encoding='utf-8').write(f'# X04-B\n\nEquivalence PASS={len(checks)} FAIL=0\nCNN windows={len(result)}\n\nDIRECTOR HANDOFF (PROJECT=NCHU_5090_A01, TASK=X04-B)\n');return 0
if __name__=='__main__':sys.exit(main())
