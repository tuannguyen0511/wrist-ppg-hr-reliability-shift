import os,sys,json,hashlib,csv,time,subprocess,re, pathlib
from pathlib import Path as P
os.environ['TF_USE_LEGACY_KERAS']='1';os.environ['WANDB_MODE']='disabled'
root=P.cwd(); shared=root.parent/'Shared_Data'; tools=root/'.x06_tools'; source=tools/'BeliefPPG'; sys.path.insert(0,str(source))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):
 if sha(p).lower()!=h.lower():raise RuntimeError('HASH_FAIL '+str(p))
def preflight():
 check(root/'plan/05_Addendum_C_SOTA_estimator.md','DB3C310291F83804F17E40FF132FBDF5E820614180E9AC55695135CF42253CFB')
 check(tools/'BeliefPPG_source.zip','4ac90f9a31401bdae05e6329c086cffb8f8ac5aee25cd7eb5b80b13bd1e2bab1')
 import zipfile
 with zipfile.ZipFile(tools/'BeliefPPG_source.zip') as z:
  for n in z.namelist():
   if not n.endswith('/') and (source/n).read_bytes()!=z.read(n):raise RuntimeError('SOURCE_CHANGED '+n)
 lock=root/'release/NCHU_5090_A01_repro/G2_LOCKS.json';check(lock,'bbd5674fcf41fdb829f86babc80e8b62d0e4a48930c56299e4ebe658c5b3ff71');g=json.loads(lock.read_text());
 for k in ['outputs/T03/loso_folds.json','outputs/T03/SHA256SUMS.txt']:check(root/k,g[k])
 for line in (root/'outputs/T03/SHA256SUMS.txt').read_text().splitlines():
  h,n=line.split(maxsplit=1);check(root/'outputs/T03'/n.strip().lstrip('*'),h)
 mf=shared/'checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv'; digest=sha(mf)
 # Find independent recorded digest in registry/T02 text evidence only.
 candidates=list(shared.glob('DATA_SOURCE_REGISTRY*'))+list((shared/'checksums').glob('DATA_SOURCE_REGISTRY*'))+list(root.glob('DATA_SOURCE_REGISTRY*'))+list((root/'configs').glob('DATA_SOURCE_REGISTRY*'))+list((root/'plan').glob('DATA_SOURCE_REGISTRY*'))+list((root/'outputs').glob('T02*/**/*manifest*'))+list((root/'reports').glob('*T02*'))
 anchors=[]
 for p in candidates:
  if p.is_file() and p.suffix.lower() in ('.json','.md','.txt','.tsv','.csv','.yaml') and p.stat().st_size<5000000 and p.resolve()!=mf.resolve():
   s=p.read_text(encoding='utf-8-sig',errors='replace');
   if mf.name in s and digest in s.lower():anchors.append(str(p))
 if not anchors:raise RuntimeError('TRUSTED_DALIA_MANIFEST_SHA_NOT_FOUND')
 folder=shared/'extracted/PPG-DaLiA_UCI495'; seen=set()
 for e in csv.DictReader(mf.open(encoding='utf-8-sig'),delimiter='\t'):
  rel=P(e['path']);p=folder/rel
  if rel.is_absolute() or '..' in rel.parts or not p.resolve().is_relative_to(folder.resolve()):raise RuntimeError('UNSAFE_PATH')
  if p.name.lower() in ('hr.csv','ibi.csv'):continue
  check(p,e['sha256']);assert p.stat().st_size==int(e['size_bytes']);seen.add(p.resolve())
 paths={f'S{i}':folder/f'inner_data/PPG_FieldStudy/S{i}/S{i}.pkl' for i in range(1,16)}
 assert all(p.resolve() in seen for p in paths.values());print('DALIA_MANIFEST_PASS',digest,flush=True)
 folds=json.loads((root/'outputs/T03/loso_folds.json').read_text());assert {f['held_out'] for f in folds}==set(paths) and len(folds)==15
 for f in folds:assert set(f['train_subjects'])==set(paths)-{f['held_out']}
 return paths,folds

def main():
 import tensorflow as tf
 from adapter import arrays,load
 from train_eval import generate_loso_split,set_seed,limit_memory_growth
 from beliefppg.util.args import parse_args
 from beliefppg.datasets.pipeline_generator import join_sessions
 from beliefppg.model.belief_ppg import build_belief_ppg
 from beliefppg.model.binned_regression_loss import BinnedRegressionLoss
 from beliefppg.model.prior_layer import PriorLayer
 from beliefppg.util.augmentations import add_augmentations
 from beliefppg.util.callbacks import get_callbacks
 import numpy as np,pandas as pd
 args=parse_args();limit_memory_growth();set_seed(args.seed)
 paths,folds=preflight()
 def ds(a):return tf.data.Dataset.from_tensor_slices(a)
 def fit(train,val):
  tr=add_augmentations(join_sessions(train,True).cache().shuffle(5000),args)
  m=build_belief_ppg(7,64,64);m.compile(optimizer=tf.optimizers.Adam(.00025),loss=BinnedRegressionLoss(64,.5,3.5,1.5))
  t=time.perf_counter();m.fit(tr.batch(128),validation_data=join_sessions(val,False).cache().batch(128),epochs=1,verbose=0,callbacks=get_callbacks(50,False));return m,time.perf_counter()-t
 # Synthetic test uses one training and one validation recording; no independent test fold possible with two subjects.
 def synth(k):
  t=np.arange(64*40)/64;u=np.arange(32*40)/32;n=17
  return arrays(np.sin(2*np.pi*(1.2+k*.1)*t),np.stack([np.sin(2*np.pi*u+j) for j in range(3)],1),70+k+np.sin(np.arange(n)/3),n)
 a,b=synth(0),synth(1);m,_=fit([ds(a)],[ds(b)])
 prior=PriorLayer(64,.5,3.5,is_online=True,return_probs=False,uncert='entropy');prior.fit_layer([a[1]],distr='gauss'); inf=tf.keras.Model(m.input,prior(m.output)); pred,unc=inf.predict(ds(b).batch(128),verbose=0);assert len(pred)==len(b[1]) and np.isfinite(pred).all() and np.isfinite(unc).all();print('SYNTHETIC_EPOCH_PASS MATCHED=17 UNMATCHED=0',flush=True)
 tf.keras.backend.clear_session();set_seed(args.seed)
 table=pd.read_csv(root/'outputs/T03/windows_dalia.csv',usecols=['subject','window_i','t_start_s']); counts={}
 for s,g in table.groupby('subject'):
  i=g.window_i.to_numpy();assert np.array_equal(i,np.arange(len(i))) and np.array_equal(g.t_start_s,2*i);counts[s]=len(i)
 assert set(counts)==set(paths);print('FULL_GRID_PASS',flush=True)
 ids=sorted(paths);splits=generate_loso_split(ids);tr,va,te=next(f for f in splits if list(f[2])==['S1']);assert set(tr)|set(va)==set(next(f['train_subjects'] for f in folds if f['held_out']=='S1'))
 device=str(tf.config.list_physical_devices('GPU')) if tf.config.list_physical_devices('GPU') else 'CPU';print('GPU_DEVICE='+device,flush=True)
 locktext=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True);(tools/'requirements.lock').write_text(locktext)
 cfg={'commit':'751cf56f30244d715fdda424cd94f91817beac44','license':(source/'LICENSE').read_text(),'device':device,'platform':sys.platform,'requirements.lock':locktext,'deviation':'OPS-10 (BeliefPPG context padding = OPS-08)','validation':list(va)}
 (root/'configs').mkdir(exist_ok=True);p=root/'configs/X06_beliefppg_env.json';assert not p.exists();p.write_text(json.dumps(cfg,indent=2))
 train=[ds(load(paths[s],counts[s])) for s in tr];val=[ds(load(paths[s],counts[s])) for s in va];_,sec=fit(train,val);print(f'SEC_PER_EPOCH={sec:.6f}\nETA_HOURS={sec*10000*16/3600:.6f}\nETA_BASIS=MAX_EPOCHS_EXTRAPOLATION_NOT_EARLY_STOP_ESTIMATE\nX06_A1_TIMING_COMPLETE',flush=True)
if __name__=='__main__':main()
