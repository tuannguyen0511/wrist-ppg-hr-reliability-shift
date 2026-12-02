import os,sys,json,hashlib,csv,time,subprocess,re, pathlib
from pathlib import Path as P
os.environ['TF_USE_LEGACY_KERAS']='1';os.environ['WANDB_MODE']='disabled'
root=P.cwd(); shared=root.parent/'Shared_Data'; tools=root/'.x06_tools'; source=tools/'BeliefPPG'; sys.path.insert(0,str(source))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):
 if sha(p).lower()!=h.lower():raise RuntimeError('HASH_FAIL '+str(p))
LOCK_SHA='358f5b014c92bff966eeea8dba0fde9c5f5dcd066c4f75008a2072422699d1c1'
LOCK_LABEL='PROSPECTIVE LOCK (X06, 2026-11-25, Director-verified)'
def verify_dalia(folder,mf,expected_sha=LOCK_SHA):
 check(mf,expected_sha)
 paths={f'S{i}':folder/f'inner_data/PPG_FieldStudy/S{i}/S{i}.pkl' for i in range(1,16)}
 wanted={p.relative_to(folder).as_posix():s for s,p in paths.items()}
 seen=set()
 with mf.open(encoding='utf-8-sig',newline='') as f:
  for e in csv.DictReader(f,delimiter='\t'):
   rel=pathlib.PurePosixPath(e['path'].replace('\\','/'))
   if rel.is_absolute() or '..' in rel.parts or ':' in str(rel):raise RuntimeError('UNSAFE_MANIFEST_PATH')
   name=rel.as_posix()
   if name not in wanted:continue
   if name in seen:raise RuntimeError('DUPLICATE_SUBJECT_ENTRY '+name)
   p=paths[wanted[name]]
   if not p.resolve().is_relative_to(folder.resolve()) or not p.is_file():raise RuntimeError('SUBJECT_PATH_FAIL '+name)
   if p.stat().st_size!=int(e['size_bytes']):raise RuntimeError('SUBJECT_SIZE_FAIL '+name)
   check(p,e['sha256']);seen.add(name)
 if seen!=set(wanted):raise RuntimeError('SUBJECT_MANIFEST_FILESET_FAIL')
 observed={p.relative_to(folder).as_posix() for p in folder.rglob('S*.pkl') if p.is_file()}
 if observed!=set(wanted):raise RuntimeError('SUBJECT_DISK_FILESET_FAIL')
 return paths

def register_lock():
 record={'label':LOCK_LABEL,'manifest_sha256':LOCK_SHA,'historical_anchor':False,'manifest':'Shared_Data/checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv','raw_archive_historical_sha256':'5772387956e34e2e2dc4c2ddbeb98cb70569d5112fa4c13ee98a17680b84a1f3','director_reported_entries_verified':78,'director_reported_extra_files':0,'x06_verified_subject_pickles':15,'basis':'Director ruling 2026-11-25, X06-A1-T, Option B'}
 p=root/'configs/X06_dalia_prospective_lock.json'
 if p.exists():
  if json.loads(p.read_text(encoding='utf-8'))!=record:raise RuntimeError('PROSPECTIVE_LOCK_CONFLICT')
 else:
  with p.open('x',encoding='utf-8') as f:json.dump(record,f,indent=2);f.write('\n')
 print(LOCK_LABEL,flush=True)
 print('DALIA_MANIFEST_SHA_PASS='+LOCK_SHA,flush=True)
 print('DALIA_SUBJECT_PICKLES_PASS=15/15',flush=True)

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
  h,n=line.split(maxsplit=1); n=n.strip().lstrip('*'); p=root/n if n.startswith('outputs/') else root/'outputs/T03'/n
  if p.name=='windows_dalia.csv':check(p,h);break
 else:raise RuntimeError('GRID_HASH_NOT_FOUND')
 mf=shared/'checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv'
 folder=shared/'extracted/PPG-DaLiA_UCI495'
 paths=verify_dalia(folder,mf)
 folds=json.loads((root/'outputs/T03/loso_folds.json').read_text());assert {f['held_out'] for f in folds}==set(paths) and len(folds)==15
 for f in folds:assert set(f['train_subjects'])==set(paths)-{f['held_out']}
 register_lock()
 return paths,folds

