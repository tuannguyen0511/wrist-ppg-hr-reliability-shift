import hashlib,json,csv,sys,re,pathlib
P=pathlib.Path
root=P.cwd(); shared=root.parent/'Shared_Data'; out=root/'outputs/X06_STAGE'; cfg=root/'configs/X06_beliefppg_env.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def check(p,h):
 if sha(p).lower()!=h.lower():raise RuntimeError('HASH_FAIL '+str(p))
check(root/'plan/05_Addendum_C_SOTA_estimator.md','DB3C310291F83804F17E40FF132FBDF5E820614180E9AC55695135CF42253CFB')
locks=root/'release/NCHU_5090_A01_repro/G2_LOCKS.json'
check(locks,'bbd5674fcf41fdb829f86babc80e8b62d0e4a48930c56299e4ebe658c5b3ff71')
g=json.loads(locks.read_text());assert len(g)==20
for k,v in g.items():check(root/k,v)
print('G2_PASS 20/20',flush=True)
check(root/'src/t03/algorithms.py','4393d9c3f69d7e6dee1725e8f0293e57c2052e23246ddcf6106205438af787e2')
mf=shared/'checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv'
# Require an independently recorded digest, not a self-generated trust anchor.
expected=sys.argv[1] if len(sys.argv)>1 else ''
if not re.fullmatch('[0-9a-fA-F]{64}',expected):
 print('STOP: TRUSTED_DALIA_MANIFEST_SHA_REQUIRED',flush=True);sys.exit(21)
check(mf,expected)
folder=shared/'extracted/PPG-DaLiA_UCI495'; entries=list(csv.DictReader(mf.open(encoding='utf-8',newline=''),delimiter='\t')); assert entries
seen=set()
for e in entries:
 rel=P(e['path']);assert not rel.is_absolute() and '..' not in rel.parts
 if rel.name.lower() in ('hr.csv','ibi.csv'):raise RuntimeError('PROHIBITED_FILE')
 p=folder/rel;assert p.resolve().is_relative_to(folder.resolve());assert p.stat().st_size==int(e['size_bytes']);check(p,e['sha256']);seen.add(rel.as_posix())
assert seen=={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
print('DALIA_MANIFEST_PASS',flush=True)
print('STOP: UPSTREAM_TRAINING_ADAPTER_NOT_VALIDATED',flush=True);sys.exit(29)
