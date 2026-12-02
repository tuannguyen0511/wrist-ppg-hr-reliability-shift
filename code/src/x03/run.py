from pathlib import Path
import hashlib, csv, json, os, sys, zipfile, stat, shutil, urllib.request, re, datetime
R=Path.cwd(); A=R/'NCHU_5090_A01'; S=R/'Shared_Data'
sha=lambda p: hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert R.name=='NCHU_5090_Research' and A.is_dir()
assert sha(A/'plan/03_Addendum_A_post_G3.md').lower()=='005bdd18b648c4fd5f414963037d1d20ec4dfb3ddd6485d07de5185dc7abe49d'
print('ADDENDUM_HASH_PASS')
# No automatic acceptance or download while rights remain unresolved.
rights=S/'WESAD_X03_RIGHTS_CLEARANCE.json'
if not rights.exists():
 print('RIGHTS_NOT_CLEAR'); sys.exit(30)
c=json.loads(rights.read_text(encoding="utf-8-sig")); assert c['approved_by']=='Tuan' and c['version']=='ICMI2018' and c['download_without_acceptance'] is True and c['derived_table_redistribution_permitted'] is False
assert c['source_url']=='https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download'
assert (A/'reports/NCHU_5090_A01-X03_RIGHTS_DIRECTOR_DECISION.md').is_file()
for target in (A/'outputs/X03', A/'reports/NCHU_5090_A01-X03_REPORT.md', A/'NCHU_5090_A01_X03_REVIEW_BUNDLE.zip'):
 assert not target.exists(), target
raw=S/'raw'/('WESAD_'+c['version']); ext=S/'extracted'/raw.name
raw.mkdir(parents=True,exist_ok=True); z=raw/'WESAD.zip'
def valid_zip(p):
 return 1_800_000_000 <= p.stat().st_size <= 3_300_000_000 and zipfile.is_zipfile(p)
try:
 if not z.exists():
  tmp=z.with_suffix('.part'); urllib.request.urlretrieve(c['source_url'],tmp)
  if not valid_zip(tmp): raise ValueError('invalid archive or size')
  tmp.rename(z)
 if not valid_zip(z): raise ValueError('invalid archive or size')
except Exception as e:
 print('DOWNLOAD_FAILED',type(e).__name__)
 print('Tuan: download WESAD.zip from https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html into Shared_Data/raw/WESAD_ICMI2018/WESAD.zip and rerun.')
 sys.exit(32)
h=sha(z); mf=raw/'SHA256SUMS.txt'; content=f'{h}  WESAD.zip\n'
if mf.exists(): assert mf.read_text()==content
else: mf.write_text(content)
for p in raw.rglob('*'):
 if p.is_file(): p.chmod(stat.S_IREAD)
if not ext.exists():
 stage=ext.with_name(ext.name+'.staging'); stage.mkdir(parents=True,exist_ok=False)
 with zipfile.ZipFile(z) as f:
  for i in f.infolist():
   p=stage/i.filename; assert p.resolve().is_relative_to(stage.resolve()) and not stat.S_ISLNK(i.external_attr>>16)
   if p.name.lower() in ('hr.csv','ibi.csv'): continue
   if i.is_dir(): p.mkdir(parents=True,exist_ok=True); continue
   p.parent.mkdir(parents=True,exist_ok=True)
   with f.open(i) as src,p.open('xb') as dst: shutil.copyfileobj(src,dst)
 stage.rename(ext)
reg=S/'DATA_SOURCE_REGISTRY.md'; entry=f'\n## {raw.name}\nSource: {c["source_url"]}\nBytes: {z.stat().st_size}\nSHA256: {h}\n'
if not reg.exists() or entry not in reg.read_text(encoding='utf8'):
 with reg.open('a',encoding='utf8') as f:f.write(entry)
# Exact path and independently recorded manifest hashes.
import importlib.util, numpy as np, pickle
hf=A/'src/t02_hf4/hf4.py'; hh=sha(hf)
for rel, expected in [
 ('release/NCHU_5090_A01_repro/REPRO_SHA256SUMS.txt','26b1c8b47535e3d9440649ad7dc0f35ca7b0ebc99fe5c8821f41254cf16db483'),
 ('.t05_hf2_recovery/manifest_v2_h7e80nfg/REPRO_SHA256SUMS.original.txt','d52c0490b0d6243bbb5f247d70fb479b1671ba13c1d037869cf6ce98846215e1')]:
 m=A/rel; assert sha(m)==expected, 'MANIFEST_HASH_FAIL'
 entries=[x.split(None,1) for x in m.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
 anchors=[x[0].lower() for x in entries if len(x)==2 and x[1].strip().lstrip('*').replace(chr(92),'/')=='src/t02_hf4/hf4.py']
 assert anchors==[hh], 'HF4_HASH_FAIL'
assert hh=='50c53b11665c598b1f8fd6e26aa1c110ce0b26617999ad33dc259f70b08ece16'
print('HF4_HASH_PASS',hh)
sys.path.insert(0,str(hf.parent))
spec=importlib.util.spec_from_file_location('hf4',hf); mod=importlib.util.module_from_spec(spec); sys.modules['hf4']=mod; spec.loader.exec_module(mod)
from hf4 import support_from_finite, ecg_defect_runs, ecg_session_metrics
rows=[]; tech=[]; subjects=set()
for p in sorted(ext.rglob('S*.pkl')):
 if not re.fullmatch(r'S[0-9]+',p.stem): continue
 sid=p.stem; assert sid not in subjects; subjects.add(sid)
 with p.open('rb') as f:d=pickle.load(f,encoding='latin1')
 label=np.asarray(d['label']).ravel(); assert len(label) and np.isfinite(label).all()
 for loc,key,fs in [('wrist','BVP',64),('wrist','ACC',32),('chest','ECG',700)]:
  x=np.asarray(d['signal'].get(loc,{}).get(key,[])); n=len(x); bad=~np.isfinite(x.reshape(n,-1)).all(axis=1) if n else np.array([],dtype=bool)
  starts=np.flatnonzero(np.diff(np.r_[False,bad,False].astype(int))==1); ends=np.flatnonzero(np.diff(np.r_[False,bad,False].astype(int))==-1)
  rows.append(dict(subject=sid,signal=key,present=bool(n),samples=n,duration_s=n/fs,nonfinite_samples=int(bad.sum()),missing_segments=json.dumps(list(zip(starts.tolist(),ends.tolist()))),labels=json.dumps(np.unique(label).tolist()),timestamp_gaps='NOT_REPORTED'))
  if key=='ECG':
   v=x.astype(float).ravel(); assert len(v)==n
   t=np.arange(n,dtype=float)*1000./700
   pre=(support_from_finite(t,v,700),*ecg_defect_runs(t,v,700))
   cuts=np.r_[0,np.flatnonzero(label[1:]!=label[:-1])+1,len(label)]
   for k,(a,b) in enumerate(zip(cuts[:-1],cuts[1:]),1):
    metrics=ecg_session_metrics(t,v,700,a*1000./700,b*1000./700,precomputed=pre)
    tech.append(dict(subject=sid,segment=k,label=int(label[a]),start_index=int(a),end_index=int(b),duration_s=(b-a)/700,clock='nominal sample index; observed packet loss NOT_REPORTED',**metrics))
 print('SUBJECT_TECHNICAL_COMPLETE',len(subjects))
assert len(subjects)==15 and len(rows)==45
print('SUBJECT_COUNT_PASS=15')
# Read local documentation, retain evidence locally only.
def doc_text(p):
 if p.suffix.lower()=='.pdf':
  import pymupdf
  with pymupdf.open(p) as doc:return [(f'page {i+1}',page.get_text()) for i,page in enumerate(doc)]
 return [('line '+str(i),line) for i,line in enumerate(p.read_text(encoding='utf-8-sig',errors='replace').splitlines(),1)]
paths=[p for p in ext.rglob('*') if p.is_file() and 'readme' in p.name.lower() and p.suffix.lower() in ('.pdf','.txt','.md')]
dalia=[p for p in S.rglob('*') if p.is_file() and 'dalia' in str(p).lower() and 'readme' in p.name.lower() and p.suffix.lower() in ('.pdf','.txt','.md')]
evidence=[]
for p in paths+dalia:
 for section,txt in doc_text(p):
  for line in txt.splitlines():
   if re.search(r'respiban|empatica|firmware|synchron|tap|precision|baseline|amusement|stress|meditation|exclu|subject|700|64 hz|32 hz|overlap',line,re.I):evidence.append((str(p.relative_to(R)),section,line))
out=A/'outputs/X03'; out.mkdir(parents=True,exist_ok=False)
for name,data in [('availability.csv',rows),('ecg_technical.csv',tech)]:
 with (out/name).open('x',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(out/'documentation_evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf8')
(out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(out.iterdir())),encoding='utf8')
report=A/'reports/NCHU_5090_A01-X03_REPORT.md'
text=f"""# X03 intake audit

Rights: Tuan approved ICMI2018; NO_REDISTRIBUTION.
Source: {c['source_url']}
Archive bytes: {z.stat().st_size}; SHA256: {h}
Frozen HF4 SHA256: {hh}; exact path verified against both pinned release manifests.

| Item | Finding | Evidence |
|---|---|---|
| Wrist | Empatica E4; BVP 64 Hz; ACC 32 Hz | SOURCE_SUPPORTED, Schmidt et al. pp. 401–402 |
| Chest | RespiBAN Professional; ECG 700 Hz | SOURCE_SUPPORTED, Schmidt et al. pp. 401–402 |
| Synchronisation | Manual double tap | SOURCE_SUPPORTED, Sec. 3.3 |
| Precision | NOT_REPORTED in paper | Sec. 3.3 |
| Protocol | baseline 20 min; amusement 392 s; TSST approximately 10 min; rest 10 min; two meditation periods 7 min each | SOURCE_SUPPORTED, Sec. 3.3 |
| Subjects | 17 recruited, 15 retained; two sensor malfunctions | SOURCE_SUPPORTED, Sec. 3.1 |
| DaLiA device comparison | Local evidence extracted; manual verification pending | Local documentation evidence |
| Firmware and overlap | NOT_REPORTED in paper; local evidence review pending | Local documentation evidence |

Schmidt et al., Introducing WESAD, ICMI 2018, pp. 400–408. DOI 10.1145/3242969.3242985; DOI_NOT_VERIFIED on publisher page.

Local readmes found: WESAD {len(paths)}, DaLiA {len(dalia)}. Evidence retained on PC only; documentation adjudication pending.

Availability: {len(subjects)} subjects, {len(rows)} signal records, {len(tech)} ECG label segments. Per-subject tables remain on PC. Nominal sample clock cannot establish observed packet loss. File-extrema plateaus are not confirmed ADC clipping. No HR, R-R, error, score or model computed.

DIRECTOR HANDOFF
PROJECT=NCHU_5090_A01
TASK=X03
STATUS=TECHNICAL_INTAKE_COMPLETE_DOCUMENTATION_REVIEW_PENDING
NO_REDISTRIBUTION=YES
"""
report.write_text(text,encoding='utf8')
assert sha(hf)==hh
with zipfile.ZipFile(A/'NCHU_5090_A01_X03_REVIEW_BUNDLE.zip','x',zipfile.ZIP_DEFLATED) as f:f.write(report,report.relative_to(A))
print('BUNDLE_REPORT_ONLY_PASS')
print('X03_TECHNICAL_INTAKE_COMPLETE_DOCUMENTATION_REVIEW_PENDING')
