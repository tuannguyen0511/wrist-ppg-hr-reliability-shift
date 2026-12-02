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
c=json.loads(rights.read_text(encoding='utf-8-sig')); assert c['approved_by']=='Tuan' and c['version']=='ICMI2018' and c['download_without_acceptance'] is True and c['derived_table_redistribution_permitted'] is False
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
# Verify exact frozen source before importing. No fallback thresholds.
import ast, inspect, importlib.util
hf=A/'src/t02_hf4/hf4.py'; hh=sha(hf); anchors=[]
for m in A.rglob('*SHA256SUMS*.txt'):
 if 't02_hf4' not in str(m).lower(): continue
 for line in m.read_text(encoding='utf-8-sig').splitlines():
  parts=line.split(None,1)
  if len(parts)==2 and parts[1].strip().replace('\\','/').endswith('hf4.py'):
   anchors.append(parts[0].lower())
assert anchors and set(anchors)=={hh}, 'HF4_FROZEN_HASH_NOT_VERIFIED'
print('HF4_HASH_PASS',hh)
sys.path.insert(0,str(hf.parent))
spec=importlib.util.spec_from_file_location('hf4',hf); mod=importlib.util.module_from_spec(spec); sys.modules['hf4']=mod; spec.loader.exec_module(mod)
from hf4 import support_from_finite, ecg_defect_runs, ecg_session_metrics
# Discover the exact local API and call pattern, rather than guessing signatures.
# Emit source-only adapter evidence if the local interface cannot be mapped safely.
import numpy as np
import pickle
import inspect
for fn in (support_from_finite,ecg_defect_runs,ecg_session_metrics):
 print('FROZEN_API',fn.__name__,inspect.signature(fn))
print('FROZEN_PROCESS_SOURCE_BEGIN')
print(inspect.getsource(mod.process_dalia_subject))
print('FROZEN_PROCESS_SOURCE_END')
print('HF4_ADAPTER_MAPPING_REQUIRED')
sys.exit(31)
import numpy as np
import pickle
# Only official locally acquired pickle files. No HR/IBI CSV access.
rows=[]; tech=[]
for p in sorted(ext.rglob('S*.pkl')):
 with p.open('rb') as f:d=pickle.load(f,encoding='latin1')
 label=np.asarray(d['label']).ravel(); sid=p.stem
 for loc,key,fs in [('wrist','BVP',64),('wrist','ACC',32),('chest','ECG',700)]:
  x=np.asarray(d['signal'].get(loc,{}).get(key,[])); n=len(x); bad=~np.isfinite(x.reshape(n,-1)).all(axis=1) if n else np.array([],dtype=bool)
  starts=np.flatnonzero(np.diff(np.r_[False,bad,False].astype(int))==1); ends=np.flatnonzero(np.diff(np.r_[False,bad,False].astype(int))==-1)
  rows.append(dict(subject=sid,signal=key,present=bool(n),samples=n,duration_s=n/fs,nonfinite_samples=int(bad.sum()),missing_segments=json.dumps(list(zip(starts.tolist(),ends.tolist()))),labels=json.dumps(np.unique(label).tolist()),timestamp_gaps='NOT_REPORTED'))
  if key=='ECG':tech.append(dict(subject=sid,flatline='NOT_EVALUATED',clipping='NOT_EVALUATED',sampling_continuity='NOT_EVALUATED'))
assert len({r['subject'] for r in rows})==15
# Discover documentation without opening raw recordings or frozen binary outputs.
docs=[p for p in ext.rglob('*') if p.is_file() and 'readme' in p.name.lower()]
dalia=[p for p in S.rglob('*') if p.is_file() and 'dalia' in str(p).lower() and 'readme' in p.name.lower()]
criteria=[p for p in A.rglob('*') if p.is_file() and p.suffix.lower() in ('.md','.txt','.json','.py') and ('hf4' in str(p).lower() or 'hf4' in p.name.lower()) and 't02' in str(p).lower()]
# Do not infer numerical criteria or execute an unknown frozen evaluator.
out=A/'outputs/X03'; out.mkdir(parents=True,exist_ok=False)
for name,data in [('availability.csv',rows),('ecg_technical.csv',tech)]:
 with (out/name).open('x',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
report=A/'reports/NCHU_5090_A01-X03_REPORT.md'; report.parent.mkdir(exist_ok=True)
with report.open('x',encoding='utf8') as f:
 f.write('# X03 intake audit (partial)\n\nRights clearance: '+json.dumps(c)+'\n\nArchive SHA256: '+h+'\n\nDocumentation candidates (local review required):\n'+ '\n'.join(str(p.relative_to(R)) for p in docs+dalia+criteria)+'\n\nPaper: Schmidt et al., ICMI 2018, pp. 400–408, DOI 10.1145/3242969.3242985 (publisher verification unavailable). Sec. 3.2: E4 BVP 64 Hz, ACC 32 Hz; RespiBAN Professional ECG 700 Hz. Sec. 3.3: manual double tap; precision NOT_REPORTED. Firmware and overlap NOT_REPORTED.\n\nECG frozen criteria not mapped; no thresholds invented. Availability is nominal aligned-array duration, not proof of raw sampling continuity.\n\nDIRECTOR HANDOFF\nPROJECT=NCHU_5090_A01\nTASK=X03\nSTATUS=PARTIAL_CRITERIA_MAPPING_REQUIRED\n')
(out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(out.glob('*.csv'))))
# No subject tables in a transferable bundle until explicit redistribution permission.
with zipfile.ZipFile(A/'NCHU_5090_A01_X03_REVIEW_BUNDLE.zip','x',zipfile.ZIP_DEFLATED) as f:
 f.write(report,report.relative_to(A))
 if c.get('derived_table_redistribution_permitted') is True:
  for p in out.iterdir(): f.write(p,p.relative_to(A))
print('X03_PARTIAL_CRITERIA_MAPPING_REQUIRED');sys.exit(31)
