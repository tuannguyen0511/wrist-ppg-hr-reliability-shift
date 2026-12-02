import pathlib,sys,os,shutil,tempfile,zipfile,json,hashlib,subprocess,datetime
from .generate import generate,sha
COUNTS={'T05':32,'X01_HF1':78,'T03':10,'T03B':28,'T04':14,'T04_HF6':6}
def guard(event,args):
 if event=='open' and args:
  try:p=os.fsdecode(args[0]).replace('\\','/').lower()
  except TypeError:return
  if any(x in '/'+p for x in ['/shared_data/','/raw/','/extracted/']) or p.split('/')[-1] in ['hr.csv','ibi.csv']:raise RuntimeError('PROHIBITED_FILE '+p)
def verify(root):
 sys.addaudithook(guard);sys.path.insert(0,str(root/'src/t05'));import verify as old
 locks=old.verify(root);assert len(locks['g2'])==20
 result={}
 anchors={'T05': '23061291d2e10318b03b055e16372aa3bfd0c5b86b00c4731613216d20db70fc', 'X01_HF1': 'b0e494aab42239e0c6589dbec1afa5c5ea50291e662a3d8b886a5be190367573'}
 for task,n in COUNTS.items():
  folder=root/'outputs'/task;mf=folder/'SHA256SUMS.txt';lines=mf.read_text().splitlines();assert task not in anchors or sha(mf)==anchors[task];assert len(lines)==n;seen=set()
  for line in lines:
   h,rel=line.split(None,1);rel=rel.strip();p=folder/rel;assert p.resolve().is_relative_to(folder.resolve()) and not p.is_symlink() and rel not in seen;seen.add(rel);assert sha(p)==h,(task,rel)
  result[task]=sha(mf);print('PREFLIGHT_PASS',task,n)
 return result

def check(dest):
 try:import fitz
 except ImportError:raise RuntimeError('PyMuPDF required for PDF open test')
 for p in (dest/'figures').glob('*.pdf'):
  with fitz.open(p) as d:assert len(d)==1 and d[0].get_text().strip()
 for p in (dest/'tables').glob('*.csv'):
  if p.name.startswith(('S8_','S9_','S10_','S11_')):assert 'EXPLORATORY_POST_G3' in p.name and 'EXPLORATORY_POST_G3' in p.read_text()
 for p in (dest/'figures').glob('F[678]*.pdf'):
  with fitz.open(p) as d:assert 'EXPLORATORY_POST_G3' in d[0].get_text()
 print('PDF_OPEN_PASS')
def compare(a,b):
 for p in a.rglob('*.csv'):assert p.read_bytes()==(b/p.relative_to(a)).read_bytes(),p
 print('CSV_BYTE_IDENTICAL_PASS')
def main(root):
 root=pathlib.Path(root).resolve();assert root.name=='NCHU_5090_A01' and root.parent.name=='NCHU_5090_Research';assert 'FINAL ACCEPTANCE' in (root/'reports/NCHU_5090_A01-X01-HF1_DIRECTOR_DECISION.md').read_text(encoding='utf8');before=verify(root)
 dest=root/'outputs/T05_HF2';report=root/'reports/NCHU_5090_A01-T05-HF2_REPORT.md';bundle=root/'NCHU_5090_A01_T05_HF2_REVIEW_BUNDLE.zip';assert not any(p.exists() for p in [dest,report,bundle]);release=root/'release/NCHU_5090_A01_repro';assert (release/'run_all.py').is_file() and not (release/'run_all_t05_original.py').exists()
 with tempfile.TemporaryDirectory(dir=root/'outputs') as tmp:
  a=generate(root,pathlib.Path(tmp)/'a');b=generate(root,pathlib.Path(tmp)/'b');check(a);compare(a,b);assert verify(root)==before
  refs={};folder=root/'outputs/T05'
  for line in (folder/'SHA256SUMS.txt').read_text().splitlines():
   h,rel=line.split(None,1);rel=rel.strip()
   if not (a/rel).exists():refs[rel]={'source':'outputs/T05/'+rel,'sha256':h}
  (a/'unchanged_T05_references.json').write_text(json.dumps(refs,indent=2,sort_keys=True));(a/'FILE_OPEN_AUDIT.txt').write_text('Python audit hook active; prohibited open attempts cause failure.\n');(a/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(a).as_posix()}\n' for p in sorted(a.rglob('*')) if p.is_file() and p.name!='SHA256SUMS.txt'));shutil.copytree(a,dest)
 # Local workspace-linked extension: original release entrypoint retained.
 shutil.copy2(release/'run_all.py',release/'run_all_t05_original.py');shutil.copy2(root/'src/t05_hf2/repro.py',release/'run_all.py')
 subprocess.run([sys.executable,str(release/'run_all.py')],check=True,cwd=release)
 assert verify(root)==before
 report.write_text('# T05-HF2 presentation report\n\nPreflight, ledger, PDF open and CSV regeneration passed. Frozen manifests reverified. No new analysis. Local workspace-linked reproduction. Licence: LICENSE_TO_BE_CHOSEN_BY_TUAN.\n\nDIRECTOR HANDOFF: NCHU_5090_A01-T05-HF2|PRESENTATION_COMPLETE\n',encoding='utf8')
 with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(dest.rglob('*')):
   if p.is_file():z.write(p,p.relative_to(root).as_posix())
  z.write(report,report.relative_to(root).as_posix())
 print('REVIEW_BUNDLE',bundle,sha(bundle));print('T05_HF2_COMPLETE')
if __name__=='__main__':main(sys.argv[1])
