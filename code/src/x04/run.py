from decimal import Decimal
import ast, hashlib, json, re, sys, zipfile
from pathlib import Path
A=Path.cwd()/'NCHU_5090_A01'; S=A.parent/'Shared_Data'; R=A/'release/NCHU_5090_A01_repro'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(ok,rc,msg):
 if not ok: print(msg);sys.exit(rc)
def manifest(p,base):
 rows={}
 for line in p.read_text(encoding='utf-8-sig').splitlines():
  if not line.strip():continue
  h,n=line.split(None,1);n=n.strip().lstrip('*').replace('\\','/')
  q=(base/n).resolve();check(q.is_relative_to(base.resolve()) and q.name.lower() not in ('hr.csv','ibi.csv'),29,'UNSAFE_PATH')
  check(n not in rows and re.fullmatch('[0-9a-fA-F]{64}',h),29,'INVALID_MANIFEST');rows[n]=h.lower()
 return rows
def main():
 check(A.is_dir() and A.parent.name=='NCHU_5090_Research',20,'PROJECT_GUARD_FAIL')
 check(not (A/'outputs/X04').exists(),26,'X04_ALREADY_EXISTS')
 check(sha(A/'plan/04_Addendum_B_WESAD.md')=='9433daeee1e48168288345d7d6a2f6904128f57224ef6b74f4fcdb12c6377bad',21,'ADDENDUM_HASH_FAIL');print('ADDENDUM_B_HASH_PASS')
 for name,count in [('T04',14),('T03',10),('T03B',28),('X01_HF1',78)]:
  b=A/'outputs'/name; m=manifest(b/'SHA256SUMS.txt',b);check(len(m)==count and all(sha(b/n)==h for n,h in m.items()),23,'FROZEN_TABLE_FAIL '+name);print('FROZEN_TABLE_PASS',name,count)
 locks=json.loads((R/'G2_LOCKS.json').read_text(encoding='utf-8-sig'))
 check(len(locks)==20,22,'G2_COUNT_FAIL')
 for n,h in locks.items():
  q=(A/n).resolve();check(q.is_relative_to(A.resolve()) and q.name.lower() not in ('hr.csv','ibi.csv'),22,'G2_PATH_FAIL');check(sha(q)==h.lower(),22,'G2_HASH_FAIL '+n)
 print('G2_LOCKS_PASS 20/20')
 tau=json.loads((A/'outputs/T03/thresholds.json').read_text(encoding='utf-8-sig'),parse_float=Decimal)['COMBINED']['tau']
 check(tau==Decimal('0.2284122303600185'),22,'TAU_FROZEN_VALUE_FAIL')
 check(tau.quantize(Decimal('0.00001'))==Decimal('0.22841'),22,'TAU_DISPLAY_FAIL')
 print('TAU_FROZEN_VALUE_PASS',tau,'DISPLAY=0.22841')
 z=S/'raw/WESAD_ICMI2018/WESAD.zip';check(sha(z)=='5e15d2606adf16d819ba535c1786d92e94bae5ff5392f7ae01fb63f9938fd71c',25,'WESAD_HASH_FAIL')
 c=json.loads((S/'WESAD_X03_RIGHTS_CLEARANCE.json').read_text(encoding='utf-8-sig'));check(c.get('approved_by')=='Tuan' and c.get('version')=='ICMI2018' and c.get('derived_table_redistribution_permitted') is False and c.get('download_without_acceptance') is True,25,'RIGHTS_FAIL')
 with zipfile.ZipFile(z) as f: ids={Path(n).stem for n in f.namelist() if re.fullmatch(r'S\d+\.pkl',Path(n).name)}
 check(len(ids)==15,25,'SUBJECT_COUNT_FAIL');print('WESAD_HASH_RIGHTS_SUBJECT_COUNT_PASS')
 m=manifest(R/'REPRO_SHA256SUMS.txt',R); sources=[n for n in m if n.startswith(('src/t03/','src/t03b/','src/t02_hf4/')) and n.endswith('.py')];check(all(n in sources for n in ['src/t03/algorithms.py','src/t03/pipeline.py','src/t02_hf4/hf4.py']),24,'SOURCE_MISSING')
 for n in sources:check(sha(A/n)==m[n],24,'SOURCE_HASH_FAIL '+n)
 print('SOURCE_HASH_PASS',len(sources))
 print('=== G2 LOCK SCHEMA ===');print(json.dumps(locks,indent=2))
 for n in sources:
  s=(A/n).read_text(encoding='utf-8-sig');ast.parse(s);print('=== VERIFIED SOURCE',n,'===');print(s)
 print('=== ADDENDUM B ===');print((A/'plan/04_Addendum_B_WESAD.md').read_text(encoding='utf-8-sig'))
 print('PREFLIGHT_ONLY: analysis adapter not implemented; no analysis executed');print('OUTPUT_X04_CREATED=NO');sys.exit(29)
if __name__=='__main__':
 try:main()
 except Exception as e:print('PREFLIGHT_EXCEPTION',type(e).__name__,str(e));sys.exit(29)
