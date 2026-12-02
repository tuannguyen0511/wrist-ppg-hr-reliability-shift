#!/usr/bin/env python3
"""X01 strict source-only preflight. No raw dataset access."""
import hashlib,importlib.util,os,pathlib,re,sys

PID='NCHU_5090_A01'
ADDENDUM_HASH='005bdd18b648c4fd5f414963037d1d20ec4dfb3ddd6485d07de5185dc7abe49d'

def sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def require(ok,reason):
 if not ok: raise RuntimeError(reason)

def install_raw_guard():
 """Installed before opening the Addendum or any research input."""
 def aud(event,args):
  if event!='open' or not args:return
  try:p=os.fsdecode(args[0]).replace('\\','/').lower()
  except (TypeError,ValueError):return
  if '/shared_data/' in p or '/raw/' in p or '/extracted/' in p or p.endswith('/hr.csv') or p.endswith('/ibi.csv'):
   raise RuntimeError('X01_PROHIBITED_RAW_HR_IBI_OPEN:'+p)
 sys.addaudithook(aud)

def load_t05_verifier(root):
 p=root/'src/t05/verify.py'
 require(p.is_file(),'X01_T05_VERIFIER_NOT_INSTALLED')
 spec=importlib.util.spec_from_file_location('t05_verify_x01',p)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module

def preflight(root):
 root=pathlib.Path(root).resolve()
 require(root.name==PID and root.parent.name=='NCHU_5090_Research','X01_PROJECT_ROOT_UNEXPECTED')
 addendum=root/'plan/03_Addendum_A_post_G3.md'
 require(addendum.is_file(),'X01_ADDENDUM_A_MISSING:'+str(addendum))
 require(sha(addendum)==ADDENDUM_HASH,'X01_ADDENDUM_A_SHA256_MISMATCH')
 print('X01_ADDENDUM_A_SHA256_PASS '+ADDENDUM_HASH,flush=True)
 t05=load_t05_verifier(root)
 # Explicit Director order: Addendum -> source output manifests -> G2 -> checkpoints.
 for name in ('T03','T03B','T04','T04_HF6'):
  t05.manifest_verify(root,name)
 locks=t05.g2_verify(root)
 t05.checkpoint_verify(root,locks)
 require((root/'outputs/T03/windows_dalia.csv').is_file(),'X01_DALIA_WINDOWS_MISSING')
 require((root/'outputs/T04/windows_galaxy.csv').is_file(),'X01_GALAXY_WINDOWS_MISSING')
 print('X01_PREFLIGHT_PASS ADDENDUM=1 T03=10/10 T03B=28/28 T04=14/14 T04_HF6=6/6 G2=20/20 CP=23/23',flush=True)
 return root

if __name__=='__main__':
 import argparse,traceback
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);x=p.parse_args()
 install_raw_guard()
 try:preflight(x.root)
 except Exception as e:
  print('X01_PREFLIGHT_FAIL '+type(e).__name__+' '+str(e),flush=True)
  traceback.print_exc();sys.exit(21)
