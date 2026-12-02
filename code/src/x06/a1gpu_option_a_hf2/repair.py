"""Resolve only the installed TensorFlow wheel's declared CUDA extra."""
import ctypes, hashlib, importlib.metadata as md, json, os, re, shlex, sys, sysconfig
from pathlib import Path
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

V=Path(sys.prefix); E=V/'x06_option_a_retry_evidence'
ROOT=Path.cwd(); LOCK=ROOT/'configs/X06_tf_gpu_probe.lock'
LIBS=('libcuda.so.1','libcudart.so.12','libcublas.so.12','libcublasLt.so.12','libcufft.so.11','libcurand.so.10','libcusolver.so.11','libcusparse.so.12','libcudnn.so.9','libnvJitLink.so.12')
def sha(p):
 with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def cuda_requirements(requires):
 out={}
 for raw in requires:
  r=Requirement(raw)
  if not canonicalize_name(r.name).startswith('nvidia-'): continue
  if r.marker is not None and not r.marker.evaluate({'extra':'and-cuda'}): continue
  assert r.url is None and not r.extras, 'UNSUPPORTED_CUDA_REQUIREMENT '+raw
  name=canonicalize_name(r.name)
  assert str(r.specifier), 'UNCONSTRAINED_CUDA_REQUIREMENT '+raw
  spec=','.join(filter(None,(out.get(name,''),str(r.specifier))))
  out[name]=str(SpecifierSet(spec))
 assert out, 'NO_DECLARED_CUDA_EXTRA'
 return out

def fingerprint():
 d=md.distribution('tensorflow'); record=d.read_text('RECORD')
 assert record, 'TF_RECORD_MISSING'
 # Include actual TF core binaries; metadata alone does not establish unchanged build.
 binaries={}
 for f in d.files or []:
  name=str(f)
  if name.startswith('tensorflow/') and ('_pywrap_tensorflow_internal.so' in name or re.search(r'libtensorflow_(?:framework|cc)\.so(?:\.\d+)*$',name)):
   p=Path(d.locate_file(f)); binaries[name]=sha(p)
 assert binaries,'TF_CORE_BINARIES_NOT_FOUND'
 return {'version':d.version,'record_sha256':hashlib.sha256(record.encode()).hexdigest(),'core_binaries':binaries}

def snapshot():
 f=fingerprint(); print('TF_VERSION='+f['version'],flush=True)
 lock_versions={canonicalize_name(a):b for a,b in re.findall(r'^([\w.-]+)==([^\s]+)$',LOCK.read_text(),re.M)}
 assert lock_versions.get('tensorflow')==f['version'],'TF_LOCK_MISMATCH'
 (E/'tf_before.json').write_text(json.dumps(f,indent=2))
 (E/'lock_before.txt').write_bytes(LOCK.read_bytes())
 req=cuda_requirements(md.distribution('tensorflow').requires or [])
 (E/'cuda_expected.json').write_text(json.dumps(req,indent=2))
 changes=[]
 for name,spec in sorted(req.items()):
  try:
   d=md.distribution(name); actual=d.version
   absent=[str(x) for x in d.files or [] if '.so' in Path(str(x)).name and not Path(d.locate_file(x)).is_file()]
  except md.PackageNotFoundError: actual='MISSING'; absent=[]
  compatible=actual!='MISSING' and SpecifierSet(spec).contains(actual,prereleases=False)
  print(f'CUDA_WHEEL={name} REQUIREMENT={spec} INSTALLED={actual} SATISFIES={compatible} MISSING_SO_FILES={len(absent)}',flush=True)
  if not compatible: changes.append(name+spec)
  elif absent: changes.append(f'{name}=={actual}')
 (E/'repair_requirements.txt').write_text(''.join(x+'\n' for x in changes))

def diagnose():
 missing=[]
 for lib in LIBS:
  try: ctypes.CDLL(lib,mode=ctypes.RTLD_LOCAL); print('DLOPEN_OK='+lib,flush=True)
  except OSError as exc:
   print(f'DLOPEN_FAIL={lib}: {exc}',flush=True); missing.append(lib)
 print('MISSING_LIBS='+(','.join(missing) if missing else 'NONE_IN_EXPLICIT_PROBE'),flush=True)

def activate():
 req=json.loads((E/'cuda_expected.json').read_text()); dirs=set()
 for name,spec in req.items():
  d=md.distribution(name); assert SpecifierSet(spec).contains(d.version,prereleases=False), 'CUDA_WHEEL_VERSION_FAIL '+name
  print(f'CUDA_RESOLVED={name}=={d.version}',flush=True)
  for f in d.files or []:
   p=Path(d.locate_file(f))
   if '.so' in p.name and 'lib' in p.parent.parts and 'nvidia' in p.parts:
    assert p.is_file(), 'CUDA_WHEEL_FILE_MISSING '+str(p)
    assert p.resolve().is_relative_to(V.resolve()),'CUDA_WHEEL_OUTSIDE_VENV'
    dirs.add(str(p.parent))
 assert dirs,'NO_NVIDIA_LIBRARY_DIRS'
 path=':'.join(['/usr/lib/wsl/lib']+sorted(dirs))
 script=V/'bin/activate_x06_cuda.sh'
 script.write_text('# X06 Option A: process-local CUDA library path only\nexport LD_LIBRARY_PATH='+shlex.quote(path)+'\n')
 (E/'ld_library_path.txt').write_text(path+'\n')
 assert fingerprint()==json.loads((E/'tf_before.json').read_text()),'TENSORFLOW_BUILD_CHANGED'
 (E/'tf_after.json').write_text(json.dumps(fingerprint(),indent=2))
 print('TF_BUILD_UNCHANGED=YES',flush=True)
 print('CUDA_ACTIVATION_SCRIPT='+str(script),flush=True)

def record():
 # Rewrite only X06 GPU lock, retaining original in the venv evidence directory.
 if not (E/'lock_before.txt').exists(): return
 orig=(E/'lock_before.txt').read_text(); hashes={}
 for line in orig.splitlines():
  if line.startswith('# wheel '):
   key=line.split()[2]; hashes.setdefault(key,[]).append(line)
 rp=E/'repair_install_report.json'
 if rp.exists():
  for item in json.loads(rp.read_text())['install']:
   meta=item['metadata']; key=canonicalize_name(meta['name'])+'=='+meta['version']
   hashes[key]=[f'# wheel {key} {alg}:{h}' for alg,h in sorted(item.get('download_info',{}).get('archive_info',{}).get('hashes',{}).items())]
 lines=['# X06-A1-GPU-A HF2; PI-authorized retry after metadata validation failure; TensorFlow build unchanged required','# Previous lock SHA256 '+sha(E/'lock_before.txt')]
 for d in sorted(md.distributions(),key=lambda x:canonicalize_name(x.metadata['Name'])):
  key=canonicalize_name(d.metadata['Name'])+'=='+d.version; lines.append(key); lines.extend(hashes.get(key,[]))
 for name in ('tf_before.json','cuda_expected.json','repair_requirements.txt','repair_install_report.json','ld_library_path.txt','diagnosis.log','dlopen.log','kernel.log','training.log','status.txt','tf_after.json'):
  p=E/name
  if p.exists():
   lines.append(f'# evidence {p} sha256:{sha(p)}')
   if name in ('tf_before.json','cuda_expected.json','repair_requirements.txt','ld_library_path.txt','status.txt','tf_after.json'):
    lines.extend('# '+s for s in p.read_text().splitlines())
 tmp=LOCK.with_name(LOCK.name+'.option_a_tmp'); tmp.write_text('\n'.join(lines)+'\n'); os.replace(tmp,LOCK)
 print('GPU_ENV_LOCK_UPDATED=YES',flush=True)

def assert_unchanged():
 assert fingerprint()==json.loads((E/'tf_before.json').read_text()),'TENSORFLOW_BUILD_CHANGED'
 print('TF_BUILD_UNCHANGED_FINAL=YES',flush=True)

if __name__=='__main__':
 {'snapshot':snapshot,'diagnose':diagnose,'activate':activate,'record':record,'verify':lambda: (assert_unchanged())}[sys.argv[1]]()
