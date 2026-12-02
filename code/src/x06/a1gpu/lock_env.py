import importlib.metadata as md
import json, platform, re, sys
from pathlib import Path

def canonical(n): return re.sub(r'[-_.]+','-',n).lower()
report=Path(sys.argv[1]); out=Path(sys.argv[2])
items=json.loads(report.read_text(encoding='utf-8'))['install']
versions={canonical(d.metadata['Name']): d.version for d in md.distributions()}
records={}
for item in items:
    m=item['metadata']; name=canonical(m['name']); version=m['version']
    if versions.get(name)!=version: raise RuntimeError('INSTALL_REPORT_VERSION_MISMATCH '+name)
    records[name]=item.get('download_info',{}).get('archive_info',{}).get('hashes',{})
lines=['# X06-A1-GPU; isolated WSL Ubuntu environment', '# Python '+platform.python_version(), '# BeliefPPG commit 751cf56f30244d715fdda424cd94f91817beac44']
for name,version in sorted(versions.items()):
    lines.append(f'{name}=={version}')
    for alg,h in sorted(records.get(name,{}).items()):
        lines.append(f'# wheel {name}=={version} {alg}:{h}')
with out.open('x',encoding='utf-8') as f: f.write('\n'.join(lines)+'\n')
print('GPU_ENV_LOCK_WRITTEN='+str(out),flush=True)
print('TF_VERSION_RESOLVED='+versions.get('tensorflow','NOT_INSTALLED'),flush=True)
