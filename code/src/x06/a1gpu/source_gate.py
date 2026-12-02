from pathlib import Path
import hashlib, sys, zipfile
root=Path.cwd(); here=Path(__file__).resolve().parent
assert root.name=='NCHU_5090_A01'
assert sys.version_info >= (3,11), 'Python >=3.11 required by HF6 integrity implementation'
assert not (root/'outputs/X06_STAGE').exists(), 'PRODUCTION_STAGE_EXISTS'
assert (root/'configs/X06_dalia_prospective_lock.json').is_file(), 'CPU_HF6_LOCK_MISSING'
expected={'adapter.py':'c2d9b5d31bb61b033fa845df3be53dfbec1e55762bdf0aa6444cf82abe3976d2','integrity.py':'efac6e82af885decad3349e3cf720b0cd2e21f76402d6431435287bbfe6286d2'}
for name,h in expected.items():
    for p in (here/name,root/'src/x06/a1t'/name):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h, 'HF6_CODE_HASH_FAIL '+str(p)
archive=root/'.x06_tools/BeliefPPG_source.zip'; source=root/'.x06_tools/BeliefPPG'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='4ac90f9a31401bdae05e6329c086cffb8f8ac5aee25cd7eb5b80b13bd1e2bab1', 'SOURCE_ARCHIVE_HASH_FAIL'
with zipfile.ZipFile(archive) as z:
    assert z.comment.decode().strip()=='751cf56f30244d715fdda424cd94f91817beac44', 'SOURCE_COMMIT_FAIL'
    raw=z.read('requirements.txt')
assert (source/'requirements.txt').read_bytes()==raw, 'SOURCE_REQUIREMENTS_HASH_FAIL'
requirements=raw.decode().splitlines()
assert requirements.count('tensorflow>=2.14.0')==1
# Only replace the CPU/default TF requirement with its CUDA extra.
requirements=[r.replace('tensorflow>=2.14.0','tensorflow[and-cuda]>=2.14.0') if r=='tensorflow>=2.14.0' else r for r in requirements]
Path(sys.argv[1]).write_text('\n'.join(requirements)+'\n',encoding='utf-8')
print('PINNED_SOURCE_AND_HF6_CODE_PASS',flush=True)
