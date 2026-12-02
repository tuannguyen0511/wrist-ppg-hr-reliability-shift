#!/usr/bin/env python3
"""T05 read-only gate. Verify BEFORE opening any derived results.
This tool never touches Shared_Data (raw or extracted). Only previously frozen
outputs, code, G2/G3 decisions, and checkpoint manifests may be opened.
"""
from __future__ import annotations
import argparse,hashlib,json,os,pathlib,re,sys

PID='NCHU_5090_A01'
ANCHORS={'T03':('27affc9d76332bf17db642ef47f237cda4c1143e32c78ce54e8513c38295a6b1',10),
         'T03B':('3eeef790f0bc679dc3ec589eae371dffcf8f0cd80ca2f8ac8eb1941515af257c',28),
         'T04':('de20c458238c9eb0ae271676e9d95f268b3f8484625167fb0c01c65355219094',14),
         'T04_HF6':('7c68237fcd923801e61b6eedf0de455d1419c72d91a53901573016776e9795b9',6)}
PLAN_SHA='a687e628c23cae09c7ada8157de920032c98f25c0ff09424a09bd32c30f9c6d0'

def fail_if(condition,message):
    if not condition:raise RuntimeError(message)

def sha(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def open_guard():
    def audit(event,args):
        if event!='open' or not args:return
        try:p=os.fsdecode(args[0]).replace('\\','/').casefold()
        except (TypeError,ValueError):return
        if '/shared_data/' in p or '/raw/' in p or '/extracted/' in p or p.endswith('/hr.csv') or p.endswith('/ibi.csv'):
            raise RuntimeError('T05_PROHIBITED_RAW_FILE_OPEN:'+p)
    sys.addaudithook(audit)

def manifest_verify(root,task):
    expected,n_expected=ANCHORS[task];directory=root/'outputs'/task
    mf=directory/'SHA256SUMS.txt'
    fail_if(mf.is_file(),'T05_MISSING_FROZEN_MANIFEST:'+task)
    if expected:fail_if(sha(mf)==expected,'T05_FROZEN_MANIFEST_ANCHOR_MISMATCH:'+task)
    lines=[x.strip() for x in mf.read_text('utf8').splitlines() if x.strip()]
    fail_if(len(lines)==n_expected,'T05_FROZEN_MANIFEST_COUNT_INVALID:'+task)
    seen=set()
    for line in lines:
        match=re.fullmatch(r'([a-f0-9]{64})\s+(.+)',line)
        fail_if(match is not None,'T05_MANIFEST_LINE_INVALID:'+task)
        h,rel=match.groups();relp=pathlib.PurePosixPath(rel)
        fail_if(not relp.is_absolute() and '..' not in relp.parts and rel not in seen,'T05_MANIFEST_PATH_INVALID:'+rel)
        seen.add(rel)
        p=directory.joinpath(*relp.parts)
        fail_if(p.is_file() and not p.is_symlink(),'T05_FROZEN_FILE_MISSING:'+str(p))
        fail_if(sha(p)==h,'T05_FROZEN_SHA256_FAIL:'+str(p))
    print(f'T05_FROZEN_SHA256_PASS {task} {n_expected}/{n_expected}',flush=True)
    return sha(mf)

def g2_verify(root):
    sys.path.insert(0,str(root/'src/t04'))
    try:
        from locked import g2_verify as g2
        return g2(root)
    finally:
        sys.path.remove(str(root/'src/t04'))

def checkpoint_verify(root,locks):
    cfg=(root/'outputs/T04/config_t04.yaml').read_text('utf8')
    def scalar(k):
        m=re.search(r'^'+re.escape(k)+r':\s*(\S+)\s*$',cfg,re.M)
        fail_if(m is not None,'T05_T04_CONFIG_MISSING:'+k)
        return m.group(1)
    fail_if(scalar('bootstrap_seed')=='20261120' and scalar('bootstrap_resamples')=='2000', 'T05_T04_BOOTSTRAP_LOCK_MISMATCH')
    g2id=hashlib.sha256(json.dumps(locks,sort_keys=True).encode()).hexdigest()
    registry_hash=sha(root/'outputs/T02_HF3/derived_timeline.csv')
    pipeline_hash=sha(root/'src/t04/pipeline.py')
    channel=scalar('gw5_ppg_column');pol=int(scalar('gw5_polarity_primary'))
    cp_root=root/'outputs/T04/checkpoints'
    expected={f'P{i:02}' for i in range(2,25)}
    found={p.stem for p in cp_root.glob('P*.json') if not p.name.endswith('.manifest.json')}
    fail_if(found==expected,'T05_CHECKPOINT_SUBJECT_SET_MISMATCH')
    for sub in sorted(expected):
        p=cp_root/(sub+'.json');m=cp_root/(sub+'.json.manifest.json')
        fail_if(p.is_file() and m.is_file(),'T05_CHECKPOINT_MISSING:'+sub)
        d=json.loads(m.read_text('utf8'))
        meta={'project':PID,'task':PID+'-T04','subject':sub,'g2_lock':g2id,'script_sha256':pipeline_hash,
              'polarity':[channel,pol],'t02_registry_sha256':registry_hash}
        fail_if(d.get('metadata')==meta and d.get('sha256')==sha(p),'T05_CHECKPOINT_HASH_OR_METADATA_INVALID:'+sub)
    print('T05_CHECKPOINTS_VERIFIED 23/23',flush=True)

def check_g3(root):
    decision=root/'reports'/f'{PID}-G3_DIRECTOR_DECISION.md'
    fail_if(decision.is_file(),'T05_G3_DIRECTOR_DECISION_MISSING')
    content=decision.read_text('utf8')
    # Explicit G3 authorisation. Avoid treating a document containing both
    # 'G3' and an unrelated 'approved' elsewhere as sufficient.
    fail_if(bool(re.search(r'(?im)^.{0,80}(?:G3.{0,50}(?:APPROVED|APPROVE|DUYỆT)|(?:APPROVED|DUYỆT).{0,50}G3)',content)),
            'T05_G3_APPROVAL_NOT_EXPLICIT')
    print('T05_G3_DIRECTOR_APPROVAL_RECORD_PRESENT',flush=True)

def verify(root,check_checkpoints=True,check_approval=True):
    root=pathlib.Path(root).resolve()
    fail_if(root.name==PID and root.parent.name=='NCHU_5090_Research','T05_PROJECT_ROOT_INVALID')
    open_guard()
    locks=g2_verify(root)
    manifests={k:manifest_verify(root,k) for k in ANCHORS}
    if check_checkpoints:checkpoint_verify(root,locks)
    if check_approval:check_g3(root)
    print('T05_PREFLIGHT_PASS G2=20/20 T03=10/10 T03B=28/28 T04=14/14 T04_HF6=6/6 CP=23/23',flush=True)
    return {'g2':locks,'manifest_sha256':manifests}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',required=True);opts=a.parse_args()
    try:verify(opts.root)
    except Exception as ex:
        import traceback
        print('T05_PREFLIGHT_FAIL '+type(ex).__name__+' '+str(ex),flush=True)
        traceback.print_exc();sys.exit(21)
