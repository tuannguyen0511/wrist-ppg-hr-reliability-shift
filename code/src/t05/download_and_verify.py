#!/usr/bin/env python3
"""Optional MANUAL raw archive acquisition, never invoked by T05/run_all.
Sources: PPG-DaLiA UCI dataset 495; GalaxyPPG Zenodo 14635823.
No extraction or processing. All downloads must match the T02 locked hashes.
"""
import argparse,hashlib,json,pathlib,urllib.request
SOURCES={
 'PPG-DaLiA_UCI495':{'filename':'ppg+dalia.zip',
   'url':'https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip',
   'sha256':'5772387956e34e2e2dc4c2ddbeb98cb70569d5112fa4c13ee98a17680b84a1f3',
   'size_bytes':2865111320,'reference':'https://archive.ics.uci.edu/dataset/495/ppg+dalia'},
 'GalaxyPPG_zenodo14635823':{'filename':'GalaxyPPG.zip',
   'api':'https://zenodo.org/api/records/14635823',
   'sha256':'3f69385eb9955dc239800bd87c0a51c12e545f16d9de4ef9572589bf41523975',
   'size_bytes':481594233,'reference':'https://zenodo.org/records/14635823'}}

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def obtain(name,record,path,download):
    if download and not path.exists():
        url=record.get('url')
        if not url:
            with urllib.request.urlopen(record['api'],timeout=45) as response:meta=json.load(response)
            files=meta.get('files',[])
            selected=[f for f in files if f.get('key')==record['filename']]
            if len(selected)!=1:raise RuntimeError('ZENODO_FILE_NAME_NOT_FOUND_IN_OFFICIAL_RECORD')
            url=selected[0].get('links',{}).get('self') or selected[0].get('links',{}).get('content')
            if not url:raise RuntimeError('ZENODO_OFFICIAL_DOWNLOAD_URL_MISSING')
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+'.part')
        if tmp.exists():raise RuntimeError('PARTIAL_DOWNLOAD_ALREADY_EXISTS:'+str(tmp))
        with urllib.request.urlopen(url,timeout=90) as response,tmp.open('xb') as target:
            for chunk in iter(lambda:response.read(4*1024*1024),b''):target.write(chunk)
        if tmp.stat().st_size!=record['size_bytes'] or digest(tmp)!=record['sha256']:
            tmp.unlink();raise RuntimeError('DOWNLOAD_SHA256_OR_SIZE_MISMATCH:'+name)
        tmp.rename(path)
    if not path.is_file():raise RuntimeError('ARCHIVE_MISSING_USE_DOWNLOAD_FLAG:'+str(path))
    if path.stat().st_size!=record['size_bytes'] or digest(path)!=record['sha256']:
        raise RuntimeError('ARCHIVE_SHA256_OR_SIZE_MISMATCH:'+str(path))
    print('ORIGINAL_ARCHIVE_VERIFIED',name,record['sha256'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',required=True,
       help='Manual download destination outside the reproducibility package')
    p.add_argument('--download',action='store_true',help='Explicit network download; not part of T05')
    a=p.parse_args();out=pathlib.Path(a.directory).resolve()
    for name,r in SOURCES.items():obtain(name,r,out/r['filename'],a.download)
