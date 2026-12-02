#!/usr/bin/env python3
"""Assemble local reproducibility copy and no-weights independent QA bundle.
No new numerical analyses, no external uploads, and no raw signal access.
"""
from __future__ import annotations
import csv,datetime,hashlib,json,os,pathlib,re,shutil,subprocess,sys,zipfile
from generate import required,sha
from verify import ANCHORS
PID='NCHU_5090_A01'

def copy_safe(src,dst):
    src=pathlib.Path(src);dst=pathlib.Path(dst)
    required(src.is_file() and not src.is_symlink(),'T05_REPRO_MISSING_OR_SYMLINK:'+str(src))
    required(not any(x in src.parts for x in ('Shared_Data','raw','extracted')) and src.name.lower() not in ('hr.csv','ibi.csv'),
             'T05_REPRO_PROHIBITED_SOURCE_FILE:'+str(src))
    dst.parent.mkdir(parents=True,exist_ok=True)
    required(not dst.exists(),'T05_REPRO_DUPLICATE_DESTINATION:'+str(dst))
    shutil.copy2(src,dst)
    required(sha(src)==sha(dst),'T05_REPRO_COPY_SHA256_MISMATCH:'+str(src))

def tree_copy(root,release,rel,allow=None):
    inp=root/rel
    if not inp.is_dir():return 0
    count=0
    for f in sorted(inp.rglob('*')):
        if not f.is_file():continue
        # No raw dataset files in the repository, including arbitrary add-ons.
        if any(k in f.parts for k in ('raw','extracted','Shared_Data')) or f.name.lower() in ('hr.csv','ibi.csv'):continue
        if allow and not allow(f):continue
        copy_safe(f,release/f.relative_to(root));count+=1
    return count

def source_files(root,release):
    count=0
    for task in ANCHORS:
        folder=root/'outputs'/task
        copy_safe(folder/'SHA256SUMS.txt',release/'outputs'/task/'SHA256SUMS.txt');count+=1
        for line in (folder/'SHA256SUMS.txt').read_text('utf8').splitlines():
            if not line.strip():continue
            _,rel=line.split(None,1);rel=rel.strip()
            rp=pathlib.PurePosixPath(rel)
            required(not rp.is_absolute() and '..' not in rp.parts,'T05_REPRO_SOURCE_PATH_TRAVERSAL')
            copy_safe(folder.joinpath(*rp.parts),(release/'outputs'/task).joinpath(*rp.parts));count+=1
    return count

def capture_environment(release):
    env=release/'environment';env.mkdir(parents=True,exist_ok=True)
    res=subprocess.run([sys.executable,'-m','pip','freeze'],text=True,capture_output=True,timeout=120)
    required(res.returncode==0,'T05_PIP_FREEZE_FAILED:'+res.stderr[-500:])
    (env/'pip_freeze.txt').write_text(res.stdout,encoding='utf8',newline='\n')
    detail={'python':sys.version,'executable_name':pathlib.Path(sys.executable).name,'platform':sys.platform}
    try:
        import torch
        detail.update(torch=str(torch.__version__),cuda_version=str(torch.version.cuda),
                      cuda_is_available=bool(torch.cuda.is_available()))
        if torch.cuda.is_available():detail['gpu_name']=str(torch.cuda.get_device_name(0))
    except ImportError:detail.update(torch='NOT_INSTALLED',cuda_version='NOT_AVAILABLE')
    (env/'python_torch_cuda.json').write_text(json.dumps(detail,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

def build_repro(root,release,generated_dir,locks):
    root=pathlib.Path(root);release=pathlib.Path(release)
    required(not release.exists(),'T05_RELEASE_STAGING_ALREADY_EXISTS')
    release.mkdir(parents=True)
    n=source_files(root,release)
    allowed_src={'t02','t02_intake','t02_hf1','t02_hf2','t02_hf3','t02_hf4',
                 't03','t03b','t04','t04_hf6','t05'}
    allowed_tests={'t02','t02_hf1','t02_hf2','t02_hf3','t02_hf4',
                   't03','t03b','t04','t04_hf6','t05'}
    extension_set={'.py','.sh','.md','.json','.yaml','.yml','.txt','.lock','.toml','.ini','.cfg'}
    for relative in ('src','tests','configs'):
        def allowed(file):
            if file.suffix.lower() not in extension_set:return False
            if relative in ('src','tests'):
                parts=file.relative_to(root/relative).parts
                if not parts or parts[0] not in (allowed_src if relative=='src' else allowed_tests):return False
            return True
        # Whitelist only project T02-T04/HF modules. In particular, never
        # include arbitrary third-party GalaxyPPG supplementary code.
        n+=tree_copy(root,release,relative,allowed)
    # Ship required frozen G1/G2/G3 records, including the 20 exact G2 lock references.
    for relative in ('PROJECT_STATE.md','plan/02_Ke_hoach_v3_reframe_A.md',
        f'reports/{PID}-T03B_DIRECTOR_DECISION.md',f'reports/{PID}-G3_DIRECTOR_DECISION.md'):
        src=root/relative
        if src.is_file() and not (release/relative).exists():copy_safe(src,release/relative);n+=1
    for rel,expect in locks.items():
        target=release/rel
        if not target.exists():copy_safe(root/rel,target);n+=1
        required(sha(target)==expect,'T05_G2_REPRO_LOCK_NOT_COPIED:'+rel)
    # Seven final CNN weights are present once at their canonical T03B paths.
    weights=[]
    for i in range(7):
        rel=f'outputs/T03B/cnn_final/rep{i:02d}/best.pt'
        actual=release/rel
        required(actual.is_file(),'T05_FINAL_CNN_WEIGHT_MISSING:'+rel)
        weights.append((rel,sha(actual)))
    (release/'final_cnn_weights_SHA256SUMS.txt').write_text(''.join(f'{h}  {r}\n' for r,h in weights),encoding='ascii')
    (release/'G2_LOCKS.json').write_text(json.dumps(locks,indent=2,sort_keys=True)+'\n',encoding='utf8')
    # Pre-existing derived per-window tables live at their canonical output paths,
    # never any raw waveforms. Stage expected presentation snapshots without models.
    expected=release/'expected_t05'
    shutil.copytree(generated_dir,expected,ignore=shutil.ignore_patterns('FILE_OPEN_AUDIT.txt'))
    # Do not duplicate final weights in another folder.
    capture_environment(release)
    (release/'LICENSE').write_text('LICENSE_TO_BE_CHOSEN_BY_TUAN (proposed: MIT for code)\n',encoding='utf8')
    local=pathlib.Path(__file__).resolve().parent
    # This utility is part of the installed src/t05/ tree, but a top-level run_all
    # makes single-command reuse straightforward on Windows.
    copy_safe(local/'run_all.py',release/'run_all.py')
    (release/'README.md').write_text(readme(),encoding='utf8',newline='\n')
    manifest=release/'REPRO_SHA256SUMS.txt'
    with manifest.open('w',encoding='ascii',newline='\n') as f:
        for file in sorted(release.rglob('*')):
            if file.is_file() and file!=manifest and file.name!='REPRO_SHA256SUMS.txt':
                f.write(sha(file)+'  '+file.relative_to(release).as_posix()+'\n')
    print('T05_REPRO_LOCAL_PACKAGE_PASS frozen_files='+str(n)+' final_cnn_weights=7',flush=True)
    return manifest

def readme():
    return '''# NCHU_5090_A01 | Frozen reproducibility release (T05)

**Local-only release. No upload or repository action is performed.**

## Pipeline and gates

- G0: frozen source intake, clock and ECG technical checks (T02 and hotfixes).
- G1: plan v3 frozen; predefined E1/E2, 80% coverage, C5 and 81-point timing grid.
- G2: DaLiA-only T03/T03B models, thresholds and 7 final CNN weights SHA-256 locked.
- G3: Director-approved confirmatory T04, with T04-HF6 source-bootstrap CI supersession.
- G4: T05 presentation assets and reproducibility packaging only; no new inference.

**Timing limitation:** `TIMING_SUBSECOND_NOT_VERIFIED`. No per-subject timing shift was applied. The 9x9 timing grid spans -4 through +4 seconds on each device axis. Respect the original protocol and C5 across the entire grid.

## Regenerate

From this directory with its scientific Python environment:

```sh
python run_all.py
```

This command checks G2 lock entries and all frozen manifest hashes, generates F2-F5 as PDF/600-dpi PNG, regenerates the tables and numbers ledger into `regenerated/T05/`, compares every table CSV and the ledger byte-for-byte with `expected_t05/`, and audits every numeric source cell at tolerance 1e-12. No raw files are read. This package does not retrain or run model inference.

- `outputs/T03`, `outputs/T03B`, `outputs/T04`, `outputs/T04_HF6` are **immutable frozen derived inputs**.
- `outputs/T03/windows_dalia.csv` and `outputs/T04/windows_galaxy.csv` are the frozen derived per-window tables.
- `outputs/T03B/cnn_final/rep00` through `rep06` contain the **seven final CNN weight files**, once each, with SHA-256 in `final_cnn_weights_SHA256SUMS.txt`. They were derived from **PPG-DaLiA (CC BY 4.0)**. This release does not include waveforms.
- `G2_LOCKS.json` and `REPRO_SHA256SUMS.txt` provide provenance.
- `environment/pip_freeze.txt` and `environment/python_torch_cuda.json` document the execution environment.
- `src` includes T02-T04 code and hotfixes; `tests` includes their tests and T05 checks.

## Raw archive access (optional, never executed by run_all)

`src/t05/download_and_verify.py --directory DEST --download` retrieves the official archives and verifies their **T02-recorded byte counts and SHA-256**. Data are stored only in the user-selected external destination. PPG-DaLiA: UCI repository dataset 495. GalaxyPPG: Zenodo record 14635823. Downloading archives is optional and unnecessary to reproduce T05 figures/tables. This release contains no raw data.

## Citations and attribution

1. A. Reiss, I. Indlekofer, P. Schmidt, and K. Van Laerhoven, "Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks," *Sensors*, vol. 19, no. 14, 3079, 2019. DOI: https://doi.org/10.3390/s19143079. PPG-DaLiA UCI 495 dataset, CC BY 4.0; dataset DOI: https://doi.org/10.24432/C53890.
2. GalaxyPPG study, *Scientific Data*, DOI: https://doi.org/10.1038/s41597-025-05152-z. Dataset record: https://doi.org/10.5281/zenodo.14635823. Dataset attribution and source license terms must be preserved.
3. Moscato et al., *Sensors* (2022), DOI: https://doi.org/10.3390/s22155831. `MOSCATO_ADAPT` is an independent implementation, not a copy of the authors' code.

**GalaxyPPG supplementary code has NOT been included or copied** (`CODE_REUSE NOT_PERMITTED`).

## Limitations

No new models, statistics, thresholds, or subject exclusions. T1 counts only frozen per-window records and prints DaLiA session count as `NOT_REPORTED` where session identifiers are absent. All result numerals are traced via `numbers_ledger.csv`. S7 impact classes reflect frozen records; `NOT_REPORTED` indicates absent documentary support. `LICENSE` remains a placeholder pending Tuan's decision.
'''

def write_review_bundle(root,out,release,bundle):
    root=pathlib.Path(root);out=pathlib.Path(out);release=pathlib.Path(release)
    files={}
    for p in out.rglob('*'):
        if p.is_file():files['outputs/T05/'+p.relative_to(out).as_posix()]=p
    rpt=root/'reports'/f'{PID}-T05_REPORT.md';required(rpt.is_file(),'T05_REPORT_MISSING')
    files['reports/'+rpt.name]=rpt
    # A package manifest only. Exclude all final weights and derived window files.
    manifest=release/'REPRO_SHA256SUMS.txt';required(manifest.is_file(),'T05_REPRO_MANIFEST_MISSING')
    files['release/NCHU_5090_A01_repro/REPRO_SHA256SUMS.txt']=manifest
    with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,path in sorted(files.items()):
            required(not name.lower().endswith('.pt') and 'cnn_final/' not in name.lower(),'T05_BUNDLE_WEIGHT_LEAK')
            z.write(path,name)
    with zipfile.ZipFile(bundle) as z:
        required(z.testzip() is None,'T05_REVIEW_BUNDLE_CRC_FAIL')
        required(not any(n.lower().endswith('.pt') for n in z.namelist()),'T05_REVIEW_BUNDLE_WEIGHTS_PRESENT')
    print('T05_REVIEW_BUNDLE_PASS '+str(bundle)+' SHA256='+sha(bundle)+' BYTES='+str(bundle.stat().st_size),flush=True)
    return bundle
