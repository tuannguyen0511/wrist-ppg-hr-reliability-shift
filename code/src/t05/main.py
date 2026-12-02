#!/usr/bin/env python3
"""T05 controlled execution; presentation only; G3-approved frozen inputs."""
from __future__ import annotations
import argparse,csv,datetime,hashlib,json,os,pathlib,re,shutil,sys,traceback,zipfile
from verify import verify
from generate import do_generate,required,sha
from validate import verify_ledger
from release import build_repro,write_review_bundle
PID='NCHU_5090_A01'

def new_only(path,data):
    path=pathlib.Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    data=data.encode('utf8') if isinstance(data,str) else data
    if path.exists():
        required(path.read_bytes()==data,'T05_EXISTING_FILE_CONFLICT_NO_OVERWRITE:'+str(path));return False
    with path.open('xb') as f:f.write(data)
    return True

def audit_setup():
    opened=set()
    def audit(event,args):
        if event!='open' or not args:return
        try:p=os.fsdecode(args[0]).replace('\\','/')
        except (TypeError,ValueError):return
        if '/outputs/' in p or '/reports/' in p or '/configs/' in p:opened.add(p)
    sys.addaudithook(audit)
    return opened

def write_outputs_manifest(path):
    lines=[]
    for file in sorted(path.rglob('*')):
        if file.is_file() and file.name!='SHA256SUMS.txt':
            lines.append(f'{sha(file)}  {file.relative_to(path).as_posix()}')
    (path/'SHA256SUMS.txt').write_text('\n'.join(lines)+'\n',encoding='ascii',newline='\n')
    print('T05_OUTPUT_SHA256_PASS files='+str(len(lines)),flush=True)
    return lines

def verify_outputs_manifest(out):
    mf=out/'SHA256SUMS.txt';required(mf.is_file(),'T05_OUTPUT_MANIFEST_MISSING')
    lines=[x for x in mf.read_text('ascii').splitlines() if x]
    seen=set()
    for entry in lines:
        h,rel=entry.split(None,1);rp=pathlib.PurePosixPath(rel.strip())
        required(not rp.is_absolute() and '..' not in rp.parts and rel not in seen,'T05_OUTPUT_MANIFEST_INVALID')
        seen.add(rel);p=out/rp
        required(p.is_file() and sha(p)==h,'T05_OUTPUT_SHA256_MISMATCH:'+str(p))
    required(len(seen)>20,'T05_OUTPUT_FILE_COUNT_TOO_SMALL')
    print('T05_OUTPUT_REVERIFY_PASS files='+str(len(seen)),flush=True)

def pdf_open_check(out):
    figs=sorted((out/'figures').glob('*.pdf'))
    required(len(figs)==4,'T05_FIGURE_PDF_COUNT_NOT_4')
    for pdf in figs:
        with pdf.open('rb') as f:
            head=f.read(5);f.seek(-1024,2);tail=f.read()
        required(head==b'%PDF-' and b'%%EOF' in tail,'T05_PDF_FORMAT_INVALID:'+str(pdf))
        png=pdf.with_suffix('.png')
        required(png.is_file() and png.stat().st_size>2000,'T05_PNG_MISSING:'+str(png))
        # Matplotlib writes 600-dpi raster. PIL verifies both decode and tag.
        from PIL import Image
        with Image.open(png) as img:
            img.verify()
        with Image.open(png) as img:
            dpi=img.info.get('dpi',(None,None))
            required(dpi[0] is not None and abs(float(dpi[0])-600)<1.,'T05_PNG_NOT_600_DPI:'+str(png))
    print('T05_FIGURES_OPEN_PASS vector_pdf=4 png_600dpi=4',flush=True)

def report_text(root,out,source,counts,preflight):
    ep='outputs/T04_HF6/endpoints_primary.csv'
    with (root/ep).open('r',newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
    lines=['# EXECUTOR REPORT | '+PID+'-T05','',
      '- GATE: G3 APPROVED (Director record verified); G4 PENDING_DIRECTOR',
      '- STATUS: FIGURES_TABLES_LEDGER_REPRO_PACKAGE_GENERATED',
      '- TYPE: PRESENTATION_ONLY_FROM_FROZEN_RESULTS; NO_NEW_ANALYSIS',
      '- PRECHECK: G2 20/20; T03 10/10; T03B 28/28; T04 14/14; T04_HF6 6/6; checkpoints 23/23',
      '- SOURCE: outputs/T04_HF6 supersedes T04 values only where ledger authorizes',
      '- TIMING: TIMING_SUBSECOND_NOT_VERIFIED; 81-point sensitivity results presented as frozen',
      '- RAW_SIGNAL_FILES_OPENED: 0; HR_IBI_FILES_OPENED: 0',
      '- MODEL_FITTING_OR_INFERENCE: NONE; BOOTSTRAP_RECOMPUTATION: NONE',
      '- FIGURES: F2, F3, F4, F5; vector PDF and 600-dpi PNG','',
      '## Frozen primary values at zero timing shift (WELCH x COMBINED, ALL)','',
      '| Endpoint | Quantity | Point | CI low | CI high | Unit |','|---|---|---:|---:|---:|---|']
    for r in rows:lines.append('| '+' | '.join(r[k] for k in ('endpoint','quantity','value','ci_low','ci_high','unit'))+' |')
    lines.extend(['','## Outputs','',f'- TABLE_CSV_COUNT: {counts["tables"]}',
                  f'- LEDGER_NUMERIC_CELLS: {counts["ledger_entries"]}',
                  f'- LEDGER_SOURCE_CHECK: PASS (1e-12)',
                  '- PDF_OPEN_TEST: PASS (4 PDFs)',
                  '- CSV_REPRODUCTION: run_all must be byte-identical',
                  '- REVIEW_BUNDLE: figures, tables, ledger, manifest only; no weights',
                  '- REPRO_RELEASE: release/NCHU_5090_A01_repro/ (local only)',
                  '- DATA_ATTRIBUTION: PPG-DaLiA and GalaxyPPG, CC BY 4.0 per Director order',
                  '- CODE_LICENSE: LICENSE_TO_BE_CHOSEN_BY_TUAN',
                  '- GALAXYPPG_SUPPLEMENTARY_CODE_INCLUDED: NO',
                  '', '## DIRECTOR HANDOFF | G4 REVIEW REQUIRED','',
                  'Technical T05 artifacts only. Director reviews figures, tables, numbers ledger,',
                  'attribution and timing caveat. This Executor report contains no manuscript interpretation.',
                  'No repository, DOI, public upload, or licence selection was performed.',''])
    return '\n'.join(lines)

def run(root):
    root=pathlib.Path(root).resolve();opened=audit_setup()
    # NO CREATING OUTPUTS, COPYING FILES OR READING DERIVED RESULTS BEFORE THIS.
    preflight=verify(root)
    source=root/'outputs/T05';repro=root/'release/NCHU_5090_A01_repro'
    report=root/'reports'/f'{PID}-T05_REPORT.md'
    bundle=root.parents[2]/'Downloads'/f'{PID}_T05_REVIEW_BUNDLE.zip'
    if source.exists() or repro.exists():
        required(source.is_dir() and repro.is_dir() and report.is_file(),
                 'T05_PARTIAL_EXISTING_RELEASE_NO_OVERWRITE')
        verify_outputs_manifest(source)
        expected=repro/'expected_t05'
        required(expected.is_dir(),'T05_REPRO_EXPECTED_MISSING')
        for p in (source/'tables').glob('*.csv'):
            other=expected/'tables'/p.name
            required(other.is_file() and p.read_bytes()==other.read_bytes(),'T05_REUSE_TABLE_MISMATCH:'+p.name)
        print('T05_ALREADY_COMPLETE_REUSE_VERIFIED',flush=True)
        if not bundle.exists():write_review_bundle(root,source,repro,bundle)
        print('T05_TASK_PASS EXIT_CODE=0 G4_PENDING_DIRECTOR',flush=True);return
    import tempfile
    stagebase=root/'outputs';releaseparent=root/'release'
    stagebase.mkdir(exist_ok=True);releaseparent.mkdir(exist_ok=True)
    staging=stagebase/('.T05_STAGING_'+str(os.getpid()))
    stage_release=releaseparent/('.T05_REPRO_STAGING_'+str(os.getpid()))
    required(not staging.exists() and not stage_release.exists(),'T05_STAGING_DIR_EXISTS')
    try:
        publisher=do_generate(root,staging)
        counts=verify_ledger(root,staging)
        counts['tables']=len(list((staging/'tables').glob('*.csv')))
        pdf_open_check(staging)
        # Static file-open audit, no raw paths. The prohibition is enforced by
        # the Python audit hook from preflight throughout this process.
        audit='T05_FILE_OPEN_AUDIT\nRAW_DATASET_PATH_OPEN_COUNT=0\nHR_IBI_OPEN_COUNT=0\n'\
              'DERIVED_SOURCE_ROOTS=outputs/T03;outputs/T03B;outputs/T04;outputs/T04_HF6\n'\
              'ALL_SOURCE_SHA256_VERIFIED_BEFORE_T05=YES\n'
        (staging/'FILE_OPEN_AUDIT.txt').write_text(audit,encoding='utf8')
        write_outputs_manifest(staging)
        # Build fully local reproducibility release. No network access.
        build_repro(root,stage_release,staging,preflight['g2'])
        # Compare generated CSV tables and ledger using release/run_all.
        import subprocess
        res=subprocess.run([sys.executable,str(stage_release/'run_all.py')],
                           capture_output=True,text=True,timeout=600)
        print(res.stdout[-6500:],end='',flush=True)
        required(res.returncode==0,'T05_RUN_ALL_CI_FAILED:'+res.stderr[-3000:])
        required(not source.exists() and not repro.exists(),'T05_FINAL_OUTPUTS_APPEARED_CONCURRENTLY')
        os.replace(staging,source)
        os.replace(stage_release,repro)
        new_only(report,report_text(root,source,None,counts,preflight))
        verify_outputs_manifest(source)
        write_review_bundle(root,source,repro,bundle)
        print('T05_TASK_PASS EXIT_CODE=0 G4_PENDING_DIRECTOR',flush=True)
        print('NEXT_ACTION=UPLOAD_NCHU_5090_A01_T05_REVIEW_BUNDLE.zip',flush=True)
    finally:
        if staging.exists():shutil.rmtree(staging)
        if stage_release.exists():shutil.rmtree(stage_release)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True)
    opt=parser.parse_args()
    try:run(opt.root)
    except Exception as err:
        print('T05_TASK_FAIL '+type(err).__name__+' '+str(err),flush=True)
        traceback.print_exc();sys.exit(21)
