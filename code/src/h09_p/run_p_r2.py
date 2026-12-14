"""Addendum P: exploratory frozen-model analyses; aggregate outputs only."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import contextlib, gc, hashlib, importlib.util, json, os, shutil, time, traceback, tempfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit
from scipy.stats import chi2
import sklearn
from threadpoolctl import threadpool_limits

PROJ = Path(__file__).resolve().parents[2]
OUT = PROJ/'outputs/H09_P'
PLAN = PROJ/'plan/19_Addendum_P_sensors_journal.md'
PLAN_SHA = '220bcaa06fdd19e34b2fc1f87ccf311324a4729b957e041b936bb7f1e7b6bc27'
CORR = PROJ/'outputs/H01/corr_root/outputs'
CNNROOT = PROJ/'outputs/T03B'
SEED, B, NBIN = 20261223, 2000, 256
NA = 'NOT_AVAILABLE'
ARMS = ('WELCH','CNN')
SPECS = (( 'WELCH','COMBINED'),('CNN','COMBINED'))
VARIANTS = ('WELCH','NO_SC','NO_SE','CNN')
REFS = {
 'outputs/H05/k3_retrained_without_feature.csv':'e15336127a32e24e337c61be017adbde230e1048a639c11ea2ffa74155584236',
 'outputs/H06_L2/l2_forecast.csv':'f706377962637115e47a91a70047baa9cfdb31e8e258d1b762e7e5c52036f5e6',
 'outputs/H07_N/N1/n1_forecast.csv':'dd626bf6411edc5eb9c4f4a4bf6ca95c9a76a298df053a8e991f3a957ae0b288',
 'outputs/H07_N/N1/n2_strata.csv':'207725b88eea619f029a0858d3c58fd91bd3428b03dc95fabbd80e00fdf03ae8',
 'outputs/H08_O/o1_no_sc_se.csv':'29683f84e816be77a109531b24984f87e59d6a1997e93fac9bb4d06a892cdab0',
 'outputs/H07_N/N1/n1_forecast_only.csv':'f2cdf2b40b1a41db9d1ba526d83196f205aa78030b7194b168481f7110204c97',
 'outputs/H07_N/N1/forecast_lock.json':'aff996f45db0934010a0f28f36fc076d0179c36bec3b537ce47a03ecc1433c05',
}
LOCKED_CODE = {'src/h03/run_h03.py': 'a380d3ebf4f1f4bb38b34d9d4aa90fecc43a5d22c7836f107c04303bb07e646a', 'src/h04/run_h04.py': '352ce99e51e66db6786a4acca281d994994366a2c167d25ec418739c90820363', 'src/h05/run_h05.py': 'f7f8913e1633c0bc89b5e9309a91cb5bff93d1732678918a3a22c25b5ba6b414', 'src/h06_l2/run_l2.py': '94995f9a9e4bf6f95de0ce6433467eb06f63702d474c54a0b5ffd095e205de18', 'src/h07_n/run_n.py': 'bb3ed887c9cfccb0e25224466c975efea430fbd145885d8fac4fcde28bb12e9a', 'src/h08_o/run_o.py': 'eda811b6152c755ff77cb37a14136167880398befc72332183f73ca1623bb443', 'src/t03/algorithms.py': '4393d9c3f69d7e6dee1725e8f0293e57c2052e23246ddcf6106205438af787e2', 'src/t03b/cnn.py': 'abd3dae2735a4a75765886b7fc923664419298ba50a01f3d9d9506ee1ab8118d', 'src/t03b/common.py': 'acbcfbb96471ea51792569878b33d5a47340d0eb988bff637f06ff395d730ae2', 'src/t03b/features.py': '033262b220c51c1a2fe99db38f650cfa3873615c04f074a6a1cee79a08d3f573', 'src/t03b/modeling.py': 'a5e1cd7b767564f87fc697b9d4a8b79d369b2015ed6b259a10ec3eaf1f234f81', 'src/t04/locked.py': '4642e55a19e03ca4ff277e7c98a47b4cb769bdeb8097228d46d847cdb9f95fe3'}
DECISIONS = '''# H09-P1 decisions
- R2 technical recovery: normalize NumPy zero-dimensional arrays before JSON or CSV serialization, retaining scalar numeric values. Validate every aggregate row and metadata for strict JSON before any output write; stage all CSVs, decisions and run_info with hashes in a new sibling directory, verify them, then publish by rename. Print result summaries only after complete publication. Keep R0/R1 and incomplete R1 output unchanged (owner may archive the failed directory). No scientific function, gate, model, seed or input changed.
- R1 technical recovery: keep original run_p.py unchanged, execute run_p_r1.py. Canonical POSIX provenance keys and one resolver for local, sibling Shared_Data and WildPPG files; preflight path roundtrip and final full rehash. No gate, method, model, threshold or seed changed. Prior run stopped before output creation.
- All analyses exploratory/post hoc; no new blinded claim, model training or target recalibration. Only K3 source-only feature-ablation reproduction uses the existing training routine. Existing files are read-only; only new log and H09_P outputs are created. No HR.csv/IBI.csv or network access.
- G1 uses S1 stored spectra and edge-replicated seven-window history, original CNN predict (eval, batch 512), arithmetic mean across seven LOSO weights; deterministic CUDA, TF32 disabled. G2 reads corrected final cnn_combined from the full PC model JSON; compare that object to the canonical digest of the supplied combined-only copy, compare all stored finite CNN scores and require finite stored scores on ready ECG-valid rows. All thresholds fixed.
- G3 uses H08.wild_green with existing N1 forecast lock and green PPG/ECG. G4 compares point E1 and fixed-rank E2 for both reduced scores on each target, not a new bootstrap. No H09 output directory before all gates and analyses finish. Resource preflight minimums: 2 GiB available host RAM, 1 GiB disk and 2 GiB available CUDA memory; use cuda:0. Raw signals/spectra released per participant; small window feature/HR arrays retained in RAM for aggregate analyses. CNN spectra use T03B.subject_fft (25 Hz, whole-record PPG bandpass, ACC axes in g); raw-flat PPG or nonfinite spectra anywhere in the seven-window history make CNN unready; history repeats the first window before index 6. ECG at original zero offset. Green only. No artificial recovery of missing windows.
- H03 bootstrap source and paired Galaxy draws with seed 20261223; independent WESAD/WildPPG and half-split streams derived from SeedSequence(20261223). All comparisons use same draws. L2 source cuts re-estimated for each draw using N1.all_cuts and L2 cumulative count routines, with a shared P1/P2 loop to avoid duplicate recutting; frozen tau/models; P1 forecast uses all finite-motion scheduled target windows (label-free), E1 ECG-valid denominator. E2 fixed global rank at 80% and participant-weighted P90 per H08/N1 (stratum E2 CI holds point stratum/rank fixed; stratum E1 CI re-cuts); undefined when rank coverage unattainable. Median absolute error and >5 bpm share on valid ready finite-error windows, additionally >5 share at tau. Report defined bootstrap counts and coverage percent / errors pp / HR bpm. Median CI uses weighted empirical quantile with resampled people.
- P2 weights use all ECG-valid windows in the denominator, including windows with missing A_RMS; finite-motion strata alone contribute to D. Report finite-motion share; weights need not sum to one when motion is missing. Stratum coverage uses finite-motion ECG-valid windows. Signed sum is target minus source, hence not identical to L2 forecast error. Each stratum mean excludes empty person-strata, weights average all participants with ECG-valid windows. If positive target weight has no source/target coverage, D undefined (no renormalization); zero mass contributes zero. Null: 500 random disjoint source halves (7 vs 8), re-cut from first half, both scores; report median and P95 and defined count. Paired E4 placement for GW5 uses identical matched keys and E4 motion only. P2/Table III CIs re-cut from resampled source per draw.
- P3 pooled finite ready ECG-valid score quantiles at 0,.005,...,1, plus all-ready endpoint; include tied scores together. Each participant coverage denominator is all ECG-valid windows. Risk averages only participants with retained windows; stop towards lower coverage once fewer than half remain (bootstrap counts multiplicity). Interpolate linearly between aggregate points for risk at 50/70/80/90 and AURC over [0.10,1.00], using risk and coverage as fractions for area. If coverage domain does not span the requested interval, no extrapolation: NOT_AVAILABLE. Also report observed coverage limits and common-support AURC differences with paired CIs as diagnostic only (not the locked use rule). Largest feasible coverage at risk <=10% is largest actual grid threshold satisfying it; zero with explicit never_reached if no such threshold. Bootstrap uses fixed pooled quantile grid, person-level retained/failed counts, paired across scores. CIs are percentile intervals, no fabricated CIs if undefined. Oracle is evaluated on the locked 200-step grid, not every possible unique threshold. AURC improvement requires defined point and paired CI upper <0; undefined is not evidence of improvement. Report GW5 oracle reachability for COMBINED and separately each score.
- P4 RCS log10(max(A_RMS,1e-12)), weighted source quantiles 5/35/65/95% on finite ECG-valid windows; knots fixed in all bootstrap fits to retain coefficient basis. Design intercept, linear and two nonlinear restricted cubic spline columns, arm, arm x each spline column. Equal total weight per participant per arm (paired arms equal contribution); only finite motion ECG-valid, missing output counted as not retained. Unpenalized weighted binomial logistic MLE, no random effects. Use up to 256 equal-count bins per participant/arm (one row per original window when fewer than 256); each bin uses mean design vector and retained count. Point fit and 2000 refits use same bins; exact unbinned point sensitivity also reported. Nonconverged or singular fits undefined, not silently regularized; if any bootstrap fit undefined, report counts and withhold Wald inference if <1900 defined or covariance singular. Wald chi-square interaction df=3, arm+interaction df=4; Holm across four joint tests (undefined family member conservatively p=1 for adjustment, its own adjusted p unavailable). Table III ten contrasts: E4-S and paired GW5-E4 by stratum, two-sided percentile sign-tail bootstrap p with +1 correction, Holm across all ten. Point/CI in pp, no pooled-window independence.
- Use rules are literal Addendum P. P2 E4 cancellation flag evaluated for Welch COMBINED; P3 candidate requires defined AURC evidence on at least one of GW5/WildPPG, otherwise no support for candidate; P4 rejection pertains only to measured A_RMS in paired GalaxyPPG. No manuscript edits. All output rows aggregates; input paths and hashes are provenance only.
'''

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(4<<20),b''): h.update(x)
    return h.hexdigest()
def verify(p,expected):
    need(Path(p).is_file() and sha(p)==expected,'HASH_OR_MISSING:'+str(p))
def input_key(p,proj):
    # as_posix() preserves the namespace delimiter on Windows and POSIX.
    if p.is_relative_to(proj):
        k=p.relative_to(proj).as_posix()
        need(not k.startswith(('Shared_Data/','WildPPG/')),'RESERVED_INPUT_KEY:'+k)
        return k
    k=p.relative_to(proj.parent).as_posix()
    need(k.startswith('Shared_Data/'),'UNEXPECTED_EXTERNAL_INPUT:'+k)
    return k

def input_path(k,files,proj):
    from pathlib import PurePosixPath
    q=PurePosixPath(k)
    need(not q.is_absolute() and '..' not in q.parts and '\\' not in k and ':' not in k and q.as_posix()==k,'INVALID_INPUT_KEY:'+k)
    if k.startswith('WildPPG/'):
        need(len(q.parts)==2,'INVALID_MAT_KEY:'+k)
        matches=[p for p in files if p.name==q.name]
        need(len(matches)==1,'MAT_INPUT_PATH:'+k)
        return matches[0]
    return (proj.parent if k.startswith('Shared_Data/') else proj).joinpath(*q.parts)

def verify_input_hashes(hashes,files,proj):
    for k,v in hashes.items():
        p=input_path(k,files,proj)
        need(p.is_file() and sha(p)==v,'INPUT_CHANGED_OR_MISSING:'+k)

def mod(name,p):
    spec=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def js(o):
    if isinstance(o,dict): return {str(k):js(v) for k,v in o.items()}
    if isinstance(o,np.ndarray): return js(o.item()) if o.ndim==0 else [js(v) for v in o]
    if isinstance(o,(list,tuple)): return [js(v) for v in o]
    if isinstance(o,(np.integer,np.bool_)): return o.item()
    if isinstance(o,(float,np.floating)): return float(o) if np.isfinite(o) else None
    return o
def report(tag,obj): print(tag+'='+json.dumps(js(obj),allow_nan=False,separators=(',',':')),flush=True)
def csv_scalar(v):
    if isinstance(v,np.ndarray):
        need(v.ndim==0,'NONSCALAR_CSV_CELL')
        return csv_scalar(v.item())
    if isinstance(v,np.generic): return v.item()
    need(v is None or isinstance(v,(str,int,float,bool)),'NONSCALAR_CSV_CELL:'+type(v).__name__)
    return v

def publish(out,frames,info,decisions):
    # Do not create the canonical output directory until every file is valid.
    need(not out.exists() and not out.is_symlink(),'OUTPUT_EXISTS')
    tables={}; reports=[]
    for name,rows in frames.items():
        clean=[{k:csv_scalar(v) for k,v in row.items()} for row in rows]
        tables[name]=pd.DataFrame(clean)
        for row in clean:
            payload=json.dumps(js(row),allow_nan=False,separators=(',',':'))
            if name!='p3_curves.csv': reports.append(name.removesuffix('.csv').upper()+'='+payload)
    json.dumps(js(info),allow_nan=False)
    stage=Path(tempfile.mkdtemp(prefix=out.name+'_staging_',dir=out.parent))
    try:
        with (stage/'DECISIONS.md').open('x',encoding='utf8') as f: f.write(decisions)
        for name,table in tables.items():
            with (stage/name).open('x',encoding='utf8',newline='') as f:
                table.to_csv(f,index=False,na_rep=NA,float_format='%.17g',lineterminator='\n')
            loaded=pd.read_csv(stage/name,keep_default_na=False)
            need(len(loaded)==len(table) and list(loaded.columns)==list(table.columns),'CSV_ROUNDTRIP:'+name)
        result=dict(info,outputs={p.name:sha(p) for p in stage.iterdir()})
        with (stage/'run_info.json').open('x',encoding='utf8') as f:
            json.dump(js(result),f,indent=2,allow_nan=False); f.write('\n')
        loaded=json.loads((stage/'run_info.json').read_text(encoding='utf8'))
        need(set(loaded['outputs'])==set(frames)|{'DECISIONS.md'},'OUTPUT_MANIFEST_NAMES')
        for name,digest in loaded['outputs'].items(): verify(stage/name,digest)
        need(not out.exists() and not out.is_symlink(),'OUTPUT_EXISTS_BEFORE_COMMIT')
        stage.rename(out)
    except BaseException:
        print('PUBLICATION_STAGING_PRESERVED='+str(stage),flush=True)
        raise
    return reports

def mean(a,axis=0):
    a=np.asarray(a,float); n=np.isfinite(a).sum(axis=axis); return np.divide(np.nansum(a,axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)
def ci(v):
    v=np.asarray(v,float); v=v[np.isfinite(v)]; return (*np.quantile(v,[.025,.975]),len(v)) if len(v) else (np.nan,np.nan,0)
def ci_fields(name,v):
    l,h,n=ci(v); return {name+'_ci_low':l,name+'_ci_high':h,name+'_n_draws':n}
def counts(draws,n): return np.stack([np.bincount(r,minlength=n) for r in draws])
def history_indices(n): return np.maximum(np.arange(n)[:,None]-np.arange(6,-1,-1),0).astype(np.int64)
def ready_hit(a,k,tau):
    x=a[k]; return x['ready']&np.isfinite(x['score'])&(x['score']>=tau)
def gate(o,gates,name,f):
    # H08 gate supplies stop-on-first-failure and records details.
    o.gate(gates,name,f)
def maxgap(g,tol):
    g=np.asarray(g,float); m=float(np.max(g)) if g.size and np.isfinite(g).all() else np.inf
    need(m<=tol,f'largest_gap={m:.17g} tolerance={tol}'); return m

def ram_free():
    if os.name=='nt':
        import ctypes
        class M(ctypes.Structure):
            _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(x,ctypes.c_ulonglong) for x in ('total','avail','page','pageavail','virtual','virtavail','ext')]
        m=M(); m.length=ctypes.sizeof(m); need(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)),'RAM_QUERY_FAILED'); return int(m.avail)
    if Path('/proc/meminfo').is_file():
        return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    return os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')

def preflight():
    need(not OUT.exists() and not OUT.is_symlink(),'OUTPUT_EXISTS')
    verify(PLAN,PLAN_SHA); need(PLAN_SHA in PLAN.with_suffix('.sha256').read_text(encoding='utf-8-sig').lower(),'PLAN_MANIFEST_MISMATCH'); print('ADDENDUM_SHA_PASS='+PLAN_SHA,flush=True)
    # Forbid accidental access even within imported project routines.
    def guard(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            p=os.fsdecode(args[0]).replace('\\','/').lower()
            need(p.rsplit('/',1)[-1] not in ('hr.csv','ibi.csv'),'FORBIDDEN_HR_IBI_OPEN')
        if event in ('socket.connect','socket.getaddrinfo'): raise RuntimeError('NETWORK_FORBIDDEN')
    sys.addaudithook(guard)
    for path,digest in LOCKED_CODE.items(): verify(PROJ/path,digest)
    print('LOCKED_SOURCE_SHA_PASS='+str(len(LOCKED_CODE)),flush=True)
    o=mod('p_o',PROJ/'src/h08_o/run_o.py'); h03,h05,l2,n,lock,_=o.modules()
    h03.BOOT_SEED=SEED; h03.B=B; l2.B=B; l2.KS=(5,); n.KS=(5,)
    files,mat_hash=n.discover()
    paths=[p for p in l2.input_paths(h03) if p.name not in ('grid_81.csv','loso_folds.json')]
    paths += [PLAN,PLAN.with_suffix('.sha256'),Path(__file__).resolve(),*n.model_paths().values(),*[PROJ/p for p in REFS],n.SHARED/'checksums'/f'{n.DATASET}.sha256',*[PROJ/'src'/p for p in ('h08_o/run_o.py','h07_n/run_n.py','t04/locked.py','t03b/cnn.py','t03b/features.py')],CNNROOT/'checkpoints/fft_S1.npy']
    loso=[CNNROOT/f'checkpoints/cnn_loso/S1/rep{i:02d}/best.pt' for i in range(7)]
    final=[CNNROOT/f'cnn_final/rep{i:02d}/best.pt' for i in range(7)]
    paths=list(dict.fromkeys(paths+loso+final)); need(all(p.is_file() for p in paths),'MISSING_INPUTS:'+str([str(p) for p in paths if not p.is_file()]))
    for p,h in REFS.items(): verify(PROJ/p,h)
    hashes={}
    for p in paths:
        k=input_key(p,PROJ)
        need(input_path(k,files,PROJ)==p,'INPUT_PATH_ROUNDTRIP:'+k)
        need(k not in hashes,'DUPLICATE_INPUT_KEY:'+k)
        hashes[k]=sha(p)
    for name,digest in mat_hash.items():
        k='WildPPG/'+name
        need(input_path(k,files,PROJ) is not None and k not in hashes,'MAT_INPUT_KEY:'+k)
        hashes[k]=digest
    print('INPUT_PATH_ROUNDTRIP_PASS='+str(len(hashes)),flush=True)
    # Verify immutable model subset using digest over canonical JSON (file itself is a subset of full PC JSON).
    cm=json.loads((CORR/'T03B/models_cnn_arm.json').read_text(encoding='utf-8'))['cnn_combined']
    need(hashlib.sha256(json.dumps(cm,sort_keys=True,separators=(',',':')).encode()).hexdigest()==CNN_MODEL_DIGEST,'CNN_MODEL_SUBSET_MISMATCH')
    verify(CORR/'T03B/thresholds_t03b.json','379af2cd972582fc0558b3eb57f915ac7fa347d7b3e9a14da7fbdd375e2e0145')
    model,_,_,_=n.load_models(n.model_paths())
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    need(torch.cuda.is_available(),'CUDA_UNAVAILABLE')
    dev=torch.device('cuda:0'); torch.cuda.set_device(dev)
    ram=ram_free(); disk=shutil.disk_usage(PROJ).free; gpu_free,gpu_total=torch.cuda.mem_get_info(dev)
    report('PREFLIGHT_RESOURCES',dict(RAM_free_bytes=ram,disk_free_bytes=disk,GPU_free_bytes=gpu_free,GPU_total_bytes=gpu_total,GPU=torch.cuda.get_device_name(dev),torch=torch.__version__,cuda=torch.version.cuda))
    need(ram>=2*1024**3 and disk>=1024**3 and gpu_free>=2*1024**3,'INSUFFICIENT_FREE_RESOURCES')
    import cnn,features
    cnn.seed_all(SEED)
    print('PREFLIGHT_PASS files='+str(len(paths)+len(files)),flush=True)
    return o,h03,h05,l2,n,lock,files,hashes,cm,model,torch,cnn,features,dev,loso,final

def ensemble(torch,cnn,dev,spectra,valid,weights):
    spectra=np.asarray(spectra,dtype=np.float32); need(spectra.ndim==3 and spectra.shape[1:]==(4,1025),'SPECTRA_SHAPE')
    h=history_indices(len(spectra)); valid=np.asarray(valid,bool)&np.isfinite(spectra).all(axis=(1,2)); idx=np.flatnonzero(valid[h].all(axis=1)); out=np.full(len(spectra),np.nan)
    if not len(idx): return out
    x=torch.as_tensor(spectra,device=dev); hist=torch.as_tensor(h,device=dev,dtype=torch.long)
    pred=[]
    for p in weights: pred.append(cnn.predict(p,x,hist,idx,dev))
    need(len(pred)==7 and np.isfinite(pred).all(),'CNN_PRED_NONFINITE'); out[idx]=np.mean(np.asarray(pred,dtype=float),axis=0)
    del x,hist,pred; torch.cuda.empty_cache(); return out

def g1(h03,torch,cnn,dev,weights):
    d=h03.read(CORR/'T03B/cnn_oof.csv'); d=d[d.subject.astype(str)=='S1']; ref=h03.num(d.HR_CNN_bpm)
    if 'window_i' in d: need(np.array_equal(h03.num(d.window_i),np.arange(len(d))),'S1_WINDOW_ORDER')
    x=np.load(CNNROOT/'checkpoints/fft_S1.npy',allow_pickle=False); need(len(x)==len(ref),'S1_FFT_LENGTH')
    out=ensemble(torch,cnn,dev,x,np.ones(len(x),bool),weights); m=np.isfinite(ref); need(m.any() and np.isfinite(out[m]).all(),'S1_FINITE_REFERENCE_NOT_REPRODUCED')
    return dict(largest_gap=maxgap(abs(out[m]-ref[m]),.01),n_finite=int(m.sum()),n_predicted=int(np.isfinite(out).sum()))

def g2(h03,lock,t,tau,cm):
    gaps={}; e1={}
    for name,expected in [('T_E4',93.4),('T_GW5',81.8)]:
        a=t[name]; q=a['CNN']; sc=lock.infer(cm,a['X'][:,[h03.FEATS.index(f) for f in cm['features']]])
        m=np.isfinite(q['score']); need(m.any() and np.isfinite(sc[m]).all() and np.isfinite(q['score'][a['valid']&q['ready']]).all(),'G2_SCORE_FINITE')
        gaps[name]=maxgap(abs(sc[m]-q['score'][m]),1e-6)
        v=100*h03.e1_vector(a,'CNN',sc,tau['CNN'])[0].mean(); e1[name]=dict(value=v,gap=maxgap([abs(v-expected)],.05))
    return dict(largest_gap=max(gaps.values()),score_gaps=gaps,E1=e1,largest_E1_gap=max(x['gap'] for x in e1.values()))

def g4(o,h03,n,s,t,wild,h05):
    fits={}; gaps={}; d=pd.read_csv(PROJ/'outputs/H08_O/o1_no_sc_se.csv')
    for drop in ('SC','SE'):
        _,oof,tau,model,cols,cs,cf=h05.k3_variant(drop); fits['NO_'+drop]=(oof,tau,model,cols,cs,cf)
    o.add_variants(h03,s,fits,source=True)
    for name,a in dict(**t,WildPPG=wild).items():
        o.add_variants(h03,a,fits)
        for k,fit in fits.items():
            tau=fit[1]; r=o.row_one(d,target=name,arm='WELCH',score=k,K=5)
            e1=100*h03.e1_vector(a,k,a[k]['score'],tau)[0].mean(); groups,_,_=n.rank_groups(h03,a,k); e2=n.p90(h03,groups)
            gaps[name+'_'+k]=dict(E1=abs(e1-float(r.target_E1)),E2=abs(e2-float(r.target_E2)),tau=abs(tau-float(r.tau)))
    return fits,dict(largest_gap=maxgap([v for x in gaps.values() for v in x.values()],1e-6),gaps=gaps)

def wild_cnn(h03,n,lock,wild,refs,files,div,cm,torch,cnn,features,dev,weights):
    results=[]; scores=[]; ready=[]
    for i,(pid,p,ref) in enumerate(zip(n.IDS,files,refs),1):
        pp,ac,_=n.read_wrist(p,pid); nw=n.window_count(len(pp)); need(nw==len(ref),'CNN_WILD_GRID')
        flat=np.array([np.ptp(pp[256*j:256*j+1024])==0 for j in range(nw)])
        bv=h03.alg.resample25(pp,128); aa=h03.alg.resample25(ac/div,128); del pp,ac
        spec=features.subject_fft(bv,aa,nw); del bv,aa
        hr=ensemble(torch,cnn,dev,spec,~flat,weights); del spec
        ix=wild['sub']==pid; X=wild['X'][ix][:,[h03.FEATS.index(f) for f in cm['features']]]
        ok=np.isfinite(hr); sc=lock.infer(cm,X); sc[~ok]=np.nan
        results.append(abs(hr-ref)); scores.append(sc); ready.append(ok); del hr,sc,X; gc.collect(); print(f'P1_CNN_WILD={i}/16',flush=True)
    wild['CNN']=dict(err=np.concatenate(results),score=np.concatenate(scores),ready=np.concatenate(ready))

# P2 and P1: cumulative counts sorted by motion, re-cut each bootstrap draw.
def d_terms(cS,cT,W):
    cS,cT,W=map(lambda x:np.asarray(x,float),(cS,cT,W)); v=np.where(W==0,0,W*(cT-cS)); return np.sum(abs(v),axis=-2),np.sum(v,axis=-2),v

def groups(l2,a,taus,valid):
    l2.SPECS=SPECS
    return l2.make_groups(a,{sp:ready_hit(a,sp[0],taus[sp[0]]) for sp in SPECS},source=valid)

def stratum_stats(l2,g,c,draw,den=None):
    cov=l2.source_coverage(g,c)[draw]
    if den is None: w=l2.target_weights(g,c)[draw]
    else:
        need(np.all(den>0),'P2_NO_VALID_PARTICIPANT')
        w=np.array([np.diff(np.r_[0,np.searchsorted(x,c,side='right'),len(x)])/d for (x,_),d in zip(g,den)])[draw]
    return mean(cov,0),mean(w,0)[:,None]

def valid_counts(a): return np.asarray([np.sum(a['valid']&(a['sub']==p)) for p in a['ids']])

def p2_p1_forecast(o,h03,h05,l2,n,s,t,wild,tau,draws,rng):
    data=dict(T_E4=t['T_E4'],WESAD=t['WESAD'],T_GW5=t['T_GW5'],T_GW5_PAIRED_E4=dict(t['T_GW5'],motion=t['T_E4']['motion']),WildPPG=wild)
    dg={**draws,'T_GW5_PAIRED_E4':draws['T_GW5']}; sg=groups(l2,s,tau,True); tg={k:groups(l2,a,tau,True) for k,a in data.items()}; wg=groups(l2,wild,tau,False)
    cut=o.cuts5(h05,l2,s); si=np.arange(len(s['ids'])); cs,_=stratum_stats(l2,sg,cut,si,valid_counts(s))
    obs=np.column_stack([h03.e1_vector(wild,k,wild[k]['score'],tau[k])[0] for k in ARMS]); source_obs=np.column_stack([h03.e1_vector(s,k,s[k]['score'],tau[k])[0] for k in ARMS]);
    fc=o.point_forecast(l2,sg,wild,cut); error=fc-100*obs.mean(0); naive=100*(source_obs.mean(0)-obs.mean(0))
    rows=[]; boot={k:np.full((B,7,2),np.nan) for k in data}; ferr=np.full((B,2),np.nan); contrast=np.full((B,2,5),np.nan); p1cov=np.full((B,5,2),np.nan)
    den={k:valid_counts(a) for k,a in data.items()}; sden=valid_counts(s)
    point={k:stratum_stats(l2,g,cut,np.arange(len(data[k]['ids'])),den[k]) for k,g in tg.items()}
    for r in range(B):
        ii=draws['S'][r]; cc=n.all_cuts(h05,l2,s,[s['ids'][i] for i in ii])[5]; c0,_=stratum_stats(l2,sg,cc,ii,sden)
        for k,g in tg.items():
            c1,w=stratum_stats(l2,g,cc,dg[k][r],den[k]); D,signed,terms=d_terms(c0,c1,w); boot[k][r]=100*np.vstack((D,signed,terms))
            if k=='T_E4': contrast[r,0]=100*(c1[:,0]-c0[:,0]); e4=c1[:,0]
            if k=='T_GW5_PAIRED_E4': contrast[r,1]=100*(c1[:,0]-e4)
            if k=='WildPPG': p1cov[r]=100*c1; ferr[r]=100*(l2.predict(c0,l2.target_weights(wg,cc)[dg[k][r]]).mean(0)-obs[dg[k][r]].mean(0))
        if (r+1)%250==0: print(f'P1_P2_BOOTSTRAP={r+1}/{B}',flush=True)
    null=np.full((500,2),np.nan)
    for r in range(500):
        ids=rng.permutation(len(si)); ii,jj=ids[:len(si)//2],ids[len(si)//2:]; cc=n.all_cuts(h05,l2,s,[s['ids'][i] for i in ii])[5]; c0,_=stratum_stats(l2,sg,cc,ii,sden); c1,w=stratum_stats(l2,sg,cc,jj,sden); null[r]=100*d_terms(c0,c1,w)[0]
    for name,a in data.items():
        ct,w=point[name]; D,signed,terms=d_terms(cs,ct,w)
        for j,k in enumerate(ARMS):
            row=dict(target=name,arm=k,score='COMBINED',K=5,D=100*D[j],signed_sum=100*signed[j],**ci_fields('D',boot[name][:,0,j]),**ci_fields('signed_sum',boot[name][:,1,j]))
            v=null[:,j]; v=v[np.isfinite(v)]; row.update(null_median=float(np.median(v)) if len(v) else np.nan,null_p95=float(np.quantile(v,.95)) if len(v) else np.nan,null_n_defined=len(v),null_n_splits=500,finite_motion_valid_share=100*mean(o.share(a,np.isfinite(a['motion']),a['valid'])))
            for b in range(5):
                row.update({f'W{b+1}':w[b,0],f'cS{b+1}':cs[b,j],f'cT{b+1}':ct[b,j],f'signed_term{b+1}_pp':100*terms[b,j],f'absolute_term{b+1}_pp':100*abs(terms[b,j]),**ci_fields(f'signed_term{b+1}',boot[name][:,b+2,j]),**ci_fields(f'absolute_term{b+1}',abs(boot[name][:,b+2,j]))})
            rows.append(row)
    table=[]; pc=[100*(point['T_E4'][0][:,0]-cs[:,0]),100*(point['T_GW5_PAIRED_E4'][0][:,0]-point['T_E4'][0][:,0])]
    for j,lab in enumerate(('T_E4_MINUS_S','T_GW5_MINUS_T_E4_PAIRED')):
        for b in range(5):
            x=contrast[:,j,b]; y=x[np.isfinite(x)]; p=min(1,2*min((1+(y<=0).sum())/(len(y)+1),(1+(y>=0).sum())/(len(y)+1))) if len(y) else np.nan
            table.append(dict(contrast=lab,stratum=b+1,estimate_pp=pc[j][b],**ci_fields('estimate',x),p_bootstrap=p))
    for r,p in zip(table,holm([r['p_bootstrap'] for r in table])): r['p_holm']=p
    return rows,table,cut,fc,error,naive,ferr,p1cov

# P3: score thresholds, aggregate sufficient counts and bootstrap.
def risk_counts(a,key):
    x=a[key]; m=a['valid']&x['ready']&np.isfinite(x['score']); need(np.isfinite(x['err'][m]).all(),'P3_NONFINITE_READY_ERROR:'+key)
    sc=x['score'][m]; need(len(sc)>0,'P3_NO_READY_SCORE')
    thresholds=np.unique(np.quantile(sc,np.linspace(0,1,201)))[::-1]
    N=[]; R=[]; E=[]
    for p in a['ids']:
        v=(a['sub']==p)&a['valid']; u=v&m; order=np.argsort(x['score'][u],kind='stable'); ss=x['score'][u][order]; bad=(x['err'][u][order]>5); idx=np.searchsorted(ss,thresholds,side='left'); N.append(v.sum()); R.append(len(ss)-idx); E.append(np.r_[0,np.cumsum(bad)][-1]-np.r_[0,np.cumsum(bad)][idx])
    return thresholds,np.asarray(N),np.asarray(R),np.asarray(E)

def risk_arrays(N,R,E,C):
    N,R,E,C=map(np.asarray,(N,R,E,C)); need(np.all(N>0),'NO_VALID_PARTICIPANT')
    coverage=(C@(R/N[:,None]))/C.sum(1)[:,None]; alive=C@(R>0).astype(float); risk=(C@np.divide(E,R,out=np.zeros_like(E,float),where=R>0)); risk=np.divide(risk,alive,out=np.full_like(risk,np.nan),where=alive>0)
    risk[alive<.5*C.sum(1)[:,None]]=np.nan
    return coverage,risk,alive

def curve_points(c,r):
    m=np.isfinite(c)&np.isfinite(r); c,r=c[m],r[m]
    if not len(c): return c,r
    # Thresholds descending; identical aggregate coverage means same accepted set.
    ix=np.r_[True,np.diff(c)>1e-14]; return c[ix],r[ix]
def area(c,r,lo=.1,hi=1.):
    if len(c)<2 or lo>=hi or c[0]>lo+1e-12 or c[-1]<hi-1e-12: return np.nan
    x=np.r_[lo,c[(c>lo)&(c<hi)],hi]; y=np.interp(x,c,r); return float(np.trapezoid(y,x)) if hasattr(np,'trapezoid') else float(np.trapz(y,x))
def risk_summary(c,r):
    c,r=curve_points(c,r); out=np.full(7,np.nan)
    if not len(c): out[5]=0.; return out
    for j,p in enumerate((.5,.7,.8,.9)):
        if c[0]-1e-12<=p<=c[-1]+1e-12: out[j]=np.interp(p,c,r)
    out[4]=area(c,r); out[5]=max(c[r<=.1+1e-12],default=0.); out[6]=c[-1]; return out

def p3(data,draws):
    curves=[]; rows=[]; cache={}
    names=('risk50','risk70','risk80','risk90','AURC','max_coverage_risk10','max_coverage')
    for name,a in data.items():
        C=np.vstack((np.ones(len(a['ids']),int),counts(draws[name],len(a['ids'])))); cache.clear()
        for key in VARIANTS:
            th,N,R,E=risk_counts(a,key); cov,risk,alive=risk_arrays(N,R,E,C); vals=np.stack([risk_summary(c,r) for c,r in zip(cov,risk)]); cache[key]=(cov,risk,vals)
            for j,v in enumerate(th):
                if np.isfinite(risk[0,j]): curves.append(dict(target=name,score=key,threshold=float(v),coverage_percent=100*cov[0,j],risk_percent=100*risk[0,j],n_participants_retained=int(alive[0,j]),**ci_fields('coverage_percent',100*cov[1:,j]),**ci_fields('risk_percent',100*risk[1:,j])))
            row=dict(target=name,score=key,arm='CNN' if key=='CNN' else 'WELCH',never_reached=bool(vals[0,5]==0),n_grid=len(th),min_coverage_percent=100*np.min(cov[0,np.isfinite(risk[0])]) if np.isfinite(risk[0]).any() else np.nan)
            for j,k in enumerate(names):
                mult=1 if k=='AURC' else 100; row[k]=mult*vals[0,j]; row.update(ci_fields(k,mult*vals[1:,j]))
            if key in ('NO_SC','NO_SE'):
                base=cache['WELCH']; d=vals[:,4]-base[2][:,4]; row['AURC_diff_vs_COMBINED']=d[0]; row.update(ci_fields('AURC_diff_vs_COMBINED',d[1:])); row['better_than_COMBINED']=bool(np.isfinite(d[0]) and np.isfinite(row['AURC_diff_vs_COMBINED_ci_high']) and row['AURC_diff_vs_COMBINED_ci_high']<0)
                # fixed common point support for diagnostic area; not used for the locked rule.
                c0,r0=curve_points(base[0][0],base[1][0]); c1,r1=curve_points(cov[0],risk[0]); lo=max(.1,c0[0],c1[0]) if len(c0) and len(c1) else np.nan; hi=min(c0[-1],c1[-1],1.) if len(c0) and len(c1) else np.nan
                cdiff=np.full(len(C),np.nan)
                if np.isfinite(lo+hi) and lo<hi:
                    for z in range(len(C)):
                        cx,rx=curve_points(cov[z],risk[z]); cy,ry=curve_points(base[0][z],base[1][z]); cdiff[z]=area(cx,rx,lo,hi)-area(cy,ry,lo,hi)
                row.update(common_area_low=lo,common_area_high=hi,common_area_diff=cdiff[0],**ci_fields('common_area_diff',cdiff[1:]))
            rows.append(row)
        print('P3_DONE='+name,flush=True)
    return curves,rows

# P4 weighted logistic spline, binned sufficient counts.
def rcs(x,k):
    x=np.asarray(x,float); k=np.asarray(k,float); need(len(k)==4 and np.all(np.diff(k)>0),'NONUNIQUE_SPLINE_KNOTS')
    h=lambda z:np.maximum(z,0)**3
    den=k[-1]-k[-2]; scale=(k[-1]-k[0])**2
    return np.column_stack([x,*[(h(x-v)-h(x-k[-2])*(k[-1]-v)/den+h(x-k[-1])*(k[-2]-v)/den)/scale for v in k[:-2]]])
def design(x,k,arm):
    z=rcs(x,k); a=np.full(len(x),arm,float); return np.column_stack((np.ones(len(x)),z,a,z*a[:,None]))
def spline_arrays(a,key,tau,knots,arm,binned):
    X=[]; Y=[]; W=[]; I=[]; hit=ready_hit(a,key,tau)
    for i,p in enumerate(a['ids']):
        m=(a['sub']==p)&a['valid']&np.isfinite(a['motion']); x=np.log10(np.maximum(a['motion'][m],1e-12)); y=hit[m].astype(float); need(len(x)>0,'P4_EMPTY_PERSON')
        z=design(x,knots,arm); nn=len(y)
        if binned and nn>NBIN:
            order=np.argsort(x,kind='stable'); zz=z[order]; yy=y[order]; edge=np.arange(NBIN+1)*nn//NBIN; n=np.diff(edge); z=np.add.reduceat(zz,edge[:-1],axis=0)/n[:,None]; y=np.add.reduceat(yy,edge[:-1])/n; w=n/nn
        else: w=np.full(nn,1/nn)
        X.append(z); Y.append(y); W.append(w); I.append(np.full(len(w),i,int))
    return np.concatenate(X),np.concatenate(Y),np.concatenate(W),np.concatenate(I)
def mle(X,y,w,start=None):
    # Unpenalized MLE; positive-definite Hessian required, no artificial ridge.
    b=np.zeros(X.shape[1]) if start is None else start.copy(); w=np.asarray(w,float); w=w/w.sum()
    def loss(v):
        z=X@v; return np.dot(w,np.logaddexp(0,z)-y*z)
    for _ in range(70):
        eta=X@b; p=expit(eta); g=X.T@(w*(p-y)); H=X.T@((w*p*(1-p))[:,None]*X)
        if np.max(abs(g))<1e-10:
            if np.max(abs(b))>1e4 or np.linalg.matrix_rank(H)<len(b): break
            return b
        try: d=np.linalg.solve(H,g)
        except np.linalg.LinAlgError: break
        old=loss(b); scale=1.
        while scale>=2**-20 and loss(b-scale*d)>old+1e-14: scale*=.5
        if scale<2**-20: break
        b-=scale*d
        if not np.isfinite(b).all() or np.max(abs(b))>1e4: break
    return np.full(X.shape[1],np.nan)
def wald(b,bs,idx,min_defined):
    good=np.isfinite(bs).all(1); v=bs[good][:,idx]; df=len(idx)
    if len(v)<max(df+1,min_defined) or not np.isfinite(b).all(): return np.nan,np.nan,int(good.sum())
    cov=np.cov(v,rowvar=False); q=b[idx]
    if np.linalg.matrix_rank(cov)<df:return np.nan,np.nan,int(good.sum())
    stat=float(q@np.linalg.solve(cov,q)); return stat,float(chi2.sf(stat,df)),int(good.sum())
def p4_fit(a,b,knots,tau,da,db):
    x0,y0,w0,i0=spline_arrays(a,'WELCH',tau,knots,0,True); x1,y1,w1,i1=spline_arrays(b,'WELCH',tau,knots,1,True)
    X=np.vstack((x0,x1)); y=np.r_[y0,y1]; w=np.r_[w0,w1]; i=np.r_[i0,i1+len(a['ids'])]; C=np.column_stack((counts(da,len(a['ids'])),counts(db,len(b['ids']))))
    point=mle(X,y,w); boot=np.full((len(da),8),np.nan)
    for j,c in enumerate(C):
        boot[j]=mle(X,y,w*c[i],point if np.isfinite(point).all() else None)
        if (j+1)%250==0: print(f'P4_REFITS={j+1}/{len(da)}',flush=True)
    return point,boot,len(y)
def holm(p):
    p=np.asarray(p,float); pp=np.where(np.isfinite(p),p,1); order=np.argsort(pp,kind='stable'); q=np.empty_like(pp); q[order]=np.minimum(1,np.maximum.accumulate(pp[order]*np.arange(len(p),0,-1))); q[~np.isfinite(p)]=np.nan; return q

def p4(h05,s,t,wild,tau,draws):
    m=s['valid']&np.isfinite(s['motion']); knots=np.log10(np.maximum(h05.wquant(s['motion'][m],s['sub'][m],s['ids'],[.05,.35,.65,.95]),1e-12)); rows=[]
    for name,aa,bb,d0,d1 in [('E4_VS_GW5',t['T_E4'],dict(t['T_GW5'],motion=t['T_E4']['motion']),'T_E4','T_GW5'),('S_VS_E4',s,t['T_E4'],'S','T_E4'),('S_VS_WESAD',s,t['WESAD'],'S','WESAD'),('S_VS_WildPPG',s,wild,'S','WildPPG')]:
        print('P4_START='+name,flush=True); b,bs,n=p4_fit(aa,bb,knots,tau,draws[d0],draws[d1]);
        x0,y0,w0,_=spline_arrays(aa,'WELCH',tau,knots,0,False); x1,y1,w1,_=spline_arrays(bb,'WELCH',tau,knots,1,False); exact=mle(np.vstack((x0,x1)),np.r_[y0,y1],np.r_[w0,w1],b if np.isfinite(b).all() else None); del x0,x1,y0,y1,w0,w1
        wa,pa,nb=wald(b,bs,[5,6,7],1900); wb,pb,_=wald(b,bs,[4,5,6,7],1900)
        rows.append(dict(comparison=name,interaction_wald=wa,interaction_df=3,interaction_p=pa,joint_wald=wb,joint_df=4,joint_p=pb,n_draws_defined=nb,n_draws=B,n_binned_rows=n,bins_per_person_arm=NBIN,exact_point_max_coefficient_gap=float(np.max(abs(exact-b))),**{f'knot{i+1}_log10_g':v for i,v in enumerate(knots)})); print('P4_DONE='+name,flush=True)
    for row,p in zip(rows,holm([r['joint_p'] for r in rows])): row['joint_p_holm']=p
    return rows

CNN_MODEL_DIGEST='06df3fa828500db018fc8b7911741f31eeda199c350a640f51ef640d50319d56'

def weighted_quantile_boot(groups,draws,q=.5):
    # Inverse weighted ECDF; each nonempty participant occurrence has equal mass.
    g=[np.sort(np.asarray(v,float)) for v in groups]; v=np.unique(np.concatenate(g)); C=counts(draws,len(g)); nonempty=np.array([len(x)>0 for x in g]); den=C[:,nonempty].sum(1); lo=np.zeros(len(C),int); hi=np.full(len(C),max(0,len(v)-1),int)
    if not len(v):return np.full(len(C),np.nan)
    while np.any(lo<hi):
        mid=(lo+hi)//2; f=np.zeros(len(C))
        for j,x in enumerate(g):
            if len(x): f+=C[:,j]*np.searchsorted(x,v[mid],side='right')/len(x)
        ok=f+1e-12>=q*den; hi=np.where(ok,mid,hi); lo=np.where(ok,lo,mid+1)
    return np.where(den>0,v[lo],np.nan)

def p1(o,h03,n,wild,tau,draw,cut,fc,error,naive,ferr,p1cov):
    rows=[]; strata=[]
    for j,k in enumerate(ARMS):
        a=wild[k]; valid=wild['valid']; ready=valid&a['ready']&np.isfinite(a['score']); need(np.isfinite(a['err'][ready]).all(),'P1_ERROR_NONFINITE')
        ep=o.endpoints(h03,n,wild,k,tau[k],draw); g=[a['err'][ready&(wild['sub']==p)] for p in wild['ids']]; all_draw=np.arange(len(g))[None,:]; med=weighted_quantile_boot(g,all_draw)[0]; mb=weighted_quantile_boot(g,draw)
        risk=100*o.share(wild,a['err']>5,ready); accepted=valid&ready_hit(wild,k,tau[k]); risk_tau=100*o.share(wild,a['err']>5,accepted)
        r=dict(target='WildPPG',arm=k,score='COMBINED',K=5,tau=tau[k],**ep,median_absolute_error_bpm=med,**ci_fields('median_absolute_error_bpm',mb),error_gt5_ready_percent=mean(risk),**ci_fields('error_gt5_ready_percent',mean(risk[draw],1)),error_gt5_at_tau_percent=mean(risk_tau),**ci_fields('error_gt5_at_tau_percent',mean(risk_tau[draw],1)),forecast=fc[j],observed_E1=ep['E1'],forecast_error=error[j],naive_error=naive[j],**ci_fields('forecast_error',ferr[:,j]),outcome=n.outcome(error[j],naive[j]))
        rows.append(r)
        edges=np.r_[-np.inf,cut,np.inf]
        for b in range(5):
            mask=np.isfinite(wild['motion'])&(wild['motion']>edges[b])&(wild['motion']<=edges[b+1]); e=o.endpoints(h03,n,wild,k,tau[k],draw,mask)
            # E1 re-cut bootstrap from P2; E2 uses fixed point stratum/rank.
            e.update(ci_fields('E1',p1cov[:,b,j])); strata.append(dict(target='WildPPG',arm=k,score='COMBINED',K=5,stratum=b+1,a_rms_low_g=edges[b],a_rms_high_g=edges[b+1],n_ECG_valid_windows=int((valid&mask).sum()),**e))
    return rows,strata

def check():
    # No project data or torch import; fixed deterministic synthetic cases.
    a=np.array([[.2],[.8]]); b=np.array([[.4],[.6]]); w=np.array([[.5],[.5]])
    d,s,v=d_terms(a,b,w); need(np.allclose([d[0],s[0]],[.2,0]),'P2_CANCEL'); need(d_terms(a,a,w)[0][0]==0,'P2_NO_SHIFT'); print('CHECK_PASS=P2_D_0.2_SIGNED_0_NO_SHIFT_0')
    # Ten windows per participant; first ten percent has zero risk; from 20% to 100% risk 0.2 in analytic curve.
    N=np.array([10,10]); R=np.array([[1,2,5,10],[1,2,5,10]]); E=np.array([[0,1,1,2],[0,1,1,2]])
    c,r,_=risk_arrays(N,R,E,np.ones((1,2),int)); v=risk_summary(c[0],r[0]); need(np.allclose(r[0],[0,.5,.2,.2]) and abs(v[4]-.23)<1e-12 and v[5]==.1,'P3_KNOWN_RISK_AREA')
    v2=risk_summary(c[0],np.full(4,.2)); need(v2[5]==0 and abs(v2[4]-.18)<1e-12,'P3_NEVER_REACHED'); need(np.isnan(area(c[0,:-1],r[0,:-1])),'P3_NO_EXTRAPOLATION'); print('CHECK_PASS=P3_RISK_AURC_0.23_MAX_COVERAGE_0.1_NEVER_REACHED')
    rng=np.random.default_rng(SEED); knots=np.array([-2.4,-1.8,-1.2,-.5]); na=24; nw=320
    # Null: no arm coefficient; independent observations under common logit model.
    def toy(arm,delta):
        x=rng.uniform(-2.7,-.2,(na,nw)); p=expit(.2-.55*x+delta*arm); hit=rng.random(x.shape)<p
        return dict(ids=list(range(na)),sub=np.repeat(np.arange(na),nw),motion=10**x.ravel(),valid=np.ones(na*nw,bool),WELCH=dict(score=hit.ravel().astype(float),ready=np.ones(na*nw,bool)))
    da=rng.integers(0,na,(320,na)); db=rng.integers(0,na,(320,na)); aa=toy(0,0); bb=toy(1,0); b,bs,_=p4_fit(aa,bb,knots,.5,da,db); _,p0,n0=wald(b,bs,[4,5,6,7],300)
    bb=toy(1,1.6); b,bs,_=p4_fit(aa,bb,knots,.5,da,db); _,p1_,n1=wald(b,bs,[4,5,6,7],300); need(p0>.05 and p1_<.001,f'P4_SYNTHETIC p_null={p0} p_effect={p1_}'); print(f'CHECK_PASS=P4_WALD p_null={p0:.9g} p_effect={p1_:.9g} defined={n0},{n1}')
    h=history_indices(10); need(np.array_equal(h[0],np.zeros(7,int)) and np.array_equal(h[3],[0,0,0,0,1,2,3]) and np.array_equal(h[9],np.arange(3,10)) and np.all(h>=0) and np.all(h<=np.arange(10)[:,None]),'HISTORY_INDEX'); print('CHECK_PASS=HISTORY_EDGE_REPLICATED_NO_NEGATIVE')
    need(np.allclose(holm([.01,.04,.02,.5]),[.04,.08,.06,.5]),'HOLM_TEST'); print('CHECK_PASS=HOLM_FAMILY')
    # PureWindowsPath tests the exact separator bug, without accessing a disk.
    from pathlib import PureWindowsPath, PurePosixPath
    for P,root in ((PureWindowsPath,'C:/Research/NCHU_5090_A01'),(PurePosixPath,'/Research/NCHU_5090_A01')):
        proj=P(root); manifest=proj.parent/'Shared_Data/checksums/WildPPG_polybox_NWTuyNojU7aya1y.sha256'; local=proj/'outputs/H01/table.csv'; mat=proj.parent/'Shared_Data/raw/WildPPG/data/WildPPG_Part_an0.mat'
        need(input_key(manifest,proj)=='Shared_Data/checksums/WildPPG_polybox_NWTuyNojU7aya1y.sha256','SHARED_KEY')
        need(input_key(local,proj)=='outputs/H01/table.csv','LOCAL_KEY')
        for p in (manifest,local): need(input_path(input_key(p,proj),[mat],proj)==p,'PATH_ROUNDTRIP')
        need(input_path('WildPPG/'+mat.name,[mat],proj)==mat,'MAT_PATH_ROUNDTRIP')
    print('CHECK_PASS=R1_WINDOWS_POSIX_INPUT_PATH_ROUNDTRIP')
    payload={'zero_d':np.array(1.25),'nan0':np.array(np.nan),'inf0':np.array(np.inf),'bool0':np.array(True),'int0':np.array(7),'nested':[np.array(2.5),np.array([3.,np.nan])], 'scalar':np.float64(4.5)}
    got=json.loads(json.dumps(js(payload),allow_nan=False))
    need(got=={'zero_d':1.25,'nan0':None,'inf0':None,'bool0':True,'int0':7,'nested':[2.5,[3.,None]],'scalar':4.5},'R2_JSON_SCALARS')
    need(csv_scalar(np.array(1.25))==1.25 and np.isinf(csv_scalar(np.array(np.inf))) and np.isnan(csv_scalar(np.array(np.nan))),'R2_CSV_SCALARS')
    print('CHECK_PASS=R2_NUMPY_ZERO_DIM_JSON_CSV')
    print('H09_P1_CHECK_COMPLETE',flush=True)

def run_body():
    start=time.monotonic(); utc=datetime.now(timezone.utc).isoformat(); gates={}
    print('PROJECT=NCHU_5090_A01 TASK=H09-P1',flush=True)
    o,h03,h05,l2,n,lock,files,hashes,cm,model,torch,cnn,features,dev,loso,final=preflight()
    gate(o,gates,'G1',lambda:g1(h03,torch,cnn,dev,loso))
    s,t,tau=h03.load(); taus=l2.configure(h03,s,t,tau); o.attach_wesad(h03,l2,t)
    # L2 merges by keys; attach remaining CNN error in the same verified ordering.
    wc=h03.read(l2.WESAD/'windows_wesad_cnn.csv'); ww=h03.read(l2.WESAD/'windows_wesad_welch.csv')
    cc=ww[['subject','window_i']].merge(wc[['subject','window_i','err_CNN']],on=['subject','window_i'],how='left',validate='one_to_one',sort=False,indicator=True); need((cc['_merge']=='both').all() and np.array_equal(cc.subject.to_numpy(str),t['WESAD']['sub']),'WESAD_CNN_ERROR_ORDER'); t['WESAD']['CNN']['err']=h03.num(cc.err_CNN); del wc,ww,cc
    gate(o,gates,'G2',lambda:g2(h03,lock,t,tau,cm))
    cut=o.cuts5(h05,l2,s); ref=o.row_one(pd.read_csv(PROJ/'outputs/H07_N/N1/n1_forecast.csv'),population='ALL',polarity='PRIMARY',arm='WELCH',score='COMBINED',K=5)
    pack=[]
    def g3_():
        w,parts,refs,lengths,div,details=o.wild_green(h03,h05,l2,n,lock,s,files,model,taus,cut,ref); pack.extend((w,refs,div)); return dict(largest_gap=max(details['forecast_gap'],details['E1_gap']),**details)
    gate(o,gates,'G3',g3_); wild,refs,div=pack
    keep=[]
    def g4_():
        fits,detail=g4(o,h03,n,s,t,wild,h05); keep.append(fits); return detail
    gate(o,gates,'G4',g4_); del keep
    wild_cnn(h03,n,lock,wild,refs,files,div,cm,torch,cnn,features,dev,final); del refs,pack; gc.collect()
    ds,dt=h03.boot_draws(); child=np.random.SeedSequence(SEED).spawn(3)
    dw=np.random.default_rng(child[0]).integers(0,len(t['WESAD']['ids']),(B,len(t['WESAD']['ids']))); dwild=np.random.default_rng(child[1]).integers(0,len(wild['ids']),(B,len(wild['ids'])))
    draws=dict(S=ds,T_E4=dt,T_GW5=dt,WESAD=dw,WildPPG=dwild)
    data=dict(S=s,**t,WildPPG=wild)
    p2,table,cut,fc,error,naive,ferr,p1cov=p2_p1_forecast(o,h03,h05,l2,n,s,t,wild,tau,draws,np.random.default_rng(child[2])); p1rows,p1strata=p1(o,h03,n,wild,tau,dwild,cut,fc,error,naive,ferr,p1cov)
    curves,p3rows=p3(data,draws); p4rows=p4(h05,s,t,wild,tau['WELCH'],draws)
    cn=next(r for r in p1rows if r['arm']=='CNN'); e4=next(r for r in p2 if r['target']=='T_E4' and r['arm']=='WELCH'); sc=[r for r in p3rows if r['target'] in ('T_GW5','WildPPG') and r['score']=='NO_SC']; gw=next(r for r in p3rows if r['target']=='T_GW5' and r['score']=='WELCH'); p4g=next(r for r in p4rows if r['comparison']=='E4_VS_GW5')
    flags=dict(P1_outcome=cn['outcome'].lower(),P1_restrict_WildPPG_claim_to_Welch=cn['outcome']!='FAIL',P2_E4_cancellation=bool(e4['D']>2) if np.isfinite(e4['D']) else None,P3_NO_SC_better_GW5_or_WildPPG=any(r['better_than_COMBINED'] for r in sc),P3_drop_candidate=not any(r['better_than_COMBINED'] for r in sc),P3_GW5_risk10_coverage20_out_of_reach=bool(gw['max_coverage_risk10']<20) if np.isfinite(gw['max_coverage']) else None,P4_reject_paired_ARMS_covariate_shift=bool(p4g['joint_p_holm']<.05) if np.isfinite(p4g['joint_p_holm']) else None)
    frames={'p1_cnn_wildppg.csv':p1rows,'p1_strata.csv':p1strata,'p2_noncancelling.csv':p2,'p3_curves.csv':curves,'p3_summary.csv':p3rows,'p4_tests.csv':p4rows,'p4_table3_holm.csv':table}
    need([len(x) for x in (p1rows,p1strata,p2,p3rows,p4rows,table)]==[2,10,10,20,4,10] and len(curves)>0,'OUTPUT_ROW_COUNTS')
    # Check every hashed input before publishing results; no data files changed.
    verify_input_hashes(hashes,files,PROJ)
    print('FINAL_INPUT_HASH_PASS='+str(len(hashes)),flush=True)
    info=dict(project='NCHU_5090_A01',task='H09-P1',task_status='COMPLETE',exploratory=True,blind=False,inputs=hashes,gates=gates,use_rules=flags,bootstrap_seed=SEED,bootstrap_draws=B,files_read=16,acc_divisor=div,cut_g=cut,thresholds=tau,packages=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,torch=torch.__version__,cuda=torch.version.cuda),runtime_seconds=time.monotonic()-start,start_utc=utc,end_utc=datetime.now(timezone.utc).isoformat())
    reports=publish(OUT,frames,info,DECISIONS)
    for line in reports: print(line,flush=True)
    report('DIRECTOR_FLAGS',flags); print('TASK_STATUS=COMPLETE'); print('H09_P1_COMPLETE',flush=True)

class Tee:
    def __init__(self,a,b): self.a,self.b=a,b
    def write(self,x): self.a.write(x); self.b.write(x); self.flush(); return len(x)
    def flush(self): self.a.flush(); self.b.flush()
    @property
    def encoding(self):return self.a.encoding
    def isatty(self):return False

def run():
    need(not OUT.exists() and not OUT.is_symlink(),'OUTPUT_EXISTS'); logs=PROJ/'logs'; logs.mkdir(exist_ok=True); p=logs/f'h09_p_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.log'
    with p.open('x',encoding='utf-8',newline='\n') as f, contextlib.redirect_stdout(Tee(sys.stdout,f)), contextlib.redirect_stderr(Tee(sys.stderr,f)), threadpool_limits(limits=1):
        print('LOG='+str(p),flush=True)
        try: run_body()
        except (Exception,SystemExit):
            print('TASK_STATUS=STOPPED',flush=True); traceback.print_exc(); raise SystemExit(1)

if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('check','run'): raise SystemExit('Usage: run_p.py check|run')
    if sys.argv[1]=='check':
        with threadpool_limits(limits=1): check()
    else: run()
