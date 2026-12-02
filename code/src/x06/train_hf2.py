#!/usr/bin/env python3
"""X06-A2 coordinator and isolated fold worker. No fidelity statistics."""
import os, sys, json, csv, hashlib, time, subprocess, re, math, shutil, traceback, fcntl
from pathlib import Path
from importlib import metadata as md
ROOT=Path.cwd(); ST=ROOT/'outputs/X06_STAGE'; HERE=Path(__file__).resolve().parent
V=Path(sys.prefix); E=V/'x06_option_a_retry_evidence'; LOCK=ROOT/'configs/X06_tf_gpu_probe.lock'
SEED=20261126; SUBJECTS=[f'S{i}' for i in range(1,16)]; UNITS=SUBJECTS+['FINAL']
COLS=['subject','window_i','HR_BELIEF','ENTROPY','STD']

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def atomic(p, data):
    p=Path(p); t=p.with_name(p.name+'.tmp'); t.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf-8'); os.replace(t,p)
def assert_sha(p,h):
    if sha(p)!=h.lower(): raise RuntimeError('HASH_FAIL '+str(p))
def manifest(p,exclude=()):
    return {f.relative_to(p).as_posix():sha(f) for f in sorted(p.rglob('*')) if f.is_file() and f.name not in exclude}
def sums(p, entries):
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(''.join(f'{h}  {n}\n' for n,h in sorted(entries.items())),encoding='utf-8'); os.replace(t,p)
def verify_unit(p,run_id,unit,counts,ledger=None):
    if ledger is not None: assert sha(p/'COMPLETE.json')==ledger[unit],'CHECKPOINT_MANIFEST_HASH_FAIL '+unit
    m=read(p/'COMPLETE.json'); assert m['run_id']==run_id and m['fold']==unit,'CHECKPOINT_ID_FAIL'
    assert manifest(p,('COMPLETE.json',))==m['files'],'CHECKPOINT_HASH_FAIL '+unit
    assert 1<=m['best_epoch']<=m['epochs']<=10000 and m['wall_seconds']>0
    assert m['determinism'] in ('ON','OFF')
    assert {'raw_model.keras','inference_model.keras'} <= set(m['files']),'MODEL_FILESET_FAIL'
    if unit!='FINAL':
        with (p/'oof.csv').open(newline='') as f:
            r=csv.DictReader(f); assert r.fieldnames==COLS; rows=list(r)
        assert len(rows)==counts[unit] and all(x['subject']==unit and int(x['window_i'])==i and all(math.isfinite(float(x[k])) for k in COLS[2:]) for i,x in enumerate(rows)), 'OOF_GRID_FAIL '+unit
    else: assert not (p/'oof.csv').exists()
    return m

def env_gate():
    from packaging.utils import canonicalize_name
    assert sys.version_info[:2]==(3,11) and V.resolve()==(Path.home()/'.venvs/NCHU_5090_A01_x06_gpu').resolve()
    assert 'wsl2' in os.uname().release.lower()
    text=LOCK.read_text(); expected={canonicalize_name(a):b for a,b in re.findall(r'^([\w.-]+)==([^\s]+)$',text,re.M)}
    actual={canonicalize_name(d.metadata['Name']):d.version for d in md.distributions()}
    assert actual==expected and actual['tensorflow']=='2.21.0','GPU_ENV_VERSION_LOCK_FAIL'
    status=E/'status.txt'; assert 'GPU_FEASIBLE=YES' in status.read_text() and re.search(r'^RC=0$',status.read_text(),re.M),'GPU_PROBE_NOT_PASS'
    for name in ['tf_before.json','tf_after.json','ld_library_path.txt','status.txt']:
        p=E/name; assert f'# evidence {p} sha256:{sha(p)}' in text,'GPU_EVIDENCE_HASH_FAIL '+name
    assert os.environ.get('LD_LIBRARY_PATH')==(E/'ld_library_path.txt').read_text().strip(),'CUDA_PATH_LOCK_FAIL'
    # Use exact fingerprint routine from the validated repair script.
    p=ROOT/'src/x06/a1gpu_option_a_hf2/repair.py'; assert_sha(p,'86f573a92c191fc7256ca1a1cfaf083bf744b01d4027c39146288acbab5e38e4')
    import importlib.util
    spec=importlib.util.spec_from_file_location('locked_repair',p); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    assert mod.fingerprint()==read(E/'tf_before.json')==read(E/'tf_after.json'),'TF_BUILD_CHANGED'
    for name,h in [('adapter.py','c2d9b5d31bb61b033fa845df3be53dfbec1e55762bdf0aa6444cf82abe3976d2'),('integrity.py','efac6e82af885decad3349e3cf720b0cd2e21f76402d6431435287bbfe6286d2')]:
        assert_sha(ROOT/'src/x06/a1gpu'/name,h);assert_sha(ROOT/'src/x06/a1t'/name,h)
    sys.path.insert(0,str(ROOT/'src/x06/a1gpu'))
    return sha(LOCK)

def preflight():
    assert_sha(HERE/'train.py','7c1d496fe04e51115528288a56ed62bc5b72dd01e8275713297a6e3e202e4ae3')
    lock_sha=env_gate()
    from integrity import preflight as gate
    paths,folds=gate()
    import pandas as pd
    import numpy as np
    t=pd.read_csv(ROOT/'outputs/T03/windows_dalia.csv',usecols=['subject','window_i','t_start_s']); counts={}
    for s,g in t.groupby('subject'):
        i=g.window_i.to_numpy();assert np.array_equal(i,np.arange(len(i))) and np.array_equal(g.t_start_s,2*i);counts[s]=len(i)
    assert set(counts)==set(SUBJECTS)==set(paths)
    # Identical upstream split generation without importing TF in the coordinator.
    # Verify with the upstream function in every worker before fitting.
    from sklearn.model_selection import KFold
    seq=np.array(sorted(paths)); splits={}
    for tr_ix,re_ix in KFold(n_splits=4,shuffle=True,random_state=7).split(seq):
        rest=seq[re_ix]
        for _ in range(len(rest)):
            splits[str(rest[-1])]={'train':list(seq[tr_ix])+list(rest[:-3]),'val':list(rest[-3:-1])};rest=np.roll(rest,1)
    for f in folds:
        s=f['held_out']; x=splits[s];assert len(x['train'])==12 and len(x['val'])==2 and set(x['train'])|set(x['val'])==set(f['train_subjects']) and not set(x['train'])&set(x['val']) and s not in set(x['train'])|set(x['val'])
    # Predeclared, fixed final-model validation split: reuse S1 internal validation.
    val=splits['S1']['val']; splits['FINAL']={'train':[s for s in sorted(paths) if s not in val],'val':val}
    spec={'seed':SEED,'gpu_lock_sha256':lock_sha,'runner_sha256':sha(HERE/'train.py'),'folds_sha256':sha(ROOT/'outputs/T03/loso_folds.json'),'grid_sha256':sha(ROOT/'outputs/T03/windows_dalia.csv'),'manifest_sha256':'358f5b014c92bff966eeea8dba0fde9c5f5dcd066c4f75008a2072422699d1c1','paths':{s:str(p) for s,p in paths.items()},'counts':counts,'splits':splits,'max_epochs':10000,'patience':50,'batch_size':128,'initial_lr':0.00025,'OPS':'OPS-10 (BeliefPPG context padding = OPS-08)','final_validation_rule':'reuse S1 internal validation; all 15 in development, 13 weight-training + 2 validation'}
    return spec

def unit_path(unit): return ST/'final_model' if unit=='FINAL' else ST/'fold_models'/unit

def decode_recording(model, features, prior, unit, n):
    """Run upstream sum-product once per complete recording, with fresh prior instances.
    The raw neural net remains batched; no prior state reset or symbolic assign.
    """
    import tensorflow as tf
    import numpy as np
    from beliefppg.model.prior_layer import PriorLayer
    assert prior.is_online.numpy() and not prior.return_probs
    transition=prior.transition_prior.numpy()
    assert np.isfinite(transition).all()
    inputs=tf.data.Dataset.from_tensor_slices(tuple(features)).batch(128)
    # Direct batches avoid Keras Dataset tuple interpretation.
    parts=[]
    for batch in inputs:
        z=model(list(batch),training=False)
        assert z.device.upper().endswith('/DEVICE:GPU:0'),'GPU_RAW_OUTPUT_PLACEMENT_FAIL'
        parts.append(z.numpy())
    probs=np.concatenate(parts,axis=0)
    assert probs.shape==(n,prior.dim) and np.isfinite(probs).all() and np.all(probs>=0)
    assert np.allclose(probs.sum(axis=1),1,rtol=1e-5,atol=1e-5),'RAW_PROBABILITY_INVALID'
    def one(uncert):
        fresh=PriorLayer(prior.dim,prior.min_hz,prior.max_hz,is_online=True,return_probs=False,transition_prior=transition,uncert=uncert)
        h,u=fresh.call(tf.convert_to_tensor(probs,dtype=tf.float32))
        assert h.device.upper().endswith('/DEVICE:GPU:0'),'GPU_PRIOR_OUTPUT_PLACEMENT_FAIL'
        return np.asarray(h.numpy()).reshape(-1),np.asarray(u.numpy()).reshape(-1)
    h,e=one('entropy'); h2,d=one('std')
    assert len(h)==len(e)==len(d)==n and all(np.isfinite(a).all() for a in (h,h2,e,d)) and np.allclose(h,h2,rtol=1e-5,atol=1e-4),'OOF_PREDICTION_INVALID'
    assert np.all(e>=-1e-5) and np.all(d>=0),'OOF_UNCERTAINTY_INVALID'
    return h,e,d

def write_oof(work,unit,h,e,d):
    tmp=work/'oof.csv.tmp'
    with tmp.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(COLS);w.writerows((unit,i,format(float(a),'.12g'),format(float(b),'.12g'),format(float(c),'.12g')) for i,(a,b,c) in enumerate(zip(h,e,d)))
    os.replace(tmp,work/'oof.csv')

def prior_continuity_gate():
    """Independent synthetic recurrence check spanning two 128-window boundaries."""
    import tensorflow as tf
    import numpy as np
    from beliefppg.model.prior_layer import PriorLayer
    rng=np.random.default_rng(SEED); dim=64; n=257
    t=np.exp(-np.abs(np.arange(dim)[:,None]-np.arange(dim)[None,:])/3).astype('float32')
    p=rng.uniform(.01,1,(n,dim)).astype('float32');p/=p.sum(axis=1,keepdims=True)
    state=np.full(dim,1/dim,dtype=np.float32);ref=[]
    for q in p:
        state=(t@state)*q;state/=state.sum();ref.append(state.copy())
    ref=np.asarray(ref);bins=(30+180*np.arange(dim)/dim).astype('float32')
    rh=ref@bins; re=-np.sum(ref*np.log(ref+1e-10),axis=1);rd=np.sqrt(np.maximum(0,ref@(bins*bins)-rh*rh))
    with tf.device('/GPU:0'):
        for u,expected in [('entropy',re),('std',rd)]:
            layer=PriorLayer(dim,.5,3.5,is_online=True,return_probs=False,transition_prior=t,uncert=u)
            h,v=layer.call(tf.constant(p))
            assert h.device.upper().endswith('/DEVICE:GPU:0'),'GPU_PRIOR_OUTPUT_PLACEMENT_FAIL'
            assert np.allclose(h.numpy(),rh,rtol=2e-5,atol=2e-4) and np.allclose(v.numpy(),expected,rtol=2e-4,atol=2e-3),'PRIOR_CONTINUITY_GATE_FAIL '+u
    print('PRIOR_CONTINUITY_GATE_PASS WINDOWS=257',flush=True)

def recover_s1():
    """Recover only the observed S1 failure, without modifying either model file."""
    env_gate()
    from integrity import source
    import tensorflow as tf
    import numpy as np
    from beliefppg.model.belief_ppg import build_belief_ppg
    from beliefppg.model.binned_regression_loss import BinnedRegressionLoss
    from beliefppg.model.prior_layer import PriorLayer
    from adapter import load
    g=tf.config.list_physical_devices('GPU');assert g and tf.test.is_built_with_cuda() and tf.__version__=='2.21.0','GPU_UNAVAILABLE'
    tf.config.set_visible_devices(g[0],'GPU');tf.config.experimental.set_memory_growth(g[0],True)
    tf.config.threading.set_intra_op_parallelism_threads(len(os.sched_getaffinity(0)));tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED);tf.config.experimental.enable_op_determinism()
    start=time.monotonic();spec=read(ST/'run_spec.json');rid=sha(ST/'run_spec.json');work=ST/'.work/S1';evidence=read(ST/'hf2_recovery.json')
    assert evidence['run_id']==rid and evidence['runner_sha256']==sha(__file__)
    for name,h in evidence['s1_model_hashes'].items():assert_sha(work/name,h)
    prior_continuity_gate()
    with tf.device('/GPU:0'):
        raw=tf.keras.models.load_model(str(work/'raw_model.keras'),compile=False)
        inf=tf.keras.models.load_model(str(work/'inference_model.keras'),compile=False)
        prior=inf.get_layer('prior_layer');assert isinstance(prior,PriorLayer)
        assert raw.trainable_variables and all(v.device.upper().endswith('/DEVICE:GPU:0') for v in raw.trainable_variables),'GPU_VARIABLE_PLACEMENT_FAIL'
        prefix=tf.keras.Model(inf.input,prior.input)
        a,b=raw.get_weights(),prefix.get_weights()
        assert len(a)==len(b) and all(np.array_equal(x,y) for x,y in zip(a,b)),'S1_RAW_INFERENCE_WEIGHTS_MISMATCH'
        test=load(spec['paths']['S1'],spec['counts']['S1'])
        h,e,d=decode_recording(raw,test[0],prior,'S1',spec['counts']['S1']);write_oof(work,'S1',h,e,d)
    for name,h in evidence['s1_model_hashes'].items():assert_sha(work/name,h)
    progress=evidence['s1_original_progress'];x=spec['splits']['S1']
    m={'run_id':rid,'fold':'S1','epochs':progress['epoch'],'best_epoch':progress['best_epoch'],'wall_seconds':progress['elapsed_minutes']*60+(time.monotonic()-start),'determinism':'ON','train':x['train'],'validation':x['val'],'files':manifest(work,('COMPLETE.json',)),'timing_note':'lower bound: original final-epoch elapsed plus recovery duration; original post-fit time unavailable','recovery':'HF2 preserved both trained model files'}
    atomic(work/'COMPLETE.json',m)
    print('S1_RECOVERY_PASS RETRAINED=NO MATCHED='+str(len(h)),flush=True)

def worker(unit,mode):
    env_gate()
    from integrity import source
    import tensorflow as tf
    g=tf.config.list_physical_devices('GPU'); assert g and tf.test.is_built_with_cuda() and tf.__version__=='2.21.0','GPU_UNAVAILABLE'
    tf.config.set_visible_devices(g[0],'GPU');tf.config.experimental.set_memory_growth(g[0],True)
    tf.config.threading.set_intra_op_parallelism_threads(len(os.sched_getaffinity(0)));tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED)
    work=ST/'.work'/unit; spec=read(ST/'run_spec.json'); run_id=sha(ST/'run_spec.json')
    lineage=read(ST/'hf2_recovery.json');assert lineage['runner_sha256']==sha(__file__) and lineage['run_id']==run_id,'HF2_WORKER_LINEAGE_FAIL'
    def det_failure(exc):
        # Never treat OOM, driver errors, generic kernel failures as determinism failures.
        s=str(exc).lower(); return (not any(x in s for x in ['out of memory','resource exhausted','cuda_error','failed to launch','device lost','illegal memory','cudnn_status','cublas_status']) and 'determin' in s and any(x in s for x in ['not support','not implemented','unimplemented','no deterministic','not available','cannot','could not','requires']))
    try:
        if mode=='ON':
            try: tf.config.experimental.enable_op_determinism()
            except Exception as e:
                atomic(work/'det_failure.json',{'type':type(e).__name__,'message':str(e),'phase':'enable'}); return 73
        import numpy as np
        import importlib
        try: importlib.import_module('wandb.keras')
        except ModuleNotFoundError as exc:
            if exc.name!='wandb.keras':raise
            sys.modules['wandb.keras']=importlib.import_module('wandb.integration.keras')
        from train_eval import generate_loso_split
        from beliefppg.util.args import parse_args
        from beliefppg.datasets.pipeline_generator import join_sessions
        from beliefppg.model.belief_ppg import build_belief_ppg
        from beliefppg.model.binned_regression_loss import BinnedRegressionLoss
        from beliefppg.model.prior_layer import PriorLayer
        from beliefppg.util.augmentations import add_augmentations
        from beliefppg.util.callbacks import get_callbacks
        from adapter import load
        sys.argv=[sys.argv[0]];args=parse_args();assert (args.batch_size,args.init_lr,args.patience,args.n_frames,args.prior)==(128,.00025,50,7,'gauss')
        x=spec['splits'][unit];tr=x['train'];va=x['val'];expected={str(te[0]):(list(a),list(b)) for a,b,te in generate_loso_split(sorted(spec['paths']))}
        if unit!='FINAL':assert (tr,va)==expected[unit]
        else:assert va==expected['S1'][1] and set(tr)|set(va)==set(SUBJECTS)
        start=time.monotonic(); counts=spec['counts']; paths=spec['paths']
        def ds(a):return tf.data.Dataset.from_tensor_slices(a)
        train=[load(paths[s],counts[s]) for s in tr]; val=[load(paths[s],counts[s]) for s in va]
        tds=add_augmentations(join_sessions([ds(a) for a in train],True).cache().shuffle(5000),args).batch(128)
        vds=join_sessions([ds(a) for a in val],False).cache().batch(128)
        class Progress(tf.keras.callbacks.Callback):
            def __init__(self):super().__init__();self.epochs=0;self.best=0;self.bestval=float('inf')
            def on_epoch_end(self,epoch,logs=None):
                self.epochs=epoch+1; v=float(logs['val_loss']); loss=float(logs['loss'])
                if not math.isfinite(v) or not math.isfinite(loss):raise RuntimeError('NONFINITE_TRAINING_LOSS')
                if v<self.bestval:self.bestval=v;self.best=epoch+1
                atomic(ST/'progress.json',{'fold':unit,'epoch':self.epochs,'best_epoch':self.best,'elapsed_minutes':(time.monotonic()-start)/60,'determinism':mode,'status':'TRAINING'})
        with tf.device('/GPU:0'):
            model=build_belief_ppg(args.n_frames,args.n_bins,args.freq,use_time_backbone=args.use_time_backbone)
            model.compile(optimizer=tf.optimizers.Adam(args.init_lr),loss=BinnedRegressionLoss(args.n_bins,args.min_hz,args.max_hz,args.sigma_y))
            assert model.trainable_variables and all(v.device.upper().endswith('/DEVICE:GPU:0') for v in model.trainable_variables),'GPU_VARIABLE_PLACEMENT_FAIL'
            cb=get_callbacks(args.patience,False);es=next(c for c in cb if isinstance(c,tf.keras.callbacks.EarlyStopping)); prog=Progress()
            model.fit(tds,validation_data=vds,epochs=10000,verbose=0,callbacks=cb+[prog])
            assert prog.best and es.best_weights is not None
            # Preserve upstream best-validation checkpoint even when max epochs is reached.
            model.set_weights(es.best_weights)
            model.save(str(work/'raw_model.keras'))
            prior=PriorLayer(args.n_bins,args.min_hz,args.max_hz,is_online=True,return_probs=False,uncert='entropy');prior.fit_layer([a[1] for a in train],distr=args.prior)
            assert np.isfinite(prior.transition_prior.numpy()).all()
            # Fresh state in the saved inference model. Save before held-out inference.
            inf=tf.keras.Model(model.input,prior(model.output));inf.save(str(work/'inference_model.keras'))
            if unit!='FINAL':
                test=load(paths[unit],counts[unit])
                h,e,d=decode_recording(model,test[0],prior,unit,counts[unit]);write_oof(work,unit,h,e,d)
        # Check saved model deserializes and can run an actual inference on GPU.
        with tf.device('/GPU:0'):
            restored=tf.keras.models.load_model(str(work/'inference_model.keras'),compile=False)
            result=restored([a[:1] for a in val[0][0]],training=False)
            assert all(np.isfinite(a.numpy()).all() for a in result),'MODEL_RELOAD_FAIL'
        m={'run_id':run_id,'fold':unit,'epochs':prog.epochs,'best_epoch':prog.best,'wall_seconds':time.monotonic()-start,'determinism':mode,'train':tr,'validation':va,'files':manifest(work,('COMPLETE.json',))}
        atomic(work/'COMPLETE.json',m);return 0
    except Exception as exc:
        if mode=='ON' and det_failure(exc):
            atomic(work/'det_failure.json',{'type':type(exc).__name__,'message':str(exc),'phase':'runtime'});return 73
        raise

def smoke():
    """PC-only serialization gate on synthetic signals; no real training or error metrics."""
    env_gate()
    from integrity import source
    import tensorflow as tf
    import numpy as np
    g=tf.config.list_physical_devices('GPU');assert g and tf.test.is_built_with_cuda()
    tf.config.set_visible_devices(g[0],'GPU');tf.config.experimental.set_memory_growth(g[0],True)
    tf.keras.utils.set_random_seed(SEED)
    from beliefppg.model.belief_ppg import build_belief_ppg
    from beliefppg.model.binned_regression_loss import BinnedRegressionLoss
    from beliefppg.model.prior_layer import PriorLayer
    from adapter import arrays
    work=ST/'.work'/'serialization_smoke'
    if work.exists():shutil.rmtree(work)
    work.mkdir()
    t=np.arange(64*40)/64;u=np.arange(32*40)/32
    a=arrays(np.sin(2*np.pi*1.2*t),np.stack([np.sin(2*np.pi*u+j) for j in range(3)],1),70+np.sin(np.arange(17)/3),17)
    with tf.device('/GPU:0'):
        m=build_belief_ppg(7,64,64,use_time_backbone=True);m.compile(optimizer=tf.optimizers.Adam(.00025),loss=BinnedRegressionLoss(64,.5,3.5,1.5))
        assert all(v.device.upper().endswith('/DEVICE:GPU:0') for v in m.trainable_variables)
        prior=PriorLayer(64,.5,3.5,is_online=True,return_probs=False,uncert='entropy');prior.fit_layer([a[1]],distr='gauss')
        inf=tf.keras.Model(m.input,prior(m.output))
        m.save(str(work/'raw_model.keras'));inf.save(str(work/'inference_model.keras'))
        restored=tf.keras.models.load_model(str(work/'inference_model.keras'),compile=False)
        x=[z[:2] for z in a[0]];p=restored(x,training=False)
        assert all(np.isfinite(z.numpy()).all() for z in p)
        raw=tf.keras.models.load_model(str(work/'raw_model.keras'),compile=False)
        assert np.isfinite(raw(x,training=False).numpy()).all()
    shutil.rmtree(work);print('MODEL_SERIALIZATION_SMOKE_PASS',flush=True)

def coordinator():
    spec=preflight();
    if ST.exists() and not (ST/'run_spec.json').exists():
        assert not any(ST.iterdir()),'UNREGISTERED_STAGE_EXISTS'
    ST.mkdir(exist_ok=True); (ST/'fold_models').mkdir(exist_ok=True);(ST/'.work').mkdir(exist_ok=True)
    with (ST/'.run.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rp=ST/'run_spec.json'
        if rp.exists(): assert read(rp)==spec,'RESUME_RUN_SPEC_MISMATCH'
        else:
            assert not any((ST/'fold_models').iterdir()) and not (ST/'final_model').exists(),'UNREGISTERED_OUTPUTS';atomic(rp,spec)
        rid=sha(rp);counts=spec['counts']; mode='ON'; fallback=ST/'determinism_fallback.json'
        lp=ST/'checkpoint_ledger.json'
        if not lp.exists():atomic(lp,{})
        ledger=read(lp);assert set(ledger)<=set(UNITS),'CHECKPOINT_LEDGER_FAIL'
        def commit(work,p,unit):
            h=sha(work/'COMPLETE.json')
            if unit in ledger:assert ledger[unit]==h,'CHECKPOINT_MANIFEST_HASH_FAIL '+unit
            else:ledger[unit]=h;atomic(lp,ledger)
            os.replace(work,p)
        smoke_record=ST/'serialization_smoke.json'
        if smoke_record.exists():assert read(smoke_record)=={'run_id':rid,'status':'PASS'},'SMOKE_RECORD_FAIL'
        else:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'smoke'],check=True);atomic(smoke_record,{'run_id':rid,'status':'PASS'})
        if (ST/'SHA256SUMS.txt').exists():
            recorded={n.strip().lstrip('*'):h for h,n in (line.split(maxsplit=1) for line in (ST/'SHA256SUMS.txt').read_text().splitlines())}
            assert manifest(ST,('SHA256SUMS.txt','.run.lock'))==recorded,'FINAL_STAGE_HASH_FAIL'
            for unit in UNITS:verify_unit(unit_path(unit),rid,unit,counts,ledger)
            for k,v in read(ST/'handoff.json').items():print(f'{k}={v}',flush=True)
            return
        # Immutable HF2 lineage. The original run_spec remains unchanged for checkpoint IDs.
        evidence_path=ST/'hf2_recovery.json'
        if not evidence_path.exists():
            assert not ledger and not any((ST/'fold_models').iterdir()) and not (ST/'final_model').exists(),'HF2_EXPECTS_UNCOMMITTED_S1'
            work=ST/'.work/S1';assert set(manifest(work))=={'raw_model.keras','inference_model.keras'},'S1_RECOVERY_FILESET_FAIL'
            progress=read(ST/'progress.json');assert progress['fold']=='S1' and progress['status']=='TRAINING' and progress['epoch']==120 and progress['best_epoch']==70 and progress['determinism']=='ON' and progress['elapsed_minutes']>0
            log=ROOT/'logs/NCHU_5090_A01-X06-A2_20261125_235103_8386.log';txt=log.read_text(errors='replace')
            assert "AttributeError: 'SymbolicTensor' object has no attribute 'assign'" in txt and 'FOLD_FAILED S1 RC=1' in txt and 'STOP_CHECKPOINTS_PRESERVED' in txt,'HF2_FAILURE_PROVENANCE_FAIL'
            atomic(evidence_path,{'run_id':rid,'runner_sha256':sha(__file__),'base_runner_sha256':sha(HERE/'train.py'),'s1_model_hashes':manifest(work),'s1_original_progress':progress,'original_log_sha256':sha(log),'original_log':str(log.relative_to(ROOT)),'inference_rule':'fresh upstream PriorLayer per uncertainty; single sum-product pass per recording; raw network batched 128','timing_note':'S1 wall_seconds lower bound; no original post-fit timing available'})
        evidence=read(evidence_path);assert evidence['run_id']==rid and evidence['runner_sha256']==sha(__file__) and evidence['base_runner_sha256']==sha(HERE/'train.py'),'HF2_LINEAGE_FAIL'
        assert_sha(ROOT/evidence['original_log'],evidence['original_log_sha256'])
        if fallback.exists(): mode='OFF'
        completed=[]
        for unit in UNITS:
            p=unit_path(unit)
            if p.exists():
                if unit=='S1':
                    for name,h in evidence['s1_model_hashes'].items():assert_sha(p/name,h)
                m=verify_unit(p,rid,unit,counts,ledger);completed.append(m);print(f"FOLD={unit} SKIP=VERIFIED EPOCHS={m['epochs']} BEST_EPOCH={m['best_epoch']} MINUTES={m['wall_seconds']/60:.3f}",flush=True);continue
            work=ST/'.work'/unit
            # Fold-level resume only. Discard only incomplete scratch owned by this runner.
            if unit=='S1' and not (work/'COMPLETE.json').exists():
                assert work.is_dir() and unit not in ledger,'S1_RECOVERY_REQUIRED'
                for name,h in evidence['s1_model_hashes'].items():assert_sha(work/name,h)
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'recover_s1'],check=True)
            if work.exists():
                if (work/'COMPLETE.json').exists():
                    if unit=='S1':
                        for name,h in evidence['s1_model_hashes'].items():assert_sha(work/name,h)
                    m=verify_unit(work,rid,unit,counts);commit(work,p,unit);completed.append(m);print(f"FOLD={unit} RECOVERED EPOCHS={m['epochs']} BEST_EPOCH={m['best_epoch']} MINUTES={m['wall_seconds']/60:.3f}",flush=True);continue
                assert unit not in ledger,'CHECKPOINT_LEDGER_WITHOUT_COMPLETE '+unit
                shutil.rmtree(work)
            assert unit not in ledger,'CHECKPOINT_LEDGER_WITHOUT_UNIT '+unit
            work.mkdir();atomic(ST/'progress.json',{'fold':unit,'epoch':0,'status':'PREPARING','determinism':mode})
            rc=subprocess.call([sys.executable,str(Path(__file__).resolve()),'worker',unit,mode])
            if rc==73 and mode=='ON' and (work/'det_failure.json').is_file():
                evidence=read(work/'det_failure.json');atomic(fallback,{'fold':unit,**evidence});mode='OFF';shutil.rmtree(work);work.mkdir()
                print('DETERMINISM=OFF FALLBACK_RECORDED',flush=True)
                rc=subprocess.call([sys.executable,str(Path(__file__).resolve()),'worker',unit,mode])
            if rc!=0:raise RuntimeError(f'FOLD_FAILED {unit} RC={rc}; checkpoints preserved')
            m=verify_unit(work,rid,unit,counts);commit(work,p,unit);completed.append(m)
            print(f"FOLD={unit} EPOCHS={m['epochs']} STOP_EPOCH={m['epochs']} BEST_EPOCH={m['best_epoch']} MINUTES={m['wall_seconds']/60:.3f}",flush=True)
        def write_csv(p,header,rows):
            tmp=p.with_suffix('.tmp');
            with tmp.open('w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
            os.replace(tmp,p)
        def rows():
            for u in SUBJECTS:
                with (unit_path(u)/'oof.csv').open(newline='') as f:
                    r=csv.reader(f);assert next(r)==COLS;yield from r
        write_csv(ST/'dalia_belief_oof.csv',COLS,rows());write_csv(ST/'training_log.csv',['fold','epochs','best_epoch','wall_seconds','determinism'],((m['fold'],m['epochs'],m['best_epoch'],m['wall_seconds'],m['determinism']) for m in completed))
        n=sum(counts.values()); det=','.join(sorted({m['determinism'] for m in completed}));handoff={'TASK':'X06-A2','FOLDS_DONE':15,'FINAL_MODEL_DONE':'YES','TOTAL_HOURS':sum(m['wall_seconds'] for m in completed)/3600,'TOTAL_HOURS_NOTE':'S1 time is a lower bound; original post-fit time unavailable','MATCHED_WINDOWS':n,'UNMATCHED_WINDOWS':0,'DETERMINISM':det,'RC':0}
        atomic(ST/'handoff.json',handoff);atomic(ST/'progress.json',{'status':'COMPLETE','fold':'FINAL','epoch':completed[-1]['epochs']})
        entries=manifest(ST,('SHA256SUMS.txt','.run.lock'));sums(ST/'SHA256SUMS.txt',entries);assert manifest(ST,('SHA256SUMS.txt','.run.lock'))==entries
        for k,v in handoff.items():print(f'{k}={v}',flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='recover_s1':recover_s1();sys.exit(0)
    if len(sys.argv)>1 and sys.argv[1]=='worker':sys.exit(worker(sys.argv[2],sys.argv[3]))
    if len(sys.argv)>1 and sys.argv[1]=='smoke':smoke();sys.exit(0)
    try:coordinator()
    except Exception:
        traceback.print_exc();print('TASK=X06-A2\nRC=1\nSTOP_CHECKPOINTS_PRESERVED',flush=True);sys.exit(1)
