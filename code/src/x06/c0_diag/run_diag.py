#!/usr/bin/env python3
"""X06-C0-DIAG: locked S2 inference reproducibility. No outcomes, no stage writes."""
import copy, importlib.util, json, os, sys, traceback
from pathlib import Path
import numpy as np
ROOT=Path.cwd(); ST=ROOT/'outputs/X06_STAGE'
C0_SHA='156c4f55c3754b05bc24547d799c810397b2e8747931785833c97fd5e684aed7'
SEED=20261126; TOL=1e-4; VARIABLES=('HR_BELIEF','ENTROPY','STD')
FIELDS=('D1_MAXDIFF','D2_LSTM_FLAGS','D3_PASS','D4_MAXDIFF','D5_SD_SUMMARY','D5_FRACTION_IN_RANGE','DROPOUT_ONLY')
class IntegrityError(RuntimeError):pass

def need(ok,msg):
    if not ok:raise IntegrityError(msg)

def emit(k,v):
    print(k+'='+ (v if isinstance(v,str) else json.dumps(v,separators=(',',':'),allow_nan=False)),flush=True)

def load_c0():
    import hashlib
    p=ROOT/'src/x06/c0/run_c0.py'
    need(hashlib.sha256(p.read_bytes()).hexdigest()==C0_SHA,'C0_SOURCE_HASH')
    spec=importlib.util.spec_from_file_location('locked_c0_diag',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def maxdiff(a,b):
    a=np.asarray(a);b=np.asarray(b)
    need(a.shape==b.shape and a.size>0 and np.isfinite(a).all() and np.isfinite(b).all(),'DIFF_SHAPE_OR_FINITE')
    return float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64))))

def weights_diff(raw,prefix):
    r={l.name:l for l in raw.layers};p={l.name:l for l in prefix.layers}
    need(len(r)==len(raw.layers) and len(p)==len(prefix.layers) and r.keys()==p.keys(),'WEIGHT_LAYER_SET')
    diffs=[];count=0
    for name in sorted(r):
        a,b=r[name],p[name]
        need(type(a)==type(b),'WEIGHT_LAYER_CLASS')
        wa,wb=a.get_weights(),b.get_weights()
        need(len(wa)==len(wb),'WEIGHT_TENSOR_COUNT')
        for x,y in zip(wa,wb):
            need(x.dtype==y.dtype,'WEIGHT_DTYPE');diffs.append(maxdiff(x,y));count+=1
    need(count==len(raw.weights)==len(prefix.weights) and count>0,'WEIGHT_TOTAL_COUNT')
    return max(diffs),count

def training_arguments(x):
    # Legacy TF-Keras serializes each inbound connection as [layer,node,tensor,kwargs].
    # Also recognize dict-based graph configs. Inspect only the saved call kwargs.
    out=[]
    if isinstance(x,dict):
        if 'training' in x:out.append(x['training'])
        for k,v in x.items():
            if k!='training':out.extend(training_arguments(v))
    elif isinstance(x,(list,tuple)):
        for v in x:out.extend(training_arguments(v))
    return out

def lstm_flags(config):
    flags={}
    for l in config['layers']:
        if l['class_name']=='LSTM':
            name=l['config']['name'];args=training_arguments(l['inbound_nodes'])
            need(name not in flags and all(type(a) is bool for a in args),'LSTM_GRAPH_FLAG_INVALID')
            flags[name]={'dropout':float(l['config']['dropout']),'training_arguments':args}
    need(len(flags)==2,'LSTM_LAYER_COUNT');return flags

def dropout_off_config(config):
    flags=lstm_flags(config);need(all(x['dropout']==.1 for x in flags.values()),'UNEXPECTED_LOCKED_LSTM_DROPOUT')
    clone=copy.deepcopy(config)
    for l in clone['layers']:
        if l['class_name']=='LSTM':l['config']['dropout']=0.0
    return clone

def clone_off(tf,model):
    # Clone only the network, not the stateful prior. Preserve graph call kwargs.
    expected=dropout_off_config(model.get_config())
    def clone_function(layer):
        config=layer.get_config()
        if isinstance(layer,tf.keras.layers.LSTM):config['dropout']=0.0
        return layer.__class__.from_config(config)
    new=tf.keras.models.clone_model(model,clone_function=clone_function)
    # Copy by layer identity, not global weight ordering.
    for layer in model.layers:new.get_layer(layer.name).set_weights(layer.get_weights())
    need(weights_diff(model,new)[0]==0,'CLONE_WEIGHT_COPY')
    need(lstm_flags(new.get_config())==lstm_flags(expected),'CLONE_LSTM_FLAGS')
    return new

def probabilities(tf,model,x,n,dim):
    # Same batching and call as frozen A2-HF2 decode_recording.
    parts=[]
    for batch in tf.data.Dataset.from_tensor_slices(tuple(x)).batch(128):
        z=model(list(batch),training=False)
        need(z.device.upper().endswith('/DEVICE:GPU:0'),'GPU_PROBABILITY_PLACEMENT')
        parts.append(z.numpy())
    p=np.concatenate(parts,axis=0)
    need(p.shape==(n,dim) and np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(1),1,rtol=1e-5,atol=1e-5),'PROBABILITY_INVALID');return p

def decode(run,model,x,prior,n):
    v=np.column_stack(run.decode_recording(model,x,prior,'S2',n)).astype(np.float64)
    need(v.shape==(n,3) and np.isfinite(v).all(),'DECODE_INVALID');return v

def variable_diff(a,b):
    need(a.ndim==2 and a.shape[1]==3 and a.shape==b.shape,'DECODE_DIFF_SHAPE')
    return {k:maxdiff(a[:,j],b[:,j]) for j,k in enumerate(VARIABLES)}

def mc_summary(draws,ref):
    a=np.asarray(draws,dtype=np.float64);ref=np.asarray(ref,dtype=np.float64)
    need(a.ndim==3 and a.shape[0]==10 and a.shape[1:]==ref.shape and ref.ndim==2 and ref.shape[1]==3 and len(ref)>0 and np.isfinite(a).all() and np.isfinite(ref).all(),'MC_SHAPE_OR_FINITE')
    # Sample SD of 10 independent requested draws, not prediction error.
    sd=np.std(a,axis=0,ddof=1);lo=a.min(0);hi=a.max(0)
    stats={k:{'median':float(np.median(sd[:,j])),'P95':float(np.percentile(sd[:,j],95)),'max':float(sd[:,j].max())} for j,k in enumerate(VARIABLES)}
    frac={k:float(np.mean((ref[:,j]>=lo[:,j])&(ref[:,j]<=hi[:,j]))) for j,k in enumerate(VARIABLES)}
    return stats,frac

def verdict(d1,d3,frac):
    failed=[]
    if not (d1['weights']==0 and d1['prior']==0):failed.append('D1')
    if not d3:failed.append('D3')
    if not frac['HR_BELIEF']>=.70:failed.append('D5')
    return not failed,failed

def preflight():
    c=load_c0();b1,entries,keys,groups,paths,alg,adapter,run,ref=c.preflight()
    spec=c.read(ST/'run_spec.json');meta=c.read(ST/'fold_models/S2/COMPLETE.json');split=spec['splits']['S2']
    train=split['train'];val=split['val'];ids=set(c.IDS)
    need(len(train)==12 and len(set(train))==12 and len(val)==2 and len(set(val))==2 and not set(train)&set(val) and set(train)|set(val)==ids-{'S2'},'S2_SPLIT')
    need(meta['train']==train and meta['validation']==val,'S2_SPLIT_ORDER')
    need(spec['batch_size']==128 and spec['OPS']=='OPS-10 (BeliefPPG context padding = OPS-08)','A2_SPEC')
    locks=b1.verify_g2c(ROOT,ST/'G2C_LOCKS.json',c.G2C)
    for f in ('raw_model.keras','inference_model.keras','COMPLETE.json'):
        key='fold_models/S2/'+f;need(locks['outputs/X06_STAGE/'+key]==entries[key],'S2_LOCK')
    manifest=(ST/'SHA256SUMS.txt').read_bytes()
    return c,b1,entries,manifest,groups,paths,adapter,run,ref,train

def setup_tf(run):
    import tensorflow as tf
    from beliefppg.model.belief_ppg import build_belief_ppg # registration only
    from beliefppg.model.binned_regression_loss import BinnedRegressionLoss
    from beliefppg.model.prior_layer import PriorLayer
    g=tf.config.list_physical_devices('GPU');need(g and tf.test.is_built_with_cuda() and tf.__version__=='2.21.0','GPU_ENV')
    tf.config.set_visible_devices(g[0],'GPU');tf.config.experimental.set_memory_growth(g[0],True)
    tf.config.threading.set_intra_op_parallelism_threads(len(os.sched_getaffinity(0)));tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED);tf.config.experimental.enable_op_determinism();run.prior_continuity_gate()
    return tf,PriorLayer

def check_gpu(model):
    need(bool(model.trainable_variables) and all(v.device.upper().endswith('/DEVICE:GPU:0') for v in model.trainable_variables),'MODEL_GPU_PLACEMENT')

def diagnostic(state,tf,PriorLayer,results):
    c,b1,entries,manifest,groups,paths,adapter,run,ref,train=state
    n=len(groups['S2']);b,a=c.wrist(paths['S2']);x=c.features(b,a,n,None,adapter,False);del b,a
    tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(SEED)
    with tf.device('/GPU:0'):
        raw=tf.keras.models.load_model(str(ST/'fold_models/S2/raw_model.keras'),compile=False)
        inf=tf.keras.models.load_model(str(ST/'fold_models/S2/inference_model.keras'),compile=False)
        prior=inf.get_layer('prior_layer');need(isinstance(prior,PriorLayer) and prior.dim==64 and prior.min_hz==.5 and prior.max_hz==3.5 and bool(prior.is_online.numpy()) and not prior.return_probs,'PRIOR_CONFIG')
        prefix=tf.keras.Model(inf.input,prior.input);check_gpu(raw);check_gpu(prefix)
        # D1. A2 passes adapter.load(...)[1] in recorded training order to fit_layer.
        # These are native DaLiA training labels, not the frozen HR_ECG table.
        wdiff,count=weights_diff(raw,prefix);ys=[]
        for s in train:
            _,y=adapter.load(paths[s],len(groups[s]));ys.append(y);del _
        refit=PriorLayer(64,.5,3.5,is_online=True,return_probs=False,uncert='entropy');refit.fit_layer(ys,distr='gauss');del ys
        d1={'weights':wdiff,'prior':maxdiff(prior.transition_prior.numpy(),refit.transition_prior.numpy())}
        results['D1_MAXDIFF']=d1;emit('D1_MAXDIFF',d1);emit('D1_WEIGHT_TENSORS',count);emit('D1_EXACT','YES' if all(v==0 for v in d1.values()) else 'NO')
        # D2. Report actual loaded graph flags on both network instances.
        flags={'raw':lstm_flags(raw.get_config()),'prefix':lstm_flags(prefix.get_config())}
        results['D2_LSTM_FLAGS']=flags;emit('D2_LSTM_FLAGS',flags)
        # D3. No disk serialization of the clones, no modifications to locked models.
        ro=clone_off(tf,raw);po=clone_off(tf,prefix);check_gpu(ro);check_gpu(po)
        p0=probabilities(tf,ro,x,n,prior.dim);p1=probabilities(tf,po,x,n,prior.dim);p2=probabilities(tf,po,x,n,prior.dim)
        d3={'raw_vs_prefix_prob':maxdiff(p0,p1),'repeat_prob':maxdiff(p1,p2),'repeat_decode':variable_diff(decode(run,po,x,prior,n),decode(run,po,x,prior,n))}
        ok3=all(v<=TOL for v in [d3['raw_vs_prefix_prob'],d3['repeat_prob'],*d3['repeat_decode'].values()]);emit('D3_MAXDIFF',d3);results['D3_PASS']='YES' if ok3 else 'NO';emit('D3_PASS',results['D3_PASS'])
        del ro,po,p0,p1,p2
        # D4/5. Same locked prefix instance; reset only the public RNG seed immediately before each run.
        # No forced internal RNG resets, no model reload, no seed search.
        def draw(seed):
            tf.keras.utils.set_random_seed(seed)
            return decode(run,prefix,x,prior,n)
        d4=variable_diff(draw(SEED),draw(SEED));results['D4_MAXDIFF']=d4;emit('D4_MAXDIFF',d4)
        draws=np.stack([draw(seed) for seed in range(1,11)],axis=0)
        sd,frac=mc_summary(draws,ref);del draws
        results['D5_SD_SUMMARY']=sd;results['D5_FRACTION_IN_RANGE']=frac;emit('D5_SD_SUMMARY',sd);emit('D5_FRACTION_IN_RANGE',frac);emit('D5_PASS','YES' if frac['HR_BELIEF']>=.70 else 'NO')
        ok,failed=verdict(d1,ok3,frac);results['DROPOUT_ONLY']='YES' if ok else 'NO';emit('FAILED_CHECKS',failed)

def final_verify(state):
    c,b1,entries,manifest,*_=state
    need((ST/'SHA256SUMS.txt').read_bytes()==manifest,'STAGE_MANIFEST_CHANGED')
    need(b1.parse_sums(ST/'SHA256SUMS.txt')==entries,'STAGE_ENTRY_CHANGED');c.verify_stage(ST,entries,79)
    b1.verify_g2c(ROOT,ST/'G2C_LOCKS.json',c.G2C);c.amendment(ROOT/'plan');need(not (ST/c.OUT).exists(),'BRIDGE_OUTPUT_EXISTS')
    emit('X06_STAGE_SHA_PASS','79/79');emit('STAGE_MANIFEST_UNCHANGED','YES')

def main():
    results={};state=None;rc=0
    try:state=preflight();tf,PriorLayer=setup_tf(state[7])
    except Exception as e:emit('PREFLIGHT_FAIL',type(e).__name__);emit('ERROR_LOCATION',location(e));rc=41
    if rc==0:
        try:diagnostic(state,tf,PriorLayer,results)
        except Exception as e:emit('DIAG_RUNTIME_STOP',type(e).__name__);emit('ERROR_LOCATION',location(e));rc=1
    if state is not None:
        try:final_verify(state)
        except Exception as e:emit('FINAL_INTEGRITY_FAIL',type(e).__name__);emit('ERROR_LOCATION',location(e));rc=41
    emit('PROJECT','NCHU_5090_A01');emit('TASK','X06-C0-DIAG')
    for k in FIELDS:
        if k=='DROPOUT_ONLY':emit(k,results.get(k,'NOT_EVALUATED') if rc==0 else 'NOT_EVALUATED')
        elif k not in results:emit(k,'NOT_EVALUATED')
    emit('RC',rc);return rc

def location(e):
    f=traceback.extract_tb(e.__traceback__)[-1];return f'{Path(f.filename).name}:{f.lineno}:{f.name}'
if __name__=='__main__':sys.exit(main())
