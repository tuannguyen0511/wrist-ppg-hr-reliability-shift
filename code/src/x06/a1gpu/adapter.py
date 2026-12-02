import numpy as np
from pathlib import Path
import pickle

def context(spec,time,n):
    idx=np.maximum(np.arange(n)[:,None]+np.arange(-6,1),0)
    # 20 s: six 2 s leading segments, followed by current 8 s window.
    # Missing segments repeat the first 2 s of the earliest window.
    t=np.concatenate([np.tile(time[:128],(6,1)),time],axis=0)
    return spec[idx],np.stack([t[i*128:i*128+1280] for i in range(n)])

def arrays(ppg,acc,hr,n):
    from beliefppg.datasets.pipeline_generator import prepare_session_spec,prepare_session_time
    ppg=np.asarray(ppg).reshape(-1,1);acc=np.asarray(acc);hr=np.asarray(hr).reshape(-1)
    # Trim to frozen grid, before upstream preprocessing only if channels differ in complete window count.
    end=8+2*(n-1)
    if min(len(ppg)//64,len(acc)//32)<end or len(hr)<n: raise ValueError('GRID_LENGTH_MISMATCH')
    # Keep full recording normalization when both channels yield same count.
    if (len(ppg)-512)//128 != (len(acc)-256)//64: ppg=ppg[:end*64];acc=acc[:end*32]
    spec=prepare_session_spec(ppg,acc,64,32,8,2,64,.5,3.5)
    time=prepare_session_time(ppg,64,64,.1,18)
    x=context(spec,time,n)
    assert x[0].shape==(n,7,64,2) and x[1].shape==(n,1280,1)
    assert all(np.isfinite(a).all() for a in (*x,hr[:n]))
    return x,hr[:n].astype('float32')

def load(path,n):
    with Path(path).open('rb') as f: d=pickle.load(f,encoding='latin1')
    return arrays(d['signal']['wrist']['BVP'],d['signal']['wrist']['ACC'],d['label'],n)
