import os,sys,time,json,subprocess
from pathlib import Path
os.environ.update(TF_USE_LEGACY_KERAS='1',WANDB_MODE='disabled')
os.environ.pop('CUDA_VISIBLE_DEVICES',None)
from integrity import preflight,root,source
import tensorflow as tf
gpus=tf.config.list_physical_devices('GPU')
if not tf.test.is_built_with_cuda() or not gpus: raise RuntimeError('NO_CUDA_GPU_IN_TRAINING_PROCESS')
tf.config.set_visible_devices(gpus[0],'GPU')
tf.config.experimental.set_memory_growth(gpus[0],True)
# Model/optimizer explicitly placed on GPU; normal CPU-only input ops remain allowed.
cores=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
tf.config.threading.set_intra_op_parallelism_threads(cores)
tf.config.threading.set_inter_op_parallelism_threads(2)
import numpy as np
import pandas as pd
from adapter import arrays,load
# Import-only compatibility for the unused W&B monitoring integration.
# No upstream source file or algorithm is modified. Never instantiate W&B callbacks.
import importlib
try:
 importlib.import_module('wandb.keras')
except ModuleNotFoundError as exc:
 if exc.name != 'wandb.keras': raise
 integration=importlib.import_module('wandb.integration.keras')
 assert hasattr(integration,'WandbMetricsLogger') and hasattr(integration,'WandbModelCheckpoint')
 sys.modules['wandb.keras']=integration
 print('WANDB_IMPORT_ALIAS=wandb.integration.keras (monitoring disabled)',flush=True)
from train_eval import generate_loso_split,set_seed
from beliefppg.util.args import parse_args
from beliefppg.datasets.pipeline_generator import join_sessions
from beliefppg.model.belief_ppg import build_belief_ppg
from beliefppg.model.binned_regression_loss import BinnedRegressionLoss
from beliefppg.model.prior_layer import PriorLayer
from beliefppg.util.augmentations import add_augmentations
from beliefppg.util.callbacks import get_callbacks
print('TF_VERSION='+tf.__version__, 'PYTHON='+sys.version.split()[0], 'GPU_VISIBLE='+str(tf.config.list_physical_devices('GPU')), 'CPU_CORES='+str(cores),sep='\n',flush=True)
args=parse_args();set_seed(args.seed)
# Verify integrity before any training, including the synthetic test.
paths,folds=preflight()
class Timer(tf.keras.callbacks.Callback):
 def __init__(self):super().__init__();self.times=[]
 def on_epoch_begin(self,epoch,logs=None):self.t=time.perf_counter()
 def on_epoch_end(self,epoch,logs=None):
  self.times.append(time.perf_counter()-self.t);print(f'EPOCH={epoch+1} SECONDS={self.times[-1]:.6f}',flush=True)
def ds(a):return tf.data.Dataset.from_tensor_slices(a)
def fit(train,val,epochs):
 tr=add_augmentations(join_sessions(train,True).cache().shuffle(5000),args)
 with tf.device('/GPU:0'):
  m=build_belief_ppg(args.n_frames,args.n_bins,args.freq,use_time_backbone=args.use_time_backbone)
  m.compile(optimizer=tf.optimizers.Adam(args.init_lr),loss=BinnedRegressionLoss(args.n_bins,args.min_hz,args.max_hz,args.sigma_y))
  assert m.trainable_variables and all(v.device.upper().endswith('/DEVICE:GPU:0') for v in m.trainable_variables), 'MODEL_VARIABLES_NOT_ON_GPU'
  print('MODEL_BUILD_PASS GPU_TRAINABLE_VARIABLES='+str(len(m.trainable_variables)),flush=True);timer=Timer()
  m.fit(tr.batch(args.batch_size),validation_data=join_sessions(val,False).cache().batch(args.batch_size),epochs=epochs,verbose=0,callbacks=get_callbacks(args.patience,False)+[timer])
  assert len(timer.times)==epochs
 return m,timer.times
def synth(k):
 t=np.arange(64*40)/64;u=np.arange(32*40)/32
 return arrays(np.sin(2*np.pi*(1.2+k*.1)*t),np.stack([np.sin(2*np.pi*u+j) for j in range(3)],1),70+k+np.sin(np.arange(17)/3),17)
print('=== SYNTHETIC GPU TEST ===',flush=True)
a,b=synth(0),synth(1);m,_=fit([ds(a)],[ds(b)],1)
with tf.device('/GPU:0'):
 prior=PriorLayer(64,.5,3.5,is_online=True,return_probs=False,uncert='entropy');prior.fit_layer([a[1]],distr='gauss');inf=tf.keras.Model(m.input,prior(m.output))
for data in (a,b):
 pred,unc=inf.predict(ds(data).batch(128),verbose=0);assert len(pred)==len(data[1]) and np.isfinite(pred).all() and np.isfinite(unc).all();mapping=dict(zip(range(len(data[1])),pred));assert set(mapping)==set(range(17))
print('SYNTHETIC_TEST=PASS MATCHED=34 UNMATCHED=0',flush=True)
del m,inf,prior,a,b;tf.keras.backend.clear_session();set_seed(args.seed)
table=pd.read_csv(root/'outputs/T03/windows_dalia.csv',usecols=['subject','window_i','t_start_s']);counts={}
for s,g in table.groupby('subject'):
 i=g.window_i.to_numpy();assert np.array_equal(i,np.arange(len(i))) and np.array_equal(g.t_start_s,2*i);counts[s]=len(i)
assert set(counts)==set(paths)
tr,va,te=next(f for f in generate_loso_split(sorted(paths)) if list(f[2])==['S1']);assert set(tr)|set(va)==set(next(f['train_subjects'] for f in folds if f['held_out']=='S1'));assert len(tr)==12 and len(va)==2 and not set(tr)&set(va) and 'S1' not in set(tr)|set(va)
print('=== REAL GPU TIMING (2 EPOCHS) ===',flush=True)
print('FOLD_S1 TRAIN=12 VALIDATION=2 HELD_OUT=1',flush=True)
train=[ds(load(paths[s],counts[s])) for s in tr];val=[ds(load(paths[s],counts[s])) for s in va]
_,times=fit(train,val,2);sec=sum(times)/2
print(f'SEC_PER_EPOCH_GPU={sec:.6f}')
for n in (100,300,1000):print(f'ETA_HOURS_{n}EP={16*n*sec/3600:.6f}')
print('PREDICTIONS_SAVED=NO',flush=True)
