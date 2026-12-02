"""Original Deep PPG architecture implementation following Director-locked 2019 specification.
No GalaxyPPG use; training targets are frozen T03 ECG reference windows.
"""
from __future__ import annotations
import copy, os, pathlib, hashlib, math, random
import numpy as np

try:
    import torch
    from torch import nn
except ImportError:
    torch=None;nn=None

if nn is not None:
 class DeepPPG(nn.Module):
    def __init__(self):
        super().__init__()
        self.start1=nn.Sequential(nn.Conv2d(4,8,(1,1)),nn.BatchNorm2d(8),nn.ELU())
        self.start2=nn.Sequential(nn.Conv2d(8,16,(7,3)),nn.BatchNorm2d(16),nn.ELU(),nn.MaxPool2d((1,2),(1,2)))
        stack=[];c=16
        for i in range(1,8):
            nxt=2**(i+4)
            stack += [nn.Conv2d(c,nxt,(1,3)),nn.BatchNorm2d(nxt),nn.ELU(),nn.MaxPool2d((1,2),(1,2))]
            c=nxt
        self.stack=nn.Sequential(*stack)
        self.end=nn.Sequential(nn.Conv2d(c,32,(1,1)),nn.BatchNorm2d(32),nn.ELU())
        self.fc1=nn.Linear(64,512)
        self.bn1=nn.BatchNorm1d(512)
        self.elu=nn.ELU()
        self.dropout=nn.Dropout(.5)
        self.fc2=nn.Linear(512,1)
    def forward(self,x):
        if x.ndim!=4 or x.shape[1:]!=(7,4,1025):raise RuntimeError('CNN_TENSOR_SHAPE_FAIL')
        z=x.permute(0,2,1,3).contiguous()
        z=self.end(self.stack(self.start2(self.start1(z))))
        z=z.flatten(1)
        if z.shape[1]!=64:raise RuntimeError('CNN_FLATTEN_SHAPE_MISMATCH:'+str(z.shape))
        return self.fc2(self.dropout(self.elu(self.bn1(self.fc1(z))))).flatten()
else:
 class DeepPPG:
    def __init__(self):raise RuntimeError('TORCH_NOT_INSTALLED')

STEPS=15000; BATCH=128; VAL_EVERY=250; LR=.001

def seed_all(seed):
    random.seed(seed);np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends,'cudnn'):
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
    # Avoid hardware-dependent TF32 shortcuts; report flags.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def safe_torch_save(obj,p):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    if tmp.exists():raise RuntimeError('STALE_TORCH_TMP:'+str(tmp))
    torch.save(obj,tmp);os.replace(tmp,p)

def train_one(data,history,targets,tr_idx,va_idx,dest,seed,meta,device):
    """Train EXACTLY 15000 iterations; on resume restore optimizer and RNG states.
    Best checkpoint is selected among every-250-step validation and final iteration.
    Returns hash-verified best state_dict path. Never tunes architecture/lr/iterations.
    """
    dest=pathlib.Path(dest); dest.mkdir(parents=True,exist_ok=True)
    best_path=dest/'best.pt';done_path=dest/'done.json';progress=dest/'progress.pt'
    import json
    from common import sha,safe_json
    if done_path.exists():
        d=json.loads(done_path.read_text('utf-8'))
        if d.get('metadata')!=meta or not best_path.is_file() or d.get('best_sha256')!=sha(best_path):
            raise RuntimeError('CNN_DONE_CHECKPOINT_VERSION_MISMATCH:'+str(dest))
        print('T03B_CNN_REUSED_VERIFIED '+str(dest),flush=True)
        return best_path,d
    seed_all(seed)
    model=DeepPPG().to(device)
    optim=torch.optim.Adam(model.parameters(),lr=LR)
    start=0;best=float('inf');best_step=-1
    generator=torch.Generator(device=device).manual_seed(seed)
    if progress.exists():
        cp=torch.load(progress,map_location=device,weights_only=True)
        if cp['metadata']!=meta:raise RuntimeError('CNN_PROGRESS_VERSION_MISMATCH')
        from common import sha
        if cp.get('best_sha256') != (sha(best_path) if best_path.exists() else None):
            raise RuntimeError('CNN_INTERRUPTED_CHECKPOINT_PAIR_MISMATCH')
        model.load_state_dict(cp['model']);optim.load_state_dict(cp['optim'])
        generator.set_state(cp['generator_state'])
        torch.set_rng_state(cp['torch_rng_state'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state_all(cp['cuda_rng_states'])
        start=int(cp['step']);best=float(cp['best']);best_step=int(cp['best_step'])
        print('T03B_CNN_RESUME step='+str(start)+' '+str(dest),flush=True)
    tr=torch.as_tensor(tr_idx,dtype=torch.long,device=device)
    va=torch.as_tensor(va_idx,dtype=torch.long,device=device)
    if len(tr)<BATCH or len(va)==0:raise RuntimeError('CNN_INSUFFICIENT_TRAIN_VALIDATION_WINDOWS')
    xref=data;href=history;yref=targets
    from torch.nn import functional as F
    for step in range(start+1,STEPS+1):
        model.train()
        selection=tr[torch.randint(len(tr),(BATCH,),generator=generator,device=device)]
        xb=xref[href[selection]]
        pred=model(xb)
        loss=F.l1_loss(pred,yref[selection]);optim.zero_grad(set_to_none=True)
        loss.backward();optim.step()
        if step%VAL_EVERY==0 or step==STEPS:
            model.eval();valid_loss=0.;nvalid=0
            with torch.inference_mode():
                for c in va.split(512):
                    z=model(xref[href[c]])
                    valid_loss+=float(torch.sum(torch.abs(z-yref[c])).item());nvalid+=len(c)
            valid_loss/=nvalid
            if not np.isfinite(valid_loss):raise RuntimeError('CNN_VALIDATION_LOSS_NONFINITE')
            if valid_loss<best:
                best=valid_loss;best_step=step
                safe_torch_save({'metadata':meta,'step':step,'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                                 'validation_mae_bpm':best},best_path)
            from common import sha
            cp={'metadata':meta,'step':step,'best':best,'best_step':best_step,
                'best_sha256':sha(best_path),
                'model':model.state_dict(),'optim':optim.state_dict(),
                'generator_state':generator.get_state(),'torch_rng_state':torch.get_rng_state(),
                'cuda_rng_states':torch.cuda.get_rng_state_all() if device.type=='cuda' else []}
            safe_torch_save(cp,progress)
            print(f'T03B_CNN_TRAIN {dest.name} step={step}/{STEPS} val_mae_bpm={valid_loss:.6f} best={best:.6f}',flush=True)
    d={'metadata':meta,'best_sha256':sha(best_path),'best_step':best_step,'best_val_mae_bpm':best,
       'steps_completed':STEPS,'iterations_per_model':STEPS,'batch_size':BATCH,'lr':LR,'validation_interval_steps':VAL_EVERY}
    safe_json(done_path,d)
    # Remove large optimizer state AFTER completing immutable best checkpoint+manifest.
    if progress.exists():progress.unlink()
    print('T03B_CNN_MODEL_PASS '+str(dest)+' best='+str(best)+' best_step='+str(best_step),flush=True)
    return best_path,d

@torch.inference_mode() if torch is not None else (lambda f:f)
def predict(model_path,spec,history,indices,device):
    ck=torch.load(model_path,map_location='cpu',weights_only=True)
    model=DeepPPG().to(device);model.load_state_dict(ck['state_dict']);model.eval()
    out=[]
    idx=torch.as_tensor(indices,dtype=torch.long,device=device)
    for batch in idx.split(512):
        out.append(model(spec[history[batch]]).float().cpu().numpy())
    return np.concatenate(out) if out else np.array([],dtype=np.float32)

def all_gpu_data(spectra,subjects):
    if torch is None:raise RuntimeError('TORCH_NOT_INSTALLED')
    if not torch.cuda.is_available():raise RuntimeError('RTX5090_CUDA_UNAVAILABLE')
    if not str(torch.version.cuda):raise RuntimeError('PYTORCH_CUDA_WHEEL_NOT_FOUND')
    match=[i for i in range(torch.cuda.device_count()) if '5090' in torch.cuda.get_device_name(i)]
    if not match:raise RuntimeError('GPU_MISMATCH_EXPECT_RTX5090')
    index=match[0];torch.cuda.set_device(index)
    cap=torch.cuda.get_device_capability(index);name=torch.cuda.get_device_name(index)
    if cap[0]<12:raise RuntimeError(f'GPU_SM120_REQUIRED found={name} cc={cap}')
    seed_all(20261121)
    dev=torch.device(f'cuda:{index}')
    # Store spectra once on GPU, not seven expanded copies: ~1.1 GiB for DaLiA.
    n=len(subjects)
    h=np.empty((n,7),np.int64)
    start=0
    for i in range(n):
        if i==0 or subjects[i]!=subjects[i-1]:start=i
        h[i]=np.maximum(np.arange(i-6,i+1),start)
    spec=torch.as_tensor(spectra,dtype=torch.float32,device=dev)
    history=torch.as_tensor(h,dtype=torch.long,device=dev)
    return dev,spec,history,dict(device_name=name,compute_capability=list(cap),torch=torch.__version__,cuda=torch.version.cuda,
      cudnn=torch.backends.cudnn.version(),deterministic=torch.are_deterministic_algorithms_enabled(),
      cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,
      tf32_matmul=torch.backends.cuda.matmul.allow_tf32)
