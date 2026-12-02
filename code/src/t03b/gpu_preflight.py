"""Prove CUDA GPU is available and can execute DeepPPG before DaLiA processing."""
import os,sys,json
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from cnn import DeepPPG,seed_all
if not torch.cuda.is_available():raise RuntimeError('T03B_CUDA_UNAVAILABLE')
n=torch.cuda.device_count();match=[i for i in range(n) if '5090' in torch.cuda.get_device_name(i)]
if not match:raise RuntimeError('T03B_EXPECTED_RTX5090_GPU_NOT_FOUND '+str([torch.cuda.get_device_name(i) for i in range(n)]))
i=match[0];torch.cuda.set_device(i)
cap=torch.cuda.get_device_capability(i)
if cap[0]<12:raise RuntimeError('T03B_CUDA_SM_120_NOT_AVAILABLE')
seed_all(20261121)
m=DeepPPG().to(f'cuda:{i}').eval()
x=torch.zeros((2,7,4,1025),device=f'cuda:{i}')
with torch.inference_mode():y=m(x)
if tuple(y.shape)!=(2,) or not torch.isfinite(y).all():raise RuntimeError('T03B_GPU_FORWARD_FAIL')
print('T03B_CUDA_PREFLIGHT_PASS '+json.dumps(dict(torch_version=torch.__version__,cuda_version=torch.version.cuda,
    device=torch.cuda.get_device_name(i),capability=cap,parameter_count=sum(p.numel() for p in m.parameters()),
    deterministic=torch.are_deterministic_algorithms_enabled())),flush=True)
