import hashlib,json,numpy as np

def compare(cpu,gpu,device):
 if not device.upper().endswith('/DEVICE:GPU:0'): raise RuntimeError('MATMUL_DEVICE_MISMATCH '+device)
 if not np.isfinite(cpu).all() or not np.isfinite(gpu).all(): raise RuntimeError('MATMUL_NONFINITE')
 c=cpu.astype(np.float64); g=gpu.astype(np.float64)
 norm=float(np.linalg.norm(c)); rel=float(np.linalg.norm(c-g))/max(norm,1e-30)
 cs=float(c.sum()); gs=float(g.sum()); checksum_rel=abs(cs-gs)/max(abs(cs),1.0)
 print(f'MATMUL_CPU_SUM={cs} MATMUL_GPU_SUM={gs} REL_CHECKSUM={checksum_rel:.9g} REL_L2={rel:.9g}',flush=True)
 for label,x in [('CPU',cpu),('GPU',gpu)]:
  y=np.array(x,dtype='<f4',copy=True); y[y==0]=0
  print(f'MATMUL_{label}_SHA256='+hashlib.sha256(y.tobytes()).hexdigest(),flush=True)
 if rel>1e-3 or checksum_rel>1e-3: raise RuntimeError('MATMUL_RELATIVE_TOLERANCE_FAIL')
 print('MATMUL_CHECK=PASS',flush=True)

def main():
 import tensorflow as tf
 print('TF_VERSION='+tf.__version__,flush=True)
 print('TF_BUILD_INFO='+json.dumps(tf.sysconfig.get_build_info(),default=str,sort_keys=True),flush=True)
 gpus=tf.config.list_physical_devices('GPU'); print('GPU_VISIBLE='+str(gpus),flush=True)
 if not tf.test.is_built_with_cuda() or not gpus: raise RuntimeError('NO_CUDA_GPU_VISIBLE')
 tf.config.set_visible_devices(gpus[0],'GPU'); tf.config.experimental.set_memory_growth(gpus[0],True); tf.config.set_soft_device_placement(False)
 rng=np.random.default_rng(12)
 a=rng.integers(-4,5,(4096,4096),dtype=np.int16).astype(np.float32); b=rng.integers(-4,5,(4096,4096),dtype=np.int16).astype(np.float32)
 with tf.device('/CPU:0'): c=tf.matmul(a,b).numpy()
 with tf.device('/GPU:0'):
  d=tf.matmul(a,b); g=d.numpy()
 compare(c,g,d.device)
if __name__=='__main__': main()
