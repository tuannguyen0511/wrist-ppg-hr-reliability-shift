"""Strict, deterministic CPU/GPU matmul comparison; no dataset access."""
import hashlib
import json
import numpy as np


def verify_result(cpu, gpu, device):
    if not device.upper().endswith('/DEVICE:GPU:0'):
        raise RuntimeError('GPU_MATMUL_DEVICE_MISMATCH: '+device)
    if not np.isfinite(cpu).all() or not np.isfinite(gpu).all():
        raise RuntimeError('MATMUL_NONFINITE')
    if not np.array_equal(cpu, gpu):
        raise RuntimeError('MATMUL_CPU_GPU_MISMATCH')
    # Canonical float32 bytes, treating signed zero identically.
    def checksum(a):
        a=np.asarray(a,dtype='<f4').copy(); a[a==0]=0
        return hashlib.sha256(a.tobytes(order='C')).hexdigest()
    return checksum(cpu),checksum(gpu)


def main():
    import tensorflow as tf
    print('TF_VERSION='+tf.__version__,flush=True)
    print('CUDA_BUILD='+str(tf.test.is_built_with_cuda()),flush=True)
    print('TF_BUILD_INFO='+json.dumps(tf.sysconfig.get_build_info(),default=str,sort_keys=True),flush=True)
    gpus=tf.config.list_physical_devices('GPU')
    print('GPU_VISIBLE='+str(gpus),flush=True)
    if not tf.test.is_built_with_cuda() or not gpus:
        raise RuntimeError('NO_CUDA_GPU_VISIBLE: TensorFlow CUDA build or GPU unavailable')
    tf.config.set_visible_devices(gpus[0],'GPU')
    tf.config.experimental.set_memory_growth(gpus[0],True)
    tf.config.set_soft_device_placement(False)
    print('GPU_DETAILS='+str(tf.config.experimental.get_device_details(gpus[0])),flush=True)
    rng=np.random.default_rng(12)
    # Small integer-valued float32 operands: exact sums within float32 precision.
    a=rng.integers(-4,5,size=(4096,4096),dtype=np.int16).astype(np.float32)
    b=rng.integers(-4,5,size=(4096,4096),dtype=np.int16).astype(np.float32)
    with tf.device('/CPU:0'):
        c=tf.matmul(tf.convert_to_tensor(a),tf.convert_to_tensor(b)).numpy()
    with tf.device('/GPU:0'):
        result=tf.matmul(tf.convert_to_tensor(a),tf.convert_to_tensor(b))
        d=result.numpy()  # Synchronize GPU execution and propagate kernel errors.
    ch,gh=verify_result(c,d,result.device)
    print('MATMUL_DEVICE='+result.device,flush=True)
    print('MATMUL_CPU_SUM='+str(c.sum(dtype=np.float64)),flush=True)
    print('MATMUL_GPU_SUM='+str(d.sum(dtype=np.float64)),flush=True)
    print('MATMUL_CPU_SHA256='+ch,flush=True)
    print('MATMUL_GPU_SHA256='+gh,flush=True)
    print('GPU_KERNEL_PASS=YES',flush=True)

if __name__=='__main__':
    main()
