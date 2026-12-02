import numpy as np,csv
from adapter import context
s=np.arange(12*64*2).reshape(12,64,2);t=np.arange(30*64).reshape(-1,1);a,b=context(s,t,12)
assert a.shape==(12,7,64,2) and b.shape==(12,1280,1)
for i in range(12):
 assert np.array_equal(a[i],s[np.maximum(np.arange(i-6,i+1),0)])
 assert np.array_equal(b[i,-512:],t[i*128:i*128+512])
 if i>=6:assert np.array_equal(b[i],t[(i-6)*128:(i-6)*128+1280])
print('OPS10_CONTEXT_PASS matched=12 unmatched=0')
with open('HEAD200.csv',encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
assert len(r)==200 and len({(x['subject'],x['window_i']) for x in r})==200 and all(float(x['t_start_s'])==2*int(x['window_i']) for x in r)
print('HEAD200_GRID_PASS 200/200')
try:import tensorflow
except ImportError:print('SYNTHETIC_TRAINING_NOT_RUN: TensorFlow unavailable')
