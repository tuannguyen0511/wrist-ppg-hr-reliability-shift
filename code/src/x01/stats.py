"""Exploratory subject bootstrap: explicit ID mapping and fixed seeds."""
import numpy as np
SEED=20261123
N_BOOT=2000

def canonical_id(x):
 t=str(x)
 return (t.rstrip('0123456789'),int(t[len(t.rstrip('0123456789')):])) if t.rstrip('0123456789')!=t else (t,-1)

def subject_draw_ids(ids,seed=SEED,n_boot=N_BOOT):
 canonical=sorted(map(str,ids),key=canonical_id)
 assert len(canonical)==len(set(canonical))
 rng=np.random.default_rng(seed)
 idx=rng.integers(0,len(canonical),(n_boot,len(canonical)),dtype=np.int32)
 return np.asarray(canonical,dtype=object)[idx]

def percentile_ci(samples):
 a=np.asarray(samples,dtype=float)
 if a.size==0 or not np.isfinite(a).all():raise RuntimeError('X01_BOOTSTRAP_NONFINITE')
 return [float(x) for x in np.quantile(a,[.025,.975])]

def subject_boot_median(subject_values,draw_ids):
 """Invariant to list order, including lexicographic S10/S2."""
 ids=list(subject_values.keys()); by_id={str(s):i for i,s in enumerate(ids)}
 a=np.asarray([subject_values[k] for k in ids],float)
 selected=np.asarray([[by_id[str(s)] for s in row] for row in draw_ids],int)
 return np.median(a[selected],axis=1)

def weighted_p90(errors,subject_ids,weights=None):
 """Equal-subject empirical CDF, first point reaching 90%."""
 e=np.asarray(errors,float);s=np.asarray(subject_ids,str)
 ok=np.isfinite(e);e=e[ok];s=s[ok]
 if len(e)==0:raise RuntimeError('X01_BOOTSTRAP_NO_ERRORS')
 ids=sorted(set(s),key=canonical_id)
 by={subject:i for i,subject in enumerate(ids)}
 ind=np.asarray([by[z] for z in s],int)
 per=np.bincount(ind,minlength=len(ids)).astype(float)
 counts=np.ones(len(ids)) if weights is None else np.asarray([weights.get(z,0) for z in ids],float)
 point_w=counts[ind]/per[ind]
 order=np.argsort(e,kind='stable')
 pos=np.searchsorted(np.cumsum(point_w[order]),0.9*np.sum(counts),side='left')
 return float(e[order[min(pos,len(e)-1)]])

def bootstrap_weighted_p90(errors,subject,draw_ids):
 sub=np.asarray(subject,dtype=str);vals=np.asarray(errors,float)
 ids=sorted(set(sub),key=canonical_id)
 by={s:i for i,s in enumerate(ids)}
 if any(s not in by for s in np.asarray(draw_ids,dtype=str).ravel()):
  raise RuntimeError('X01_BOOTSTRAP_UNKNOWN_SUBJECT')
 denom={s:np.sum(sub==s) for s in ids}
 out=[]
 for draw in draw_ids:
  counts={s:0 for s in ids}
  for s in draw:counts[str(s)]+=1
  out.append(weighted_p90(vals,sub,counts))
 return np.asarray(out,float)
