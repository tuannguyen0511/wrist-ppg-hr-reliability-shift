"""Erratum E2: derived error/ECG shift and 164-value frozen identity gate."""
from __future__ import annotations
import json,sys,pathlib
import numpy as np
import pandas as pd
from core import require,numeric,yes,sha

class Shifted:
 def __init__(self,df):
  self.df=df
  data=[json.loads(s) for s in df.ecg_shift_results_json]
  require(all(set(map(str,range(-4,5)))<=set(z) for z in data),'X01_HF1_SHIFT_GRID_MISSING')
  self.valid={d:np.asarray([bool(z[str(d)][0]) for z in data],bool) for d in range(-4,5)}
  self.ref={d:np.asarray([float(z[str(d)][1]) if z[str(d)][1] is not None else np.nan for z in data]) for d in range(-4,5)}
  original=numeric(df,'HR_ECG_bpm');zero=self.ref[0]
  require(np.array_equal(np.isfinite(original),np.isfinite(zero)),'X01_HF1_HR_ECG_JSON0_MISSING_MISMATCH')
  dif=np.abs(original[np.isfinite(original)]-zero[np.isfinite(zero)])
  require((dif<=1e-9).all(),'X01_HF1_HR_ECG_JSON0_IDENTITY_FAIL')
  self.n_checked=int(np.isfinite(original).sum())

 def error(self,d,arm):
  hr=numeric(self.df,'HR_PPG_welch' if arm=='WELCH' else 'HR_CNN')
  return np.abs(hr-self.ref[d])

 def missing(self,arm):
  hr=numeric(self.df,'HR_PPG_welch' if arm=='WELCH' else 'HR_CNN')
  return (~np.isfinite(hr))|(~yes(self.df.device_present))


def frozen_t03_algorithms(root):
 modpath=pathlib.Path(root)/'src/t03/algorithms.py'
 require(modpath.is_file(),'X01_HF1_FROZEN_T03_ALGORITHMS_MISSING')
 from core import external_module
 mod=external_module(modpath,'x01_hf1_t03_frozen_algorithms')
 return mod.rank_keep,mod.weighted_quantile,mod.score_threshold,mod.fit_model,mod.score_model


def run_gate(root,a,b,sa,sb,rank_keep,weighted_quantile):
 frozen=pd.read_csv(root/'outputs/T04_HF6/grid_81.csv',low_memory=False)
 subset=frozen[(frozen.scope=='ALL')&(frozen.endpoint=='E2')&(frozen.method=='COMBINED')]
 sub=a.subject.to_numpy(dtype=str);idx=numeric(a,'t_start_utc_ms')
 diffs=[];cnt=0
 for de in range(-4,5):
  for dg in range(-4,5):
   pair=sa.valid[de]&sb.valid[dg]
   for dev,df,sh,d in [('T_E4',a,sa,de),('T_GW5',b,sb,dg)]:
    err=sh.error(d,'WELCH');miss=sh.missing('WELCH')
    sel,cov=rank_keep(numeric(df,'score_WELCH_COMBINED'),sub,idx,pair,miss,.8)
    val=weighted_quantile(err[sel],sub[sel],.9)
    row=subset[(subset.delta_e4_s==de)&(subset.delta_gw5_s==dg)&(subset.arm=='WELCH')&(subset.quantity==dev)]
    require(len(row)==1,'X01_HF1_GATE_ROW_MISSING')
    old=float(row.iloc[0].value);diffs.append(abs(val-old));cnt+=1
    require(abs(val-old)<=1e-9,f'X01_HF1_IDENTITY_GATE_FAIL WELCH {de} {dg} {dev} {val} != {old}')
 print('X01_HF1_IDENTITY_GATE WELCH=162/162',flush=True)
 pair=sa.valid[0]&sb.valid[0]
 for dev,df,sh in [('T_E4',a,sa),('T_GW5',b,sb)]:
  err=sh.error(0,'CNN');miss=sh.missing('CNN')
  sel,cov=rank_keep(numeric(df,'score_CNN_COMBINED'),sub,idx,pair,miss,.8)
  val=weighted_quantile(err[sel],sub[sel],.9)
  row=subset[(subset.delta_e4_s==0)&(subset.delta_gw5_s==0)&(subset.arm=='CNN')&(subset.quantity==dev)]
  require(len(row)==1,'X01_HF1_GATE_CNN_MISSING')
  old=float(row.iloc[0].value);diffs.append(abs(val-old));cnt+=1
  require(abs(val-old)<=1e-9,'X01_HF1_IDENTITY_GATE_FAIL CNN '+dev)
 print('X01_HF1_IDENTITY_GATE_PASS values='+str(cnt)+' max_abs_diff='+str(max(diffs)),flush=True)
 return max(diffs)
