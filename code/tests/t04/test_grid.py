"""No Galaxy input: test paired 81-point grid and CI algebra on artificial subjects."""
from __future__ import annotations
import tempfile,pathlib,unittest
import numpy as np
import pandas as pd
from pipeline import grid_statistics
from locked import METHODS

class TestGrid(unittest.TestCase):
 def test_identical_two_arm_delta_device_exact_zero(self):
  subj=[f'P{i:02}' for i in range(2,25)]
  shifts={str(i):(True,75.,'OK') for i in range(-4,5)}
  rows=[]
  for s in subj:
   r=dict(subject=s,session_index=1,window_i=0,t_start_utc_ms=1000.,ecg_shifts=shifts,
          device_present=True,HR_PPG_welch=74.,HR_CNN=74.,score_WELCH_NONE=1.,score_CNN_NONE=1.)
   for arm in ('WELCH','CNN'):
    for method in METHODS:
     r[f'score_{arm}_{method}']=.5
   rows.append(r)
  left=pd.DataFrame(rows);right=left.copy(deep=True)
  spol=[dict(x,device='galaxy') for x in rows]
  sidx=np.array([f'S{i}' for i in range(1,16)],dtype=str)
  src={}
  for arm in ('WELCH','CNN'):
   src[arm]=dict(subject=sidx,indices=np.zeros(15),valid=np.ones(15,bool),steady=np.ones(15,bool),
     scores={m:np.ones(15)*.5 for m in METHODS},missing=np.zeros(15,bool),error=np.ones(15),ids=sidx.tolist())
  src['summary']=pd.DataFrame([dict(arm=a,scope='ALL',method=m,coverage_at_tau=.8 if m!='NONE' else np.nan,p90_bpm=1.)
                for a in ('WELCH','CNN') for m in METHODS])
  models={'t03tau':{m:{'tau':.2} for m in ('ACC','PPG_SQI','COMBINED')},
          'tb':{'WELCH':{'MOSCATO_ADAPT':{'tau':.2}},
                'CNN':{m:{'tau':.2} for m in ('ACC','PPG_SQI','COMBINED','MOSCATO_ADAPT')}}}
  with tempfile.TemporaryDirectory() as tmp:
   out=pathlib.Path(tmp)
   grid,spol_out,_,_=grid_statistics(left,right,spol,src,models,out)
   self.assertEqual(len(grid),81*2*5*2*6)
   d=grid[grid.quantity.eq('delta_device')]
   self.assertTrue(np.all(d.value.fillna(0).to_numpy()==0.))
   self.assertTrue(np.all(d.ci_low.fillna(0).to_numpy()==0.))
   self.assertTrue(np.all(d.ci_high.fillna(0).to_numpy()==0.))
   self.assertEqual(len(spol_out),2)

if __name__=='__main__':unittest.main(verbosity=2)
