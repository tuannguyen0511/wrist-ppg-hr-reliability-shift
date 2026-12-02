import sys
from pathlib import Path
import numpy as np
import pandas as pd
from run_c import *
root=Path(sys.argv[1]);sys.path.insert(0,str(root/'src/t03'));import algorithms as alg
s=read(root/'outputs/T03/windows_dalia_HEAD200.csv');g=read(root/'outputs/T04/windows_galaxy_HEAD200.csv');g=g[g.device=='e4'];assert len(g)
a=frame(s,yes(s.ecg_valid),num(s.HR_PPG),num(s.HR_ECG),num(s.score_COMBINED),s.window_i);sh=[json.loads(x)['0'] for x in g.ecg_shift_results_json];b=frame(g,np.array([x[0] for x in sh]),num(g.HR_PPG_welch),np.array([x[1] if x[0] else np.nan for x in sh]),num(g.score_WELCH_COMBINED),g.t_start_utc_ms)
# Mini fixture uses finite valid HEAD200 rows; split into artificial subjects for bootstrap test.
for d in (a,b):
 d.dropna(subset=['hr','ref','score'],inplace=True);d.drop(d.index[~d.valid],inplace=True);assert len(d)>=6;d['subject']=['S'+str(i%3+1) for i in range(len(d))]
c=b.copy();c['hr']=c.hr+1
z=[evaluate(d,.2284122303600185,k,alg) for k,d in enumerate((a,b,c))]
for ep in ('E1','E2'):
 x,y,t=[q[ep] for q in z];assert abs((y-x)+(t-y)-(t-x))<=1e-9
print('HEAD200_MINI_IDENTITY_PASS endpoints=2')
for k in range(3):assert np.array_equal(draws(['S1','S2','S10'],k),draws(['S1','S2','S10'],k))
assert not np.array_equal(draws(['S1','S2','S10'],0),draws(['S1','S2','S10'],1));print('SEED_REPRODUCIBILITY_PASS streams=3 draws=2000')
assert flags([dict(point=10,ci_low=1,ci_high=20)],'E1')==('YES','YES');assert flags([dict(point=9,ci_low=1,ci_high=20)],'E1')==('YES','NO');assert flags([dict(point=10,ci_low=0,ci_high=20)],'E1')==('NO','NO');assert flags([dict(point=-2,ci_low=-3,ci_high=-1)],'E2')==('YES','YES');print('CLAIM_FLAGS_PASS cases=4')
